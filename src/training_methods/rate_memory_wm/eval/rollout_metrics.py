"""Autonomous World Model rollout validation: 2D Path Wasserstein-2, Chapman-Kolmogorov, and Memory Kernel Norms."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
from torch.utils.data import DataLoader

from ..method import RateMemoryWorldModelMethod
from ..probes.info_probes import GridAttentionPoolProbe, _node_invariant_features


def exact_empirical_wasserstein2_2d(pts_a: np.ndarray, pts_b: np.ndarray, max_points: int = 256, seed: int = 0) -> float:
    """Exact 2D Earth Mover / Wasserstein-2 distance between equal-sized empirical subsamples."""
    rng = np.random.default_rng(seed)
    n = min(len(pts_a), len(pts_b), max_points)
    if n == 0:
        return 0.0
    ia = rng.choice(len(pts_a), size=n, replace=False) if len(pts_a) > n else np.arange(n)
    ib = rng.choice(len(pts_b), size=n, replace=False) if len(pts_b) > n else np.arange(n)
    cost_sq = cdist(pts_a[ia], pts_b[ib], metric="sqeuclidean")
    row_ind, col_ind = linear_sum_assignment(cost_sq)
    return float(np.sqrt(np.mean(cost_sq[row_ind, col_ind])))


@torch.no_grad()
def evaluate_autonomous_rollouts(
    method: RateMemoryWorldModelMethod,
    test_loader: DataLoader,
    device: torch.device,
    *,
    ncp_probe_state: dict[str, Any] | None = None,
    long_horizon_steps: int = 100,
    ck_lag: int = 3,
    rollout_swarm: int = 8,
) -> dict[str, Any]:
    """Validate long-horizon autonomous NeuralGLE stability, 2D (n_core, n_pre) W2 path fidelity, and CK consistency."""
    method.eval()
    degree_dims = tuple(2 * ell + 1 for ell in method.l_degrees)

    ncp_probe: GridAttentionPoolProbe | None = None
    y_mean = y_std = None
    if ncp_probe_state is not None:
        ncp_probe = GridAttentionPoolProbe(
            int(ncp_probe_state["d_inv"]),
            out_dim=2,
            hidden=64,
            rms_norm_input=bool(ncp_probe_state.get("rms_norm_input", False)),
        ).to(device)
        ncp_probe.load_state_dict(ncp_probe_state["state_dict"])
        ncp_probe.eval()
        y_mean = ncp_probe_state["y_mean"].to(device)
        y_std = ncp_probe_state["y_std"].to(device)

    zs_init_list, zeq_init_list, past_lists, md_ncp_fut_list = [], [], [], []
    for batch in test_loader:
        b_dev = {k: v.to(device) for k, v in batch.items()}
        coords, aux, box = method._select_frame_inputs(b_dev, frame_idx=-1)
        bn = method.encode(coords, atom_aux=aux, box_length=box, deterministic=True)
        zs_init_list.append(bn.mu_s)
        zeq_init_list.append(bn.mu_eq)
        if "n_core_pre_fut" in b_dev:
            md_ncp_fut_list.append(b_dev["n_core_pre_fut"])

        h_avail = b_dev["obs_hist"].shape[1]
        p_frames = []
        if method.memory_len > 0 and h_avail > 1:
            n_past = min(method.memory_len, h_avail - 1)
            for idx in range(h_avail - 1 - n_past, h_avail - 1):
                cp, ap, _ = method._select_frame_inputs(b_dev, frame_idx=idx)
                p_frames.append(method.encode(cp, atom_aux=ap, box_length=box, deterministic=True).mu_s)
        past_lists.append(p_frames)
        if sum(len(x) for x in zs_init_list) >= 64:
            break

    zs0 = torch.cat(zs_init_list, dim=0)[:64]
    zeq0 = torch.cat(zeq_init_list, dim=0)[:64]
    past_merged: list[torch.Tensor] = []
    if past_lists and past_lists[0]:
        for t_i in range(len(past_lists[0])):
            past_merged.append(torch.cat([pl[t_i] for pl in past_lists], dim=0)[:64])

    # 1. Long-horizon autonomous rollout stability (up to 300 macrosteps without touching atoms; chunked to 16 anchors for safe VRAM!)
    n_long = min(16, len(zs0))
    past_long = [p[:n_long] for p in past_merged] if past_merged else None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pred_lat_long, _, pred_zs_long = method.rollout(
        zs0[:n_long],
        zeq0[:n_long],
        past_zs=past_long,
        steps=long_horizon_steps,
        swarm_size=min(4, rollout_swarm),
        stochastic=True,
    )
    finite_fraction = float(torch.isfinite(pred_lat_long).float().mean().item())
    init_rms = float(torch.sqrt(zs0[:n_long].pow(2).mean() + 1e-8).item())
    end_rms = float(torch.sqrt(pred_zs_long[:, :, -1].pow(2).mean() + 1e-8).item())
    rms_ratio = end_rms / max(init_rms, 1e-6)
    del pred_lat_long, pred_zs_long

    # 2. 2D Transition-Path Wasserstein-2 distance W_2 in (n_core, n_pre) plane
    path_w2 = None
    if ncp_probe is not None and md_ncp_fut_list:
        md_ncp = torch.cat(md_ncp_fut_list, dim=0)[: len(zs0)]  # [B, M_sw, K_md, 2]
        k_md = md_ncp.shape[2]
        pred_lat_short, _, zs_short = method.rollout(
            zs0,
            zeq0,
            past_zs=past_merged,
            steps=k_md,
            swarm_size=rollout_swarm,
            stochastic=True,
        )
        b_sz, s_sz, k_sz, m_nodes, d_s = zs_short.shape
        s_dim_flat = m_nodes * d_s
        m_harm = sum(degree_dims)
        if zeq0.numel() > 0 and m_harm > 0:
            zeq_rep = pred_lat_short[..., s_dim_flat:].reshape(b_sz * s_sz * k_sz, m_nodes, method.d_v, m_harm)
        else:
            zeq_rep = zs_short.new_zeros((b_sz * s_sz * k_sz, m_nodes, 0, 0))
        z_inv_flat = _node_invariant_features(zs_short.reshape(b_sz * s_sz * k_sz, m_nodes, d_s), zeq_rep, degree_dims)
        pred_ncp = (ncp_probe(z_inv_flat) * y_std + y_mean).view(b_sz, s_sz, k_sz, 2)

        wm_pts = pred_ncp.reshape(-1, 2).cpu().numpy()
        md_pts = md_ncp.reshape(-1, 2).cpu().numpy()
        md_scale = np.maximum(md_pts.std(axis=0, keepdims=True), 1e-4)
        path_w2 = exact_empirical_wasserstein2_2d(wm_pts / md_scale, md_pts / md_scale)

    # 3. Chapman-Kolmogorov transition consistency: direct 2*ck_lag rollout vs restarted two-stage ck_lag + ck_lag
    _, _, zs_direct = method.rollout(zs0, zeq0, past_zs=past_merged, steps=2 * ck_lag, swarm_size=rollout_swarm, stochastic=True)
    _, _, zs_half1 = method.rollout(zs0, zeq0, past_zs=past_merged, steps=ck_lag, swarm_size=rollout_swarm, stochastic=True)
    mid_s = zs_half1[:, :, -1].reshape(-1, method.num_nodes, method.d_s)
    mid_eq = (
        zeq0.unsqueeze(1).expand(len(zs0), rollout_swarm, *zeq0.shape[1:]).reshape(-1, *zeq0.shape[1:])
        if zeq0.numel() > 0
        else mid_s.new_zeros((len(mid_s), method.num_nodes, 0, 0))
    )
    _, _, zs_half2 = method.rollout(mid_s, mid_eq, past_zs=None, steps=ck_lag, swarm_size=1, stochastic=True)
    end_direct = zs_direct[:, :, -1].mean(dim=(1, 2))  # [B, d_s]
    end_chained = zs_half2[:, 0, -1].view(len(zs0), rollout_swarm, method.num_nodes, method.d_s).mean(dim=(1, 2))
    ck_error = float(torch.sqrt((end_direct - end_chained).pow(2).mean() + 1e-12).item())

    bath_ctx = method.dynamics.infer_bath_context(zs0)
    t_eff_vals = method.dynamics.effective_temperature(bath_ctx)
    out = {
        "long_rollout_steps": long_horizon_steps,
        "rollout_finite_fraction": finite_fraction,
        "rollout_rms_ratio_end_vs_start": rms_ratio,
        "transition_path_w2": path_w2,
        "chapman_kolmogorov_error": ck_error,
        "memory_kernel_norm": float(method.dynamics.memory_kernel_norm().item()),
        "effective_temperature": float(t_eff_vals.mean().item()),
        "prony_timescales": method.dynamics.prony_timescales(),
    }
    if t_eff_vals.ndim > 0 and t_eff_vals.numel() > 1:
        out["effective_temperature_std"] = float(t_eff_vals.std(unbiased=False).item())
        out["effective_temperature_min"] = float(t_eff_vals.min().item())
        out["effective_temperature_max"] = float(t_eff_vals.max().item())
    return out
