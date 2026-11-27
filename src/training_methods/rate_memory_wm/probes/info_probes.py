"""Frozen Information Probes & Latent Shooting: Committor CMI (bits), Information Ladder, (n_core, n_pre), and DP R^2."""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..method import RateMemoryWorldModelMethod

LN2 = math.log(2.0)


def _node_invariant_features(z_s: torch.Tensor, z_eq: torch.Tensor, degree_dims: tuple[int, ...]) -> torch.Tensor:
    """Build strictly SO(3)-invariant per-node readout features [z_s, rms(z_eq,l)] -> [B, M, D_inv]."""
    if z_eq.numel() == 0 or not degree_dims:
        return z_s
    blocks = torch.split(z_eq, degree_dims, dim=-1)
    eq_norms = torch.cat([torch.sqrt(blk.pow(2).mean(dim=-1) + 1e-8) for blk in blocks], dim=-1)
    return torch.cat([z_s, eq_norms], dim=-1)


@torch.no_grad()
def collect_frozen_representations(
    method: RateMemoryWorldModelMethod,
    loader: DataLoader,
    device: torch.device,
    *,
    active_stages: int | None = None,
) -> dict[str, torch.Tensor]:
    """Extract detached present + causal-history SO(3)-invariant representations and probe targets."""
    method.eval()
    degree_dims = tuple(2 * ell + 1 for ell in method.l_degrees)
    z_curr_list, z_hist_list, zs_raw_list, zeq_raw_list = [], [], [], []
    past_zs_batches: list[torch.Tensor] = []
    f_curr_list = []
    p_comm_list, ncp_list, dp_list = [], [], []
    rates = []

    for batch in loader:
        b_dev = {k: v.to(device) for k, v in batch.items()}
        coords, aux, box = method._select_frame_inputs(b_dev, frame_idx=-1)
        bn = method.encode(coords, atom_aux=aux, box_length=box, deterministic=True, active_stages=active_stages)
        z_inv = _node_invariant_features(bn.mu_s, bn.mu_eq, degree_dims)
        f_pred = method.field_decoder(bn.mu_s, bn.mu_eq)
        z_curr_list.append(z_inv.cpu())
        zs_raw_list.append(bn.mu_s.cpu())
        zeq_raw_list.append(bn.mu_eq.cpu())
        f_curr_list.append(f_pred.cpu())
        rates.append(float(bn.rate_bits_per_node.item()))

        h_avail = b_dev["obs_hist"].shape[1]
        h_feats = []
        past_mu_frames = []
        for h_i in range(h_avail):
            c_h, a_h, _ = method._select_frame_inputs(b_dev, frame_idx=h_i)
            bn_h = method.encode(c_h, atom_aux=a_h, box_length=box, deterministic=True, active_stages=active_stages)
            h_feats.append(_node_invariant_features(bn_h.mu_s, bn_h.mu_eq, degree_dims).mean(dim=1))
            if h_i < h_avail - 1:
                past_mu_frames.append(bn_h.mu_s.cpu())
        z_hist_list.append(torch.cat(h_feats, dim=-1).cpu())
        if past_mu_frames and method.memory_len > 0:
            n_past = min(method.memory_len, len(past_mu_frames))
            past_zs_batches.append(torch.stack(past_mu_frames[-n_past:], dim=1))  # [B, L_mem, M, d_s]

        if "p_committor" in batch:
            p_comm_list.append(batch["p_committor"].float())
        if "n_core_pre_curr" in batch:
            ncp_list.append(batch["n_core_pre_curr"].float())
        if "dp_target" in batch:
            dp_list.append(batch["dp_target"].float())

    out: dict[str, torch.Tensor] = {
        "z_curr": torch.cat(z_curr_list, dim=0),       # [N, M, D_inv]
        "z_hist": torch.cat(z_hist_list, dim=0),       # [N, H * D_inv]
        "z_s": torch.cat(zs_raw_list, dim=0),          # [N, M, d_s]
        "z_eq": torch.cat(zeq_raw_list, dim=0),        # [N, M, d_v, M_harm]
        "f_curr": torch.cat(f_curr_list, dim=0),       # [N, M, F_fields]
        "rate_bits": torch.tensor(float(np.mean(rates)) if rates else 0.0),
    }
    if past_zs_batches:
        out["past_zs"] = torch.cat(past_zs_batches, dim=0)  # [N, L_mem, M, d_s]
    if p_comm_list:
        out["p_committor"] = torch.cat(p_comm_list, dim=0)
    if ncp_list:
        out["n_core_pre"] = torch.cat(ncp_list, dim=0)
    if dp_list:
        out["dp_target"] = torch.cat(dp_list, dim=0)
    return out


class GridAttentionPoolProbe(nn.Module):
    """SO(3)-invariant Attention + Mean + Max pooling readout over grid nodes -> logits/targets."""

    def __init__(self, d_in: int, out_dim: int = 1, hidden: int = 64, *, rms_norm_input: bool = False):
        super().__init__()
        self.rms_norm_input = bool(rms_norm_input)
        self.node_mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.attn = nn.Linear(hidden, 1)
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, z_nodes: torch.Tensor) -> torch.Tensor:
        if self.rms_norm_input:
            rms = torch.sqrt(z_nodes.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-6)
            z_nodes = z_nodes / rms
        h = self.node_mlp(z_nodes)  # [B, M, H]
        w = torch.softmax(self.attn(h), dim=1)
        attn_pool = (w * h).sum(dim=1)
        mean_pool = h.mean(dim=1)
        max_pool = h.amax(dim=1)
        return self.head(torch.cat([attn_pool, mean_pool, max_pool], dim=-1))


def _soft_bce(logits: torch.Tensor, p_target: torch.Tensor) -> torch.Tensor:
    q = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    p = p_target.clamp(0.0, 1.0)
    return -(p * torch.log(q) + (1.0 - p) * torch.log(1.0 - q))


def _r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    ss_res = (pred - target).pow(2).sum().item()
    ss_tot = (target - target.mean(dim=0, keepdim=True)).pow(2).sum().item()
    return float(1.0 - ss_res / max(ss_tot, 1e-8))


def fit_and_evaluate_probes(
    method: RateMemoryWorldModelMethod,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    *,
    probe_epochs: int = 200,
    lr: float = 3e-3,
    pre_core_cutoff: float | None = None,
    active_stages: int | None = None,
    run_latent_shooting: bool = True,
    shooting_branches: int = 64,
    shooting_steps: int = 20,
) -> dict[str, Any]:
    """Fit frozen probes strictly on `train` split and evaluate predictive information on `test` split."""
    tr = collect_frozen_representations(method, train_loader, device, active_stages=active_stages)
    te = collect_frozen_representations(method, test_loader, device, active_stages=active_stages)

    z_tr = tr["z_curr"].to(device)
    z_te = te["z_curr"].to(device)
    f_tr = tr["f_curr"].to(device)
    d_inv = z_tr.shape[-1]
    results: dict[str, Any] = {"rate_bits_per_node": float(te["rate_bits"].item())}

    # 1. Committor Probe (Markovian present state Z_t) -> Delta I_comm^all and Delta I_comm^pre [bits]
    comm_probe: GridAttentionPoolProbe | None = None
    if "p_committor" in tr and "p_committor" in te:
        p_tr = tr["p_committor"].to(device)
        p_te = te["p_committor"].to(device)

        comm_probe = GridAttentionPoolProbe(d_inv, out_dim=1, hidden=64).to(device)
        opt = torch.optim.AdamW(comm_probe.parameters(), lr=lr, weight_decay=1e-3)
        for _ in range(probe_epochs):
            opt.zero_grad(set_to_none=True)
            loss = _soft_bce(comm_probe(z_tr).squeeze(-1), p_tr).mean()
            loss.backward()
            opt.step()

        comm_probe.eval()
        with torch.no_grad():
            p_bar = p_tr.mean().clamp(1e-6, 1.0 - 1e-6)
            base_ce_all = -(p_te * torch.log(p_bar) + (1.0 - p_te) * torch.log(1.0 - p_bar))
            pred_logits = comm_probe(z_te).squeeze(-1)
            pred_q = torch.sigmoid(pred_logits)
            model_ce_all = _soft_bce(pred_logits, p_te)
            delta_i_all = float((base_ce_all.mean() - model_ce_all.mean()).item() / LN2)

            delta_i_pre = delta_i_all
            if "n_core_pre" in te and "n_core_pre" in tr:
                ncore_te = te["n_core_pre"][:, 0].to(device)
                ncore_tr = tr["n_core_pre"][:, 0].to(device)
                cutoff = float(pre_core_cutoff) if pre_core_cutoff is not None else (5.0 if method.grid_size > 1 else 25.0)
                pre_mask = ncore_te <= cutoff
                tr_pre_mask = ncore_tr <= cutoff
                if pre_mask.sum() >= 3 and tr_pre_mask.sum() >= 8:
                    pre_probe = GridAttentionPoolProbe(d_inv, out_dim=1, hidden=48).to(device)
                    opt_pre = torch.optim.AdamW(pre_probe.parameters(), lr=lr, weight_decay=3e-3)
                    with torch.enable_grad():
                        for _ in range(probe_epochs):
                            opt_pre.zero_grad(set_to_none=True)
                            lp = _soft_bce(pre_probe(z_tr[tr_pre_mask]).squeeze(-1), p_tr[tr_pre_mask]).mean()
                            lp.backward()
                            opt_pre.step()
                    pre_probe.eval()
                    p_bar_pre = p_tr[tr_pre_mask].mean().clamp(1e-6, 1.0 - 1e-6)
                    base_ce_pre = -(p_te[pre_mask] * torch.log(p_bar_pre) + (1.0 - p_te[pre_mask]) * torch.log(1.0 - p_bar_pre))
                    pre_ce = _soft_bce(pre_probe(z_te[pre_mask]).squeeze(-1), p_te[pre_mask])
                    delta_i_pre = float((base_ce_pre.mean() - pre_ce.mean()).item() / LN2)

        zh_tr = tr["z_hist"].to(device)
        zh_te = te["z_hist"].to(device)
        hist_probe = nn.Sequential(nn.Linear(zh_tr.shape[-1], 64), nn.SiLU(), nn.Linear(64, 1)).to(device)
        opt_h = torch.optim.AdamW(hist_probe.parameters(), lr=lr, weight_decay=1e-3)
        for _ in range(probe_epochs):
            opt_h.zero_grad(set_to_none=True)
            lh = _soft_bce(hist_probe(zh_tr).squeeze(-1), p_tr).mean()
            lh.backward()
            opt_h.step()
        with torch.no_grad():
            hist_ce = _soft_bce(hist_probe(zh_te).squeeze(-1), p_te)
            delta_i_hist = float((base_ce_all.mean() - hist_ce.mean()).item() / LN2)

        results.update(
            {
                "delta_i_comm_all_bits": delta_i_all,
                "delta_i_comm_pre_bits": delta_i_pre,
                "delta_i_comm_hist_bits": delta_i_hist,
                "memory_recovered_info_bits": max(0.0, delta_i_hist - delta_i_all),
                "committor_r2": _r2_score(pred_q, p_te),
                "committor_brier": float((pred_q - p_te).pow(2).mean().item()),
            }
        )

    # 2. (n_core, n_pre) Probe (with RMS-normalized rollout state support for W2 and Latent Shooting!)
    ncp_probe: GridAttentionPoolProbe | None = None
    if "n_core_pre" in tr and "n_core_pre" in te:
        y_tr = tr["n_core_pre"].to(device)
        y_te = te["n_core_pre"].to(device)
        y_mean = y_tr.mean(dim=0, keepdim=True)
        y_std = y_tr.std(dim=0, keepdim=True).clamp_min(1e-5)

        ncp_probe = GridAttentionPoolProbe(d_inv, out_dim=2, hidden=64, rms_norm_input=True).to(device)
        opt_n = torch.optim.AdamW(ncp_probe.parameters(), lr=lr, weight_decay=1e-3)
        for _ in range(probe_epochs):
            opt_n.zero_grad(set_to_none=True)
            pred_n = ncp_probe(z_tr)
            ln = (pred_n - (y_tr - y_mean) / y_std).pow(2).mean()
            ln.backward()
            opt_n.step()

        ncp_probe.eval()
        with torch.no_grad():
            pred_te = ncp_probe(z_te) * y_std + y_mean
            results["n_core_r2"] = _r2_score(pred_te[:, 0], y_te[:, 0])
            results["n_pre_r2"] = _r2_score(pred_te[:, 1], y_te[:, 1])
            results["_ncp_probe_state"] = {
                "state_dict": {k: v.cpu() for k, v in ncp_probe.state_dict().items()},
                "y_mean": y_mean.cpu(),
                "y_std": y_std.cpu(),
                "d_inv": d_inv,
                "rms_norm_input": True,
            }

    # 3. Node-wise Dynamic Propensity DP^(m) Probe -> R^2
    if "dp_target" in tr and "dp_target" in te:
        dp_tr = tr["dp_target"].to(device)
        dp_te = te["dp_target"].to(device)
        dp_probe = nn.Sequential(nn.Linear(d_inv, 64), nn.SiLU(), nn.Linear(64, 1)).to(device)
        opt_d = torch.optim.AdamW(dp_probe.parameters(), lr=lr, weight_decay=1e-3)
        for _ in range(probe_epochs):
            opt_d.zero_grad(set_to_none=True)
            ld = (dp_probe(z_tr).squeeze(-1) - dp_tr).pow(2).mean()
            ld.backward()
            opt_d.step()
        with torch.no_grad():
            pred_dp = dp_probe(z_te).squeeze(-1)
            results["dp_r2"] = _r2_score(pred_dp.reshape(-1, 1), dp_te.reshape(-1, 1))

    # 4. Latent Shooting Committor (autonomous generative shooting; endpoint readout fitted strictly on TRAIN rollouts!)
    if run_latent_shooting and "p_committor" in te and "p_committor" in tr and method.variant not in ("vamp_tae", "spib"):
        t0 = time.perf_counter()
        k_shoot = min(int(shooting_steps), max(1, int(method.rollout_steps)))
        s_dim_flat = method.num_nodes * method.d_s
        m_harm = sum(2 * ell + 1 for ell in method.l_degrees)
        degree_dims = tuple(2 * ell + 1 for ell in method.l_degrees)

        @torch.no_grad()
        def _rollout_endpoint_summary(
            zs_all: torch.Tensor,
            zeq_all: torch.Tensor,
            past_all_t: torch.Tensor | None,
            n_branches: int,
        ) -> torch.Tensor:
            """Summarize autonomous K-step rollout endpoint fields+latents into permutation-invariant [N, 3*D_feat]."""
            feats = []
            k_hot = max(1, method.num_nodes // 16)
            for st in range(0, len(zs_all), 16):
                ed = min(st + 16, len(zs_all))
                p_slice = (
                    [past_all_t[st:ed, li].to(device) for li in range(past_all_t.shape[1])]
                    if past_all_t is not None
                    else None
                )
                pred_lat_traj, pred_f_traj, zs_traj = method.rollout(
                    zs_all[st:ed].to(device),
                    zeq_all[st:ed].to(device),
                    past_zs=p_slice,
                    steps=k_shoot,
                    swarm_size=n_branches,
                    stochastic=(method.variant != "det_jepa"),
                )
                zs_end = zs_traj[:, :, -1]          # [b, S, M, d_s]
                f_end = pred_f_traj[:, :, -1]       # [b, S, M, F]
                b_c, s_c = zs_end.shape[:2]
                if zeq_all.numel() > 0:
                    zeq_end = pred_lat_traj[:, :, -1, s_dim_flat:].reshape(
                        b_c * s_c, method.num_nodes, method.d_v, m_harm
                    )
                else:
                    zeq_end = zs_end.new_zeros((b_c * s_c, method.num_nodes, 0, 0))
                z_end_inv = _node_invariant_features(
                    zs_end.reshape(b_c * s_c, method.num_nodes, method.d_s), zeq_end, degree_dims
                ).view(b_c, s_c, method.num_nodes, -1)
                zf_end = torch.cat([z_end_inv, f_end], dim=-1)  # [b, S, M, D_feat]
                f_mean = zf_end.mean(dim=2)
                f_std = zf_end.std(dim=2, unbiased=False)
                f_top = torch.topk(zf_end, k=k_hot, dim=2, largest=True).values.mean(dim=2)
                # Branch-averaged endpoint summary [b, 3*D_feat]
                feats.append(torch.cat([f_mean, f_std, f_top], dim=-1).mean(dim=1))
            return torch.cat(feats, dim=0)

        # Fit calibrated logistic readout strictly on TRAIN autonomous rollout endpoints (zero test peeking!)
        n_tr_shoot = min(len(tr["z_s"]), 256)
        tr_sub_idx = torch.linspace(0, len(tr["z_s"]) - 1, n_tr_shoot).long()
        tr_past_sub = tr["past_zs"][tr_sub_idx] if "past_zs" in tr else None
        x_shoot_tr = _rollout_endpoint_summary(
            tr["z_s"][tr_sub_idx], tr["z_eq"][tr_sub_idx], tr_past_sub, n_branches=min(16, int(shooting_branches))
        )
        p_tr_sub = tr["p_committor"][tr_sub_idx].to(device)
        sh_mu = x_shoot_tr.mean(dim=0, keepdim=True)
        sh_sd = x_shoot_tr.std(dim=0, keepdim=True).clamp_min(1e-4)
        x_tr_n = (x_shoot_tr - sh_mu) / sh_sd

        shoot_head = nn.Sequential(
            nn.Linear(x_tr_n.shape[-1], 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        ).to(device)
        opt_sh = torch.optim.AdamW(shoot_head.parameters(), lr=lr, weight_decay=2e-2)
        for _ in range(probe_epochs):
            opt_sh.zero_grad(set_to_none=True)
            lsh = _soft_bce(shoot_head(x_tr_n).squeeze(-1), p_tr_sub).mean()
            lsh.backward()
            opt_sh.step()
        shoot_head.eval()

        # Evaluate strictly on TEST autonomous rollout endpoints
        x_shoot_te = _rollout_endpoint_summary(
            te["z_s"], te["z_eq"], te.get("past_zs"), n_branches=int(shooting_branches)
        )
        p_te = te["p_committor"].to(device)
        with torch.no_grad():
            p_shoot = torch.sigmoid(shoot_head((x_shoot_te - sh_mu) / sh_sd).squeeze(-1))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(te["z_s"]))
        results["latent_shooting_r2"] = _r2_score(p_shoot, p_te)
        results["latent_shooting_mae"] = float((p_shoot - p_te).abs().mean().item())
        results["latent_shooting_brier"] = float((p_shoot - p_te).pow(2).mean().item())
        results["latent_shooting_ms_per_anchor"] = elapsed_ms

    return results
