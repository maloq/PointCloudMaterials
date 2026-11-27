"""Multi-temperature & iso-structural remelting benchmark for condition-free Rate-Memory World Models."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import zarr

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path

from ..envs.lj3d import (
    _integrate_verlet_segment,
    build_fcc_supercell,
    lj_forces_and_energies,
)
from ..envs.order_params import (
    compute_steinhardt_lechner_dellago,
    largest_cluster_masses,
)
from ..envs.schema import canonicalize_train_test_split
from ..method import RateMemoryWorldModelMethod
from ..models.grid_encoder import _knn_periodic, make_periodic_grid_centers
from ..models.harmonics import cosine_cutoff
from ..probes.info_probes import GridAttentionPoolProbe, _node_invariant_features, _r2_score, _soft_bce
from .rollout_metrics import exact_empirical_wasserstein2_2d


def _auroc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    pos_ranks = ranks[labels == 1].sum()
    n_p, n_n = float(len(pos)), float(len(neg))
    return float((pos_ranks - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-7 or np.std(b) < 1e-7:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _compute_jvp_batch(pos_anchor: torch.Tensor, box_len: float, r_cut: float = 2.50, jvp_dirs: int = 4) -> np.ndarray:
    dev = pos_anchor.device
    n_anc, n_atoms, _ = pos_anchor.shape
    jvp_comp_np = np.empty((n_anc, n_atoms, jvp_dirs), dtype=np.float32)
    tau_jvp = 25 * 0.004

    def short_det_force_flow(r_in: torch.Tensor) -> torch.Tensor:
        f_0, _ = lj_forces_and_energies(r_in, box_len, r_cut=r_cut)
        r_mid = r_in + 0.5 * (tau_jvp * tau_jvp) * f_0
        f_1, _ = lj_forces_and_energies(r_mid, box_len, r_cut=r_cut)
        return 0.5 * (f_0 + f_1)

    for st in range(0, n_anc, 4):
        ed = min(st + 4, n_anc)
        b_j = ed - st
        p_a = pos_anchor[st:ed]
        raw_d = torch.randn((b_j, jvp_dirs, n_atoms * 3), device=dev)
        q_d, _ = torch.linalg.qr(raw_d.transpose(1, 2))
        t_dirs = q_d.transpose(1, 2).reshape(b_j, jvp_dirs, n_atoms, 3)
        cols = []
        with torch.enable_grad():
            for p_i in range(jvp_dirs):
                _, jvp_f = torch.autograd.functional.jvp(short_det_force_flow, p_a, t_dirs[:, p_i], create_graph=False)
                cols.append(torch.sqrt(jvp_f.pow(2).sum(dim=-1) + 1e-8).detach())
        jvp_comp_np[st:ed] = torch.stack(cols, dim=-1).cpu().numpy()
    return jvp_comp_np


def evaluate_multitemp_checkpoint(
    cfg_path: str | Path,
    *,
    iso_source_zarr: str | Path | None = None,
    baseline_json: str | Path | None = None,
    seed: int = 20261127,
) -> dict[str, Any]:
    """Run held-out natural multi-T + iso-structural 20-embryo remelting benchmark on a frozen checkpoint.

    Fits all diagnostic readouts strictly on the model's declared `train` split (zero test or OOD-T peeking).
    Never passes explicit temperature to encoder, dynamics, or probes.
    """
    t_wall0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    cfg = load_config(cfg_path, resolve_tokens=True)
    out_dir = resolve_path(cfg["output_dir"])
    tech_dir = out_dir / "technical"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(tech_dir / "last.pt", map_location=dev, weights_only=False)
    model = RateMemoryWorldModelMethod(cfg).to(dev)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    zarr_path = resolve_path(cfg["data"]["swarm_path"])
    store = zarr.open_group(str(zarr_path), mode="r")
    meta = dict(store.attrs.get("metadata", {}))
    box_len = float(meta["box_length"])
    r_nb = float(meta["r_nb"])
    r_grid = float(meta["r_grid"])
    grid_size = int(meta["grid_size"])
    dt_macro = float(meta["dt_macro"])
    degree_dims = tuple(2 * ell + 1 for ell in model.l_degrees)
    m_harm = sum(degree_dims)
    s_dim_flat = model.num_nodes * model.d_s
    m_nodes = model.num_nodes

    split_raw = np.asarray(store["split"][:])
    splits = canonicalize_train_test_split(len(split_raw), split_array=split_raw)
    tr_idx, te_idx = splits["train"], splits["test"]

    obs_bar_orig = np.asarray(store["obs_bar_hist"][:], dtype=np.float32)
    obs_raw_orig = np.asarray(store["obs_hist"][:], dtype=np.float32)
    cage_orig = np.asarray(store["cage_var_hist"][:], dtype=np.float32)
    jvp_orig = np.asarray(store["jvp_compliance"][:], dtype=np.float32)
    ncp_orig = np.asarray(store["n_core_pre_curr"][:], dtype=np.float32)
    pcomm_orig = np.asarray(store["p_committor"][:], dtype=np.float32)
    dp_orig = np.asarray(store["dp_target"][:], dtype=np.float32)
    temp_orig = np.asarray(store["temperature_audit"][:], dtype=np.float32)

    print(f"[Multi-T Eval] Fitting frozen readouts strictly on TRAIN ({len(tr_idx)} anchors)...", flush=True)
    z_tr_list, x_box_tr, y_box_tr = [], [], []
    with torch.no_grad():
        for s in range(0, len(tr_idx), 32):
            sl = tr_idx[s : s + 32]
            b_d = {
                "obs_hist": torch.from_numpy(obs_raw_orig[sl]).to(dev),
                "obs_bar_hist": torch.from_numpy(obs_bar_orig[sl]).to(dev),
                "cage_var_hist": torch.from_numpy(cage_orig[sl]).to(dev),
                "jvp_compliance": torch.from_numpy(jvp_orig[sl]).to(dev),
                "box_length": torch.full((len(sl),), box_len, device=dev),
            }
            cc, ac, bc = model._select_frame_inputs(b_d, frame_idx=-1)
            bn = model.encode(cc, atom_aux=ac, box_length=bc, deterministic=True)
            z_inv = _node_invariant_features(bn.mu_s, bn.mu_eq, degree_dims)
            z_tr_list.append(z_inv)

            b_ctx = model.dynamics.infer_bath_context(bn.mu_s)
            t_eff_b = model.dynamics.effective_temperature(b_ctx)
            t3 = t_eff_b.view(-1, 1, 1) if t_eff_b.ndim == 1 else t_eff_b
            t4 = t_eff_b.view(-1, 1, 1, 1) if t_eff_b.ndim == 1 else t_eff_b
            ms = model.dynamics._eval_mob_s(bn.mu_s, b_ctx)
            meq = model.dynamics._eval_mob_eq(bn.mu_s, b_ctx).view(*bn.mu_s.shape[:-1], model.d_v, len(degree_dims))
            for noisy in (False, True):
                if not noisy:
                    zs_u, zeq_u = bn.mu_s, bn.mu_eq
                else:
                    zs_u = bn.mu_s + torch.sqrt(2.0 * t3 * dt_macro) * model.dynamics._smooth_stencil(
                        torch.sqrt(ms) * torch.randn_like(bn.mu_s)
                    )
                    if model.dynamics.state_dependent_t_eff and model.dynamics.is_grid:
                        meq_full = model.dynamics._expand_eq_mobility(meq)
                        zeq_u = bn.mu_eq + torch.sqrt(2.0 * t4 * dt_macro) * model.dynamics._smooth_stencil_eq(
                            torch.sqrt(meq_full) * torch.randn_like(bn.mu_eq)
                        )
                    else:
                        blks = torch.split(bn.mu_eq, degree_dims, dim=-1)
                        zeq_u = torch.cat(
                            [zb + torch.sqrt(2.0 * meq[..., i : i + 1] * t4 * dt_macro) * torch.randn_like(zb) for i, zb in enumerate(blks)],
                            dim=-1,
                        )
                fd_u = model.field_decoder(zs_u, zeq_u)
                zi_u = torch.cat([_node_invariant_features(zs_u, zeq_u, degree_dims), fd_u], dim=-1).cpu().numpy()
                k_hot = max(1, m_nodes // 16)
                top_k = np.partition(zi_u, m_nodes - k_hot, axis=1)[:, -k_hot:, :].mean(axis=1)
                xb = np.concatenate([zi_u.mean(axis=1), zi_u.std(axis=1), top_k], axis=-1)
                x_box_tr.append(xb)
                y_box_tr.append(ncp_orig[sl])

    z_tr = torch.cat(z_tr_list, dim=0)
    p_tr = torch.from_numpy(pcomm_orig[tr_idx]).to(dev)
    y_ncp_tr = torch.from_numpy(ncp_orig[tr_idx]).to(dev)
    dp_tr = torch.from_numpy(dp_orig[tr_idx]).to(dev)
    d_inv = z_tr.shape[-1]

    comm_probe = GridAttentionPoolProbe(d_inv, out_dim=1, hidden=64).to(dev)
    opt_c = torch.optim.AdamW(comm_probe.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(200):
        opt_c.zero_grad(set_to_none=True)
        _soft_bce(comm_probe(z_tr).squeeze(-1), p_tr).mean().backward()
        opt_c.step()
    comm_probe.eval()

    y_mean = y_ncp_tr.mean(dim=0, keepdim=True)
    y_std = y_ncp_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    ncp_probe = GridAttentionPoolProbe(d_inv, out_dim=2, hidden=64, rms_norm_input=True).to(dev)
    opt_n = torch.optim.AdamW(ncp_probe.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(200):
        opt_n.zero_grad(set_to_none=True)
        (ncp_probe(z_tr) - (y_ncp_tr - y_mean) / y_std).pow(2).mean().backward()
        opt_n.step()
    ncp_probe.eval()

    dp_probe = torch.nn.Sequential(torch.nn.Linear(d_inv, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1)).to(dev)
    opt_d = torch.optim.AdamW(dp_probe.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(200):
        opt_d.zero_grad(set_to_none=True)
        (dp_probe(z_tr).squeeze(-1) - dp_tr).pow(2).mean().backward()
        opt_d.step()
    dp_probe.eval()

    xb_mat = np.concatenate(x_box_tr, axis=0)
    yb_mat = np.concatenate(y_box_tr, axis=0)
    b_mu = xb_mat.mean(0, keepdims=True)
    b_sd = np.maximum(xb_mat.std(0, keepdims=True), 0.15)
    xb_n = (xb_mat - b_mu) / b_sd
    phi_b = np.concatenate([xb_n, np.ones((len(xb_n), 1))], axis=-1)
    w_box = np.linalg.solve(phi_b.T @ phi_b + 50.0 * np.eye(phi_b.shape[1]), phi_b.T @ yb_mat)
    d_zf = d_inv + model.out_fields

    def read_box_ncp(zinv_f: np.ndarray) -> np.ndarray:
        lead = zinv_f.shape[:-2]
        fl = zinv_f.reshape(-1, m_nodes, d_zf)
        k_hot = max(1, m_nodes // 16)
        top_k = np.partition(fl, m_nodes - k_hot, axis=1)[:, -k_hot:, :].mean(axis=1)
        xb = np.concatenate([fl.mean(axis=1), fl.std(axis=1), top_k], axis=-1)
        xn = (xb - b_mu) / b_sd
        phi = np.concatenate([xn, np.ones((len(xn), 1))], axis=-1)
        return np.clip((phi @ w_box).reshape(*lead, 2), 0.0, None)

    # Calibrate 1D logistic rollout max-n_core -> p_birth strictly on TRAIN rollouts
    tr_sub = tr_idx[np.linspace(0, len(tr_idx) - 1, min(192, len(tr_idx))).round().astype(int)]
    nc_tr_chunks = []
    with torch.no_grad():
        for st in range(0, len(tr_sub), 32):
            sl = tr_sub[st : st + 32]
            b_r = {
                "obs_hist": torch.from_numpy(obs_raw_orig[sl]).to(dev),
                "obs_bar_hist": torch.from_numpy(obs_bar_orig[sl]).to(dev),
                "cage_var_hist": torch.from_numpy(cage_orig[sl]).to(dev),
                "jvp_compliance": torch.from_numpy(jvp_orig[sl]).to(dev),
                "box_length": torch.full((len(sl),), box_len, device=dev),
            }
            cc_r, ac_r, bc_r = model._select_frame_inputs(b_r, frame_idx=-1)
            bn_r = model.encode(cc_r, atom_aux=ac_r, box_length=bc_r, deterministic=True)
            p_zs_r = []
            for fi in range(4):
                cfi, afi, _ = model._select_frame_inputs(b_r, frame_idx=fi)
                p_zs_r.append(model.encode(cfi, atom_aux=afi, box_length=bc_r, deterministic=True).mu_s)
            plat_r, pf_r, pzs_r = model.rollout(bn_r.mu_s, bn_r.mu_eq, past_zs=p_zs_r, steps=12, swarm_size=8, stochastic=True)
            pzeq_r = plat_r[..., s_dim_flat:].reshape(len(sl) * 8 * 12, m_nodes, model.d_v, m_harm)
            zi_r = _node_invariant_features(pzs_r.reshape(-1, m_nodes, model.d_s), pzeq_r, degree_dims).view(len(sl), 8, 12, m_nodes, d_inv)
            z_f_r = np.concatenate([zi_r.cpu().numpy(), pf_r.cpu().numpy()], axis=-1)
            nc_tr_chunks.append(read_box_ncp(z_f_r)[..., 0].max(axis=-1).mean(axis=-1))
    nc_tr_roll = np.concatenate(nc_tr_chunks, axis=0)
    cal_a = torch.tensor([0.25], device=dev, requires_grad=True)
    cal_b = torch.tensor([-5.0], device=dev, requires_grad=True)
    opt_cal = torch.optim.Adam([cal_a, cal_b], lr=0.05)
    x_cal_t = torch.from_numpy(nc_tr_roll.astype(np.float32)).to(dev)
    y_cal_t = torch.from_numpy(pcomm_orig[tr_sub]).to(dev)
    for _ in range(300):
        opt_cal.zero_grad()
        _soft_bce(cal_a * x_cal_t + cal_b, y_cal_t).mean().backward()
        opt_cal.step()
    cal_a_f, cal_b_f = float(cal_a.item()), float(cal_b.item())

    # =========================================================================
    # TEST 1: Independent Natural Pure-Melt Multi-T Swarms (includes interpolated 0.52 & extrapolated 0.46, 0.90!)
    # =========================================================================
    temps = [0.46, 0.52, 0.58, 0.64, 0.72, 0.90]
    n_parents_per_t = 40
    t_macros = 125
    n_anchors_per_t = 40
    swarm_size = 16
    future_steps = 12
    extra_macros = 16
    birth_thresh = 30.0
    onset_cut = 5.0
    h_len = 5

    ref_pos, _ = build_fcc_supercell(2048, 0.990, dev)
    n_atoms = ref_pos.shape[0]
    total_parents = len(temps) * n_parents_per_t
    parent_temps = np.repeat(temps, n_parents_per_t).astype(np.float32)

    print(f"[Multi-T Eval] Simulating {total_parents} independent pure-melt trajectories across T*={temps}...", flush=True)
    traj_pos = np.empty((t_macros, total_parents, n_atoms, 3), dtype=np.float32)
    traj_bar = np.empty((t_macros, total_parents, n_atoms, 3), dtype=np.float32)
    traj_cage = np.empty((t_macros, total_parents, n_atoms, 1), dtype=np.float32)
    traj_ncp = np.empty((t_macros, total_parents, 2), dtype=np.float32)

    with torch.no_grad():
        for pst in range(0, total_parents, 120):
            ped = min(pst + 120, total_parents)
            b_cur = ped - pst
            t_vec = torch.from_numpy(parent_temps[pst:ped]).to(dev)
            pos = (ref_pos.unsqueeze(0).expand(b_cur, -1, -1) + 0.45 * torch.randn((b_cur, n_atoms, 3), device=dev)) % box_len
            vel = torch.randn_like(pos) * math.sqrt(6.0)
            pos, vel, _, _, _, _ = _integrate_verlet_segment(
                pos, vel, box_len=box_len, steps=500, dt=0.004, t_star=6.0, gamma=3.0,
                r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=0,
            )
            vel = torch.randn_like(pos) * torch.sqrt(t_vec.view(-1, 1, 1))
            vel = vel - vel.mean(dim=1, keepdim=True)
            pos, vel, _, _, _, _ = _integrate_verlet_segment(
                pos, vel, box_len=box_len, steps=200, dt=0.004, t_star=t_vec, gamma=1.0,
                r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=0,
            )
            for m_i in range(t_macros):
                pos, vel, _, r_bar, cage_v, _ = _integrate_verlet_segment(
                    pos, vel, box_len=box_len, steps=100, dt=0.004, t_star=t_vec, gamma=0.35,
                    r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=50,
                )
                op_i = compute_steinhardt_lechner_dellago(r_bar, box_len, r_nb=r_nb)
                ncp_i = largest_cluster_masses(op_i["w_core"], op_i["w_pre"], op_i["nbr_idx"], op_i["dist"], r_nb=r_nb)
                traj_pos[m_i, pst:ped] = pos.cpu().numpy()
                traj_bar[m_i, pst:ped] = r_bar.cpu().numpy()
                traj_cage[m_i, pst:ped] = cage_v.cpu().numpy()
                traj_ncp[m_i, pst:ped] = ncp_i.cpu().numpy()

    selected_all: list[dict[str, Any]] = []
    parent_birth_stats: dict[float, float] = {}
    min_f = h_len - 1
    for t_idx, temp_val in enumerate(temps):
        p_lo, p_hi = t_idx * n_parents_per_t, (t_idx + 1) * n_parents_per_t
        cands: dict[str, list[dict[str, Any]]] = {"prebirth": [], "bulk": [], "onset": [], "post": []}
        born_cnt = 0
        for pid in range(p_lo, p_hi):
            nc_line = traj_ncp[:, pid, 0]

            def pack_w(f_idx: int) -> dict[str, Any]:
                sl = slice(f_idx - h_len + 1, f_idx + 1)
                return {
                    "obs_hist": traj_pos[sl, pid].copy(),
                    "obs_bar_hist": traj_bar[sl, pid].copy(),
                    "cage_var_hist": traj_cage[sl, pid].copy(),
                    "ncp_curr": traj_ncp[f_idx, pid].copy(),
                    "temp": temp_val,
                }

            est = np.where(nc_line >= birth_thresh)[0]
            if len(est) > 0:
                born_cnt += 1
                t_est = int(est[0])
                below = np.where(nc_line[:t_est] <= onset_cut)[0]
                t_b = int(below[-1] + 1) if len(below) > 0 else max(min_f, t_est - 4)
                for off in (-6, -4, -3, -2, -1):
                    f0 = t_b + off
                    if min_f <= f0 < t_macros and nc_line[f0] <= onset_cut:
                        cands["prebirth"].append(pack_w(f0))
                for off in (-20, -14):
                    f0 = t_b + off
                    if min_f <= f0 < t_macros and nc_line[f0] <= 2.5:
                        cands["bulk"].append(pack_w(f0))
                for off in (0, 1, 2, 3):
                    f0 = t_b + off
                    if min_f <= f0 < t_macros and onset_cut < nc_line[f0] <= 28.0:
                        cands["onset"].append(pack_w(f0))
                for f0 in range(t_b + 1, min(t_macros, t_est + 5)):
                    if min_f <= f0 and 28.0 < nc_line[f0] <= 110.0:
                        cands["post"].append(pack_w(f0))
                        break
            else:
                fl = np.where((nc_line > onset_cut) & (np.arange(t_macros) >= min_f))[0]
                if len(fl) > 0:
                    f_fl = int(rng.choice(fl))
                    cands["onset"].append(pack_w(f_fl))
                    if f_fl - 2 >= min_f and nc_line[f_fl - 2] <= onset_cut:
                        cands["prebirth"].append(pack_w(f_fl - 2))
                valid_f = np.arange(min_f, t_macros)
                f_hi = int(valid_f[int(np.argmax(traj_ncp[valid_f, pid, 1]))])
                cands["prebirth"].append(pack_w(f_hi))
                cands["bulk"].append(pack_w(int(rng.choice(valid_f))))

        quotas = {"prebirth": 18, "bulk": 10, "onset": 8, "post": 4}
        picked_t, leftover_t = [], []
        for bk, q in quotas.items():
            pool = cands[bk]
            if len(pool) <= q:
                picked_t.extend(pool)
            else:
                order = np.argsort([x["ncp_curr"][1] for x in pool])
                pos_idx = set(order[np.linspace(0, len(pool) - 1, q).round().astype(int)].tolist())
                for ii, item in enumerate(pool):
                    if ii in pos_idx and len(picked_t) < n_anchors_per_t:
                        picked_t.append(item)
                    else:
                        leftover_t.append(item)
        if len(picked_t) < n_anchors_per_t and leftover_t:
            need = n_anchors_per_t - len(picked_t)
            for ei in rng.choice(len(leftover_t), size=min(need, len(leftover_t)), replace=False):
                picked_t.append(leftover_t[int(ei)])
        selected_all.extend(picked_t[:n_anchors_per_t])
        parent_birth_stats[temp_val] = round(born_cnt / float(n_parents_per_t), 4)

    n_tot_anc = len(selected_all)
    obs_raw_mt = np.stack([x["obs_hist"] for x in selected_all], axis=0).astype(np.float32)
    obs_bar_mt = np.stack([x["obs_bar_hist"] for x in selected_all], axis=0).astype(np.float32)
    cage_mt = np.stack([x["cage_var_hist"] for x in selected_all], axis=0).astype(np.float32)
    ncp_curr_mt = np.stack([x["ncp_curr"] for x in selected_all], axis=0).astype(np.float32)
    temp_mt = np.array([x["temp"] for x in selected_all], dtype=np.float32)
    pos_anc_dev = torch.from_numpy(obs_raw_mt[:, -1]).to(dev)
    jvp_mt = _compute_jvp_batch(pos_anc_dev, box_len, r_cut=2.50, jvp_dirs=4)

    p_comm_mt = np.empty((n_tot_anc,), dtype=np.float32)
    ncp_fut_mt = np.empty((n_tot_anc, swarm_size, future_steps, 2), dtype=np.float32)
    dp_raw_mt = np.empty((n_tot_anc, n_atoms), dtype=np.float32)

    with torch.no_grad():
        for ast in range(0, n_tot_anc, 15):
            aed = min(ast + 15, n_tot_anc)
            b_a = aed - ast
            tot_b = b_a * swarm_size
            t_sw = torch.from_numpy(np.repeat(temp_mt[ast:aed], swarm_size)).to(dev)
            p_sw = pos_anc_dev[ast:aed].unsqueeze(1).expand(-1, swarm_size, -1, -1).reshape(tot_b, n_atoms, 3).clone()
            v_sw = torch.randn_like(p_sw) * torch.sqrt(t_sw.view(-1, 1, 1))
            v_sw = v_sw - v_sw.mean(dim=1, keepdim=True)
            unwrapped = torch.zeros_like(p_sw)
            max_c = torch.zeros((b_a, swarm_size), device=dev)
            born_b = torch.zeros((b_a, swarm_size), dtype=torch.bool, device=dev)
            for ms_i in range(future_steps):
                p_sw, v_sw, _, pbar_sw, _, d_seg = _integrate_verlet_segment(
                    p_sw, v_sw, box_len=box_len, steps=100, dt=0.004, t_star=t_sw, gamma=0.35,
                    r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=50,
                )
                unwrapped = unwrapped + d_seg
                op_s = compute_steinhardt_lechner_dellago(pbar_sw, box_len, r_nb=r_nb)
                ncp_s = largest_cluster_masses(op_s["w_core"], op_s["w_pre"], op_s["nbr_idx"], op_s["dist"], r_nb=r_nb).view(b_a, swarm_size, 2)
                max_c = torch.maximum(max_c, ncp_s[..., 0])
                born_b |= max_c >= birth_thresh
                ncp_fut_mt[ast:aed, :, ms_i] = ncp_s.cpu().numpy()
                if ms_i + 1 == 4:
                    dp_raw_mt[ast:aed] = unwrapped.view(b_a, swarm_size, n_atoms, 3).pow(2).sum(dim=-1).mean(dim=1).cpu().numpy()
            born_flat = born_b.reshape(-1)
            max_c_flat = max_c.reshape(-1)
            extra_done = 0
            while extra_done < extra_macros:
                act = (~born_flat).nonzero().squeeze(-1)
                if act.numel() == 0:
                    break
                rm = min(4, extra_macros - extra_done)
                pa, va, _, pba, _, _ = _integrate_verlet_segment(
                    p_sw[act], v_sw[act], box_len=box_len, steps=rm * 100, dt=0.004, t_star=t_sw[act], gamma=0.35,
                    r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=50,
                )
                p_sw[act], v_sw[act] = pa, va
                op_a = compute_steinhardt_lechner_dellago(pba, box_len, r_nb=r_nb)
                ncp_a = largest_cluster_masses(op_a["w_core"], op_a["w_pre"], op_a["nbr_idx"], op_a["dist"], r_nb=r_nb)
                max_c_flat[act] = torch.maximum(max_c_flat[act], ncp_a[:, 0])
                born_flat[act] |= max_c_flat[act] >= birth_thresh
                extra_done += rm
            p_comm_mt[ast:aed] = born_flat.view(b_a, swarm_size).float().mean(dim=-1).cpu().numpy()

    grid_pos_1 = make_periodic_grid_centers(grid_size, box_len, dev, torch.float32).unsqueeze(0)
    dp_grid_rel = np.empty((n_tot_anc, m_nodes), dtype=np.float32)
    for t_val in temps:
        mask_t = temp_mt == t_val
        liq_t = mask_t & (ncp_curr_mt[:, 0] < 2.5) & (p_comm_mt < 0.15)
        scale_t = float(np.mean(dp_raw_mt[liq_t])) if np.any(liq_t) else float(np.mean(dp_raw_mt[mask_t]))
        dpa_t = torch.from_numpy((dp_raw_mt[mask_t] / max(scale_t, 1e-6)).astype(np.float32)).to(dev)
        pa_t = torch.from_numpy(obs_bar_mt[mask_t, -1]).to(dev)
        gp = grid_pos_1.expand(len(dpa_t), -1, -1)
        g_idx, _, g_dist = _knn_periodic(gp, pa_t, box_len, 48, r_grid, exclude_self=False)
        w_im = cosine_cutoff(g_dist, r_grid)
        dp_g = torch.gather(dpa_t.unsqueeze(1).expand(-1, m_nodes, -1), 2, g_idx)
        dp_grid_rel[mask_t] = ((w_im * dp_g).sum(dim=-1) / w_im.sum(dim=-1).clamp_min(1e-6)).cpu().numpy()

    hs_all, zinv_all, teff_all, q_probe_all, ncp_probe_all, dp_pred_all = [], [], [], [], [], []
    ncp_roll_all = np.empty((n_tot_anc, 12, 13, 2), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, n_tot_anc, 32):
            ed = min(st + 32, n_tot_anc)
            b_d = {
                "obs_hist": torch.from_numpy(obs_raw_mt[st:ed]).to(dev),
                "obs_bar_hist": torch.from_numpy(obs_bar_mt[st:ed]).to(dev),
                "cage_var_hist": torch.from_numpy(cage_mt[st:ed]).to(dev),
                "jvp_compliance": torch.from_numpy(jvp_mt[st:ed]).to(dev),
                "box_length": torch.full((ed - st,), box_len, device=dev),
            }
            cc, ac, bc = model._select_frame_inputs(b_d, frame_idx=-1)
            h_s, h_eq = model.encoder(cc, atom_aux=ac, box_length=bc)
            bn = model.bottleneck(h_s, h_eq, deterministic=True)
            zi = _node_invariant_features(bn.mu_s, bn.mu_eq, degree_dims)
            f0 = model.field_decoder(bn.mu_s, bn.mu_eq)
            b_ctx = model.dynamics.infer_bath_context(bn.mu_s)
            t_eff_b = model.dynamics.effective_temperature(b_ctx)
            if t_eff_b.ndim == 0:
                t_eff_b = t_eff_b.expand(ed - st)

            hs_all.append(h_s.mean(dim=1).cpu().numpy())
            zinv_all.append(zi.mean(dim=1).cpu().numpy())
            teff_all.append(t_eff_b.cpu().numpy())
            q_probe_all.append(torch.sigmoid(comm_probe(zi).squeeze(-1)).cpu().numpy())
            ncp_probe_all.append((ncp_probe(zi) * y_std + y_mean).cpu().numpy())
            dp_pred_all.append(dp_probe(zi).squeeze(-1).cpu().numpy())

            p_zs = []
            for fi in range(4):
                cfi, afi, _ = model._select_frame_inputs(b_d, frame_idx=fi)
                p_zs.append(model.encode(cfi, atom_aux=afi, box_length=bc, deterministic=True).mu_s)

            torch.manual_seed(100 + st)
            plat, pf, pzs = model.rollout(bn.mu_s, bn.mu_eq, past_zs=p_zs, steps=12, swarm_size=12, stochastic=True)
            bsz = ed - st
            pzeq = plat[..., s_dim_flat:].reshape(bsz * 12 * 12, m_nodes, model.d_v, m_harm)
            zi_fut = _node_invariant_features(pzs.reshape(-1, m_nodes, model.d_s), pzeq, degree_dims).view(bsz, 12, 12, m_nodes, d_inv)
            z0_zf = np.concatenate([zi.cpu().numpy(), f0.cpu().numpy()], axis=-1)
            zfut_zf = np.concatenate([zi_fut.cpu().numpy(), pf.cpu().numpy()], axis=-1)
            ncp0 = read_box_ncp(z0_zf)[:, None, None, :].repeat(12, axis=1)
            ncpf = read_box_ncp(zfut_zf)
            ncp_roll_all[st:ed] = np.concatenate([ncp0, ncpf], axis=2)

    hs_mat = np.concatenate(hs_all, axis=0)
    zinv_mat = np.concatenate(zinv_all, axis=0)
    teff_np = np.concatenate(teff_all, axis=0)
    q_probe_np = np.concatenate(q_probe_all, axis=0)
    ncp_probe_np = np.concatenate(ncp_probe_all, axis=0)
    dp_pred_np = np.concatenate(dp_pred_all, axis=0)

    perm_t = rng.permutation(n_tot_anc)
    i_tr_t, i_te_t = perm_t[: n_tot_anc // 2], perm_t[n_tot_anc // 2 :]

    def _ridge_r2(x_feat: np.ndarray, y_val: np.ndarray) -> float:
        xm, xs = x_feat[i_tr_t].mean(0, keepdims=True), np.maximum(x_feat[i_tr_t].std(0, keepdims=True), 1e-5)
        xtr = np.concatenate([(x_feat[i_tr_t] - xm) / xs, np.ones((len(i_tr_t), 1))], axis=-1)
        xte = np.concatenate([(x_feat[i_te_t] - xm) / xs, np.ones((len(i_te_t), 1))], axis=-1)
        w = np.linalg.solve(xtr.T @ xtr + 5.0 * np.eye(xtr.shape[1]), xtr.T @ y_val[i_tr_t])
        pred = xte @ w
        return float(1.0 - np.sum((pred - y_val[i_te_t]) ** 2) / np.sum((y_val[i_te_t] - y_val[i_te_t].mean()) ** 2))

    per_temp_metrics: dict[str, Any] = {}
    for t_val in temps:
        m = temp_mt == t_val
        p_md_t = p_comm_mt[m]
        q_pr_t = q_probe_np[m]
        nc_curr_t = ncp_curr_mt[m]
        nc_pr_t = ncp_probe_np[m]
        nc_fut_md = ncp_fut_mt[m]
        nc_fut_wm = ncp_roll_all[m, :, 1:]
        max_wm_nc = nc_fut_wm[..., 0].max(axis=-1).mean(axis=-1)
        p_roll_cal = 1.0 / (1.0 + np.exp(-(cal_a_f * max_wm_nc + cal_b_f)))
        ref_scale = np.array([[20.0, 25.0]], dtype=np.float32)
        w2_t = exact_empirical_wasserstein2_2d(nc_fut_wm.reshape(-1, 2) / ref_scale, nc_fut_md.reshape(-1, 2) / ref_scale)
        liq_m = (nc_curr_t[:, 0] <= 2.5) & (p_md_t == 0.0)
        bulk_end_wm = float(nc_fut_wm[liq_m, :, -1, 0].mean()) if np.any(liq_m) else float("nan")
        false_birth_rate_liq = float((nc_fut_wm[liq_m, :, -1, 0].mean(axis=1) >= 30.0).mean()) if np.any(liq_m) else 0.0
        per_temp_metrics[f"{t_val:.2f}"] = {
            "T_star": t_val,
            "parent_born_fraction": parent_birth_stats[t_val],
            "mean_cage_var": round(float(cage_mt[m, -1].mean()), 5),
            "inferred_t_eff_mean": round(float(teff_np[m].mean()), 5),
            "mean_p_comm_md": round(float(p_md_t.mean()), 4),
            "mean_p_probe": round(float(q_pr_t.mean()), 4),
            "mean_p_rollout": round(float(p_roll_cal.mean()), 4),
            "committor_brier_probe": round(float(np.mean((q_pr_t - p_md_t) ** 2)), 4),
            "committor_brier_rollout": round(float(np.mean((p_roll_cal - p_md_t) ** 2)), 4),
            "committor_corr_probe": round(_safe_corr(q_pr_t, p_md_t), 4),
            "committor_corr_rollout": round(_safe_corr(max_wm_nc, p_md_t), 4),
            "committor_auroc_rollout": round(_auroc_binary(max_wm_nc, (p_md_t >= 0.25).astype(int)), 4),
            "n_core_r2": round(_r2_score(torch.tensor(nc_pr_t[:, 0]), torch.tensor(nc_curr_t[:, 0])), 4),
            "n_pre_r2": round(_r2_score(torch.tensor(nc_pr_t[:, 1]), torch.tensor(nc_curr_t[:, 1])), 4),
            "dp_corr": round(_safe_corr(dp_pred_np[m].reshape(-1), dp_grid_rel[m].reshape(-1)), 4),
            "path_w2_norm": round(w2_t, 4),
            "md_ncore_end_mean": round(float(nc_fut_md[:, :, -1, 0].mean()), 2),
            "wm_ncore_end_mean": round(float(nc_fut_wm[:, :, -1, 0].mean()), 2),
            "wm_bulk_p0_ncore_end": round(bulk_end_wm, 2),
            "wm_bulk_false_birth_rate": round(false_birth_rate_liq, 4),
        }

    # =========================================================================
    # TEST 2: Iso-Structural Thermal Fate Shift (same 20 unseen embryos shot at 5 temperatures!)
    # =========================================================================
    if iso_source_zarr is not None:
        iso_store = zarr.open_group(str(resolve_path(iso_source_zarr)), mode="r")
        iso_split = canonicalize_train_test_split(len(iso_store["split"][:]), split_array=np.asarray(iso_store["split"][:]))["test"]
        iso_ncp = np.asarray(iso_store["n_core_pre_curr"][:], dtype=np.float32)
        iso_pcomm = np.asarray(iso_store["p_committor"][:], dtype=np.float32)
        iso_bar = np.asarray(iso_store["obs_bar_hist"][:], dtype=np.float32)
        iso_jvp = np.asarray(iso_store["jvp_compliance"][:], dtype=np.float32)
    else:
        iso_split, iso_ncp, iso_pcomm, iso_bar, iso_jvp = te_idx, ncp_orig, pcomm_orig, obs_bar_orig, jvp_orig

    iso_cand = np.array([i for i in iso_split if 8.0 <= iso_ncp[i, 0] <= 22.0 and 0.20 <= iso_pcomm[i] <= 0.85], dtype=np.int64)
    if len(iso_cand) < 20:
        iso_cand = np.array([i for i in iso_split if 8.0 <= iso_ncp[i, 0] <= 26.0], dtype=np.int64)
    iso_sel = iso_cand[:20]
    iso_temps = [0.46, 0.52, 0.58, 0.68, 0.85]
    iso_results: dict[str, Any] = {}

    pos_iso0 = torch.from_numpy(iso_bar[iso_sel, -1]).to(dev)
    jvp_iso0 = iso_jvp[iso_sel]

    with torch.no_grad():
        for t_iso in iso_temps:
            b_iso = len(iso_sel)
            v_probe = torch.randn_like(pos_iso0) * math.sqrt(t_iso)
            v_probe = v_probe - v_probe.mean(dim=1, keepdim=True)
            _, _, _, rbar_iso, cage_iso, _ = _integrate_verlet_segment(
                pos_iso0.clone(), v_probe, box_len=box_len, steps=50, dt=0.004, t_star=t_iso, gamma=0.5,
                r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=50,
            )
            p_sw_i = pos_iso0.unsqueeze(1).expand(-1, 16, -1, -1).reshape(b_iso * 16, n_atoms, 3).clone()
            v_sw_i = torch.randn_like(p_sw_i) * math.sqrt(t_iso)
            v_sw_i = v_sw_i - v_sw_i.mean(dim=1, keepdim=True)

            md_curve_iso = np.empty((b_iso, 16, 13), dtype=np.float32)
            md_curve_iso[:, :, 0] = iso_ncp[iso_sel, 0:1]
            max_ci = torch.zeros((b_iso, 16), device=dev)
            born_i = torch.zeros((b_iso, 16), dtype=torch.bool, device=dev)
            for ms_i in range(12):
                p_sw_i, v_sw_i, _, pbi, _, _ = _integrate_verlet_segment(
                    p_sw_i, v_sw_i, box_len=box_len, steps=100, dt=0.004, t_star=t_iso, gamma=0.35,
                    r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=50,
                )
                opi = compute_steinhardt_lechner_dellago(pbi, box_len, r_nb=r_nb)
                ncpi = largest_cluster_masses(opi["w_core"], opi["w_pre"], opi["nbr_idx"], opi["dist"], r_nb=r_nb).view(b_iso, 16, 2)
                md_curve_iso[:, :, ms_i + 1] = ncpi[..., 0].cpu().numpy()
                max_ci = torch.maximum(max_ci, ncpi[..., 0])
                born_i |= max_ci >= birth_thresh
            p_sw_i, v_sw_i, _, pbi2, _, _ = _integrate_verlet_segment(
                p_sw_i, v_sw_i, box_len=box_len, steps=16 * 100, dt=0.004, t_star=t_iso, gamma=0.35,
                r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=50,
            )
            opi2 = compute_steinhardt_lechner_dellago(pbi2, box_len, r_nb=r_nb)
            ncpi2 = largest_cluster_masses(opi2["w_core"], opi2["w_pre"], opi2["nbr_idx"], opi2["dist"], r_nb=r_nb).view(b_iso, 16, 2)
            born_i |= ncpi2[..., 0] >= birth_thresh
            p_md_iso = born_i.float().mean(dim=-1).cpu().numpy()

            obs_h_iso = rbar_iso.unsqueeze(1).expand(-1, 5, -1, -1)
            cage_h_iso = cage_iso.unsqueeze(1).expand(-1, 5, -1, -1)
            b_d_iso = {
                "obs_hist": obs_h_iso,
                "obs_bar_hist": obs_h_iso,
                "cage_var_hist": cage_h_iso,
                "jvp_compliance": torch.from_numpy(jvp_iso0).to(dev),
                "box_length": torch.full((b_iso,), box_len, device=dev),
            }
            cci, aci, bci = model._select_frame_inputs(b_d_iso, frame_idx=-1)
            bni = model.encode(cci, atom_aux=aci, box_length=bci, deterministic=True)
            zii = _node_invariant_features(bni.mu_s, bni.mu_eq, degree_dims)
            q_iso = torch.sigmoid(comm_probe(zii).squeeze(-1)).cpu().numpy()
            b_ctx_i = model.dynamics.infer_bath_context(bni.mu_s)
            teff_iso = model.dynamics.effective_temperature(b_ctx_i)
            teff_iso_val = float(teff_iso.mean().item())

            torch.manual_seed(77)
            plati, pfi, pzsi = model.rollout(bni.mu_s, bni.mu_eq, past_zs=[bni.mu_s] * 4, steps=12, swarm_size=12, stochastic=True)
            pzeqi = plati[..., s_dim_flat:].reshape(b_iso * 12 * 12, m_nodes, model.d_v, m_harm)
            zi_fi = _node_invariant_features(pzsi.reshape(-1, m_nodes, model.d_s), pzeqi, degree_dims).view(b_iso, 12, 12, m_nodes, d_inv)
            f0i = model.field_decoder(bni.mu_s, bni.mu_eq)
            z0i_zf = np.concatenate([zii.cpu().numpy(), f0i.cpu().numpy()], axis=-1)
            zfi_zf = np.concatenate([zi_fi.cpu().numpy(), pfi.cpu().numpy()], axis=-1)
            wm_curve_iso = np.concatenate(
                [read_box_ncp(z0i_zf)[:, None, None, 0].repeat(12, axis=1), read_box_ncp(zfi_zf)[..., 0]],
                axis=2,
            )
            max_wm_iso = wm_curve_iso[:, :, 1:].max(axis=-1).mean(axis=-1)
            p_wm_iso = 1.0 / (1.0 + np.exp(-(cal_a_f * max_wm_iso + cal_b_f)))

            iso_results[f"{t_iso:.2f}"] = {
                "T_star": t_iso,
                "mean_cage_var": round(float(cage_iso.mean().item()), 5),
                "inferred_t_eff_mean": round(teff_iso_val, 5),
                "md_p_birth_mean": round(float(p_md_iso.mean()), 4),
                "wm_probe_p_mean": round(float(q_iso.mean()), 4),
                "wm_rollout_p_mean": round(float(p_wm_iso.mean()), 4),
                "md_ncore_curve": [round(float(x), 2) for x in md_curve_iso.mean(axis=(0, 1))],
                "wm_ncore_curve": [round(float(x), 2) for x in wm_curve_iso.mean(axis=(0, 1))],
            }
            print(
                f"   [Iso-Embryo T*={t_iso:.2f}] T_eff={teff_iso_val:.4f} | "
                f"MD p_B={p_md_iso.mean():.3f} (n_core: {md_curve_iso[:,:,0].mean():.1f}->{md_curve_iso[:,:,-1].mean():.1f}) | "
                f"WM p_B={p_wm_iso.mean():.3f} (n_core: {wm_curve_iso[:,:,0].mean():.1f}->{wm_curve_iso[:,:,-1].mean():.1f})",
                flush=True,
            )

    summary = {
        "protocol": cfg.get("protocol", out_dir.name),
        "explicit_temperature_input": False,
        "state_dependent_t_eff": bool(model.dynamics.state_dependent_t_eff),
        "implicit_temperature_r2_from_encoder_hs": round(_ridge_r2(hs_mat, temp_mt), 4),
        "implicit_temperature_r2_from_bottleneck_z": round(_ridge_r2(zinv_mat, temp_mt), 4),
        "inferred_t_eff_vs_true_t_corr": round(_safe_corr(teff_np, temp_mt), 4),
        "natural_swarms_by_temperature": per_temp_metrics,
        "iso_structural_embryos_by_temperature": iso_results,
        "elapsed_seconds": round(time.perf_counter() - t_wall0, 1),
    }
    save_json(tech_dir / "multi_temperature_eval.json", summary)

    # 4-panel comparative diagnostic figure (with optional single-T v3 baseline overlay)
    base_data = json.loads(resolve_path(baseline_json).read_text()) if baseline_json and resolve_path(baseline_json).is_file() else None
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=160)
    t_arr = np.array(temps)
    t_axis = np.arange(13) * dt_macro

    ax = axes[0, 0]
    ax.plot(t_arr, [per_temp_metrics[f"{t:.2f}"]["mean_p_comm_md"] for t in temps], "o-", color="#0f172a", lw=2.4, label="Ground-truth MD ⟨p_birth⟩")
    ax.plot(t_arr, [per_temp_metrics[f"{t:.2f}"]["mean_p_rollout"] for t in temps], "^-", color="#2563eb", lw=2.3, label="Multi-T World Model rollout")
    ax.plot(t_arr, [per_temp_metrics[f"{t:.2f}"]["mean_p_probe"] for t in temps], "d:", color="#059669", lw=1.9, label="Multi-T Bottleneck probe")
    if base_data:
        ax.plot(t_arr, [base_data["natural_swarms_by_temperature"][f"{t:.2f}"]["mean_p_rollout_v3"] for t in temps], "s--", color="#dc2626", lw=1.7, alpha=0.8, label="Single-T v3 rollout (T*=0.58)")
    ax.set_xlabel("Reduced Temperature T*")
    ax.set_ylabel("Mean Birth Committor ⟨p_birth⟩")
    ax.set_title("(a) Natural Pure-Melt Multi-T Calibration")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2)

    ax = axes[0, 1]
    ax.plot(t_arr, [per_temp_metrics[f"{t:.2f}"]["path_w2_norm"] for t in temps], "o-", color="#2563eb", lw=2.3, label="Multi-T World Model W2")
    if base_data:
        ax.plot(t_arr, [base_data["natural_swarms_by_temperature"][f"{t:.2f}"]["path_w2_norm"] for t in temps], "s--", color="#dc2626", lw=1.9, label="Single-T v3 W2")
    ax2 = ax.twinx()
    ax2.plot(t_arr, [per_temp_metrics[f"{t:.2f}"]["inferred_t_eff_mean"] for t in temps], "d:", color="#7c3aed", lw=2.0, label="Inferred T_eff(z_s0)")
    ax.set_xlabel("Reduced Temperature T*")
    ax.set_ylabel("2D Path W2 (lower is better)", color="#2563eb")
    ax2.set_ylabel("Condition-Free Inferred T_eff(z_s0)", color="#7c3aed")
    ax.set_title(f"(b) Path W2 & Implicit T_eff (r={summary['inferred_t_eff_vs_true_t_corr']:.2f})")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.2)

    ax = axes[1, 0]
    cols = ["#1d4ed8", "#0284c7", "#059669", "#d97706", "#dc2626"]
    for ci, ti in enumerate(iso_temps):
        d = iso_results[f"{ti:.2f}"]
        ax.plot(t_axis, d["md_ncore_curve"], "-", color=cols[ci], lw=2.1, label=f"MD T*={ti:.2f}")
        ax.plot(t_axis, d["wm_ncore_curve"], "--", color=cols[ci], lw=1.9)
    ax.set_xlabel("Rollout Time t [tau_LJ]")
    ax.set_ylabel("Mean Core Mass ⟨n_core(t)⟩")
    ax.set_title("(c) Iso-Structural 20-Embryo Growth vs Remelting (solid=MD, dashed=Multi-T WM)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, ncol=2)

    ax = axes[1, 1]
    iso_arr = np.array(iso_temps)
    ax.plot(iso_arr, [iso_results[f"{t:.2f}"]["md_ncore_curve"][-1] for t in iso_temps], "o-", color="#0f172a", lw=2.4, label="MD endpoint n_core(4.8 tau)")
    ax.plot(iso_arr, [iso_results[f"{t:.2f}"]["wm_ncore_curve"][-1] for t in iso_temps], "^-", color="#2563eb", lw=2.3, label="Multi-T WM endpoint")
    if base_data:
        ax.plot(iso_arr, [base_data["iso_structural_embryos_by_temperature"][f"{t:.2f}"]["wm_ncore_curve"][-1] for t in iso_temps], "s--", color="#dc2626", lw=1.9, label="Single-T v3 endpoint")
    ax.axhline(iso_results["0.58"]["md_ncore_curve"][0], color="#64748b", ls=":", lw=1.4, label="Initial embryo n_core(0)")
    ax.set_xlabel("Target Bath Temperature T*")
    ax.set_ylabel("Final Mean Core Size ⟨n_core(4.8 tau)⟩")
    ax.set_title("(d) Iso-Structural Nucleation -> Remelting Phase Boundary")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(plots_dir / "multi_temperature_eval.png")
    plt.close(fig)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate condition-free RMWM across temperatures & iso-structural remelting.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--iso-source-zarr", default="datasets/lj3d_spontaneous_birth_n2048_800x32.zarr")
    parser.add_argument("--baseline-json", default="output/rate_memory_wm/lj3d_spontaneous_birth_m4_vib_v3/technical/multi_temperature_v3.json")
    args = parser.parse_args(argv)
    res = evaluate_multitemp_checkpoint(args.config, iso_source_zarr=args.iso_source_zarr, baseline_json=args.baseline_json)
    print(json.dumps({k: v for k, v in res.items() if k != "iso_structural_embryos_by_temperature"}, indent=2))


if __name__ == "__main__":
    main()
