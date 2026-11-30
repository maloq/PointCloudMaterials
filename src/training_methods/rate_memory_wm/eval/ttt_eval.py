"""Time-Temperature-Transformation (TTT) C-curve benchmark: unbiased 3D LJ MD vs autonomous condition-free NeuralGLE."""
from __future__ import annotations

import argparse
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

from ..envs.lj3d import _integrate_verlet_segment, build_fcc_supercell, lj_forces_and_energies
from ..envs.order_params import compute_steinhardt_lechner_dellago, largest_cluster_masses
from ..envs.schema import canonicalize_train_test_split
from ..method import RateMemoryWorldModelMethod
from ..probes.info_probes import GridAttentionPoolProbe, _node_invariant_features

DEFAULT_TTT_TEMPS: tuple[float, ...] = (0.06, 0.12, 0.20, 0.28, 0.36, 0.46, 0.52, 0.58, 0.64, 0.72, 0.84)
DENSE_TTT_TEMPS: tuple[float, ...] = (
    0.06, 0.09, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40, 0.43,
    0.46, 0.49, 0.52, 0.55, 0.58, 0.61, 0.64, 0.68, 0.72, 0.78, 0.84,
)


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


def _mfpt_and_quantiles(fpt: np.ndarray, max_time: float) -> dict[str, Any]:
    """Compute nucleation fraction, empirical median/q25 induction time (warning-free), and MLE hazard rate."""
    born = np.isfinite(fpt)
    n_tot = int(len(fpt))
    n_born = int(born.sum())
    frac = float(n_born / max(1, n_tot))
    total_exposure = float(np.where(born, fpt, max_time).sum())
    rate_mle = n_born / max(total_exposure, 1e-8)
    tau_mle = (1.0 / rate_mle) if n_born > 0 else float("inf")

    def _censored_quantile(q: float) -> float | None:
        if n_born == 0:
            return None
        s = np.sort(fpt[born])
        idx_f = q * (n_tot - 1)
        lo = int(math.floor(idx_f))
        hi = int(math.ceil(idx_f))
        if hi >= n_born:
            return None
        w = idx_f - lo
        return float((1.0 - w) * s[lo] + w * s[hi])

    t_med = _censored_quantile(0.50)
    t_q25 = _censored_quantile(0.25)
    return {
        "n_trajs": n_tot,
        "n_born": n_born,
        "born_fraction": round(frac, 4),
        "tau_mle_tauLJ": round(tau_mle, 2) if math.isfinite(tau_mle) else None,
        "tau_q25_tauLJ": round(t_q25, 2) if t_q25 is not None else None,
        "tau_median_tauLJ": round(t_med, 2) if t_med is not None else None,
        "rate_per_tauLJ": round(rate_mle, 5),
    }


def simulate_ttt_md_bank(
    temps: tuple[float, ...],
    *,
    n_melts_per_t: int = 32,
    n_macros: int = 150,
    box_len: float = 12.74,
    r_nb: float = 1.40,
    dt_macro: float = 0.40,
    birth_threshold: float = 30.0,
    seed: int = 20261128,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Simulate isothermal pure-melt 3D LJ MD across `temps` with per-temperature deterministic seeding.

    Per-temperature seeding guarantees that sharding temperatures across multiple GPUs produces
    exact, reproducible MD ground truth + initial H=5 pure-melt windows + JVP compliance.
    """
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_pos, _ = build_fcc_supercell(2048, 0.990, dev)
    n_atoms = ref_pos.shape[0]
    n_temps = len(temps)
    total_melts = n_temps * n_melts_per_t
    h_len = 5
    max_time = n_macros * dt_macro

    md_fpt = np.full(total_melts, np.inf, dtype=np.float64)
    md_max_ncore = np.zeros(total_melts, dtype=np.float32)
    md_msd_10 = np.zeros(total_melts, dtype=np.float32)
    init_obs_raw = np.empty((total_melts, h_len, n_atoms, 3), dtype=np.float32)
    init_obs_bar = np.empty((total_melts, h_len, n_atoms, 3), dtype=np.float32)
    init_cage = np.empty((total_melts, h_len, n_atoms, 1), dtype=np.float32)
    init_ncore0 = np.empty((total_melts,), dtype=np.float32)
    init_t_kin = np.empty((total_melts,), dtype=np.float32)
    init_jvp = np.empty((total_melts, n_atoms, 4), dtype=np.float32)

    print(
        f"[TTT MD] Simulating {total_melts} isothermal pure-melt 3D LJ trajectories across T*={list(temps)} "
        f"({n_melts_per_t} melts/T x {n_macros} macros = {max_time:.1f} tau_LJ)...",
        flush=True,
    )
    # Process 1..3 temperatures per batch (up to ~160 parallel trajectories on GPU) while seeding each T* independently
    max_par = 160
    t_per_chunk = max(1, max_par // max(1, n_melts_per_t))
    with torch.no_grad():
        for t_st in range(0, n_temps, t_per_chunk):
            t_ed = min(t_st + t_per_chunk, n_temps)
            pst, ped = t_st * n_melts_per_t, t_ed * n_melts_per_t
            b_cur = ped - pst
            t_chunk = temps[t_st:t_ed]
            t_vec = torch.from_numpy(np.repeat(np.asarray(t_chunk, dtype=np.float32), n_melts_per_t)).to(dev)

            # Per-temperature deterministic initial melt noise (shard-invariant!)
            pos_parts, vel_parts = [], []
            for tv in t_chunk:
                t_seed = int(seed) + int(round(float(tv) * 10000))
                gen = torch.Generator(device=dev).manual_seed(t_seed)
                noise_p = torch.randn((n_melts_per_t, n_atoms, 3), generator=gen, device=dev)
                noise_v = torch.randn((n_melts_per_t, n_atoms, 3), generator=gen, device=dev)
                pos_parts.append((ref_pos.unsqueeze(0).expand(n_melts_per_t, -1, -1) + 0.45 * noise_p) % box_len)
                vel_parts.append(noise_v * math.sqrt(3.0))
            pos = torch.cat(pos_parts, dim=0)
            vel = torch.cat(vel_parts, dim=0)

            # Seed global RNG deterministically for this chunk's Langevin thermostats
            torch.manual_seed(int(seed) + int(round(float(t_chunk[0]) * 10000)) + 17)
            pos, vel, _, _, _, _ = _integrate_verlet_segment(
                pos, vel, box_len=box_len, steps=500, dt=0.004, t_star=3.0, gamma=3.0,
                r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=0,
            )
            vel = torch.randn_like(pos) * torch.sqrt(t_vec.view(-1, 1, 1))
            vel = vel - vel.mean(dim=1, keepdim=True)
            pos, vel, _, _, _, _ = _integrate_verlet_segment(
                pos, vel, box_len=box_len, steps=800, dt=0.004, t_star=t_vec, gamma=6.0,
                r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=0,
            )
            pos, vel, _, _, _, _ = _integrate_verlet_segment(
                pos, vel, box_len=box_len, steps=200, dt=0.004, t_star=t_vec, gamma=0.35,
                r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=0,
            )

            for hi in range(h_len):
                pos, vel, _, r_bar, cage_v, _ = _integrate_verlet_segment(
                    pos, vel, box_len=box_len, steps=100, dt=0.004, t_star=t_vec, gamma=0.35,
                    r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=50,
                )
                init_obs_raw[pst:ped, hi] = pos.cpu().numpy()
                init_obs_bar[pst:ped, hi] = r_bar.cpu().numpy()
                init_cage[pst:ped, hi] = cage_v.cpu().numpy()
                if hi == h_len - 1:
                    op0 = compute_steinhardt_lechner_dellago(r_bar, box_len, r_nb=r_nb)
                    nc0 = largest_cluster_masses(op0["w_core"], op0["w_pre"], op0["nbr_idx"], op0["dist"], r_nb=r_nb)[:, 0]
                    init_ncore0[pst:ped] = nc0.cpu().numpy()
                    init_t_kin[pst:ped] = (vel.pow(2).sum(dim=-1).mean(dim=-1) / 3.0).cpu().numpy()

            init_jvp[pst:ped] = _compute_jvp_batch(pos, box_len, r_cut=2.50, jvp_dirs=4)

            unwrapped = torch.zeros_like(pos)
            fpt_c = torch.full((b_cur,), float("inf"), device=dev)
            max_nc = torch.from_numpy(init_ncore0[pst:ped]).to(dev)
            fpt_c = torch.where(max_nc >= birth_threshold, torch.zeros_like(fpt_c), fpt_c)
            for m_i in range(1, n_macros + 1):
                pos, vel, _, r_bar, _, d_seg = _integrate_verlet_segment(
                    pos, vel, box_len=box_len, steps=100, dt=0.004, t_star=t_vec, gamma=0.35,
                    r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=50,
                )
                if m_i <= 10:
                    unwrapped = unwrapped + d_seg
                    if m_i == 10:
                        md_msd_10[pst:ped] = unwrapped.pow(2).sum(dim=-1).mean(dim=-1).cpu().numpy()
                op_i = compute_steinhardt_lechner_dellago(r_bar, box_len, r_nb=r_nb)
                nc_i = largest_cluster_masses(op_i["w_core"], op_i["w_pre"], op_i["nbr_idx"], op_i["dist"], r_nb=r_nb)[:, 0]
                max_nc = torch.maximum(max_nc, nc_i)
                newly_born = torch.isinf(fpt_c) & (nc_i >= birth_threshold)
                fpt_c = torch.where(newly_born, torch.full_like(fpt_c, m_i * dt_macro), fpt_c)

            md_fpt[pst:ped] = fpt_c.cpu().numpy()
            md_max_ncore[pst:ped] = max_nc.cpu().numpy()
            print(f"[TTT MD] Completed chunk T*={list(t_chunk)} ({ped}/{total_melts}, {time.perf_counter()-t0:.1f}s)", flush=True)

    bank = {
        "temps": tuple(float(x) for x in temps),
        "n_melts_per_t": int(n_melts_per_t),
        "n_macros": int(n_macros),
        "box_len": float(box_len),
        "r_nb": float(r_nb),
        "dt_macro": float(dt_macro),
        "birth_threshold": float(birth_threshold),
        "seed": int(seed),
        "md_fpt": md_fpt,
        "md_max_ncore": md_max_ncore,
        "md_msd_10": md_msd_10,
        "init_obs_raw": init_obs_raw,
        "init_obs_bar": init_obs_bar,
        "init_cage": init_cage,
        "init_ncore0": init_ncore0,
        "init_t_kin": init_t_kin,
        "init_jvp": init_jvp,
    }
    if save_path is not None:
        out_p = resolve_path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bank, out_p)
        print(f"[TTT MD] Saved reusable MD bank ({len(temps)} temps x {n_melts_per_t} melts) to {out_p} in {time.perf_counter()-t0:.1f}s", flush=True)
    return bank


def merge_ttt_md_shards(shard_paths: list[str | Path], out_path: str | Path) -> dict[str, Any]:
    """Merge independent temperature shards simulated on parallel GPUs into one sorted MD bank."""
    shards = [torch.load(resolve_path(p), map_location="cpu", weights_only=False) for p in shard_paths]
    per_t: list[tuple[float, dict[str, np.ndarray]]] = []
    ref = shards[0]
    for sh in shards:
        nm = int(sh["n_melts_per_t"])
        for ti, tv in enumerate(sh["temps"]):
            lo, hi = ti * nm, (ti + 1) * nm
            per_t.append((
                float(tv),
                {
                    k: sh[k][lo:hi]
                    for k in ("md_fpt", "md_max_ncore", "md_msd_10", "init_obs_raw", "init_obs_bar", "init_cage", "init_ncore0", "init_t_kin", "init_jvp")
                },
            ))
    per_t.sort(key=lambda item: item[0])
    merged = {
        "temps": tuple(item[0] for item in per_t),
        "n_melts_per_t": int(ref["n_melts_per_t"]),
        "n_macros": int(ref["n_macros"]),
        "box_len": float(ref["box_len"]),
        "r_nb": float(ref["r_nb"]),
        "dt_macro": float(ref["dt_macro"]),
        "birth_threshold": float(ref["birth_threshold"]),
        "seed": int(ref["seed"]),
    }
    for k in ("md_fpt", "md_max_ncore", "md_msd_10", "init_obs_raw", "init_obs_bar", "init_cage", "init_ncore0", "init_t_kin", "init_jvp"):
        merged[k] = np.concatenate([item[1][k] for item in per_t], axis=0)
    out_p = resolve_path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, out_p)
    print(f"[TTT MD] Merged {len(shards)} shards -> {len(merged['temps'])} temps x {merged['n_melts_per_t']} melts at {out_p}", flush=True)
    return merged


def run_ttt_benchmark(
    cfg_path: str | Path,
    *,
    temps: tuple[float, ...] = DEFAULT_TTT_TEMPS,
    n_melts_per_t: int = 32,
    n_macros: int = 150,
    wm_branches_per_melt: int = 4,
    birth_threshold: float = 30.0,
    seed: int = 20261128,
    md_bank_path: str | Path | None = None,
) -> dict[str, Any]:
    """Measure the full isothermal TTT C-curve (induction time tau_nuc vs T*) in unbiased 3D LJ MD and autonomous NeuralGLE."""
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    cfg = load_config(cfg_path, resolve_tokens=True)
    out_dir = resolve_path(cfg["output_dir"])
    tech_dir = out_dir / "technical"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    gen_cfg = cfg.get("data", {}).get("generator", {})
    sched = gen_cfg.get("t_star_schedule") or [0.48, 0.84]
    train_t_lo, train_t_hi = float(min(sched)), float(max(sched))

    ckpt = torch.load(tech_dir / "last.pt", map_location=dev, weights_only=False)
    model = RateMemoryWorldModelMethod(cfg).to(dev)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    # Fit train-only RMS-normalized ncp_probe + SO(3) eq-only probe (zero test/OOD leakage!)
    zarr_path = resolve_path(cfg["data"]["swarm_path"])
    store = zarr.open_group(str(zarr_path), mode="r")
    meta = dict(store.attrs.get("metadata", {}))
    box_len = float(meta["box_length"])
    r_nb = float(meta["r_nb"])
    dt_macro = float(meta["dt_macro"])
    degree_dims = tuple(2 * ell + 1 for ell in model.l_degrees)
    m_harm = sum(degree_dims)
    m_nodes = model.num_nodes

    split_raw = np.asarray(store["split"][:])
    tr_idx = canonicalize_train_test_split(len(split_raw), split_array=split_raw)["train"]
    obs_raw_tr = np.asarray(store["obs_hist"][:], dtype=np.float32)[tr_idx]
    obs_bar_tr = np.asarray(store["obs_bar_hist"][:], dtype=np.float32)[tr_idx]
    cage_tr = np.asarray(store["cage_var_hist"][:], dtype=np.float32)[tr_idx]
    jvp_tr = np.asarray(store["jvp_compliance"][:], dtype=np.float32)[tr_idx]
    ncp_tr = np.asarray(store["n_core_pre_curr"][:], dtype=np.float32)[tr_idx]
    f_tr = np.asarray(store["fields_curr"][:], dtype=np.float32)[tr_idx]
    f_mean = torch.from_numpy(f_tr.mean(axis=(0, 1))).to(dev)
    f_std = torch.from_numpy(np.maximum(f_tr.std(axis=(0, 1)), 1e-5)).to(dev)

    print(f"[TTT] Fitting converged 3-seed train-only ncp_probe + SO(3) eq-only audit probe ({len(tr_idx)} train anchors)...", flush=True)
    z_tr_l = []
    with torch.no_grad():
        for st in range(0, len(tr_idx), 32):
            ed = min(st + 32, len(tr_idx))
            bd = {
                "obs_hist": torch.from_numpy(obs_raw_tr[st:ed]).to(dev),
                "obs_bar_hist": torch.from_numpy(obs_bar_tr[st:ed]).to(dev),
                "cage_var_hist": torch.from_numpy(cage_tr[st:ed]).to(dev),
                "jvp_compliance": torch.from_numpy(jvp_tr[st:ed]).to(dev),
                "box_length": torch.full((ed - st,), box_len, device=dev),
            }
            cc, ac, bc = model._select_frame_inputs(bd, frame_idx=-1)
            bn = model.encode(cc, atom_aux=ac, box_length=bc, deterministic=True)
            z_tr_l.append(_node_invariant_features(bn.mu_s, bn.mu_eq, degree_dims))
    z_tr = torch.cat(z_tr_l, dim=0)
    d_inv = z_tr.shape[-1]
    y_tr = torch.from_numpy(ncp_tr).to(dev)
    ym, ys = y_tr.mean(0, keepdim=True), y_tr.std(0, keepdim=True).clamp_min(1e-5)
    y_tr_std = (y_tr - ym) / ys

    ncp_probes: list[GridAttentionPoolProbe] = []
    for p_seed in (0, 1, 2):
        torch.manual_seed(p_seed)
        pr = GridAttentionPoolProbe(d_inv, out_dim=2, hidden=64, rms_norm_input=True).to(dev)
        opt_n = torch.optim.AdamW(pr.parameters(), lr=3e-3, weight_decay=1e-2)
        for _ in range(400):
            opt_n.zero_grad(set_to_none=True)
            (pr(z_tr) - y_tr_std).pow(2).mean().backward()
            opt_n.step()
        pr.eval()
        ncp_probes.append(pr)

    d_eq_inv = d_inv - model.d_s
    eq_probe: GridAttentionPoolProbe | None = None
    if d_eq_inv > 0:
        torch.manual_seed(42)
        eq_probe = GridAttentionPoolProbe(d_eq_inv, out_dim=2, hidden=64, rms_norm_input=True).to(dev)
        opt_eq = torch.optim.AdamW(eq_probe.parameters(), lr=3e-3, weight_decay=1e-3)
        z_tr_eq = z_tr[..., model.d_s :]
        for _ in range(400):
            opt_eq.zero_grad(set_to_none=True)
            (eq_probe(z_tr_eq) - y_tr_std).pow(2).mean().backward()
            opt_eq.step()
        eq_probe.eval()
    torch.manual_seed(int(seed))

    # 1. Load cached MD bank OR run fresh unbiased 3D LJ pure-melt MD
    if md_bank_path is not None and resolve_path(md_bank_path).exists():
        bank_p = resolve_path(md_bank_path)
        print(f"[TTT] Loading cached MD bank from {bank_p}...", flush=True)
        bank = torch.load(bank_p, map_location="cpu", weights_only=False)
        temps = tuple(float(x) for x in bank["temps"])
        n_melts_per_t = int(bank["n_melts_per_t"])
        n_macros = int(bank["n_macros"])
        dt_macro = float(bank["dt_macro"])
        birth_threshold = float(bank["birth_threshold"])
    else:
        bank = simulate_ttt_md_bank(
            temps,
            n_melts_per_t=n_melts_per_t,
            n_macros=n_macros,
            box_len=box_len,
            r_nb=r_nb,
            dt_macro=dt_macro,
            birth_threshold=birth_threshold,
            seed=seed,
            save_path=md_bank_path,
        )

    max_time = n_macros * dt_macro
    total_melts = len(temps) * n_melts_per_t
    md_fpt = bank["md_fpt"]
    md_msd_10 = bank["md_msd_10"]
    init_obs_raw = bank["init_obs_raw"]
    init_obs_bar = bank["init_obs_bar"]
    init_cage = bank["init_cage"]
    init_ncore0 = bank["init_ncore0"]
    init_t_kin = bank["init_t_kin"]
    init_jvp = bank["init_jvp"]

    # 2. Autonomous Condition-Free Latent World Model Rollouts from IDENTICAL Pure-Melt Initial States
    print(f"[TTT Latent] Running {total_melts} x {wm_branches_per_melt} x {n_macros} autonomous latent rollouts...", flush=True)
    wm_fpt = np.full((total_melts, wm_branches_per_melt), np.inf, dtype=np.float64)
    wm_fpt_eq = np.full((total_melts, wm_branches_per_melt), np.inf, dtype=np.float64)
    wm_max_ncore = np.zeros((total_melts, wm_branches_per_melt), dtype=np.float32)
    wm_end_ncore = np.zeros((total_melts, wm_branches_per_melt), dtype=np.float32)
    wm_rs_end = np.zeros((total_melts, wm_branches_per_melt), dtype=np.float32)
    wm_du_box = np.zeros((total_melts, wm_branches_per_melt), dtype=np.float32)
    wm_teff = np.zeros(total_melts, dtype=np.float32)
    wm_mob_mean = np.zeros(total_melts, dtype=np.float32)

    with torch.no_grad():
        for st in range(0, total_melts, 16):
            ed = min(st + 16, total_melts)
            bsz = ed - st
            bd = {
                "obs_hist": torch.from_numpy(init_obs_raw[st:ed]).to(dev),
                "obs_bar_hist": torch.from_numpy(init_obs_bar[st:ed]).to(dev),
                "cage_var_hist": torch.from_numpy(init_cage[st:ed]).to(dev),
                "jvp_compliance": torch.from_numpy(init_jvp[st:ed]).to(dev),
                "box_length": torch.full((bsz,), box_len, device=dev),
            }
            cc, ac, bc = model._select_frame_inputs(bd, frame_idx=-1)
            bn = model.encode(cc, atom_aux=ac, box_length=bc, deterministic=True)
            p_zs = []
            for fi in range(4):
                cf, af, _ = model._select_frame_inputs(bd, frame_idx=fi)
                p_zs.append(model.encode(cf, atom_aux=af, box_length=bc, deterministic=True).mu_s)

            b_ctx = model.dynamics.infer_bath_context(bn.mu_s)
            teff_b = model.dynamics.effective_temperature(b_ctx)
            mob_b = model.dynamics._eval_mob_s(bn.mu_s, b_ctx).mean(dim=(1, 2))
            wm_teff[st:ed] = teff_b.cpu().numpy() if teff_b.ndim > 0 else np.full(bsz, float(teff_b.item()))
            wm_mob_mean[st:ed] = mob_b.cpu().numpy()

            s_sw = wm_branches_per_melt
            tot_bs = bsz * s_sw
            cur_s = bn.mu_s.unsqueeze(1).expand(bsz, s_sw, -1, -1).reshape(tot_bs, m_nodes, model.d_s).contiguous()
            cur_eq = bn.mu_eq.unsqueeze(1).expand(bsz, s_sw, -1, -1, -1).reshape(tot_bs, m_nodes, model.d_v, m_harm).contiguous()
            b_ctx_sw = b_ctx.unsqueeze(1).expand(bsz, s_sw, -1).reshape(tot_bs, -1).contiguous() if b_ctx is not None else None
            hist_exp = [zp.unsqueeze(1).expand(bsz, s_sw, -1, -1).reshape(tot_bs, m_nodes, model.d_s).contiguous() for zp in p_zs]
            mem_state = model.dynamics.init_memory_state(cur_s, hist_exp, bath_ctx=b_ctx_sw, dt=dt_macro)
            bath_cache = model.dynamics.prepare_bath_cache(b_ctx_sw, dt=dt_macro)

            u0_box = (model.field_decoder(cur_s, cur_eq) * f_std + f_mean)[..., 1].mean(dim=-1)
            fpt_w = torch.full((tot_bs,), float("inf"), device=dev)
            fpt_eq_w = torch.full((tot_bs,), float("inf"), device=dev)
            max_w = torch.zeros((tot_bs,), device=dev)
            nc_last = torch.zeros((tot_bs,), device=dev)
            for m_i in range(1, n_macros + 1):
                out_s = model.dynamics.step(
                    cur_s, cur_eq, mem_state=mem_state, bath_ctx=b_ctx_sw, bath_cache=bath_cache, dt=dt_macro, stochastic=True
                )
                cur_s, cur_eq, mem_state = out_s.z_s, out_s.z_eq, out_s.mem_state
                zi = _node_invariant_features(cur_s, cur_eq, degree_dims)
                pred_std = sum(pr(zi) for pr in ncp_probes) / float(len(ncp_probes))
                nc_hat = (pred_std * ys + ym)[:, 0].clamp_min(0.0)
                max_w = torch.maximum(max_w, nc_hat)
                newly = torch.isinf(fpt_w) & (nc_hat >= birth_threshold)
                fpt_w = torch.where(newly, torch.full_like(fpt_w, m_i * dt_macro), fpt_w)
                if eq_probe is not None:
                    nc_eq_hat = (eq_probe(zi[..., model.d_s :]) * ys + ym)[:, 0].clamp_min(0.0)
                    newly_eq = torch.isinf(fpt_eq_w) & (nc_eq_hat >= birth_threshold)
                    fpt_eq_w = torch.where(newly_eq, torch.full_like(fpt_eq_w, m_i * dt_macro), fpt_eq_w)
                if m_i == n_macros:
                    nc_last = nc_hat

            u_end = (model.field_decoder(cur_s, cur_eq) * f_std + f_mean)[..., 1].mean(dim=-1)
            rs_end = cur_s.pow(2).mean(dim=(1, 2)).sqrt()
            wm_fpt[st:ed] = fpt_w.view(bsz, s_sw).cpu().numpy()
            wm_fpt_eq[st:ed] = fpt_eq_w.view(bsz, s_sw).cpu().numpy()
            wm_max_ncore[st:ed] = max_w.view(bsz, s_sw).cpu().numpy()
            wm_end_ncore[st:ed] = nc_last.view(bsz, s_sw).cpu().numpy()
            wm_rs_end[st:ed] = rs_end.view(bsz, s_sw).cpu().numpy()
            wm_du_box[st:ed] = (u_end - u0_box).view(bsz, s_sw).cpu().numpy()

    # Aggregate per-temperature TTT statistics
    by_temp: dict[str, Any] = {}
    print(f"\n=== TTT CURVE SUMMARY ({len(temps)} temps x {n_melts_per_t} melts, 60 tau_LJ window, n_core >= {birth_threshold:.0f}) ===")
    print(
        f"{'T*':>5s} | {'MD born%':>8s} | {'MD tau_MLE':>10s} | {'T_eff':>7s} | {'mob_s':>6s} | "
        f"{'WM born%':>8s} | {'WM tau_MLE':>10s} | {'EQ born%':>8s} | {'EQ tau_MLE':>10s} | {'rs_end':>6s} | {'du_box':>7s}"
    )
    print("-" * 116)
    for t_idx, tv in enumerate(temps):
        lo, hi = t_idx * n_melts_per_t, (t_idx + 1) * n_melts_per_t
        md_s = _mfpt_and_quantiles(md_fpt[lo:hi], max_time)
        wm_s = _mfpt_and_quantiles(wm_fpt[lo:hi].reshape(-1), max_time)
        wm_eq_s = _mfpt_and_quantiles(wm_fpt_eq[lo:hi].reshape(-1), max_time) if eq_probe is not None else None
        msd_v = float(md_msd_10[lo:hi].mean())
        teff_v = float(wm_teff[lo:hi].mean())
        mob_v = float(wm_mob_mean[lo:hi].mean())
        rs_v = float(wm_rs_end[lo:hi].mean())
        du_v = float(wm_du_box[lo:hi].mean())
        by_temp[f"{tv:.3f}"] = {
            "T_star": tv,
            "in_training_range": bool(train_t_lo <= tv <= train_t_hi),
            "init_t_kin_mean": round(float(init_t_kin[lo:hi].mean()), 3),
            "init_max_ncore": round(float(init_ncore0[lo:hi].max()), 2),
            "md_msd_4tau": round(msd_v, 4),
            "md": md_s,
            "wm": wm_s,
            "wm_eq_only": wm_eq_s,
            "wm_inferred_t_eff": round(teff_v, 5),
            "wm_mean_mobility_s": round(mob_v, 4),
            "wm_mean_max_ncore": round(float(wm_max_ncore[lo:hi].mean()), 2),
            "wm_mean_end_ncore": round(float(wm_end_ncore[lo:hi].mean()), 2),
            "wm_rs_end": round(rs_v, 3),
            "wm_du_box": round(du_v, 4),
        }
        fmt_t = lambda x: f"{x:10.1f}" if x is not None else "      >600"
        eq_b_str = f"{100*wm_eq_s['born_fraction']:7.1f}%" if wm_eq_s is not None else "     n/a"
        eq_t_str = fmt_t(wm_eq_s["tau_mle_tauLJ"]) if wm_eq_s is not None else "       n/a"
        print(
            f"{tv:5.3f} | {100*md_s['born_fraction']:7.1f}% | {fmt_t(md_s['tau_mle_tauLJ'])} | "
            f"{teff_v:7.4f} | {mob_v:6.3f} | {100*wm_s['born_fraction']:7.1f}% | {fmt_t(wm_s['tau_mle_tauLJ'])} | "
            f"{eq_b_str} | {eq_t_str} | {rs_v:6.2f} | {du_v:+7.3f}"
        )

    payload = {
        "protocol": cfg.get("protocol", out_dir.name),
        "n_temps": len(temps),
        "n_melts_per_t": n_melts_per_t,
        "wm_branches_per_melt": wm_branches_per_melt,
        "n_macros": n_macros,
        "max_time_tauLJ": max_time,
        "birth_threshold": birth_threshold,
        "training_temp_range": [train_t_lo, train_t_hi],
        "by_temperature": by_temp,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    save_json(tech_dir / "ttt_curve_md_vs_latent.json", payload)

    # 3-panel TTT publication diagnostic plot
    t_arr = np.array(temps)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.1), dpi=170)
    lbl_short = out_dir.name

    ax = axes[0]
    md_tau = [by_temp[f"{t:.3f}"]["md"]["tau_mle_tauLJ"] for t in temps]
    wm_tau = [by_temp[f"{t:.3f}"]["wm"]["tau_mle_tauLJ"] for t in temps]
    md_pts = [(tau, t) for tau, t in zip(md_tau, temps) if tau is not None]
    wm_pts = [(tau, t) for tau, t in zip(wm_tau, temps) if tau is not None]
    ax.axhspan(train_t_lo, train_t_hi, color="#2563eb", alpha=0.08, label=f"Training T* [{train_t_lo:.2f}, {train_t_hi:.2f}]")
    if md_pts:
        ax.plot([p[0] for p in md_pts], [p[1] for p in md_pts], "o-", color="#0f172a", lw=2.2, ms=4.2, label=f"3D LJ MD ({n_melts_per_t} melts/T)")
    if wm_pts:
        ax.plot([p[0] for p in wm_pts], [p[1] for p in wm_pts], "^--", color="#dc2626", lw=2.0, ms=4.2, label="Latent rollout (3-seed probe)")
    if eq_probe is not None:
        eq_tau = [by_temp[f"{t:.3f}"]["wm_eq_only"]["tau_mle_tauLJ"] for t in temps]
        eq_pts = [(tau, t) for tau, t in zip(eq_tau, temps) if tau is not None]
        if eq_pts:
            ax.plot([p[0] for p in eq_pts], [p[1] for p in eq_pts], "s:", color="#ea580c", lw=1.6, ms=3.8, alpha=0.85, label="Latent (pure SO(3) l=4,6)")
    ax.set_xscale("log")
    ax.set_xlabel("Mean Induction Time τ_nuc (MLE) [τ_LJ, log scale]")
    ax.set_ylabel("Reduced Temperature T*")
    ax.set_title(f"(a) TTT Diagram ({len(temps)} temperatures)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.8, loc="upper right")

    ax = axes[1]
    ax.axvspan(train_t_lo, train_t_hi, color="#2563eb", alpha=0.08, label="Training T* range")
    ax.plot(t_arr, [by_temp[f"{t:.3f}"]["md"]["born_fraction"] for t in temps], "o-", color="#0f172a", lw=2.2, ms=4.0, label="MD P_born (60 τ_LJ)")
    ax.plot(t_arr, [by_temp[f"{t:.3f}"]["wm"]["born_fraction"] for t in temps], "^--", color="#dc2626", lw=2.0, ms=4.0, label="Latent P_born (3-seed)")
    if eq_probe is not None:
        ax.plot(t_arr, [by_temp[f"{t:.3f}"]["wm_eq_only"]["born_fraction"] for t in temps], "s:", color="#ea580c", lw=1.6, ms=3.8, alpha=0.85, label="Latent P_born (SO(3) l=4,6)")
    ax.set_xlabel("Reduced Temperature T*")
    ax.set_ylabel("Crystallized Fraction within 60 τ_LJ")
    ax.set_title("(b) Nucleation Probability Bell Curve (Nose)")
    ax.set_ylim(-0.04, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.9)

    ax = axes[2]
    ax.axvspan(train_t_lo, train_t_hi, color="#2563eb", alpha=0.08)
    l1 = ax.plot(t_arr, [by_temp[f"{t:.3f}"]["md_msd_4tau"] for t in temps], "s-", color="#059669", lw=2.0, ms=3.8, label="MD Liquid MSD (4 τ_LJ)")
    ax.set_xlabel("Reduced Temperature T*")
    ax.set_ylabel("MD Liquid MSD(4 τ_LJ) [σ²]", color="#059669")
    ax2 = ax.twinx()
    l2 = ax2.plot(t_arr, [by_temp[f"{t:.3f}"]["wm_inferred_t_eff"] for t in temps], "d--", color="#7c3aed", lw=1.9, ms=3.8, label="Latent T_eff(z_s0)")
    l3 = ax2.plot(t_arr, [by_temp[f"{t:.3f}"]["wm_mean_mobility_s"] for t in temps], "v:", color="#d97706", lw=1.8, ms=3.8, label="Latent Mobility ⟨M_s⟩")
    ax2.set_ylabel("Inferred T_eff & Latent Mobility M_s", color="#7c3aed")
    ax.set_title("(c) Glassy Diffusive Slowdown vs Latent Bath State")
    ax.grid(alpha=0.25)
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.9, loc="upper left")

    fig.tight_layout()
    plot_path = plots_dir / "ttt_curve_md_vs_latent.png"
    fig.savefig(plot_path)
    plt.close(fig)
    print(f"\n[TTT] Saved JSON & plot ({lbl_short}) to {plot_path} in {time.perf_counter()-t0:.1f}s!", flush=True)
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Measure TTT curve in 3D LJ MD and autonomous NeuralGLE latent rollouts.")
    parser.add_argument("--config", default="configs/training/rmwm_lj3d_multitemp.yaml")
    parser.add_argument("--n-melts", type=int, default=32)
    parser.add_argument("--n-macros", type=int, default=150)
    parser.add_argument("--dense", action="store_true", help="Use 22-temperature smooth TTT schedule (2x denser).")
    parser.add_argument("--temps", default="", help="Optional comma-separated T* list overriding default schedule.")
    parser.add_argument("--md-only", action="store_true", help="Simulate only the MD bank shard and save to --md-out.")
    parser.add_argument("--merge-shards", default="", help="Comma-separated shard .pt paths to merge into --md-out.")
    parser.add_argument("--md-out", default="", help="Output path for --md-only or --merge-shards.")
    parser.add_argument("--md-bank", default="", help="Path to cached MD bank .pt to load (or save if absent).")
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args(argv)

    if args.merge_shards:
        assert args.md_out, "--md-out is required with --merge-shards"
        merge_ttt_md_shards([s.strip() for s in args.merge_shards.split(",") if s.strip()], args.md_out)
        return

    temps = (
        tuple(float(x.strip()) for x in args.temps.split(",") if x.strip())
        if args.temps
        else (DENSE_TTT_TEMPS if args.dense else DEFAULT_TTT_TEMPS)
    )
    if args.md_only:
        assert args.md_out, "--md-out is required with --md-only"
        simulate_ttt_md_bank(
            temps,
            n_melts_per_t=args.n_melts,
            n_macros=args.n_macros,
            seed=args.seed,
            save_path=args.md_out,
        )
        return

    run_ttt_benchmark(
        args.config,
        temps=temps,
        n_melts_per_t=args.n_melts,
        n_macros=args.n_macros,
        seed=args.seed,
        md_bank_path=args.md_bank or None,
    )


if __name__ == "__main__":
    main()
