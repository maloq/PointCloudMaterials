"""Stage-2 multi-horizon physical-field training for long-horizon TTT barrier calibration.

Strictly condition-free (ZERO explicit T*, age, or time inputs), strictly self-supervised
(uses ONLY the 8 physical anchor fields [rho, u, g_1..g_6] via `_spatial_hotspot_profile`
and the strictly proper Swarm Energy Score; ZERO n_core/committor/AP labels in loss),
and strictly train-only (disjoint RNG seed and unseen interpolation/OOD temperatures in `ttt_eval`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import zarr

from src.runtime.config import load_config, save_csv, save_json
from src.runtime.paths import resolve_path
from src.runtime.tracking import make_tracker
from src.training_methods.core import build_method

from .envs import build_swarm_dataloaders
from .envs.lj3d import _integrate_verlet_segment, build_fcc_supercell, lj_forces_and_energies
from .envs.order_params import compute_grid_physical_fields
from .eval import evaluate_autonomous_rollouts
from .eval.ttt_eval import _compute_jvp_batch
from .losses.swarm_energy import _spatial_hotspot_profile, trajectory_swarm_energy_loss
from .method import RateMemoryWorldModelMethod
from .probes import fit_and_evaluate_probes
from .probes.info_probes import _node_invariant_features
from .runner import _DeferredCloseTracker, _write_metrics_doc, write_prediction_context


def _branch_dispersion_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Strictly self-supervised inter-branch spread + 1D marginal Wasserstein (quantile) loss across stochastic swarms.

    Prevents Stage-2 from collapsing bimodal first-order nucleation into a narrow deterministic mean drift.
    Inputs have shape [B, M_branches, K_ckpts, D_feat].
    """
    std_p = torch.sqrt(pred.var(dim=1, unbiased=False) + 1e-6)
    std_t = torch.sqrt(target.var(dim=1, unbiased=False) + 1e-6)
    qs = torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90], device=pred.device, dtype=pred.dtype)
    q_p = torch.quantile(pred, qs, dim=1)
    q_t = torch.quantile(target, qs, dim=1)
    return torch.nn.functional.l1_loss(std_p, std_t) + torch.nn.functional.l1_loss(q_p, q_t)


def _standardize_hotspot_profile(
    raw_prof: np.ndarray,
    field_mean: np.ndarray,
    field_std: np.ndarray,
) -> np.ndarray:
    """Convert raw 5-stat, 7-stat, or 9-stat spatial profile [..., n_stats*C] into standardized units."""
    c_dim = len(field_mean)
    n_stats = raw_prof.shape[-1] // c_dim
    if n_stats not in (5, 7, 9) or raw_prof.shape[-1] != n_stats * c_dim:
        raise ValueError(f"Expected last dim 5*{c_dim}, 7*{c_dim}, or 9*{c_dim}, got {raw_prof.shape[-1]}")
    blocks = raw_prof.reshape(*raw_prof.shape[:-1], n_stats, c_dim).astype(np.float32)
    fm = field_mean.astype(np.float32)
    fs = np.maximum(field_std.astype(np.float32), 1e-5)
    out = np.empty_like(blocks)
    out[..., 0, :] = (blocks[..., 0, :] - fm) / fs  # mean
    out[..., 1, :] = blocks[..., 1, :] / fs         # std
    if n_stats == 9:
        out[..., 2:8, :] = (blocks[..., 2:8, :] - fm) / fs  # q10, q25, q50, q75, q90, smooth_q90
        out[..., 8, :] = blocks[..., 8, :]                  # dimensionless 6-neighbor autocorrelation (Moran's I)
    else:
        out[..., 2, :] = (blocks[..., 2, :] - fm) / fs  # top-6% hotspot mean
        out[..., 3, :] = (blocks[..., 3, :] - fm) / fs  # bottom-6% coldspot mean
        out[..., 4, :] = (blocks[..., 4, :] - fm) / fs  # bulk median
        if n_stats == 7:
            out[..., 5, :] = (blocks[..., 5, :] - fm) / fs  # 7-point locally smoothed top-6% peak
            out[..., 6, :] = blocks[..., 6, :]              # dimensionless 6-neighbor autocorrelation (Moran's I)
    return out.reshape(*raw_prof.shape[:-1], n_stats * c_dim)


def _encode_ema_latent_profile(
    method: RateMemoryWorldModelMethod,
    pos_flat: torch.Tensor,
    box_len: float,
    b_a: int,
    n_branches: int,
    *,
    curr_det_zs: torch.Tensor,
    curr_det_zeq: torch.Tensor,
    z0_ema_zs: torch.Tensor,
    z0_ema_zeq: torch.Tensor,
    include_spatial_coherence: bool = False,
    uniform_quantiles: bool = False,
) -> torch.Tensor:
    """Compute telescopically anchored SO(3)-invariant latent spatial profile [b_a, n_branches, n_stats*d_inv]
    using ONLY the frozen self-supervised Stage-1 EMA encoder (ZERO labels, ZERO T* inputs).
    """
    method.ema_encoder.eval()
    method.ema_bottleneck.eval()
    total = pos_flat.shape[0]
    degree_dims = tuple(2 * ell + 1 for ell in method.l_degrees)
    chunk_sz = max(1, method.max_ema_encode_frames)
    zs_parts, zeq_parts = [], []
    bx_full = torch.full((total,), box_len, device=pos_flat.device, dtype=pos_flat.dtype)
    for st in range(0, total, chunk_sz):
        ed = min(st + chunk_sz, total)
        hs, heq = method.ema_encoder(pos_flat[st:ed].float(), atom_aux=None, box_length=bx_full[st:ed])
        bn = method.ema_bottleneck(hs, heq, deterministic=True)
        zs_parts.append(bn.mu_s)
        zeq_parts.append(bn.mu_eq)
    zs_raw = torch.cat(zs_parts, dim=0).view(b_a, n_branches, method.num_nodes, method.d_s)
    zeq_raw = torch.cat(zeq_parts, dim=0).view(b_a, n_branches, method.num_nodes, method.d_v, -1)
    # Telescopic anchoring at t=0 identical to Stage-1 `encode_ema_targets` (zero domain shift at t->0!)
    zs_anc = curr_det_zs[:, None] + (zs_raw - z0_ema_zs[:, None])
    zeq_anc = curr_det_zeq[:, None] + (zeq_raw - z0_ema_zeq[:, None])
    inv = _node_invariant_features(
        zs_anc.reshape(total, method.num_nodes, method.d_s),
        zeq_anc.reshape(total, method.num_nodes, method.d_v, -1),
        degree_dims,
    )  # [total, M_nodes, d_inv]
    d_inv = inv.shape[-1]
    return _spatial_hotspot_profile(
        inv.view(b_a, n_branches, 1, method.num_nodes, d_inv),
        include_spatial_coherence=include_spatial_coherence,
        uniform_quantiles=uniform_quantiles,
    )[:, :, 0]


def generate_long_horizon_train_swarms(
    save_path: str | Path,
    *,
    temps: tuple[float, ...] = (0.08, 0.16, 0.26, 0.36, 0.46, 0.54, 0.62, 0.72, 0.84),
    n_anchors_per_t: int = 4,
    n_branches: int = 8,
    n_macros: int = 150,
    stride: int = 15,
    box_len: float = 12.74,
    r_grid: float = 3.20,
    grid_size: int = 8,
    seed: int = 7777,
    ema_method: RateMemoryWorldModelMethod | None = None,
    spatial_coherence_profile: bool = False,
    uniform_quantile_profile: bool = False,
) -> Path:
    """Generate train-only pure-melt 60-tau MD branching swarms storing physical & self-supervised EMA-latent profiles."""
    out_p = resolve_path(save_path)
    if out_p.exists():
        store_chk = zarr.open_group(str(out_p), mode="r")
        meta_chk = dict(store_chk.attrs.get("metadata", {}))
        has_coh = bool(meta_chk.get("spatial_coherence_profile", False))
        has_uq = bool(meta_chk.get("uniform_quantile_profile", False))
        if (
            (ema_method is None or "latent_profile_swarm_fut" in store_chk)
            and has_coh == bool(spatial_coherence_profile)
            and has_uq == bool(uniform_quantile_profile)
        ):
            print(f"[LongHorizon] Reusing existing train-only dataset at {out_p}", flush=True)
            return out_p

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    ref_pos, _ = build_fcc_supercell(2048, 0.990, dev)
    n_atoms = ref_pos.shape[0]
    h_len = 5
    n_ckpts = n_macros // stride
    anchor_temps = np.repeat(np.asarray(temps, dtype=np.float32), n_anchors_per_t)
    n_anc = len(anchor_temps)
    n_stats = 9 if uniform_quantile_profile else (7 if spatial_coherence_profile else 5)
    d_fld_prof = n_stats * 8

    obs_raw = np.empty((n_anc, h_len, n_atoms, 3), dtype=np.float32)
    obs_bar = np.empty((n_anc, h_len, n_atoms, 3), dtype=np.float32)
    cage_v = np.empty((n_anc, h_len, n_atoms, 1), dtype=np.float32)
    profiles = np.empty((n_anc, n_branches, n_ckpts, d_fld_prof), dtype=np.float32)
    d_lat_prof = (n_stats * (ema_method.d_s + ema_method.d_v * len(ema_method.l_degrees))) if ema_method is not None else 0
    lat_profiles = np.empty((n_anc, n_branches, n_ckpts, d_lat_prof), dtype=np.float32) if ema_method is not None else None

    print(
        f"[LongHorizon] Generating {n_anc} train-only pure-melt anchors x {n_branches} branches x "
        f"{n_macros} macrosteps across T*={list(temps)} (seed={seed}, ema_latent={ema_method is not None})...",
        flush=True,
    )
    with torch.no_grad():
        t_vec = torch.from_numpy(anchor_temps).to(dev)
        pos = (ref_pos.unsqueeze(0).expand(n_anc, -1, -1) + 0.45 * torch.randn((n_anc, n_atoms, 3), device=dev)) % box_len
        vel = torch.randn_like(pos) * math.sqrt(3.0)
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
            pos, vel, _, r_bar, cv, _ = _integrate_verlet_segment(
                pos, vel, box_len=box_len, steps=100, dt=0.004, t_star=t_vec, gamma=0.35,
                r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=50,
            )
            obs_raw[:, hi] = pos.cpu().numpy()
            obs_bar[:, hi] = r_bar.cpu().numpy()
            cage_v[:, hi] = cv.cpu().numpy()

        jvp_comp = _compute_jvp_batch(pos, box_len, r_cut=2.50, jvp_dirs=4)

        # Precompute t=0 deterministic online & EMA latents for exact telescopic anchoring
        det0_zs_all = det0_zeq_all = ema0_zs_all = ema0_zeq_all = None
        if ema_method is not None:
            ema_method.eval()
            dzs, dzeq, ezs, ezeq = [], [], [], []
            for st in range(0, n_anc, 12):
                ed = min(st + 12, n_anc)
                bd0 = {
                    "obs_hist": torch.from_numpy(obs_raw[st:ed]).to(dev),
                    "obs_bar_hist": torch.from_numpy(obs_bar[st:ed]).to(dev),
                    "cage_var_hist": torch.from_numpy(cage_v[st:ed]).to(dev),
                    "jvp_compliance": torch.from_numpy(jvp_comp[st:ed]).to(dev),
                    "box_length": torch.full((ed - st,), box_len, device=dev),
                }
                cc, ac, bc = ema_method._select_frame_inputs(bd0, frame_idx=-1)
                bn0 = ema_method.encode(cc, atom_aux=ac, box_length=bc, deterministic=True)
                dzs.append(bn0.mu_s); dzeq.append(bn0.mu_eq)
                hs0, heq0 = ema_method.ema_encoder(bd0["obs_hist"][:, -1].float(), atom_aux=None, box_length=bc)
                bn0_e = ema_method.ema_bottleneck(hs0, heq0, deterministic=True)
                ezs.append(bn0_e.mu_s); ezeq.append(bn0_e.mu_eq)
            det0_zs_all = torch.cat(dzs, dim=0)
            det0_zeq_all = torch.cat(dzeq, dim=0)
            ema0_zs_all = torch.cat(ezs, dim=0)
            ema0_zeq_all = torch.cat(ezeq, dim=0)

        # Fork n_branches independent stochastic Langevin MD trajectories from each anchor
        anc_per_chunk = 18  # 18 * 8 = 144 parallel 2048-atom trajectories on RTX 5090
        for ast in range(0, n_anc, anc_per_chunk):
            aed = min(ast + anc_per_chunk, n_anc)
            b_a = aed - ast
            p_b = pos[ast:aed].unsqueeze(1).expand(b_a, n_branches, n_atoms, 3).reshape(b_a * n_branches, n_atoms, 3).contiguous()
            t_b = t_vec[ast:aed].repeat_interleave(n_branches)
            v_b = torch.randn_like(p_b) * torch.sqrt(t_b.view(-1, 1, 1))
            v_b = v_b - v_b.mean(dim=1, keepdim=True)

            ck_idx = 0
            for m_i in range(1, n_macros + 1):
                p_b, v_b, atom_e, _, _, _ = _integrate_verlet_segment(
                    p_b, v_b, box_len=box_len, steps=100, dt=0.004, t_star=t_b, gamma=0.35,
                    r_cut=2.50, verlet_k=128, rebuild_every=10, vib_window=0,
                )
                if m_i % stride == 0:
                    flds = compute_grid_physical_fields(
                        p_b, box_len, atom_energies=atom_e, grid_size=grid_size, r_grid=r_grid,
                    )
                    prof = _spatial_hotspot_profile(
                        flds.view(b_a, n_branches, 1, -1, 8),
                        include_spatial_coherence=spatial_coherence_profile,
                        uniform_quantiles=uniform_quantile_profile,
                    )[:, :, 0]
                    profiles[ast:aed, :, ck_idx] = prof.cpu().numpy()
                    if ema_method is not None and lat_profiles is not None:
                        assert det0_zs_all is not None and det0_zeq_all is not None and ema0_zs_all is not None and ema0_zeq_all is not None
                        lprof = _encode_ema_latent_profile(
                            ema_method,
                            p_b,
                            box_len,
                            b_a,
                            n_branches,
                            curr_det_zs=det0_zs_all[ast:aed],
                            curr_det_zeq=det0_zeq_all[ast:aed],
                            z0_ema_zs=ema0_zs_all[ast:aed],
                            z0_ema_zeq=ema0_zeq_all[ast:aed],
                            include_spatial_coherence=spatial_coherence_profile,
                            uniform_quantiles=uniform_quantile_profile,
                        )
                        lat_profiles[ast:aed, :, ck_idx] = lprof.cpu().numpy()
                    ck_idx += 1
            print(f"[LongHorizon MD] Completed anchors {aed}/{n_anc} ({time.perf_counter()-t0:.1f}s)", flush=True)

    from .envs.schema import zarr_create_array, zarr_open_write

    store = zarr_open_write(out_p)
    zarr_create_array(store, "obs_hist", data=obs_raw, chunks=(6, h_len, n_atoms, 3))
    zarr_create_array(store, "obs_bar_hist", data=obs_bar, chunks=(6, h_len, n_atoms, 3))
    zarr_create_array(store, "cage_var_hist", data=cage_v, chunks=(6, h_len, n_atoms, 1))
    zarr_create_array(store, "jvp_compliance", data=jvp_comp, chunks=(6, n_atoms, 4))
    zarr_create_array(store, "profile_swarm_fut", data=profiles, chunks=(6, n_branches, n_ckpts, d_fld_prof))
    if lat_profiles is not None:
        zarr_create_array(store, "latent_profile_swarm_fut", data=lat_profiles, chunks=(6, n_branches, n_ckpts, d_lat_prof))
    zarr_create_array(store, "temperature_audit", data=anchor_temps)
    store.attrs["metadata"] = {
        "temps": list(temps),
        "n_anchors_per_t": int(n_anchors_per_t),
        "n_branches": int(n_branches),
        "n_macros": int(n_macros),
        "stride": int(stride),
        "box_length": float(box_len),
        "seed": int(seed),
        "has_ema_latent_profile": lat_profiles is not None,
        "spatial_coherence_profile": bool(spatial_coherence_profile),
        "uniform_quantile_profile": bool(uniform_quantile_profile),
        "role": "train_only_long_horizon_physical_and_ema_latent",
    }

    print("\n[LongHorizon MD] Physical & EMA-latent audit (t=6 -> 60 tau_LJ):", flush=True)
    for t_val in temps:
        mask = np.abs(anchor_temps - t_val) < 1e-3
        u_start = float(profiles[mask, :, 0, 1].mean())
        u_end = float(profiles[mask, :, -1, 1].mean())
        extra = ""
        if lat_profiles is not None and ema_method is not None:
            d_inv = ema_method.d_s + ema_method.d_v * len(ema_method.l_degrees)
            stat_idx = 6 if uniform_quantile_profile else 2
            q_idx = stat_idx * d_inv + (d_inv - 1)
            q_0 = float(lat_profiles[mask, :, 0, q_idx].mean())
            q_e = float(lat_profiles[mask, :, -1, q_idx].mean())
            lbl = "q90_zeq_last" if uniform_quantile_profile else "top6_zeq6"
            extra = f" | {lbl}: {q_0:.3f} -> {q_e:.3f} (dq={q_e-q_0:+.3f})"
        print(f"  T*={t_val:.2f}: u_box {u_start:.3f} -> {u_end:.3f} (du={u_end-u_start:+.3f}){extra}", flush=True)
    print(f"[LongHorizon] Saved train-only long-horizon dataset to {out_p} in {time.perf_counter()-t0:.1f}s!", flush=True)
    return out_p


def run_long_horizon_stage2(cfg_path: str | Path) -> dict[str, Any]:
    """Train Stage-2 multi-horizon NeuralGLE (frozen Stage-1 encoder/decoder + short & 60-tau physical ES)."""
    t0 = time.perf_counter()
    c = load_config(cfg_path, resolve_tokens=True)
    out = resolve_path(c["output_dir"])
    tech_dir = out / "technical"
    tables_dir = out / "tables"
    tech_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    save_json(tech_dir / "resolved_config.json", c)

    seed = int(c.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Stage-1 short-horizon dataset (strict train/test split)
    train_loader, test_loader, data_info = build_swarm_dataloaders(c.get("data", {}))
    meta = dict(data_info["metadata"])
    field_mean = np.asarray(data_info["field_mean"], dtype=np.float32)
    field_std = np.asarray(data_info["field_std"], dtype=np.float32)

    # 2. Build model & initialize from Stage-1 checkpoint; freeze encoder/bottleneck/field_decoder
    lh_cfg = dict(c["long_horizon"])
    use_ema_latent = bool(lh_cfg.get("use_ema_latent_profile", False))
    method = build_method(c).to(dev)
    assert isinstance(method, RateMemoryWorldModelMethod)
    init_ckpt_path = resolve_path(lh_cfg["init_from"])
    init_ck = torch.load(init_ckpt_path, map_location=dev, weights_only=False)
    upgrade_matched_shell = bool(lh_cfg.get("upgrade_matched_shell", False))
    reinit_dynamics_general = bool(lh_cfg.get("reinit_dynamics_general", False))
    if reinit_dynamics_general:
        keep_dyn_prefixes = ("dynamics.bath_encoder.", "dynamics.t_eff_head.")
        filtered_sd = {
            k: v
            for k, v in init_ck["model"].items()
            if not k.startswith("dynamics.") or k == "dynamics.log_t_eff" or k.startswith(keep_dyn_prefixes)
        }
        incompat = method.load_state_dict(filtered_sd, strict=False)
        bad_missing = [k for k in incompat.missing_keys if not k.startswith("dynamics.")]
        if bad_missing or incompat.unexpected_keys:
            raise RuntimeError(
                f"reinit_dynamics_general mismatch: bad_missing={bad_missing}, unexpected={incompat.unexpected_keys}"
            )
    elif upgrade_matched_shell:
        if not (
            method.dynamics.double_well_base
            and method.dynamics.matched_shell_base
            and method.dynamics.liq_eq_radius is not None
            and method.dynamics.cryst_eq_radius is not None
            and method.dynamics.delta_mu_head is not None
            and method.dynamics.log_tau_lse is not None
        ):
            raise ValueError("upgrade_matched_shell=True requires double_well_base=True and matched_shell_base=True")
        incompat = method.load_state_dict(init_ck["model"], strict=False)
        expected_missing = {"dynamics.liq_eq_radius.weight", "dynamics.liq_eq_radius.bias"}
        if set(incompat.missing_keys) != expected_missing or incompat.unexpected_keys:
            raise RuntimeError(
                f"upgrade_matched_shell mismatch: missing={incompat.missing_keys}, unexpected={incompat.unexpected_keys}"
            )
        with torch.no_grad():
            torch.nn.init.normal_(method.dynamics.liq_eq_radius.weight, mean=0.0, std=1e-2)
            torch.nn.init.constant_(method.dynamics.liq_eq_radius.bias, float(lh_cfg.get("init_liq_radius_bias", 0.35)))
            torch.nn.init.normal_(method.dynamics.cryst_eq_radius.weight, mean=0.0, std=1e-2)
            torch.nn.init.constant_(method.dynamics.cryst_eq_radius.bias, float(lh_cfg.get("init_cryst_radius_bias", 1.75)))
            torch.nn.init.normal_(method.dynamics.delta_mu_head.weight, mean=0.0, std=1e-2)
            torch.nn.init.zeros_(method.dynamics.delta_mu_head.bias)
            method.dynamics.log_tau_lse.fill_(float(lh_cfg.get("init_log_tau_lse", -0.8)))
    else:
        method.load_state_dict(init_ck["model"], strict=True)
    if lh_cfg.get("init_logit_smooth") is not None and method.dynamics.logit_smooth is not None:
        with torch.no_grad():
            method.dynamics.logit_smooth.fill_(float(lh_cfg["init_logit_smooth"]))
    if lh_cfg.get("init_log_tau_lse") is not None and method.dynamics.log_tau_lse is not None and not upgrade_matched_shell:
        with torch.no_grad():
            method.dynamics.log_tau_lse.fill_(float(lh_cfg["init_log_tau_lse"]))
    freeze_t_eff = bool(lh_cfg.get("freeze_t_eff", False))
    for name, p in method.named_parameters():
        is_dyn = name.startswith("dynamics.")
        if freeze_t_eff and (
            name == "dynamics.log_t_eff" or name.startswith(("dynamics.t_eff_head.", "dynamics.bath_encoder."))
        ):
            is_dyn = False
        p.requires_grad_(is_dyn)
    method.encoder.eval()
    method.bottleneck.eval()
    method.field_decoder.eval()
    method.ema_encoder.eval()
    method.ema_bottleneck.eval()
    if bool(lh_cfg.get("compile", False)):
        method.dynamics.enable_compile(mode=str(lh_cfg.get("compile_mode", "default")))

    # 3. Ensure train-only long-horizon physical (+ optional self-supervised EMA-latent) dataset exists
    uniform_quantile_profile = bool(lh_cfg.get("uniform_quantile_profile", False))
    spatial_coherence_profile = bool(lh_cfg.get("spatial_coherence_profile", False))
    n_prof_stats = 9 if uniform_quantile_profile else (7 if spatial_coherence_profile else 5)
    lh_path = generate_long_horizon_train_swarms(
        lh_cfg["dataset_path"],
        temps=tuple(float(x) for x in lh_cfg.get("t_star_schedule", [0.08, 0.16, 0.26, 0.36, 0.46, 0.54, 0.62, 0.72, 0.84])),
        n_anchors_per_t=int(lh_cfg.get("n_anchors_per_t", 4)),
        n_branches=int(lh_cfg.get("n_branches", 8)),
        n_macros=int(lh_cfg.get("n_macros", 150)),
        stride=int(lh_cfg.get("stride", 15)),
        box_len=float(meta["box_length"]),
        seed=int(lh_cfg.get("seed", 7777)),
        ema_method=method if use_ema_latent else None,
        spatial_coherence_profile=spatial_coherence_profile,
        uniform_quantile_profile=uniform_quantile_profile,
    )

    # Record prediction context (including Stage-2 provenance)
    ctx_path = write_prediction_context(c, out, data_info)
    ctx_data = json.loads(ctx_path.read_text(encoding="utf-8"))
    frozen_mods = ["encoder", "bottleneck", "ema_encoder", "ema_bottleneck", "field_decoder"]
    if freeze_t_eff:
        frozen_mods.extend(["dynamics.bath_encoder", "dynamics.log_t_eff", "dynamics.t_eff_head"])
    ctx_data["stage2_long_horizon"] = {
        "init_from": str(init_ckpt_path),
        "train_only_long_horizon_dataset": str(lh_path),
        "frozen_modules": frozen_mods,
        "trainable_modules": ["dynamics_free_energy_mobility_memory" if freeze_t_eff else "dynamics"],
        "freeze_t_eff": freeze_t_eff,
        "reinit_dynamics_general": reinit_dynamics_general,
        "upgrade_matched_shell": upgrade_matched_shell,
        "spatial_coherence_profile": spatial_coherence_profile,
        "uniform_quantile_profile": uniform_quantile_profile,
        "well_lr_mult": float(lh_cfg.get("well_lr_mult", 1.0)),
        "swarm_spread_weight": float(lh_cfg.get("swarm_spread_weight", 0.0)),
        "long_horizon_target": (
            "self_supervised_ema_latent_so3_invariant_uniform_quantile_profile_plus_physical_fields_zero_labels"
            if (use_ema_latent and uniform_quantile_profile)
            else (
                "self_supervised_ema_latent_so3_invariant_hotspot_profile_plus_physical_fields_zero_labels"
                if use_ema_latent
                else "physical_field_hotspot_profile_8ch_only_zero_crystallization_labels"
            )
        ),
        "use_ema_latent_profile": use_ema_latent,
        "n_macros": int(lh_cfg.get("n_macros", 150)),
        "stride": int(lh_cfg.get("stride", 15)),
        "bptt_window": int(lh_cfg.get("bptt_window", 30)),
    }
    save_json(ctx_path, ctx_data)

    # 4. Pre-encode the train-only long-horizon anchors ONCE (takes ~1.5s!)
    lh_store = zarr.open_group(str(lh_path), mode="r")
    lh_obs_raw = np.asarray(lh_store["obs_hist"][:], dtype=np.float32)
    lh_obs_bar = np.asarray(lh_store["obs_bar_hist"][:], dtype=np.float32)
    lh_cage = np.asarray(lh_store["cage_var_hist"][:], dtype=np.float32)
    lh_jvp = np.asarray(lh_store["jvp_compliance"][:], dtype=np.float32)
    lh_prof_std = _standardize_hotspot_profile(
        np.asarray(lh_store["profile_swarm_fut"][:], dtype=np.float32), field_mean, field_std
    )  # [N_lh, M_br, n_ckpts, n_stats*8]
    lh_lat_prof_t = (
        torch.from_numpy(np.asarray(lh_store["latent_profile_swarm_fut"][:], dtype=np.float32)).to(dev)
        if (use_ema_latent and "latent_profile_swarm_fut" in lh_store)
        else None
    )
    degree_dims = tuple(2 * ell + 1 for ell in method.l_degrees)
    d_inv = method.d_s + method.d_v * len(degree_dims)
    n_lh = lh_obs_raw.shape[0]
    box_len = float(meta["box_length"])
    telescopic_delta = bool(lh_cfg.get("telescopic_delta", False))

    lh_zs_hist = []
    lh_zeq0 = []
    lh_prof_dec0 = []
    lh_prof_md0 = []
    with torch.no_grad():
        for st in range(0, n_lh, 12):
            ed = min(st + 12, n_lh)
            bd = {
                "obs_hist": torch.from_numpy(lh_obs_raw[st:ed]).to(dev),
                "obs_bar_hist": torch.from_numpy(lh_obs_bar[st:ed]).to(dev),
                "cage_var_hist": torch.from_numpy(lh_cage[st:ed]).to(dev),
                "jvp_compliance": torch.from_numpy(lh_jvp[st:ed]).to(dev),
                "box_length": torch.full((ed - st,), box_len, device=dev),
            }
            hs_b = []
            for hi in range(5):
                cc, ac, bc = method._select_frame_inputs(bd, frame_idx=hi)
                bn = method.encode(cc, atom_aux=ac, box_length=bc, deterministic=True)
                hs_b.append(bn.mu_s)
                if hi == 4:
                    lh_zeq0.append(bn.mu_eq)
                    f_dec0 = method.field_decoder(bn.mu_s, bn.mu_eq)
                    p_dec0 = _spatial_hotspot_profile(
                        f_dec0.view(ed - st, 1, 1, method.num_nodes, method.out_fields),
                        include_spatial_coherence=spatial_coherence_profile,
                        uniform_quantiles=uniform_quantile_profile,
                    )[:, 0, 0]
                    lh_prof_dec0.append(p_dec0)
            lh_zs_hist.append(torch.stack(hs_b, dim=1))
            if telescopic_delta:
                pos0 = bd["obs_hist"][:, -1]
                _, ae0 = lj_forces_and_energies(pos0, box_len, r_cut=2.50)
                f_md0 = compute_grid_physical_fields(pos0, box_len, atom_energies=ae0, grid_size=method.grid_size, r_grid=3.20)
                p_md0_raw = _spatial_hotspot_profile(
                    f_md0.view(ed - st, 1, 1, method.num_nodes, method.out_fields),
                    include_spatial_coherence=spatial_coherence_profile,
                    uniform_quantiles=uniform_quantile_profile,
                )[:, 0, 0].cpu().numpy()
                lh_prof_md0.append(torch.from_numpy(_standardize_hotspot_profile(p_md0_raw, field_mean, field_std)).to(dev))
    lh_zs_hist_t = torch.cat(lh_zs_hist, dim=0)   # [N_lh, 5, 512, d_s]
    lh_zeq0_t = torch.cat(lh_zeq0, dim=0)         # [N_lh, 512, d_v, M_harm]
    lh_prof_t = torch.from_numpy(lh_prof_std).to(dev)  # [N_lh, M_br, n_ckpts, n_stats*8]
    lh_prof_dec0_t = torch.cat(lh_prof_dec0, dim=0)    # [N_lh, n_stats*8]
    if telescopic_delta:
        lh_prof_md0_t = torch.cat(lh_prof_md0, dim=0)  # [N_lh, n_stats*8]
        lh_prof_t = lh_prof_t - lh_prof_md0_t[:, None, None, :]

    # 5. Setup online W&B tracking + optimizer
    stable_run_id = f"rmwm-{out.name}-{hashlib.sha1(str(out.resolve()).encode()).hexdigest()[:8]}"
    raw_tracker = make_tracker(c, output_dir=tech_dir, name=out.name, run_id=stable_run_id)
    tracker = _DeferredCloseTracker(raw_tracker)

    opt_cfg = c.get("optim", {})
    base_lr = float(opt_cfg.get("lr", 1.5e-4))
    min_lr = float(opt_cfg.get("min_lr", 1.0e-5))
    epochs = int(c.get("epochs", 35))
    warmup_epochs = int(opt_cfg.get("warmup_epochs", 2))
    grad_clip = float(opt_cfg.get("grad_clip", 1.0))

    well_lr_mult = float(lh_cfg.get("well_lr_mult", 1.0))
    well_keys = (
        "delta_mu_head.",
        "cryst_eq_radius.",
        "liq_eq_radius.",
        "ref_eq_radius.",
        "cryst_eq_center.",
        "loc_eq_center.",
        "log_tau_lse",
        "confine_eq_log_k",
        "confine_log_k",
        "logit_smooth",
        "bath_mob_log_scale.",
    )
    base_params: list[torch.nn.Parameter] = []
    well_params: list[torch.nn.Parameter] = []
    for n, p in method.dynamics.named_parameters():
        if not p.requires_grad:
            continue
        if abs(well_lr_mult - 1.0) > 1e-6 and any(n == k or n.startswith(k) for k in well_keys):
            well_params.append(p)
        else:
            base_params.append(p)
    param_groups: list[dict[str, Any]] = [{"params": base_params, "lr": base_lr, "base_lr": base_lr}]
    if well_params:
        param_groups.append({"params": well_params, "lr": base_lr * well_lr_mult, "base_lr": base_lr * well_lr_mult})
    opt = torch.optim.AdamW(
        param_groups,
        lr=base_lr,
        weight_decay=float(opt_cfg.get("weight_decay", 1e-4)),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - warmup_epochs), eta_min=min_lr)

    lh_bsz = int(lh_cfg.get("batch_size", 6))
    lh_swarm = int(lh_cfg.get("model_swarm_size", 4))
    n_macros = int(lh_cfg.get("n_macros", 150))
    stride = int(lh_cfg.get("stride", 15))
    bptt_window = int(lh_cfg.get("bptt_window", 30))
    checkpoint_steps = int(lh_cfg.get("checkpoint_steps", 0))
    long_weight = float(lh_cfg.get("long_weight", 1.5))
    long_latent_weight = float(lh_cfg.get("long_latent_weight", 2.5 if use_ema_latent else 0.0))
    long_field_weight = float(lh_cfg.get("long_field_weight", 0.5 if use_ema_latent else long_weight))
    swarm_spread_weight = float(lh_cfg.get("swarm_spread_weight", 0.0))
    latent_eq_boost = float(lh_cfg.get("latent_eq_boost", 1.0))
    hotspot_top6_boost = float(lh_cfg.get("hotspot_top6_boost", 1.0))
    default_coh_boost = 1.0 if uniform_quantile_profile else (2.5 if spatial_coherence_profile else 1.0)
    coherence_boost = float(lh_cfg.get("coherence_boost", default_coh_boost))
    standardize_latent_profile = bool(lh_cfg.get("standardize_latent_profile", False))
    short_weight = float(lh_cfg.get("short_weight", 1.0))
    # Optional channel weight vector balancing per-channel scale, z_eq invariants, hotspot tail, and spatial coherence
    lat_prof_weight: torch.Tensor | None = None
    if lh_lat_prof_t is not None and (
        abs(latent_eq_boost - 1.0) > 1e-6
        or abs(hotspot_top6_boost - 1.0) > 1e-6
        or abs(coherence_boost - 1.0) > 1e-6
        or standardize_latent_profile
    ):
        w_inv = torch.ones(d_inv, device=dev, dtype=torch.float32)
        if standardize_latent_profile:
            ch_std = lh_lat_prof_t[..., d_inv : 2 * d_inv].mean(dim=(0, 1, 2)).clamp_min(0.08)
            inv_scale = 1.0 / ch_std
            w_inv = w_inv * (inv_scale / inv_scale.pow(2).mean().sqrt().clamp_min(1e-5))
        if abs(latent_eq_boost - 1.0) > 1e-6:
            w_inv[method.d_s :] = w_inv[method.d_s :] * latent_eq_boost
        w_full = w_inv.repeat(n_prof_stats)
        if n_prof_stats in (5, 7) and abs(hotspot_top6_boost - 1.0) > 1e-6:
            w_full[2 * d_inv : 3 * d_inv] = w_full[2 * d_inv : 3 * d_inv] * hotspot_top6_boost
            if n_prof_stats == 7:
                w_full[5 * d_inv : 6 * d_inv] = w_full[5 * d_inv : 6 * d_inv] * hotspot_top6_boost
        if n_prof_stats == 7 and abs(coherence_boost - 1.0) > 1e-6:
            w_full[6 * d_inv : 7 * d_inv] = w_full[6 * d_inv : 7 * d_inv] * coherence_boost
        elif n_prof_stats == 9 and abs(coherence_boost - 1.0) > 1e-6:
            w_full[8 * d_inv : 9 * d_inv] = w_full[8 * d_inv : 9 * d_inv] * coherence_boost
        lat_prof_weight = w_full.view(1, 1, 1, n_prof_stats * d_inv)
    short_steps_per_lh = int(lh_cfg.get("short_steps_per_lh", 3))
    dt_macro = float(method.dt_macro)

    short_iter = iter(train_loader)
    history: list[dict[str, float]] = []
    last_metrics: dict[str, float] = {}

    for ep in range(epochs):
        if ep < warmup_epochs:
            scale = float(ep + 1) / float(max(1, warmup_epochs))
            for pg in opt.param_groups:
                pg["lr"] = float(pg["base_lr"]) * scale
            cur_lr = float(opt.param_groups[0]["lr"])
        else:
            cur_lr = float(opt.param_groups[0]["lr"])

        method.dynamics.train()
        perm = torch.randperm(n_lh, device=dev)
        acc = {"loss": 0.0, "long_es": 0.0, "short_loss": 0.0, "field_es": 0.0, "latent_es": 0.0, "rate_bits": 0.0, "mem_norm": 0.0, "t_eff": 0.0}
        n_lh_batches = 0

        for lst in range(0, n_lh, lh_bsz):
            l_idx = perm[lst : lst + lh_bsz]
            b_cur = int(l_idx.numel())
            if b_cur == 0:
                continue

            # (A) Interleaved short-horizon K=16 train steps (keeps Shooting R2, CK, growth & remelting intact!)
            sh_l_sum = sh_fes_sum = sh_les_sum = sh_rate_sum = 0.0
            for _ in range(short_steps_per_lh):
                try:
                    s_batch = next(short_iter)
                except StopIteration:
                    short_iter = iter(train_loader)
                    s_batch = next(short_iter)
                s_dev = {k: v.to(dev) for k, v in s_batch.items()}
                # Preserve exact Stage-1 VIB stochastic sampling (with frozen norm buffers!) so short_loss never inflates T_eff!
                method.eval()
                method.dynamics.train(True)
                if telescopic_delta:
                    method.bottleneck.train(True)
                    for norm_attr in ("norm_s", "norm_eq", "out_norm_eq"):
                        nm = getattr(method.bottleneck, norm_attr, None)
                        if nm is not None:
                            nm.eval()
                opt.zero_grad(set_to_none=True)
                s_loss, s_m = method.step(s_dev)
                method.bottleneck.eval()
                (short_weight * s_loss).backward()
                torch.nn.utils.clip_grad_norm_(method.dynamics.parameters(), grad_clip)
                opt.step()
                sh_l_sum += float(s_m["loss"])
                sh_fes_sum += float(s_m["field_es"])
                sh_les_sum += float(s_m["latent_es"])
                sh_rate_sum += float(s_m["rate_bits"])

            # (B) Long-horizon 150-step (60 tau_LJ) continuous rollout with 30-step windowed BPTT!
            zh = lh_zs_hist_t[l_idx]
            zs0 = zh[:, -1]
            zeq0 = lh_zeq0_t[l_idx]
            tgt_prof = lh_prof_t[l_idx]  # [b_cur, M_br, n_ckpts, 40]
            dec0_b = lh_prof_dec0_t[l_idx][:, None, :]  # [b_cur, 1, 40]

            tot_bs = b_cur * lh_swarm
            cur_s = zs0.unsqueeze(1).expand(b_cur, lh_swarm, *zs0.shape[1:]).reshape(tot_bs, *zs0.shape[1:]).contiguous()
            cur_eq = zeq0.unsqueeze(1).expand(b_cur, lh_swarm, *zeq0.shape[1:]).reshape(tot_bs, *zeq0.shape[1:]).contiguous()
            with torch.no_grad():
                bath_init = method.dynamics.infer_bath_context(zs0).unsqueeze(1).expand(b_cur, lh_swarm, -1).reshape(tot_bs, -1).contiguous()
            past_sw = [zh[:, hi].unsqueeze(1).expand(b_cur, lh_swarm, *zs0.shape[1:]).reshape(tot_bs, *zs0.shape[1:]).contiguous() for hi in range(4)]
            mem_st = method.dynamics.init_memory_state(cur_s, past_sw, bath_ctx=bath_init, dt=dt_macro).detach()

            opt.zero_grad(set_to_none=True)
            method.dynamics.train()
            win_profs: list[torch.Tensor] = []
            win_lprofs: list[torch.Tensor] = []
            win_ck_indices: list[int] = []
            n_windows = max(1, (n_macros + bptt_window - 1) // max(1, bptt_window)) if bptt_window > 0 else 1
            lh_loss_val = 0.0
            lh_finite = True
            ck_cursor = 0
            bath_sw = None
            bath_cache = None
            bath_b = None
            tgt_lprof = lh_lat_prof_t[l_idx] if lh_lat_prof_t is not None else None
            use_ckpt = checkpoint_steps > 0 and mem_st is not None

            def _rollout_segment(
                s_in: torch.Tensor,
                eq_in: torch.Tensor,
                mem_in: torch.Tensor,
                zs0_in: torch.Tensor,
                n_seg: int,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                b_loc = method.dynamics.infer_bath_context(zs0_in)
                b_sw_loc = b_loc.unsqueeze(1).expand(b_cur, lh_swarm, -1).reshape(tot_bs, -1).contiguous()
                b_cache_loc = method.dynamics.prepare_bath_cache(b_sw_loc, dt=dt_macro)
                cs, ceq, cm = s_in, eq_in, mem_in
                for _ in range(n_seg):
                    o_st = method.dynamics.step(
                        cs, ceq, mem_state=cm, bath_ctx=b_sw_loc, bath_cache=b_cache_loc, dt=dt_macro, stochastic=True
                    )
                    cs, ceq, cm = o_st.z_s, o_st.z_eq, o_st.mem_state
                return cs, ceq, cm

            st_i = 0
            while st_i < n_macros:
                if use_ckpt:
                    next_ck = ((st_i // stride) + 1) * stride
                    next_win = ((st_i // bptt_window) + 1) * bptt_window if bptt_window > 0 else n_macros
                    seg_end = min(n_macros, next_ck, next_win, st_i + checkpoint_steps)
                    n_seg = seg_end - st_i
                    cur_s, cur_eq, mem_st = torch.utils.checkpoint.checkpoint(
                        _rollout_segment,
                        cur_s,
                        cur_eq,
                        mem_st,
                        zs0,
                        n_seg,
                        use_reentrant=False,
                    )
                    st_i = seg_end
                else:
                    st_i += 1
                    if bath_sw is None:
                        bath_b = method.dynamics.infer_bath_context(zs0)
                        bath_sw = bath_b.unsqueeze(1).expand(b_cur, lh_swarm, -1).reshape(tot_bs, -1).contiguous()
                        bath_cache = method.dynamics.prepare_bath_cache(bath_sw, dt=dt_macro)
                    out_st = method.dynamics.step(
                        cur_s, cur_eq, mem_state=mem_st, bath_ctx=bath_sw, bath_cache=bath_cache, dt=dt_macro, stochastic=True
                    )
                    cur_s, cur_eq, mem_st = out_st.z_s, out_st.z_eq, out_st.mem_state
                if st_i % stride == 0:
                    inv_i = _node_invariant_features(cur_s, cur_eq, degree_dims)
                    f_dec = method.field_decoder.decode_from_invariants(inv_i)  # [tot_bs, 512, 8]
                    prof_i = _spatial_hotspot_profile(
                        f_dec.view(b_cur, lh_swarm, 1, method.num_nodes, method.out_fields),
                        include_spatial_coherence=spatial_coherence_profile,
                        uniform_quantiles=uniform_quantile_profile,
                    )[:, :, 0]
                    if telescopic_delta:
                        prof_i = prof_i - dec0_b
                    win_profs.append(prof_i)
                    if tgt_lprof is not None and long_latent_weight > 0.0:
                        lprof_i = _spatial_hotspot_profile(
                            inv_i.view(b_cur, lh_swarm, 1, method.num_nodes, d_inv),
                            include_spatial_coherence=spatial_coherence_profile,
                            uniform_quantiles=uniform_quantile_profile,
                        )[:, :, 0]
                        win_lprofs.append(lprof_i)
                    win_ck_indices.append(ck_cursor)
                    ck_cursor += 1
                is_win_end = (bptt_window > 0 and st_i % bptt_window == 0) or (st_i == n_macros)
                if is_win_end and win_profs:
                    pred_w = torch.stack(win_profs, dim=2)  # [b_cur, lh_swarm, k_w, 40]
                    tgt_w = tgt_prof[:, :, win_ck_indices, :]
                    l_fld_w, _ = trajectory_swarm_energy_loss(
                        pred_w,
                        tgt_w,
                        alpha=method.energy_alpha,
                        joint_weight=method.joint_weight,
                        marginal_weight=method.marginal_weight,
                    )
                    l_w = long_field_weight * l_fld_w
                    if tgt_lprof is not None and win_lprofs and long_latent_weight > 0.0:
                        pred_lw = torch.stack(win_lprofs, dim=2)
                        tgt_lw = tgt_lprof[:, :, win_ck_indices, :]
                        if lat_prof_weight is not None:
                            pred_lw = pred_lw * lat_prof_weight
                            tgt_lw = tgt_lw * lat_prof_weight
                        l_lat_w, _ = trajectory_swarm_energy_loss(
                            pred_lw,
                            tgt_lw,
                            alpha=method.energy_alpha,
                            joint_weight=method.joint_weight,
                            marginal_weight=method.marginal_weight,
                        )
                        l_w = l_w + long_latent_weight * l_lat_w
                        if swarm_spread_weight > 0.0:
                            l_w = l_w + swarm_spread_weight * _branch_dispersion_loss(pred_lw, tgt_lw)
                    if swarm_spread_weight > 0.0:
                        l_w = l_w + (0.25 * swarm_spread_weight) * _branch_dispersion_loss(pred_w, tgt_w)
                    if torch.isfinite(l_w):
                        (l_w / float(n_windows)).backward()
                        lh_loss_val += float(l_w.detach()) / float(n_windows)
                    else:
                        lh_finite = False
                    win_profs = []
                    win_lprofs = []
                    win_ck_indices = []
                    bath_sw = None
                    bath_cache = None
                    cur_s = cur_s.detach()
                    cur_eq = cur_eq.detach()
                    if mem_st is not None:
                        mem_st = mem_st.detach()

            grads = [p.grad for p in method.dynamics.parameters() if p.grad is not None]
            grad_ok = bool(torch.isfinite(torch.stack(torch._foreach_norm(grads))).all().item()) if grads else True
            if lh_finite and grad_ok:
                torch.nn.utils.clip_grad_norm_(method.dynamics.parameters(), grad_clip)
                opt.step()
            else:
                print(f"[Stage2] WARNING skipped non-finite long-horizon batch at ep={ep+1}", flush=True)
                opt.zero_grad(set_to_none=True)

            if bath_b is None:
                with torch.no_grad():
                    bath_b = method.dynamics.infer_bath_context(zs0)
            teff_m = float(method.dynamics.effective_temperature(bath_b).detach().mean())
            mnorm = float(method.dynamics.memory_kernel_norm().detach())
            sh_l_avg = sh_l_sum / max(1, short_steps_per_lh)
            acc["long_es"] += lh_loss_val
            acc["short_loss"] += sh_l_avg
            acc["loss"] += float(lh_loss_val + short_weight * sh_l_avg)
            acc["field_es"] += sh_fes_sum / max(1, short_steps_per_lh)
            acc["latent_es"] += sh_les_sum / max(1, short_steps_per_lh)
            acc["rate_bits"] += sh_rate_sum / max(1, short_steps_per_lh)
            acc["mem_norm"] += mnorm
            acc["t_eff"] += teff_m
            n_lh_batches += 1

        if ep >= warmup_epochs:
            sched.step()

        ep_rec = {"epoch": ep, "lr": cur_lr}
        for k, v in acc.items():
            ep_rec[f"train/{k}"] = v / max(1, n_lh_batches)
        history.append(ep_rec)
        last_metrics = ep_rec
        tracker.log(ep_rec, step=ep)
        if ep == 0 or (ep + 1) % 5 == 0 or ep == epochs - 1:
            print(
                f"[Stage2 Ep {ep+1:03d}/{epochs:03d}] ({time.perf_counter()-t0:.0f}s) "
                f"long_es={ep_rec['train/long_es']:.4f} | short={ep_rec['train/short_loss']:.4f} | "
                f"t_eff={ep_rec['train/t_eff']:.4f} | mem={ep_rec['train/mem_norm']:.4f}",
                flush=True,
            )

    # Save frozen final checkpoint (`last.pt` and `best.pt` per strict train/test rule)
    ck_payload = {"model": method.state_dict(), "epoch": epochs - 1, "config": c}
    torch.save(ck_payload, tech_dir / "last.pt")
    torch.save(ck_payload, tech_dir / "best.pt")
    save_json(tech_dir / "history.json", history)

    # 6. Standard held-out TEST evaluation (identical to runner.py — zero test peeking during training!)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    method.eval()
    test_acc: dict[str, float] = {}
    n_te = 0
    with torch.no_grad():
        for tb in test_loader:
            tb_dev = {k: v.to(dev) for k, v in tb.items()}
            _, tm = method.step(tb_dev)
            for k, v in tm.items():
                test_acc[k] = test_acc.get(k, 0.0) + float(v)
            n_te += 1
    test_eval_loss = {k: v / max(1, n_te) for k, v in test_acc.items()}

    eval_cfg = c.get("eval", {})
    probe_metrics = fit_and_evaluate_probes(
        method,
        train_loader,
        test_loader,
        dev,
        probe_epochs=int(eval_cfg.get("probe_epochs", 200)),
        lr=float(eval_cfg.get("probe_lr", 3e-3)),
        pre_core_cutoff=eval_cfg.get("pre_core_cutoff"),
        run_latent_shooting=bool(eval_cfg.get("run_latent_shooting", True)),
        shooting_branches=int(eval_cfg.get("shooting_branches", 64)),
        shooting_steps=int(eval_cfg.get("shooting_steps", 16)),
    )
    ncp_state = probe_metrics.pop("_ncp_probe_state", None)
    save_json(tech_dir / "probes.json", probe_metrics)

    rollout_metrics = evaluate_autonomous_rollouts(
        method,
        test_loader,
        dev,
        ncp_probe_state=ncp_state,
        long_horizon_steps=int(eval_cfg.get("long_horizon_steps", 300)),
        ck_lag=int(eval_cfg.get("ck_lag", 3)),
        rollout_swarm=int(eval_cfg.get("rollout_swarm", 8)),
    )
    save_json(tech_dir / "rollout_metrics.json", rollout_metrics)

    rcfg = c.get("rmwm", {})
    row = {
        "variant": rcfg.get("variant", "rmwm"),
        "modality": rcfg.get("modality", "M4"),
        "bottleneck": rcfg.get("bottleneck", "vib"),
        "beta": rcfg.get("beta", 0.03),
        "memory_len": method.memory_len,
        "memory_mode": method.dynamics.memory_mode,
        "train_loss": last_metrics.get("train/short_loss"),
        "train_long_es": last_metrics.get("train/long_es"),
        "test_loss": test_eval_loss.get("loss"),
        "rate_bits_per_node": probe_metrics.get("rate_bits_per_node", test_eval_loss.get("rate_bits")),
        "delta_i_comm_all_bits": probe_metrics.get("delta_i_comm_all_bits"),
        "delta_i_comm_pre_bits": probe_metrics.get("delta_i_comm_pre_bits"),
        "memory_recovered_info_bits": probe_metrics.get("memory_recovered_info_bits"),
        "committor_r2": probe_metrics.get("committor_r2"),
        "n_core_r2": probe_metrics.get("n_core_r2"),
        "n_pre_r2": probe_metrics.get("n_pre_r2"),
        "dp_r2": probe_metrics.get("dp_r2"),
        "latent_shooting_r2": probe_metrics.get("latent_shooting_r2"),
        "transition_path_w2": rollout_metrics.get("transition_path_w2"),
        "chapman_kolmogorov_error": rollout_metrics.get("chapman_kolmogorov_error"),
        "rollout_finite_fraction": rollout_metrics.get("rollout_finite_fraction"),
        "memory_kernel_norm": rollout_metrics.get("memory_kernel_norm", test_eval_loss.get("mem_norm")),
    }
    save_csv(tables_dir / "summary.csv", [row])
    _write_metrics_doc(tables_dir)

    final = {
        "output_dir": str(out),
        "train": {"last": last_metrics, "epochs": epochs},
        "test": test_eval_loss,
        "probes": probe_metrics,
        "rollouts": rollout_metrics,
        "summary_row": row,
    }
    raw_tracker.summary({f"eval/{k}": v for k, v in row.items() if v is not None})
    raw_tracker.close()
    save_json(tech_dir / "complete.json", final)
    print(json.dumps(row, indent=2, default=str), flush=True)
    return final


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stage-2 multi-horizon physical-field NeuralGLE training.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    run_long_horizon_stage2(args.config)


if __name__ == "__main__":
    main()
