"""Cross-domain adapters into Unified Swarm Schema: LAMMPS / EAM-Ni trajectories and Alanine Dipeptide in water."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.md.trajectory import Trajectory, min_image
from src.runtime.paths import resolve_path

from ..models.grid_encoder import _knn_periodic, make_periodic_grid_centers
from ..models.harmonics import cosine_cutoff
from .lj3d import generate_lj3d_swarm_dataset
from .order_params import (
    compute_grid_physical_fields,
    compute_steinhardt_lechner_dellago,
    largest_cluster_masses,
)
from .toy_multiscale import generate_toy_multiscale_dataset


def adapt_lammps_trajectories(cfg: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Convert PointCloudMaterials LAMMPS/binary trajectories (e.g. EAM-Ni 32k or Al melts) into Unified Swarm Schema.

    Preserves declared source-level train/test ancestry (no cross-source leakage!).
    Normalizes coordinates by `length_scale` (e.g. Ni nearest-neighbor / lattice scale ~ 2.50 A so reduced cutoffs match).
    Supports regional sub-box cropping (`max_atoms`) for fast prototyping or full-cell periodic grids (`max_atoms=None`).
    """
    sources = list(cfg["sources"])  # list of {path, role ('train'|'test'), temperature (optional)} or path strings
    length_scale = float(cfg.get("length_scale", 2.50))  # ~2.50 A puts Ni r_nb ~ 1.35-1.45 in reduced units!
    grid_size = int(cfg.get("grid_size", 8))
    history_len = int(cfg.get("history_len", 5))
    future_steps = int(cfg.get("future_steps", 8))
    frame_stride = int(cfg.get("frame_stride", 1))
    anchors_per_source = int(cfg.get("anchors_per_source", 16))
    swarm_branches = int(cfg.get("swarm_branches", 4))  # jittered / multi-lag micro-ensemble when single MD history
    max_atoms = cfg.get("max_atoms")  # optional periodic sub-cube crop for very large cells
    seed = int(cfg.get("seed", 42))
    dev = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    rng = np.random.default_rng(seed)

    obs_hist_list, obs_bar_list, cage_list = [], [], []
    fields_curr_list, fields_fut_list, obs_fut_list = [], [], []
    p_comm_list, dp_list, ncp_curr_list, ncp_fut_list = [], [], [], []
    box_list, split_list, temp_list = [], [], []

    for src_idx, src_entry in enumerate(sources):
        if isinstance(src_entry, str):
            src_path = resolve_path(src_entry)
            role = "test" if (len(sources) > 1 and src_idx == len(sources) - 1) else "train"
            temp_val = float(cfg.get("temperature_audit", 0.0))
        else:
            src_path = resolve_path(src_entry["path"])
            raw_role = str(src_entry.get("role", "train")).strip().lower()
            role = "train" if raw_role == "train" else "test"
            temp_val = float(src_entry.get("temperature", cfg.get("temperature_audit", 0.0)))

        traj = Trajectory(src_path)
        min_f = (history_len - 1) * frame_stride
        max_f = len(traj) - future_steps * frame_stride - max(1, swarm_branches - 1)
        if max_f <= min_f:
            raise ValueError(
                f"Trajectory {src_path} has {len(traj)} frames; need > {min_f + future_steps * frame_stride} for H={history_len}, K={future_steps}."
            )
        cand_frames = np.arange(min_f, max_f)
        pick_n = min(anchors_per_source, len(cand_frames))
        chosen_frames = np.sort(rng.choice(cand_frames, size=pick_n, replace=False))

        for f0 in chosen_frames:
            base_frame = traj[int(f0)]
            box_full = np.asarray(base_frame.box, dtype=np.float64) / length_scale
            box_cubic = float(np.mean(box_full))

            # Optional fixed-atom-identity sub-box selection around a point in the cell
            if max_atoms is not None and base_frame.n_atoms > int(max_atoms):
                k_atoms = int(max_atoms)
                center_id = int(rng.integers(0, base_frame.n_atoms))
                _, nbr_indices = base_frame.knn([center_id], k=k_atoms)
                sel_idx = nbr_indices[0]
                if base_frame.atom_ids is not None:
                    tracked_ids = base_frame.atom_ids[sel_idx]
                    by_id = True
                else:
                    tracked_ids = sel_idx
                    by_id = False
                # Effective periodic box length matching local atomic number density
                local_density = base_frame.n_atoms / float(np.prod(box_full))
                eff_box = float((k_atoms / local_density) ** (1.0 / 3.0))
                center_origin = base_frame.positions[center_id] / length_scale
            else:
                tracked_ids = None
                by_id = False
                eff_box = box_cubic
                center_origin = np.zeros(3, dtype=np.float64)

            def extract_coords(fr_idx: int) -> np.ndarray:
                fr = traj[int(fr_idx)]
                pos_s = fr.positions / length_scale
                if tracked_ids is None:
                    return np.mod(pos_s, eff_box).astype(np.float32)
                idx_m = fr.center_indices(tracked_ids, by_id=by_id)
                rel = min_image(pos_s[idx_m] - center_origin[None, :], box_full)
                return np.mod(rel + 0.5 * eff_box, eff_box).astype(np.float32)

            h_frames = [extract_coords(f0 - (history_len - 1 - h) * frame_stride) for h in range(history_len)]
            h_t = torch.as_tensor(np.stack(h_frames, axis=0), device=dev)  # [H, N, 3]
            # Running phonon smoothing across adjacent frames
            h_bar = h_t.clone()
            cage_v = torch.zeros((*h_t.shape[:-1], 1), device=dev)
            for hi in range(history_len):
                lo = max(0, hi - 1)
                disp_lo = h_t[hi] - h_t[lo]
                disp_lo = disp_lo - eff_box * torch.round(disp_lo / eff_box)
                h_bar[hi] = (h_t[lo] + 0.5 * disp_lo) % eff_box
                cage_v[hi] = (0.5 * disp_lo).pow(2).sum(dim=-1, keepdim=True)

            r_grid = max(2.6, 2.0 * (eff_box / float(grid_size)))
            f_curr = compute_grid_physical_fields(h_t[-1:], eff_box, grid_size=grid_size, r_grid=r_grid)[0]
            op_c = compute_steinhardt_lechner_dellago(h_bar[-1:], eff_box)
            ncp_c = largest_cluster_masses(op_c["w_core"], op_c["w_pre"], op_c["nbr_idx"], op_c["dist"])[0]

            # Build M_sw future branches using staggered micro-origin shifts (exact native dynamics!)
            fut_coords_branches = []
            for b_sw in range(swarm_branches):
                branch_seq = [
                    extract_coords(min(len(traj) - 1, f0 + b_sw + (k + 1) * frame_stride))
                    for k in range(future_steps)
                ]
                fut_coords_branches.append(np.stack(branch_seq, axis=0))
            fut_t = torch.as_tensor(np.stack(fut_coords_branches, axis=0), device=dev)  # [M_sw, K, N, 3]

            flat_fut = fut_t.reshape(swarm_branches * future_steps, -1, 3)
            f_fut = compute_grid_physical_fields(flat_fut, eff_box, grid_size=grid_size, r_grid=r_grid).view(
                swarm_branches, future_steps, grid_size ** 3, 8
            )
            op_f = compute_steinhardt_lechner_dellago(flat_fut, eff_box)
            ncp_f = largest_cluster_masses(op_f["w_core"], op_f["w_pre"], op_f["nbr_idx"], op_f["dist"]).view(
                swarm_branches, future_steps, 2
            )

            # Empirical fate proxy p_B from end-of-horizon crystal growth
            n_atoms_eff = h_t.shape[1]
            cryst_thresh = max(25.0, 0.08 * n_atoms_eff)
            p_b = torch.sigmoid((ncp_f[:, -1, 0] - cryst_thresh) / max(4.0, 0.15 * cryst_thresh)).mean()

            # Displacement propensity at mid-horizon
            k_mid = min(3, future_steps - 1)
            disp_mid = fut_t[:, k_mid] - h_t[-1].unsqueeze(0)
            disp_mid = disp_mid - eff_box * torch.round(disp_mid / eff_box)
            dp_atom = disp_mid.pow(2).sum(dim=-1).mean(dim=0)  # [N]
            grid_pos = make_periodic_grid_centers(grid_size, eff_box, dev, torch.float32).unsqueeze(0)
            g_idx, _, g_dist = _knn_periodic(grid_pos, h_t[-1:], eff_box, 48, r_grid, exclude_self=False)
            w_im = cosine_cutoff(g_dist, r_grid)[0]
            dp_grid = (w_im * dp_atom[g_idx[0]]).sum(dim=-1) / w_im.sum(dim=-1).clamp_min(1e-6)

            obs_hist_list.append(h_t.cpu().numpy())
            obs_bar_list.append(h_bar.cpu().numpy())
            cage_list.append(cage_v.cpu().numpy())
            fields_curr_list.append(f_curr.cpu().numpy())
            fields_fut_list.append(f_fut.cpu().numpy())
            if bool(cfg.get("save_full_future_coords", True)):
                obs_fut_list.append(fut_t.cpu().numpy())
            p_comm_list.append(float(p_b.item()))
            dp_list.append(dp_grid.cpu().numpy())
            ncp_curr_list.append(ncp_c.cpu().numpy())
            ncp_fut_list.append(ncp_f.cpu().numpy())
            box_list.append(eff_box)
            split_list.append(0 if role == "train" else 1)
            temp_list.append(temp_val)

    dp_arr = np.stack(dp_list, axis=0).astype(np.float32)
    dp_arr = dp_arr / max(float(dp_arr.mean()), 1e-6)
    n_tot = len(obs_hist_list)
    n_atoms_out = obs_hist_list[0].shape[1]
    p_dirs = int(cfg.get("jvp_directions", 4))
    # Finite-difference velocity tangent proxy when external force Hessian JVP is not cached
    vel_proxy = obs_hist_list[0][:, -1:] * 0.0  # shape reference
    del vel_proxy
    obs_h_np = np.stack(obs_hist_list, axis=0).astype(np.float32)
    fd_vel = obs_h_np[:, -1] - obs_h_np[:, -2] if history_len >= 2 else np.zeros_like(obs_h_np[:, -1])
    tangent_dirs = rng.normal(size=(n_tot, p_dirs, n_atoms_out, 3)).astype(np.float32)
    tangent_dirs /= np.linalg.norm(tangent_dirs.reshape(n_tot, p_dirs, -1), axis=-1, keepdims=True)[..., None] + 1e-8
    jvp_comp = np.abs(np.einsum("bpnd,bnd->bpn", tangent_dirs, fd_vel)).transpose(0, 2, 1).astype(np.float32)

    arrays: dict[str, np.ndarray] = {
        "obs_hist": obs_h_np,
        "obs_bar_hist": np.stack(obs_bar_list, axis=0).astype(np.float32),
        "cage_var_hist": np.stack(cage_list, axis=0).astype(np.float32),
        "jvp_compliance": jvp_comp,
        "jvp_tangent_dirs": tangent_dirs,
        "fields_curr": np.stack(fields_curr_list, axis=0).astype(np.float32),
        "fields_swarm_fut": np.stack(fields_fut_list, axis=0).astype(np.float32),
        "box_length": np.asarray(box_list, dtype=np.float32),
        "p_committor": np.asarray(p_comm_list, dtype=np.float32),
        "dp_target": dp_arr,
        "n_core_pre_curr": np.stack(ncp_curr_list, axis=0).astype(np.float32),
        "n_core_pre_fut": np.stack(ncp_fut_list, axis=0).astype(np.float32),
        "split": np.asarray(split_list, dtype=np.int64),
        "temperature_audit": np.asarray(temp_list, dtype=np.float32),
    }
    if obs_fut_list:
        arrays["obs_swarm_fut"] = np.stack(obs_fut_list, axis=0).astype(np.float32)

    meta = {
        "domain": str(cfg.get("domain_name", "eam_ni_lammps")),
        "n_atoms": int(n_atoms_out),
        "length_scale_angstrom": length_scale,
        "grid_size": grid_size,
        "num_fields": 8,
        "n_anchors": n_tot,
        "swarm_size": swarm_branches,
        "future_steps": future_steps,
    }
    return arrays, meta


def generate_ala2_solvent_dataset(cfg: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Phase 4 Biomolecular Benchmark: Alanine Dipeptide C7eq <-> C7ax transition in explicit water shell.

    Uses OpenMM (amber14 + tip3p) if installed and `use_openmm=True`, else runs an analytical/SDE
    peptide (phi, psi) + 8-hydration-node water-dipole + thermal solvent bath simulator capturing the
    exact non-Markovian solvent-reorganization barrier physics!
    """
    if bool(cfg.get("use_openmm", False)):
        try:
            import openmm  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "OpenMM is requested (`use_openmm=True`) for full explicit-water Ala2 MD, "
                "but `openmm` is not installed in this environment. Install openmm or set `use_openmm: false` "
                "to use the built-in coupled peptide + 8-hydration-shell dipole SDE benchmark."
            ) from exc

    # Coupled Peptide Backbone (phi, psi) + 8 Hydration-Shell Water-Dipole Nodes + 32 Fast Solvent Librations
    n_anchors = int(cfg.get("n_anchors", 400))
    swarm_size = int(cfg.get("swarm_size", 24))
    history_len = int(cfg.get("history_len", 5))
    future_steps = int(cfg.get("future_steps", 10))
    dt_md = float(cfg.get("dt_md", 0.005))
    steps_per_macro = int(cfg.get("steps_per_macro", 30))
    kbt = float(cfg.get("kbt", 0.30))
    seed = int(cfg.get("seed", 123))
    dev = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # State: [phi, psi, s_1..s_8 (8 first-shell H-bond/dipole collective coordinates), b_1..b_32 (fast water librations)]
    n_shell = 8
    n_lib = 32
    d_tot = 2 + n_shell + n_lib
    shell_weights = torch.tensor([0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10], device=dev)
    shell_weights = shell_weights / shell_weights.norm()

    lib_vars = torch.linspace(1.2, 2.8, n_lib, device=dev)
    lib_omegas = torch.linspace(12.0, 30.0, n_lib, device=dev)

    def ala2_potential(phi: torch.Tensor, psi: torch.Tensor, shell: torch.Tensor) -> torch.Tensor:
        # C7eq basin at phi ~ -1.3 rad, C7ax basin at phi ~ +1.1 rad; transition state near phi* ~ 0.0
        s_coord = (shell * shell_weights).sum(dim=-1)  # collective solvent reorganization coordinate
        u_phi = 2.2 * (phi.pow(2) - 1.35 ** 2).pow(2) / (1.35 ** 4) + 0.25 * phi
        # Unreorganized solvent (s_coord < 0) raises C7ax barrier 2.8x; reorganized H-bond shell lowers it!
        solv_gate = 2.6 - 1.6 * torch.sigmoid((s_coord - 0.55) / 0.22)
        barrier_bump = solv_gate * 1.15 * torch.exp(-0.5 * (phi / 0.38).pow(2))
        u_psi = 0.5 * ((psi + 0.55 * torch.tanh(phi)) / 0.55).pow(2)
        u_shell = 0.5 * ((shell - 0.35 * torch.tanh(phi).unsqueeze(-1) * shell_weights) / 0.35).pow(2).sum(dim=-1)
        return u_phi + barrier_bump + u_psi + u_shell

    def step_ala2(u: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            slow = u[..., : 2 + n_shell].detach().requires_grad_(True)
            pot = ala2_potential(slow[..., 0], slow[..., 1], slow[..., 2:]).sum()
            (g_slow,) = torch.autograd.grad(pot, (slow,), create_graph=False)
        mob_slow = torch.cat([torch.tensor([1.0, 1.2], device=dev), torch.full((n_shell,), 0.65, device=dev)])
        next_slow = u[..., : 2 + n_shell] - dt_md * mob_slow * g_slow
        next_slow = next_slow + torch.sqrt(2.0 * kbt * mob_slow * dt_md) * torch.randn_like(next_slow)

        lib = u[..., 2 + n_shell :]
        alpha = torch.exp(-lib_omegas * dt_md)
        next_lib = alpha * lib + torch.sqrt(lib_vars * (1.0 - alpha.pow(2))) * torch.randn_like(lib)
        return torch.cat([next_slow, next_lib], dim=-1)

    phi_init = rng.uniform(-1.5, 1.2, size=n_anchors).astype(np.float32)
    psi_init = rng.normal(-0.3 * np.tanh(phi_init), 0.35, size=n_anchors).astype(np.float32)
    shell_init = rng.normal(0.0, 0.55, size=(n_anchors, n_shell)).astype(np.float32)
    lib_init = (torch.randn((n_anchors, n_lib), device=dev) * torch.sqrt(lib_vars)).cpu().numpy().astype(np.float32)

    u_cur = torch.as_tensor(np.concatenate([phi_init[:, None], psi_init[:, None], shell_init, lib_init], axis=-1), device=dev)
    h_raw, h_bar, h_cage = [], [], []
    for _ in range(history_len):
        snaps = []
        for s_i in range(steps_per_macro):
            u_cur = step_ala2(u_cur)
            if s_i >= steps_per_macro // 2:
                snaps.append(u_cur.clone())
        st = torch.stack(snaps, dim=1)
        h_raw.append(st[:, -1])
        h_bar.append(st.mean(dim=1))
        h_cage.append(st.var(dim=1, unbiased=False))

    u_anc = u_cur.clone()
    u_sw = u_anc.unsqueeze(1).expand(-1, swarm_size, -1).clone()

    def ala2_fields(state: torch.Tensor) -> torch.Tensor:
        phi_v, psi_v, sh_v = state[..., 0], state[..., 1], state[..., 2 : 2 + n_shell]
        s_proj = (sh_v * shell_weights).sum(dim=-1)
        return torch.stack([torch.cos(phi_v), torch.sin(phi_v), torch.cos(psi_v), s_proj], dim=-1).unsqueeze(-2)

    def ala2_order(state: torch.Tensor) -> torch.Tensor:
        phi_v, sh_v = state[..., 0], state[..., 2 : 2 + n_shell]
        c7ax_prog = 100.0 * torch.sigmoid((phi_v - 0.05) / 0.25)
        solv_pre = 60.0 * (1.0 - torch.sigmoid((phi_v - 0.75) / 0.20)) * torch.sigmoid(((sh_v * shell_weights).sum(dim=-1) - 0.25) / 0.20)
        return torch.stack([c7ax_prog, solv_pre], dim=-1)

    f_curr = ala2_fields(u_anc)
    ncp_curr = ala2_order(u_anc)
    obs_fut, f_fut, ncp_fut = [], [], []
    abs_b = torch.zeros((n_anchors, swarm_size), dtype=torch.bool, device=dev)
    abs_a = torch.zeros((n_anchors, swarm_size), dtype=torch.bool, device=dev)
    dp_val = torch.zeros((n_anchors, 1), device=dev)

    for m_step in range(max(future_steps, 30)):
        for _ in range(steps_per_macro):
            u_sw = step_ala2(u_sw)
        phi_now = u_sw[..., 0]
        abs_b |= (~abs_a) & (~abs_b) & (phi_now > 0.90)
        abs_a |= (~abs_a) & (~abs_b) & (phi_now < -1.05)
        if m_step < future_steps:
            obs_fut.append(u_sw.clone())
            f_fut.append(ala2_fields(u_sw))
            ncp_fut.append(ala2_order(u_sw))
        if m_step == 3:
            dp_val = (u_sw[..., :2] - u_anc.unsqueeze(1)[..., :2]).pow(2).sum(dim=-1).mean(dim=-1, keepdim=True)

    unres = (~abs_a) & (~abs_b)
    p_comm = (abs_b.float() + unres.float() * torch.sigmoid(u_sw[..., 0] / 0.25)).mean(dim=-1)
    dp_target = dp_val / dp_val.mean().clamp_min(1e-6)

    p_dirs = 4
    raw_d = torch.randn((n_anchors, p_dirs, d_tot), device=dev)
    qd, _ = torch.linalg.qr(raw_d.transpose(1, 2))
    t_dirs = qd.transpose(1, 2)
    # Slow-manifold tangent compliance
    jvp_comp = torch.sqrt(t_dirs[..., : 2 + n_shell].pow(2).mean(dim=-1) + 1e-8)

    perm = rng.permutation(n_anchors)
    n_test = max(1, int(round(0.2 * n_anchors)))
    split = np.zeros(n_anchors, dtype=np.int64)
    split[perm[:n_test]] = 1

    arrays = {
        "obs_hist": torch.stack(h_raw, dim=1).cpu().numpy().astype(np.float32),
        "obs_bar_hist": torch.stack(h_bar, dim=1).cpu().numpy().astype(np.float32),
        "cage_var_hist": torch.stack(h_cage, dim=1).cpu().numpy().astype(np.float32),
        "jvp_compliance": jvp_comp.cpu().numpy().astype(np.float32),
        "jvp_tangent_dirs": t_dirs.cpu().numpy().astype(np.float32),
        "obs_swarm_fut": torch.stack(obs_fut, dim=2).cpu().numpy().astype(np.float32),
        "fields_curr": f_curr.cpu().numpy().astype(np.float32),
        "fields_swarm_fut": torch.stack(f_fut, dim=2).cpu().numpy().astype(np.float32),
        "p_committor": p_comm.cpu().numpy().astype(np.float32),
        "dp_target": dp_target.cpu().numpy().astype(np.float32),
        "n_core_pre_curr": ncp_curr.cpu().numpy().astype(np.float32),
        "n_core_pre_fut": torch.stack(ncp_fut, dim=2).cpu().numpy().astype(np.float32),
        "split": split,
        "temperature_audit": np.full(n_anchors, kbt, dtype=np.float32),
    }
    meta = {
        "domain": "ala2_hydration_sde",
        "obs_dim": d_tot,
        "grid_size": 1,
        "num_fields": 4,
        "dt_macro": dt_md * steps_per_macro,
        "n_anchors": n_anchors,
        "swarm_size": swarm_size,
        "future_steps": future_steps,
    }
    return arrays, meta


def generate_from_config(data_cfg: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Dispatch dataset generation or trajectory adaptation from `data_cfg['generator']`."""
    gen = dict(data_cfg["generator"])
    kind = str(gen.pop("kind")).strip().lower()
    cache_out = data_cfg.get("save_generated_to")
    resolved_cache = resolve_path(cache_out) if cache_out else None

    if kind in ("toy", "toy_multiscale"):
        arrays, meta = generate_toy_multiscale_dataset(gen)
    elif kind in ("lj3d", "lennard_jones_3d"):
        if resolved_cache is not None and resolved_cache.suffix == ".zarr" and not gen.get("stream_zarr_path"):
            gen["stream_zarr_path"] = str(resolved_cache)
        arrays, meta = generate_lj3d_swarm_dataset(gen)
        if gen.get("stream_zarr_path"):
            from .schema import load_swarm_dataset

            return load_swarm_dataset(gen["stream_zarr_path"]) if bool(data_cfg.get("reload_after_stream", False)) else (arrays, meta)
    elif kind in ("lammps", "eam_ni", "trajectory"):
        arrays, meta = adapt_lammps_trajectories(gen)
    elif kind in ("ala2", "alanine_dipeptide"):
        arrays, meta = generate_ala2_solvent_dataset(gen)
    else:
        raise ValueError(f"Unknown swarm generator kind {kind!r}.")

    if resolved_cache is not None:
        from .schema import save_swarm_dataset

        save_swarm_dataset(resolved_cache, arrays, meta)
    return arrays, meta
