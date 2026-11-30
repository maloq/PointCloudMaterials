"""Phase 1 3D Shifted Lennard-Jones Spontaneous Nucleus-Birth Swarm Generator (Pure Melt Backtracking + Verlet MD + JVP)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from ..models.grid_encoder import _knn_periodic, make_periodic_grid_centers
from ..models.harmonics import cosine_cutoff, periodic_displacement
from .order_params import (
    compute_grid_physical_fields,
    compute_steinhardt_lechner_dellago,
    largest_cluster_masses,
)


@dataclass(frozen=True)
class LJ3DSwarmConfig:
    n_atoms: int = 2048                # 4 * 8^3 = 2048 atoms
    rho_star: float = 0.990            # supercooled liquid density at fast spontaneous-nucleation TTT nose
    t_star: float = 0.58               # single-T default (used when t_star_schedule is None)
    t_star_schedule: tuple[float, ...] | None = None  # optional multi-T pure-melt grid, e.g. (0.48, 0.54, 0.58, 0.64, 0.72, 0.84)
    thermal_jump_fraction: float = 0.0 # fraction of anchors from natural spontaneous embryos re-thermostatted across T* (remelt/quench)
    thermal_jump_temps: tuple[float, ...] | None = None  # target temperatures for natural embryo thermal jumps
    r_cut: float = 2.50
    dt_md: float = 0.004
    gamma_langevin: float = 0.35       # gentle Langevin coupling preserving collective hydrodynamic/precursor modes
    n_anchors: int = 800
    n_parent_melts: int = 384          # independent 100%-pure-melt trajectories searched for spontaneous births
    parent_macros: int = 155           # 62 tau_LJ unbiased pure-melt evolution per parent trajectory
    swarm_size: int = 32
    history_len: int = 5
    future_steps: int = 12             # K_max = 12 saved macrosteps (4.8 tau_LJ) for World Model training
    steps_per_macro: int = 100         # Delta_t = 0.40 tau_LJ (100 MD steps)
    vib_window_steps: int = 50         # tau_vib = 0.20 tau_LJ (50 MD steps)
    committor_extra_macros: int = 16   # total birth-committor horizon = 12 + 16 = 28 macrosteps (11.2 tau_LJ)
    birth_core_threshold: float = 30.0 # persistent crystal core size defining established nucleus birth
    onset_core_cutoff: float = 5.0     # pre-birth liquid boundary (n_core <= 5.0 -> crystal-free liquid!)
    jvp_steps: int = 25                # 0.10 tau_LJ short tangent compliance window
    jvp_directions: int = 4
    grid_size: int = 8                 # 8 x 8 x 8 periodic Eulerian grid (M = 512 nodes)
    melt_t_star: float = 6.0           # high-T disordering melt temperature guaranteeing zero residual crystal
    melt_equil_steps: int = 500        # high-T disordering melt steps guaranteeing zero residual crystal
    quench_steps: int = 200            # thermalization quench MD steps from melt_t_star -> target t_star
    quench_gamma: float = 1.0          # Langevin friction during initial quench (use >=5.0 for fast isothermal quench)
    pre_equil_macros: int = 0          # extra gentle gamma_langevin macrosteps before recording trajectory
    thermal_jump_equil_steps: int = 50 # thermalization steps after re-thermostatting natural embryo donor
    thermal_jump_equil_gamma: float = 1.5
    postbirth_max_core: float = 120.0  # upper n_core cap for post-birth established/grown crystal sampling
    bulk_quota_fraction: float = 0.18
    prebirth_quota_fraction: float = 0.45
    onset_quota_fraction: float = 0.25
    uniform_random_windows: bool = False  # 100% uniform random (parent, time) sampling (zero n_core/n_pre selection)
    verlet_skin_k: int = 128
    verlet_rebuild_every: int = 10
    parallel_trajs: int = 256          # 8 anchors x 32 swarm branches per GPU batch
    test_fraction: float = 0.20
    seed: int = 42
    save_full_future_coords: bool = True
    future_coords_float16: bool = True
    stream_zarr_path: str | None = None
    device: str | None = None


def build_fcc_supercell(n_target: int, rho_star: float, device: torch.device) -> tuple[torch.Tensor, float]:
    """Build cubic reference positions matched to density rho_star (melted thoroughly at T*=6.0 before any MD)."""
    m_cells = max(2, round((n_target / 4.0) ** (1.0 / 3.0)))
    n_fcc = 4 * (m_cells ** 3)
    box_len = float((n_fcc / float(rho_star)) ** (1.0 / 3.0))
    a_lat = box_len / float(m_cells)
    basis = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
        device=device,
        dtype=torch.float32,
    )
    grid_1d = torch.arange(m_cells, device=device, dtype=torch.float32)
    ix, iy, iz = torch.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    origins = torch.stack([ix, iy, iz], dim=-1).reshape(-1, 1, 3)
    coords = ((origins + basis.unsqueeze(0)) * a_lat).reshape(-1, 3) % box_len
    return coords, box_len


def lj_forces_and_energies(
    positions: torch.Tensor,
    box_len: float,
    r_cut: float = 2.50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable shifted Lennard-Jones forces [B, N, 3] and per-atom energies [B, N] (used by JVP)."""
    disp = periodic_displacement(positions.unsqueeze(2), positions.unsqueeze(1), box_len)
    d2 = disp.pow(2).sum(dim=-1)
    n_atoms = positions.shape[1]
    eye = torch.eye(n_atoms, dtype=torch.bool, device=positions.device).unsqueeze(0)
    mask = (~eye) & (d2 < float(r_cut * r_cut))

    d2_safe = d2.masked_fill(~mask, 4.0).clamp_min(0.68)
    inv_r2 = 1.0 / d2_safe
    inv_r6 = inv_r2 * inv_r2 * inv_r2
    inv_r12 = inv_r6 * inv_r6

    rc2 = 1.0 / (r_cut * r_cut)
    rc6 = rc2 * rc2 * rc2
    e_shift = 4.0 * (rc6 * rc6 - rc6)

    m_f = mask.to(positions.dtype)
    pair_e = (4.0 * (inv_r12 - inv_r6) - e_shift) * m_f
    f_mag_over_r = -24.0 * inv_r2 * (2.0 * inv_r12 - inv_r6) * m_f
    forces = (f_mag_over_r.unsqueeze(-1) * disp).sum(dim=2).clamp(-150.0, 150.0)
    atom_e = 0.5 * pair_e.sum(dim=-1)
    return forces, atom_e


@torch.no_grad()
def build_verlet_list(pos: torch.Tensor, box_len: float, max_k: int = 128) -> torch.Tensor:
    """Memory-chunked periodic Verlet neighbor list [B, N, K_verlet] in int32."""
    b, n, _ = pos.shape
    k = min(int(max_k), n - 1)
    eye = torch.eye(n, dtype=torch.bool, device=pos.device).unsqueeze(0)
    b_chunk = max(1, 32768 // max(1, n))
    chunks = []
    for st in range(0, b, b_chunk):
        ed = min(st + b_chunk, b)
        p = pos[st:ed]
        disp = p.unsqueeze(2) - p.unsqueeze(1)
        disp = disp - box_len * torch.round(disp / box_len)
        d2 = disp.pow(2).sum(dim=-1).masked_fill(eye, float("inf"))
        chunks.append(torch.topk(d2, k=k, dim=-1, largest=False).indices.to(torch.int32))
    return torch.cat(chunks, dim=0)


def _lj_forces_verlet_eager(
    pos: torch.Tensor,
    verlet_idx: torch.Tensor,
    box_len: float,
    r_cut: float = 2.50,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, n, k = verlet_idx.shape
    nbr_pos = torch.gather(
        pos, 1, verlet_idx.long().reshape(b, -1).unsqueeze(-1).expand(-1, -1, 3)
    ).view(b, n, k, 3)
    disp = nbr_pos - pos.unsqueeze(2)
    disp = disp - box_len * torch.round(disp / box_len)
    d2 = disp.pow(2).sum(dim=-1)
    mask = d2 < float(r_cut * r_cut)
    d2_safe = d2.masked_fill(~mask, 4.0).clamp_min(0.68)
    inv_r2 = 1.0 / d2_safe
    inv_r6 = inv_r2 * inv_r2 * inv_r2
    inv_r12 = inv_r6 * inv_r6
    rc2 = 1.0 / (r_cut * r_cut)
    rc6 = rc2 * rc2 * rc2
    e_shift = 4.0 * (rc6 * rc6 - rc6)
    m_f = mask.to(pos.dtype)
    pair_e = (4.0 * (inv_r12 - inv_r6) - e_shift) * m_f
    f_over_r = -24.0 * inv_r2 * (2.0 * inv_r12 - inv_r6) * m_f
    return (f_over_r.unsqueeze(-1) * disp).sum(dim=2).clamp(-150.0, 150.0), 0.5 * pair_e.sum(dim=-1)


_COMPILED_LJ_VERLET = None


def get_fast_lj_verlet(use_compile: bool = True):
    global _COMPILED_LJ_VERLET
    if not use_compile or not torch.cuda.is_available():
        return _lj_forces_verlet_eager
    if _COMPILED_LJ_VERLET is None:
        _COMPILED_LJ_VERLET = torch.compile(_lj_forces_verlet_eager)
    return _COMPILED_LJ_VERLET


@torch.no_grad()
def _integrate_verlet_segment(
    pos: torch.Tensor,
    vel: torch.Tensor,
    *,
    box_len: float,
    steps: int,
    dt: float,
    t_star: float | torch.Tensor,
    gamma: float,
    r_cut: float,
    verlet_k: int,
    rebuild_every: int,
    vib_window: int = 0,
    force_fn=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integrate `steps` of unbiased BAOAB Langevin MD using Verlet neighbor lists and phonon-window averaging."""
    fn = force_fn or get_fast_lj_verlet(pos.is_cuda and pos.shape[1] >= 512)
    v_idx = build_verlet_list(pos, box_len, max_k=verlet_k)
    forces, atom_e = fn(pos, v_idx, box_len, r_cut)

    half_dt = 0.5 * dt
    c1 = math.exp(-gamma * dt)
    if gamma > 0.0:
        if torch.is_tensor(t_star):
            c2: float | torch.Tensor = torch.sqrt(
                torch.clamp((1.0 - c1 * c1) * t_star.to(pos.device, pos.dtype).view(-1, 1, 1), min=0.0)
            )
            has_noise = True
        else:
            c2 = math.sqrt(max(0.0, 1.0 - c1 * c1) * float(t_star))
            has_noise = c2 > 0.0
    else:
        c2 = 0.0
        has_noise = False

    unwrapped_total = torch.zeros_like(pos)
    vib_start = max(0, steps - vib_window) if vib_window > 0 else steps
    p_vib_ref = pos.clone()
    vib_disp = torch.zeros_like(pos)
    vib_sum = torch.zeros_like(pos)
    vib_sq_sum = torch.zeros_like(pos)
    vib_cnt = 0

    for s in range(steps):
        if s > 0 and s % rebuild_every == 0:
            v_idx = build_verlet_list(pos, box_len, max_k=verlet_k)
        p_prev = pos
        vel = vel + half_dt * forces
        pos = (pos + half_dt * vel) % box_len
        if has_noise:
            vel = c1 * vel + c2 * torch.randn_like(vel)
        else:
            vel = c1 * vel
        pos = (pos + half_dt * vel) % box_len
        forces, atom_e = fn(pos, v_idx, box_len, r_cut)
        vel = vel + half_dt * forces

        d_step = pos - p_prev
        d_step = d_step - box_len * torch.round(d_step / box_len)
        unwrapped_total = unwrapped_total + d_step

        if s >= vib_start:
            if vib_cnt == 0:
                p_vib_ref = p_prev.clone()
                vib_disp = d_step.clone()
            else:
                vib_disp = vib_disp + d_step
            vib_sum = vib_sum + vib_disp
            vib_sq_sum = vib_sq_sum + vib_disp.pow(2)
            vib_cnt += 1

    if vib_cnt > 0:
        mean_d = vib_sum / float(vib_cnt)
        r_bar = (p_vib_ref + mean_d) % box_len
        cage_var = (vib_sq_sum / float(vib_cnt) - mean_d.pow(2)).clamp_min(0.0).sum(dim=-1, keepdim=True)
    else:
        r_bar = pos.clone()
        cage_var = torch.zeros((*pos.shape[:-1], 1), device=pos.device, dtype=pos.dtype)

    return pos, vel, atom_e, r_bar, cage_var, unwrapped_total


@torch.no_grad()
def _harvest_spontaneous_pure_melt_windows(
    cfg: LJ3DSwarmConfig,
    ref_pos: torch.Tensor,
    box_len: float,
    r_nb: float,
    dev: torch.device,
) -> dict[str, Any]:
    """Simulate 100%-pure-melt trajectories (ZERO seeds!) across one or multiple temperatures and backtrack
    spontaneous liquid-origin birth events (plus optional natural-embryo thermal-jump remelt/quench windows).

    Harvests continuous H-frame causal windows at exact spacing `Delta_t = steps_per_macro * dt_md`:
      1. `bulk_liquid`: non-nucleating melts & far pre-birth liquid (n_core <= 5, low/baseline n_pre)
      2. `prebirth_precursor`: backtracked [-7..-1] macrosteps strictly BEFORE birth (n_core <= 5, elevated n_pre!)
      3. `birth_onset`: nascent embryos right around birth & flickering subcritical embryos (5 < n_core <= 28)
      4. `early_postbirth`: newly established growing nuclei (n_core > 28)
      5. `thermal_jump_quench` / `thermal_jump_remelt`: natural spontaneous embryos re-thermostatted across T*
         strictly preserving their parent melt's `source_id` and `split` (zero train/test leakage!).
    """
    n_atoms = ref_pos.shape[0]
    temps = [float(t) for t in cfg.t_star_schedule] if cfg.t_star_schedule else [float(cfg.t_star)]
    n_temps = len(temps)
    base_parents = max(int(cfg.n_parent_melts), max(16, cfg.n_anchors // 2))
    parents_per_t = max(4, int(math.ceil(base_parents / float(n_temps))))
    n_parents = parents_per_t * n_temps
    t_macros = max(cfg.history_len + 12, int(cfg.parent_macros))
    h_len = cfg.history_len
    birth_thresh = float(cfg.birth_core_threshold) if n_atoms >= 1000 else max(18.0, 0.08 * n_atoms)
    onset_cut = float(cfg.onset_core_cutoff)

    rng = np.random.default_rng(int(cfg.seed))
    # Assign disjoint train/test roles at the PARENT MELT level, stratified per temperature BEFORE inspecting outcomes!
    parent_temp_idx = np.repeat(np.arange(n_temps, dtype=np.int64), parents_per_t)
    parent_temps = np.asarray([temps[i] for i in parent_temp_idx], dtype=np.float64)
    test_parent_set: set[int] = set()
    for t_idx in range(n_temps):
        lo = t_idx * parents_per_t
        perm_t = rng.permutation(parents_per_t)
        n_test_t = max(1, int(round(parents_per_t * cfg.test_fraction)))
        for p_local in perm_t[:n_test_t].tolist():
            test_parent_set.add(lo + p_local)

    min_f = h_len - 1
    n_valid_f = max(1, t_macros - min_f)
    uniform_frames_by_pid: dict[int, list[int]] = {}
    uniform_selected: list[dict[str, Any]] = []
    if cfg.uniform_random_windows:
        base_u = cfg.n_anchors // n_temps
        rem_u = cfg.n_anchors - base_u * n_temps
        for t_idx in range(n_temps):
            quota_t = base_u + (1 if t_idx < rem_u else 0)
            lo = t_idx * parents_per_t
            total_pairs = parents_per_t * n_valid_f
            chosen = rng.choice(total_pairs, size=quota_t, replace=quota_t > total_pairs)
            for flat_id in chosen.tolist():
                pid_u = lo + (int(flat_id) // n_valid_f)
                f_u = min_f + (int(flat_id) % n_valid_f)
                uniform_frames_by_pid.setdefault(pid_u, []).append(f_u)

    candidates_by_t: list[dict[str, list[dict[str, Any]]]] = [
        {
            "bulk_liquid": [],
            "prebirth_precursor": [],
            "birth_onset": [],
            "early_postbirth": [],
        }
        for _ in range(n_temps)
    ]
    embryo_donors: list[dict[str, Any]] = []
    born_by_t: list[int] = [0 for _ in range(n_temps)]

    batch_p = min(192, n_parents)
    born_parent_count = 0

    for p_start in range(0, n_parents, batch_p):
        p_end = min(p_start + batch_p, n_parents)
        b_cur = p_end - p_start
        t_vec = torch.as_tensor(parent_temps[p_start:p_end], device=dev, dtype=torch.float32)

        # Step A: High-temperature disordering melt (ZERO crystal seeds anywhere!)
        pos = (ref_pos.unsqueeze(0).expand(b_cur, -1, -1) + 0.45 * torch.randn((b_cur, n_atoms, 3), device=dev)) % box_len
        vel = torch.randn_like(pos) * math.sqrt(float(cfg.melt_t_star))
        pos, vel, _, rb_init, _, _ = _integrate_verlet_segment(
            pos, vel,
            box_len=box_len, steps=cfg.melt_equil_steps, dt=cfg.dt_md, t_star=float(cfg.melt_t_star),
            gamma=3.0, r_cut=cfg.r_cut, verlet_k=cfg.verlet_skin_k,
            rebuild_every=cfg.verlet_rebuild_every, vib_window=min(50, cfg.melt_equil_steps),
        )
        op_m = compute_steinhardt_lechner_dellago(rb_init, box_len, r_nb=r_nb)
        ncp_m = largest_cluster_masses(op_m["w_core"], op_m["w_pre"], op_m["nbr_idx"], op_m["dist"], r_nb=r_nb)
        max_melt_core = float(ncp_m[:, 0].max().item())
        if p_start == 0:
            print(
                f"[LJ3D Pure Melt] Verified high-T (T*={cfg.melt_t_star:.1f}) melt state: max n_core = {max_melt_core:.3f} (0.0 = crystal-free liquid).",
                flush=True,
            )

        # Step B: Quench each parent isothermally to its assigned target T* and run `t_macros` unbiased macrosteps
        vel = torch.randn_like(pos) * torch.sqrt(t_vec.view(-1, 1, 1))
        vel = vel - vel.mean(dim=1, keepdim=True)
        pos, vel, _, _, _, _ = _integrate_verlet_segment(
            pos, vel,
            box_len=box_len, steps=int(cfg.quench_steps), dt=cfg.dt_md, t_star=t_vec,
            gamma=float(cfg.quench_gamma), r_cut=cfg.r_cut, verlet_k=cfg.verlet_skin_k, rebuild_every=cfg.verlet_rebuild_every,
        )
        if int(cfg.pre_equil_macros) > 0:
            pos, vel, _, _, _, _ = _integrate_verlet_segment(
                pos, vel,
                box_len=box_len, steps=int(cfg.pre_equil_macros) * cfg.steps_per_macro, dt=cfg.dt_md, t_star=t_vec,
                gamma=cfg.gamma_langevin, r_cut=cfg.r_cut, verlet_k=cfg.verlet_skin_k, rebuild_every=cfg.verlet_rebuild_every,
            )

        traj_pos = np.empty((t_macros, b_cur, n_atoms, 3), dtype=np.float32)
        traj_bar = np.empty((t_macros, b_cur, n_atoms, 3), dtype=np.float32)
        traj_cage = np.empty((t_macros, b_cur, n_atoms, 1), dtype=np.float32)
        traj_e = np.empty((t_macros, b_cur, n_atoms), dtype=np.float32)
        traj_ncp = np.empty((t_macros, b_cur, 2), dtype=np.float32)

        for m_i in range(t_macros):
            pos, vel, atom_e, r_bar, cage_v, _ = _integrate_verlet_segment(
                pos, vel,
                box_len=box_len, steps=cfg.steps_per_macro, dt=cfg.dt_md, t_star=t_vec,
                gamma=cfg.gamma_langevin, r_cut=cfg.r_cut, verlet_k=cfg.verlet_skin_k,
                rebuild_every=cfg.verlet_rebuild_every, vib_window=cfg.vib_window_steps,
            )
            op_i = compute_steinhardt_lechner_dellago(r_bar, box_len, r_nb=r_nb)
            ncp_i = largest_cluster_masses(op_i["w_core"], op_i["w_pre"], op_i["nbr_idx"], op_i["dist"], r_nb=r_nb)
            traj_pos[m_i] = pos.cpu().numpy()
            traj_bar[m_i] = r_bar.cpu().numpy()
            traj_cage[m_i] = cage_v.cpu().numpy()
            traj_e[m_i] = atom_e.cpu().numpy()
            traj_ncp[m_i] = ncp_i.cpu().numpy()

        # Step C: Extract windows (either pre-drawn 100% uniform random windows or birth-backtracked regimes)
        for bi in range(b_cur):
            pid = p_start + bi
            role = 1 if pid in test_parent_set else 0
            t_idx = int(parent_temp_idx[pid])
            t_cur = temps[t_idx]
            cands = candidates_by_t[t_idx]
            nc_line = traj_ncp[:, bi, 0]

            def pack_window(f_idx: int, regime_tag: str) -> dict[str, Any]:
                sl = slice(f_idx - h_len + 1, f_idx + 1)
                return {
                    "obs_hist": traj_pos[sl, bi].copy(),
                    "obs_bar_hist": traj_bar[sl, bi].copy(),
                    "cage_var_hist": traj_cage[sl, bi].copy(),
                    "atom_e_curr": traj_e[f_idx, bi].copy(),
                    "ncp_curr": traj_ncp[f_idx, bi].copy(),
                    "source_id": pid,
                    "split": role,
                    "t_star": t_cur,
                    "regime": regime_tag,
                }

            established = np.where(nc_line >= birth_thresh)[0]
            if cfg.uniform_random_windows:
                if len(established) > 0:
                    born_parent_count += 1
                    born_by_t[t_idx] += 1
                for f0 in uniform_frames_by_pid.get(pid, ()):
                    uniform_selected.append(pack_window(f0, "uniform_random"))
                continue

            if len(established) > 0:
                born_parent_count += 1
                born_by_t[t_idx] += 1
                t_est = int(established[0])
                below_onset = np.where(nc_line[:t_est] <= onset_cut)[0]
                t_birth = int(below_onset[-1] + 1) if len(below_onset) > 0 else max(min_f, t_est - 4)

                # 1) Pre-birth precursor windows strictly BEFORE crystal appearance (n_core <= 5.0!)
                for off in (-7, -5, -4, -3, -2, -1):
                    f0 = t_birth + off
                    if min_f <= f0 < t_macros and nc_line[f0] <= onset_cut:
                        cands["prebirth_precursor"].append(pack_window(f0, "prebirth_precursor"))

                # 2) Far pre-birth un-prestructured liquid control from the same melt
                for off in (-25, -18):
                    f0 = t_birth + off
                    if min_f <= f0 < t_macros and nc_line[f0] <= 2.5:
                        cands["bulk_liquid"].append(pack_window(f0, "bulk_liquid"))

                # 3) Birth-moment & critical nascent embryos (5 < n_core <= 28)
                for off in (0, 1, 2, 3):
                    f0 = t_birth + off
                    if min_f <= f0 < t_macros:
                        if onset_cut < nc_line[f0] <= 28.0:
                            cands["birth_onset"].append(pack_window(f0, "birth_onset"))
                            if 8.0 <= nc_line[f0] <= 28.0:
                                embryo_donors.append(
                                    {
                                        "pos": traj_pos[f0, bi].copy(),
                                        "n_core": float(nc_line[f0]),
                                        "source_id": pid,
                                        "split": role,
                                        "origin_t_star": t_cur,
                                    }
                                )
                        elif nc_line[f0] <= onset_cut:
                            cands["prebirth_precursor"].append(pack_window(f0, "prebirth_precursor"))

                # 4) Early post-birth established nucleus (28 < n_core <= 110) and optional grown crystal (110 < n_core <= postbirth_max_core)
                got_early = False
                got_grown = float(cfg.postbirth_max_core) <= 120.0
                post_end = min(t_macros, t_est + (14 if not got_grown else 6))
                for f0 in range(t_birth + 1, post_end):
                    if min_f > f0:
                        continue
                    nc_val = float(nc_line[f0])
                    if not got_early and 28.0 < nc_val <= min(110.0, float(cfg.postbirth_max_core)):
                        cands["early_postbirth"].append(pack_window(f0, "early_postbirth"))
                        got_early = True
                        if nc_val <= 95.0:
                            embryo_donors.append(
                                {
                                    "pos": traj_pos[f0, bi].copy(),
                                    "n_core": nc_val,
                                    "source_id": pid,
                                    "split": role,
                                    "origin_t_star": t_cur,
                                }
                            )
                    elif not got_grown and 110.0 < nc_val <= float(cfg.postbirth_max_core):
                        cands["early_postbirth"].append(pack_window(f0, "grown_crystal"))
                        got_grown = True
                    if got_early and got_grown:
                        break
            else:
                # Non-nucleating melt: sample bulk liquid control + any flickering subcritical embryo + high-n_pre liquid
                flicker = np.where((nc_line > onset_cut) & (np.arange(t_macros) >= min_f))[0]
                if len(flicker) > 0:
                    f_fl = int(rng.choice(flicker))
                    cands["birth_onset"].append(pack_window(f_fl, "flickering_subcritical"))
                    if f_fl - 2 >= min_f and nc_line[f_fl - 2] <= onset_cut:
                        cands["prebirth_precursor"].append(pack_window(f_fl - 2, "pre_flicker_liquid"))
                if n_temps > 1:
                    valid_f = np.arange(min_f, t_macros)
                    f_hi = int(valid_f[int(np.argmax(traj_ncp[valid_f, bi, 1]))])
                    if nc_line[f_hi] <= onset_cut:
                        cands["prebirth_precursor"].append(pack_window(f_hi, "high_npre_liquid"))
                liq_frames = np.where((nc_line <= 2.5) & (np.arange(t_macros) >= min_f))[0]
                if len(liq_frames) > 0:
                    n_pick_liq = 3 if n_temps > 1 else 2
                    for f_l in rng.choice(liq_frames, size=min(n_pick_liq, len(liq_frames)), replace=False):
                        cands["bulk_liquid"].append(pack_window(int(f_l), "bulk_liquid"))

        print(
            f"[LJ3D Pure Melt] Searched {p_end}/{n_parents} pure melts | spontaneous births: {born_parent_count} | "
            f"embryo donors: {len(embryo_donors)}",
            flush=True,
        )

    # Step D: Selection per temperature (either 100% uniform random or quota-stratified)
    n_jump_target = (
        int(round(cfg.n_anchors * float(cfg.thermal_jump_fraction)))
        if (not cfg.uniform_random_windows and float(cfg.thermal_jump_fraction) > 0.0 and n_temps > 1 and len(embryo_donors) > 0)
        else 0
    )
    if cfg.uniform_random_windows:
        selected = list(uniform_selected)
        for t_idx, t_val in enumerate(temps):
            n_sel_t = sum(1 for item in selected if abs(item["t_star"] - t_val) < 1e-6)
            print(
                f"[LJ3D Uniform Unbiased] T*={t_val:.2f}: born_parents_audit={born_by_t[t_idx]}/{parents_per_t}, "
                f"selected_uniform={n_sel_t}",
                flush=True,
            )
    else:
        n_nat_total = cfg.n_anchors - n_jump_target
        base_per_t = n_nat_total // n_temps
        rem_per_t = n_nat_total - base_per_t * n_temps

        selected = []
        for t_idx, t_val in enumerate(temps):
            quota_t = base_per_t + (1 if t_idx < rem_per_t else 0)
            cands = candidates_by_t[t_idx]
            q_pre = int(round(float(cfg.prebirth_quota_fraction) * quota_t))
            q_bulk = int(round(float(cfg.bulk_quota_fraction) * quota_t))
            q_onset = int(round(float(cfg.onset_quota_fraction) * quota_t))
            q_post = max(0, quota_t - q_pre - q_bulk - q_onset)
            target_quotas = {
                "prebirth_precursor": q_pre,
                "bulk_liquid": q_bulk,
                "birth_onset": q_onset,
                "early_postbirth": q_post,
            }
            picked_t: list[dict[str, Any]] = []
            leftover_t: list[dict[str, Any]] = []
            for bucket, quota in target_quotas.items():
                pool = cands[bucket]
                if len(pool) <= quota:
                    picked_t.extend(pool)
                else:
                    order = np.argsort([item["ncp_curr"][1] for item in pool])
                    pick_pos = np.linspace(0, len(pool) - 1, quota).round().astype(int)
                    picked_set = set(order[pick_pos].tolist())
                    for idx_item, item in enumerate(pool):
                        if idx_item in picked_set and len(picked_t) < quota_t:
                            picked_t.append(item)
                        else:
                            leftover_t.append(item)
            if len(picked_t) < quota_t and leftover_t:
                need = quota_t - len(picked_t)
                extra_idx = rng.choice(len(leftover_t), size=min(need, len(leftover_t)), replace=False)
                for ei in extra_idx:
                    picked_t.append(leftover_t[int(ei)])
            selected.extend(picked_t[:quota_t])
            print(
                f"[LJ3D Pure Melt] T*={t_val:.2f}: born_parents={born_by_t[t_idx]}/{parents_per_t}, "
                f"selected_natural={len(picked_t[:quota_t])}",
                flush=True,
            )

    # Step E: Natural Spontaneous Embryo Thermal-Jump Cohort (exposes BOTH cold-quench growth & hot-bath remelting!)
    if n_jump_target > 0 and embryo_donors:
        jump_temps = [float(t) for t in cfg.thermal_jump_temps] if cfg.thermal_jump_temps else list(temps)
        tr_donors = [d for d in embryo_donors if d["split"] == 0]
        te_donors = [d for d in embryo_donors if d["split"] == 1]
        n_jump_test = max(1, int(round(n_jump_target * cfg.test_fraction))) if te_donors else 0
        n_jump_train = n_jump_target - n_jump_test

        def _assign_donors(pool: list[dict[str, Any]], count: int) -> list[tuple[dict[str, Any], float]]:
            if not pool or count <= 0:
                return []
            large_pool = [d for d in pool if d["n_core"] >= 18.0] or pool
            assigned: list[tuple[dict[str, Any], float]] = []
            for j in range(count):
                t_j = jump_temps[j % len(jump_temps)]
                src_pool = large_pool if t_j >= 0.70 else pool
                donor = src_pool[int(rng.integers(0, len(src_pool)))]
                assigned.append((donor, t_j))
            return assigned

        jump_specs = _assign_donors(tr_donors, n_jump_train) + _assign_donors(te_donors, n_jump_test)
        jump_specs = [jump_specs[int(i)] for i in rng.permutation(len(jump_specs))]
        print(
            f"[LJ3D Thermal Jump] Preparing {len(jump_specs)} natural spontaneous embryo jumps across T*={jump_temps} "
            f"(strict parent-disjoint split, exact Delta_t={cfg.steps_per_macro*cfg.dt_md:.2f} history)...",
            flush=True,
        )

        jump_selected: list[dict[str, Any]] = []
        for j_st in range(0, len(jump_specs), batch_p):
            j_ed = min(j_st + batch_p, len(jump_specs))
            sub_specs = jump_specs[j_st:j_ed]
            b_j = len(sub_specs)
            pos_j = torch.as_tensor(np.stack([s[0]["pos"] for s in sub_specs], axis=0), device=dev, dtype=torch.float32)
            t_j_vec = torch.as_tensor([s[1] for s in sub_specs], device=dev, dtype=torch.float32)
            vel_j = torch.randn_like(pos_j) * torch.sqrt(t_j_vec.view(-1, 1, 1))
            vel_j = vel_j - vel_j.mean(dim=1, keepdim=True)

            # Brief velocity/phonon thermalization at t_jump before recording authentic H-frame causal history
            pos_j, vel_j, _, _, _, _ = _integrate_verlet_segment(
                pos_j, vel_j,
                box_len=box_len, steps=int(cfg.thermal_jump_equil_steps), dt=cfg.dt_md, t_star=t_j_vec,
                gamma=float(cfg.thermal_jump_equil_gamma), r_cut=cfg.r_cut, verlet_k=cfg.verlet_skin_k, rebuild_every=cfg.verlet_rebuild_every,
            )

            h_pos = np.empty((b_j, h_len, n_atoms, 3), dtype=np.float32)
            h_bar = np.empty((b_j, h_len, n_atoms, 3), dtype=np.float32)
            h_cage = np.empty((b_j, h_len, n_atoms, 1), dtype=np.float32)
            last_e = None
            last_ncp = None
            for hi in range(h_len):
                pos_j, vel_j, ae_j, rbar_j, cage_j, _ = _integrate_verlet_segment(
                    pos_j, vel_j,
                    box_len=box_len, steps=cfg.steps_per_macro, dt=cfg.dt_md, t_star=t_j_vec,
                    gamma=cfg.gamma_langevin, r_cut=cfg.r_cut, verlet_k=cfg.verlet_skin_k,
                    rebuild_every=cfg.verlet_rebuild_every, vib_window=cfg.vib_window_steps,
                )
                h_pos[:, hi] = pos_j.cpu().numpy()
                h_bar[:, hi] = rbar_j.cpu().numpy()
                h_cage[:, hi] = cage_j.cpu().numpy()
                if hi == h_len - 1:
                    last_e = ae_j.cpu().numpy()
                    op_j = compute_steinhardt_lechner_dellago(rbar_j, box_len, r_nb=r_nb)
                    last_ncp = largest_cluster_masses(
                        op_j["w_core"], op_j["w_pre"], op_j["nbr_idx"], op_j["dist"], r_nb=r_nb
                    ).cpu().numpy()

            assert last_e is not None and last_ncp is not None
            for bi, (donor, t_j) in enumerate(sub_specs):
                if t_j >= 0.68:
                    reg_tag = "thermal_jump_remelt"
                elif t_j <= 0.25:
                    reg_tag = "thermal_jump_glassy"
                else:
                    reg_tag = "thermal_jump_quench"
                jump_selected.append(
                    {
                        "obs_hist": h_pos[bi].copy(),
                        "obs_bar_hist": h_bar[bi].copy(),
                        "cage_var_hist": h_cage[bi].copy(),
                        "atom_e_curr": last_e[bi].copy(),
                        "ncp_curr": last_ncp[bi].copy(),
                        "source_id": int(donor["source_id"]),
                        "split": int(donor["split"]),
                        "t_star": float(t_j),
                        "regime": reg_tag,
                    }
                )
        selected.extend(jump_selected)

    # Shuffle selected anchors deterministically so GPU batches mix temperatures and regimes evenly
    perm_sel = rng.permutation(len(selected))
    selected = [selected[int(i)] for i in perm_sel[: cfg.n_anchors]]

    return {
        "selected": selected,
        "born_parent_count": born_parent_count,
        "born_by_t": {temps[i]: born_by_t[i] for i in range(n_temps)},
        "n_parents": n_parents,
        "parents_per_t": parents_per_t,
        "temps": temps,
    }


def generate_lj3d_swarm_dataset(
    cfg: LJ3DSwarmConfig | dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Generate 3D Lennard-Jones spontaneous liquid-origin nucleus-birth swarm dataset (single-T or multi-T)."""
    if isinstance(cfg, LJ3DSwarmConfig):
        c = cfg
    else:
        raw = dict(cfg or {})
        if raw.get("t_star_schedule") is not None:
            raw["t_star_schedule"] = tuple(float(x) for x in raw["t_star_schedule"])
        if raw.get("thermal_jump_temps") is not None:
            raw["thermal_jump_temps"] = tuple(float(x) for x in raw["thermal_jump_temps"])
        c = LJ3DSwarmConfig(**raw)
    dev = torch.device(c.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(c.seed))
    t_start = time.perf_counter()

    ref_pos, box_len = build_fcc_supercell(c.n_atoms, c.rho_star, dev)
    n_atoms = ref_pos.shape[0]
    r_nb = 1.40 * (0.955 / c.rho_star) ** (1.0 / 3.0)
    r_grid = max(2.6, 2.0 * (box_len / float(c.grid_size)))
    m_nodes = c.grid_size ** 3

    t_desc = f"schedule={list(c.t_star_schedule)}" if c.t_star_schedule else f"T*={c.t_star}"
    print(
        f"[LJ3D Spontaneous Birth] Running {c.n_parent_melts} pure-melt trajectories (ZERO seeds, N={n_atoms}, "
        f"rho*={c.rho_star}, {t_desc}, L_box={box_len:.3f})...",
        flush=True,
    )
    harvest = _harvest_spontaneous_pure_melt_windows(c, ref_pos, box_len, r_nb, dev)
    selected = harvest["selected"]
    n_anc = len(selected)

    obs_hist_np = np.stack([x["obs_hist"] for x in selected], axis=0).astype(np.float32)
    obs_bar_np = np.stack([x["obs_bar_hist"] for x in selected], axis=0).astype(np.float32)
    cage_np = np.stack([x["cage_var_hist"] for x in selected], axis=0).astype(np.float32)
    atom_e_curr_np = np.stack([x["atom_e_curr"] for x in selected], axis=0).astype(np.float32)
    ncp_curr_np = np.stack([x["ncp_curr"] for x in selected], axis=0).astype(np.float32)
    source_ids = np.array([x["source_id"] for x in selected], dtype=np.int64)
    split = np.array([x["split"] for x in selected], dtype=np.int64)
    temp_arr = np.array([x["t_star"] for x in selected], dtype=np.float32)
    regimes = np.array([x["regime"] for x in selected])

    pos_anchor_all = torch.as_tensor(obs_hist_np[:, -1], device=dev, dtype=torch.float32)

    # Present 8^3 physical grid fields + exact 4-direction JVP tangent compliance
    fields_curr_np = np.empty((n_anc, m_nodes, 8), dtype=np.float32)
    for st in range(0, n_anc, 64):
        ed = min(st + 64, n_anc)
        ae = torch.as_tensor(atom_e_curr_np[st:ed], device=dev)
        fields_curr_np[st:ed] = compute_grid_physical_fields(
            pos_anchor_all[st:ed], box_len, atom_energies=ae, grid_size=c.grid_size, r_grid=r_grid
        ).cpu().numpy()

    jvp_comp_np = np.empty((n_anc, n_atoms, c.jvp_directions), dtype=np.float32)
    jvp_dirs_np = np.empty((n_anc, c.jvp_directions, n_atoms, 3), dtype=np.float32)
    jvp_batch = max(1, 8192 // max(1, n_atoms))
    tau_jvp = c.jvp_steps * c.dt_md

    def short_det_force_flow(r_in: torch.Tensor) -> torch.Tensor:
        f_0, _ = lj_forces_and_energies(r_in, box_len, r_cut=c.r_cut)
        r_mid = r_in + 0.5 * (tau_jvp * tau_jvp) * f_0
        f_1, _ = lj_forces_and_energies(r_mid, box_len, r_cut=c.r_cut)
        return 0.5 * (f_0 + f_1)

    for st in range(0, n_anc, jvp_batch):
        ed = min(st + jvp_batch, n_anc)
        b_j = ed - st
        p_a = pos_anchor_all[st:ed]
        raw_d = torch.randn((b_j, c.jvp_directions, n_atoms * 3), device=dev)
        q_d, _ = torch.linalg.qr(raw_d.transpose(1, 2))
        t_dirs = q_d.transpose(1, 2).reshape(b_j, c.jvp_directions, n_atoms, 3)
        cols = []
        for p_i in range(c.jvp_directions):
            _, jvp_f = torch.autograd.functional.jvp(short_det_force_flow, p_a, t_dirs[:, p_i], create_graph=False)
            cols.append(torch.sqrt(jvp_f.pow(2).sum(dim=-1) + 1e-8))
        jvp_comp_np[st:ed] = torch.stack(cols, dim=-1).cpu().numpy()
        jvp_dirs_np[st:ed] = t_dirs.cpu().numpy()

    # Optional streaming Zarr store
    zarr_store = None
    fut_coord_dtype = np.float16 if c.future_coords_float16 else np.float32
    if c.stream_zarr_path:
        import zarr

        from .schema import zarr_create_array, zarr_open_write

        zpath = Path(c.stream_zarr_path)
        zarr_store = zarr_open_write(zpath)
        a_chunk = min(8, n_anc)
        zarr_create_array(zarr_store, "obs_hist", data=obs_hist_np, chunks=(a_chunk, c.history_len, n_atoms, 3))
        zarr_create_array(zarr_store, "obs_bar_hist", data=obs_bar_np, chunks=(a_chunk, c.history_len, n_atoms, 3))
        zarr_create_array(zarr_store, "cage_var_hist", data=cage_np, chunks=(a_chunk, c.history_len, n_atoms, 1))
        zarr_create_array(zarr_store, "jvp_compliance", data=jvp_comp_np, chunks=(a_chunk, n_atoms, c.jvp_directions))
        zarr_create_array(zarr_store, "jvp_tangent_dirs", data=jvp_dirs_np, chunks=(a_chunk, c.jvp_directions, n_atoms, 3))
        zarr_create_array(zarr_store, "fields_curr", data=fields_curr_np, chunks=(a_chunk, m_nodes, 8))
        zarr_create_array(zarr_store, "n_core_pre_curr", data=ncp_curr_np, chunks=(n_anc, 2))
        zarr_create_array(zarr_store, "fields_swarm_fut", shape=(n_anc, c.swarm_size, c.future_steps, m_nodes, 8), chunks=(a_chunk, c.swarm_size, c.future_steps, m_nodes, 8), dtype="f4")
        zarr_create_array(zarr_store, "n_core_pre_fut", shape=(n_anc, c.swarm_size, c.future_steps, 2), chunks=(a_chunk, c.swarm_size, c.future_steps, 2), dtype="f4")
        zarr_create_array(zarr_store, "p_committor", shape=(n_anc,), chunks=(n_anc,), dtype="f4")
        if c.save_full_future_coords:
            zarr_create_array(
                zarr_store,
                "obs_swarm_fut",
                shape=(n_anc, c.swarm_size, c.future_steps, n_atoms, 3),
                chunks=(min(4, n_anc), c.swarm_size, c.future_steps, n_atoms, 3),
                dtype="f2" if c.future_coords_float16 else "f4",
            )

    n_prebirth_total = int((ncp_curr_np[:, 0] <= c.onset_core_cutoff).sum())
    print(
        f"[LJ3D Spontaneous Birth] Harvested {n_anc} natural windows ({n_prebirth_total} strictly crystal-free n_core <= {c.onset_core_cutoff}!) "
        f"in {time.perf_counter()-t_start:.1f}s. Starting {n_anc} x {c.swarm_size} birth-committor shooting...",
        flush=True,
    )

    # Parallel Swarm Shooting for Spontaneous Birth Committor p_birth in [0, 1]
    anchors_per_batch = max(1, c.parallel_trajs // c.swarm_size)
    p_comm_np = np.empty((n_anc,), dtype=np.float32)
    dp_raw_np = np.empty((n_anc, n_atoms), dtype=np.float32)
    fields_fut_chunks: list[np.ndarray] = []
    ncp_fut_chunks: list[np.ndarray] = []
    obs_fut_chunks: list[np.ndarray] = []
    max_quant_err = 0.0

    birth_thresh = float(c.birth_core_threshold) if n_atoms >= 1000 else max(18.0, 0.08 * n_atoms)
    dp_macro_idx = min(4, c.future_steps)

    total_chunks = math.ceil(n_anc / anchors_per_batch)
    for chunk_idx, a_start in enumerate(range(0, n_anc, anchors_per_batch)):
        a_end = min(a_start + anchors_per_batch, n_anc)
        b_anc = a_end - a_start
        total_b = b_anc * c.swarm_size
        t_sw = torch.as_tensor(np.repeat(temp_arr[a_start:a_end], c.swarm_size), device=dev, dtype=torch.float32)

        p_sw = pos_anchor_all[a_start:a_end].unsqueeze(1).expand(-1, c.swarm_size, -1, -1).reshape(total_b, n_atoms, 3).clone()
        v_sw = torch.randn_like(p_sw) * torch.sqrt(t_sw.view(-1, 1, 1))
        v_sw = v_sw - v_sw.mean(dim=1, keepdim=True)

        unwrapped_sw = torch.zeros_like(p_sw)
        dp_msd = torch.zeros((b_anc, n_atoms), device=dev)
        max_core_seen = torch.zeros((b_anc, c.swarm_size), device=dev)
        absorbed_born = torch.zeros((b_anc, c.swarm_size), dtype=torch.bool, device=dev)

        c_fields_fut = np.empty((b_anc, c.swarm_size, c.future_steps, m_nodes, 8), dtype=np.float32)
        c_ncp_fut = np.empty((b_anc, c.swarm_size, c.future_steps, 2), dtype=np.float32)
        c_obs_fut = (
            np.empty((b_anc, c.swarm_size, c.future_steps, n_atoms, 3), dtype=fut_coord_dtype)
            if c.save_full_future_coords
            else None
        )

        # Stage A: First K_max = 12 macrosteps saved at exact Delta_t = 0.4 tau_LJ cadence
        for m_step in range(c.future_steps):
            p_sw, v_sw, e_sw, p_bar_sw, _, d_seg = _integrate_verlet_segment(
                p_sw, v_sw,
                box_len=box_len, steps=c.steps_per_macro, dt=c.dt_md, t_star=t_sw,
                gamma=c.gamma_langevin, r_cut=c.r_cut, verlet_k=c.verlet_skin_k,
                rebuild_every=c.verlet_rebuild_every, vib_window=c.vib_window_steps,
            )
            unwrapped_sw = unwrapped_sw + d_seg
            op_sw = compute_steinhardt_lechner_dellago(p_bar_sw, box_len, r_nb=r_nb)
            ncp_sw = largest_cluster_masses(
                op_sw["w_core"], op_sw["w_pre"], op_sw["nbr_idx"], op_sw["dist"], r_nb=r_nb
            ).view(b_anc, c.swarm_size, 2)

            max_core_seen = torch.maximum(max_core_seen, ncp_sw[..., 0])
            absorbed_born |= max_core_seen >= birth_thresh

            f_grid = compute_grid_physical_fields(
                p_sw, box_len, atom_energies=e_sw, grid_size=c.grid_size, r_grid=r_grid
            ).view(b_anc, c.swarm_size, m_nodes, 8)
            c_fields_fut[:, :, m_step] = f_grid.cpu().numpy()
            c_ncp_fut[:, :, m_step] = ncp_sw.cpu().numpy()

            if c_obs_fut is not None:
                p_np = p_sw.view(b_anc, c.swarm_size, n_atoms, 3).cpu().numpy()
                if c.future_coords_float16:
                    p_f16 = p_np.astype(np.float16)
                    q_err = float(np.max(np.abs(p_f16.astype(np.float32) - p_np)))
                    if q_err > max_quant_err:
                        max_quant_err = q_err
                    c_obs_fut[:, :, m_step] = p_f16
                else:
                    c_obs_fut[:, :, m_step] = p_np

            if m_step + 1 == dp_macro_idx:
                dp_msd = unwrapped_sw.view(b_anc, c.swarm_size, n_atoms, 3).pow(2).sum(dim=-1).mean(dim=1)

        # Stage B: Active-only continuation for remaining `committor_extra_macros` (skips branches already born!)
        born_flat = absorbed_born.reshape(-1)
        max_c_flat = max_core_seen.reshape(-1)
        extra_done = 0
        stride_macros = 4
        while extra_done < c.committor_extra_macros:
            active_idx = (~born_flat).nonzero().squeeze(-1)
            if active_idx.numel() == 0:
                break
            run_m = min(stride_macros, c.committor_extra_macros - extra_done)
            pa, va, _, pbar_a, _, _ = _integrate_verlet_segment(
                p_sw[active_idx], v_sw[active_idx],
                box_len=box_len, steps=run_m * c.steps_per_macro, dt=c.dt_md, t_star=t_sw[active_idx],
                gamma=c.gamma_langevin, r_cut=c.r_cut, verlet_k=c.verlet_skin_k,
                rebuild_every=c.verlet_rebuild_every, vib_window=c.vib_window_steps,
            )
            p_sw[active_idx], v_sw[active_idx] = pa, va
            op_a = compute_steinhardt_lechner_dellago(pbar_a, box_len, r_nb=r_nb)
            ncp_a = largest_cluster_masses(
                op_a["w_core"], op_a["w_pre"], op_a["nbr_idx"], op_a["dist"], r_nb=r_nb
            )
            max_c_flat[active_idx] = torch.maximum(max_c_flat[active_idx], ncp_a[:, 0])
            born_flat[active_idx] |= max_c_flat[active_idx] >= birth_thresh
            extra_done += run_m

        # Exact binary birth fraction across the 32 shooting branches: p_hat_B = N_born / M_sw in {0/32, ..., 32/32}!
        p_b = born_flat.view(b_anc, c.swarm_size).float().mean(dim=-1)
        p_comm_np[a_start:a_end] = p_b.cpu().numpy()
        dp_raw_np[a_start:a_end] = dp_msd.cpu().numpy()

        if zarr_store is not None:
            zarr_store["fields_swarm_fut"][a_start:a_end] = c_fields_fut
            zarr_store["n_core_pre_fut"][a_start:a_end] = c_ncp_fut
            if c_obs_fut is not None:
                zarr_store["obs_swarm_fut"][a_start:a_end] = c_obs_fut
        else:
            fields_fut_chunks.append(c_fields_fut)
            ncp_fut_chunks.append(c_ncp_fut)
            if c_obs_fut is not None:
                obs_fut_chunks.append(c_obs_fut)

        if (chunk_idx + 1) % max(1, total_chunks // 10) == 0 or a_end == n_anc:
            done_p = p_comm_np[:a_end]
            done_nc = ncp_curr_np[:a_end, 0]
            n_tr = int(((done_p >= 0.15) & (done_p <= 0.85)).sum())
            n_pre_tr = int(((done_nc <= c.onset_core_cutoff) & (done_p >= 0.15)).sum())
            elapsed = time.perf_counter() - t_start
            print(
                f"[LJ3D Spontaneous Birth] Chunk {chunk_idx + 1}/{total_chunks} ({a_end}/{n_anc} anchors) | "
                f"transition [0.15,0.85]: {n_tr} | pre-birth (n_core<=5 & p_B>=0.15): {n_pre_tr} | elapsed: {elapsed:.1f}s",
                flush=True,
            )

    # Normalize DP_i by bulk liquid MSD and pool to grid cells
    liq_sel = (ncp_curr_np[:, 0] < 2.0) & (p_comm_np < 0.15)
    msd_liq = float(np.mean(dp_raw_np[liq_sel])) if np.any(liq_sel) else float(np.mean(dp_raw_np))
    msd_liq = max(msd_liq, 1e-6)
    dp_atom_np = (dp_raw_np / msd_liq).astype(np.float32)

    dp_grid_np = np.empty((n_anc, m_nodes), dtype=np.float32)
    grid_pos_1 = make_periodic_grid_centers(c.grid_size, box_len, dev, torch.float32).unsqueeze(0)
    for st in range(0, n_anc, 64):
        ed = min(st + 64, n_anc)
        gp = grid_pos_1.expand(ed - st, -1, -1)
        g_idx, _, g_dist = _knn_periodic(gp, pos_anchor_all[st:ed], box_len, 48, r_grid, exclude_self=False)
        w_im = cosine_cutoff(g_dist, r_grid)
        dpa = torch.as_tensor(dp_atom_np[st:ed], device=dev)
        dp_g = torch.gather(dpa.unsqueeze(1).expand(-1, m_nodes, -1), 2, g_idx)
        dp_grid_np[st:ed] = ((w_im * dp_g).sum(dim=-1) / w_im.sum(dim=-1).clamp_min(1e-6)).cpu().numpy()

    box_arr = np.full(n_anc, box_len, dtype=np.float32)
    n_trans_total = int(((p_comm_np >= 0.15) & (p_comm_np <= 0.85)).sum())
    n_prebirth_active = int(((ncp_curr_np[:, 0] <= c.onset_core_cutoff) & (p_comm_np >= 0.15)).sum())

    unique_temps = sorted(set(round(float(t), 4) for t in temp_arr.tolist()))
    temp_breakdown: dict[str, dict[str, Any]] = {}
    for tv in unique_temps:
        mt = np.abs(temp_arr - tv) < 1e-3
        temp_breakdown[f"{tv:.2f}"] = {
            "n_anchors": int(mt.sum()),
            "n_train": int((mt & (split == 0)).sum()),
            "n_test": int((mt & (split != 0)).sum()),
            "mean_p_comm": round(float(p_comm_np[mt].mean()), 4),
            "mean_ncore_curr": round(float(ncp_curr_np[mt, 0].mean()), 2),
            "mean_cage_var": round(float(cage_np[mt, -1].mean()), 5),
        }

    metadata = {
        "domain": "lj3d",
        "protocol": (
            "unbiased_uniform_random_multitemp"
            if c.uniform_random_windows
            else (
                "spontaneous_pure_melt_multitemp_birth_and_remelt"
                if len(unique_temps) > 1
                else "spontaneous_pure_melt_birth_backtracking"
            )
        ),
        "seeded": False,
        "potential": "lennard_jones_shifted_rcut_2.5",
        "n_atoms": int(n_atoms),
        "box_length": box_len,
        "rho_star": c.rho_star,
        "t_star_audit": unique_temps if len(unique_temps) > 1 else c.t_star,
        "t_star_breakdown_audit": temp_breakdown,
        "born_parents_by_t_audit": {f"{k:.2f}": int(v) for k, v in harvest["born_by_t"].items()},
        "r_cut": c.r_cut,
        "r_nb": r_nb,
        "grid_size": c.grid_size,
        "r_grid": r_grid,
        "num_fields": 8,
        "dt_md": c.dt_md,
        "dt_macro": c.dt_md * c.steps_per_macro,
        "n_anchors": n_anc,
        "n_parent_melts": harvest["n_parents"],
        "n_spontaneous_born_parents": harvest["born_parent_count"],
        "swarm_size": c.swarm_size,
        "future_steps": c.future_steps,
        "birth_horizon_macros": c.future_steps + c.committor_extra_macros,
        "birth_core_threshold": birth_thresh,
        "n_transition_anchors_015_085": n_trans_total,
        "n_prebirth_liquid_anchors_ncore_le_5": n_prebirth_total,
        "n_prebirth_high_committor_ncore_le_5_p_ge_015": n_prebirth_active,
        "regime_counts": {k: int((regimes == k).sum()) for k in np.unique(regimes)},
        "future_coords_dtype": "float16" if c.future_coords_float16 else "float32",
        "future_coords_max_quantization_error_sigma": max_quant_err,
        "config": asdict(c),
    }

    if zarr_store is not None:
        from .schema import zarr_create_array

        zarr_store["p_committor"][:] = p_comm_np
        zarr_create_array(zarr_store, "dp_target", data=dp_grid_np, chunks=(n_anc, m_nodes))
        zarr_create_array(zarr_store, "dp_atom", data=dp_atom_np, chunks=(min(64, n_anc), n_atoms))
        zarr_create_array(zarr_store, "box_length", data=box_arr, chunks=(n_anc,))
        zarr_create_array(zarr_store, "split", data=split, chunks=(n_anc,))
        zarr_create_array(zarr_store, "source_id", data=source_ids, chunks=(n_anc,))
        zarr_create_array(zarr_store, "temperature_audit", data=temp_arr, chunks=(n_anc,))
        zarr_create_array(zarr_store, "anchor_regime", data=regimes.astype("U32"), chunks=(n_anc,))
        zarr_store.attrs["metadata"] = metadata
        arrays = {
            "obs_hist": obs_hist_np,
            "obs_bar_hist": obs_bar_np,
            "cage_var_hist": cage_np,
            "jvp_compliance": jvp_comp_np,
            "fields_curr": fields_curr_np,
            "box_length": box_arr,
            "p_committor": p_comm_np,
            "dp_target": dp_grid_np,
            "dp_atom": dp_atom_np,
            "n_core_pre_curr": ncp_curr_np,
            "split": split,
            "source_id": source_ids,
            "temperature_audit": temp_arr,
            "anchor_regime": regimes.astype("U32"),
        }
        return arrays, metadata

    arrays = {
        "obs_hist": obs_hist_np,
        "obs_bar_hist": obs_bar_np,
        "cage_var_hist": cage_np,
        "jvp_compliance": jvp_comp_np,
        "jvp_tangent_dirs": jvp_dirs_np,
        "fields_curr": fields_curr_np,
        "fields_swarm_fut": np.concatenate(fields_fut_chunks, axis=0),
        "box_length": box_arr,
        "p_committor": p_comm_np,
        "dp_target": dp_grid_np,
        "dp_atom": dp_atom_np,
        "n_core_pre_curr": ncp_curr_np,
        "n_core_pre_fut": np.concatenate(ncp_fut_chunks, axis=0),
        "split": split,
        "source_id": source_ids,
        "temperature_audit": temp_arr,
        "anchor_regime": regimes.astype("U32"),
    }
    if obs_fut_chunks:
        arrays["obs_swarm_fut"] = np.concatenate(obs_fut_chunks, axis=0)
    return arrays, metadata
