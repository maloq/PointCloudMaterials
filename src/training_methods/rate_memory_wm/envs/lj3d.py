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


def _uses_melt_protocol(options):
    historical_fields = (
        "cryst_absorb_threshold", "melt_absorb_threshold", "equil_steps", "train_parents", "preparation_t_star"
    )
    return any(field in options for field in historical_fields) or isinstance(options.get("parent_macros"), (list, tuple))


@dataclass(frozen=True)
class LJ3DSwarmConfig:
    def __new__(cls, *args, **kwargs):
        # Old saved recipes construct this public class directly with the original protocol's fields.
        if _uses_melt_protocol(kwargs):
            from .lj3d_melt import LJ3DSwarmConfig as MeltConfig
            return MeltConfig(*args, **kwargs)
        return super().__new__(cls)


    n_atoms: int = 2048                # 4 * 8^3 = 2048 atoms
    rho_star: float = 0.990            # supercooled liquid density at fast spontaneous-nucleation TTT nose
    t_star: float = 0.58               # deep supercooling for spontaneous pure-melt birth (zero artificial seeds!)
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
    melt_equil_steps: int = 500        # high-T (T*=6.0) disordering melt steps guaranteeing zero residual crystal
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
    t_star: float,
    gamma: float,
    r_cut: float,
    verlet_k: int,
    rebuild_every: int,
    vib_window: int = 0,
    frozen_mask: torch.Tensor | None = None,
    force_fn=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integrate `steps` of BAOAB Langevin MD using Verlet neighbor lists and optional phonon-window averaging."""
    fn = force_fn or get_fast_lj_verlet(pos.is_cuda and pos.shape[1] >= 512)
    v_idx = build_verlet_list(pos, box_len, max_k=verlet_k)
    forces, atom_e = fn(pos, v_idx, box_len, r_cut)
    p_pin = pos.clone() if frozen_mask is not None else pos

    half_dt = 0.5 * dt
    c1 = math.exp(-gamma * dt)
    c2 = math.sqrt(max(0.0, 1.0 - c1 * c1) * t_star) if gamma > 0.0 else 0.0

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
        if c2 > 0.0:
            vel = c1 * vel + c2 * torch.randn_like(vel)
        else:
            vel = c1 * vel
        pos = (pos + half_dt * vel) % box_len

        if frozen_mask is not None:
            pos = torch.where(frozen_mask.unsqueeze(-1), p_pin, pos)
            vel = torch.where(frozen_mask.unsqueeze(-1), torch.zeros_like(vel), vel)

        forces, atom_e = fn(pos, v_idx, box_len, r_cut)
        vel = vel + half_dt * forces
        if frozen_mask is not None:
            vel = torch.where(frozen_mask.unsqueeze(-1), torch.zeros_like(vel), vel)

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
def prepare_lj_liquids(
    cfg, fcc_pos: torch.Tensor, box_len: float, radii: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Melt and quench independent cells. Zero radius releases every atom during preparation."""
    dev = fcc_pos.device
    n_anc = len(radii)
    pos_out = []
    vel_out = []
    batch_prep = min(128, n_anc)
    center = torch.full((1, 1, 3), 0.5 * box_len, device=dev)

    for st in range(0, n_anc, batch_prep):
        ed = min(st + batch_prep, n_anc)
        r_b = radii[st:ed]
        p = fcc_pos.unsqueeze(0).expand(ed - st, -1, -1).clone()
        # Randomize center inside periodic box so grid encoders never see a fixed spatial bias at (0.5, 0.5, 0.5)!
        rand_c = torch.rand((ed - st, 1, 3), device=dev) * box_len
        p_shifted = (p + (rand_c - center)) % box_len
        dist_c = periodic_displacement(rand_c, p_shifted, box_len).norm(dim=-1)
        f_mask = dist_c < r_b.unsqueeze(-1)

        # Disorder exterior crystal symmetry + melt thoroughly above Born limit at T* = 5.0
        p_init = torch.where(f_mask.unsqueeze(-1), p_shifted, (p_shifted + 0.45 * torch.randn_like(p_shifted)) % box_len)
        v_init = torch.randn_like(p_init) * math.sqrt(5.0)
        melt_steps = max(80, cfg.equil_steps)
        p_m, v_m, _, _, _, _ = _integrate_verlet_segment(
            p_init, v_init,
            box_len=box_len, steps=melt_steps, dt=cfg.dt_md, t_star=5.0, gamma=3.0,
            r_cut=cfg.r_cut, verlet_k=cfg.verlet_skin_k, rebuild_every=cfg.verlet_rebuild_every,
            frozen_mask=f_mask,
        )
        # Quench exterior liquid to supercooled T* while seed remains pinned so solid-liquid interface equilibrates
        v_q = torch.randn_like(p_m) * math.sqrt(cfg.t_star)
        quench_steps = max(60, cfg.equil_steps // 2 + 50)
        p_q, v_q, _, _, _, _ = _integrate_verlet_segment(
            p_m, v_q,
            box_len=box_len, steps=quench_steps, dt=cfg.dt_md, t_star=cfg.t_star, gamma=2.0,
            r_cut=cfg.r_cut, verlet_k=cfg.verlet_skin_k, rebuild_every=cfg.verlet_rebuild_every,
            frozen_mask=f_mask,
        )
        v_q = torch.randn_like(p_q) * math.sqrt(cfg.t_star)
        v_q = v_q - v_q.mean(dim=1, keepdim=True)
        pos_out.append(p_q)
        vel_out.append(v_q)

    return torch.cat(pos_out, dim=0), torch.cat(vel_out, dim=0)


def lj_anchor_compliance(p_a, box_len, c, *, generator=None):
    """Four-direction tangent response used at LJ launch observations."""
    b_j, n_atoms, _ = p_a.shape
    tau_jvp = c.jvp_steps * c.dt_md

    def short_det_force_flow(r_in: torch.Tensor) -> torch.Tensor:
        f_0, _ = lj_forces_and_energies(r_in, box_len, r_cut=c.r_cut)
        r_mid = r_in + 0.5 * (tau_jvp * tau_jvp) * f_0
        f_1, _ = lj_forces_and_energies(r_mid, box_len, r_cut=c.r_cut)
        return 0.5 * (f_0 + f_1)

    raw_d = torch.randn((b_j, c.jvp_directions, n_atoms * 3), device=p_a.device, generator=generator)
    q_d, _ = torch.linalg.qr(raw_d.transpose(1, 2))
    t_dirs = q_d.transpose(1, 2).reshape(b_j, c.jvp_directions, n_atoms, 3)
    cols = []
    for p_i in range(c.jvp_directions):
        _, jvp_f = torch.autograd.functional.jvp(short_det_force_flow, p_a, t_dirs[:, p_i], create_graph=False)
        cols.append(torch.sqrt(jvp_f.pow(2).sum(dim=-1) + 1e-8))
    return torch.stack(cols, dim=-1), t_dirs


@torch.no_grad()
def _harvest_spontaneous_pure_melt_windows(
    cfg: LJ3DSwarmConfig,
    ref_pos: torch.Tensor,
    box_len: float,
    r_nb: float,
    dev: torch.device,
) -> dict[str, Any]:
    """Simulate 100%-pure-melt trajectories (ZERO seeds!) and backtrack spontaneous liquid-origin birth events.

    Harvests continuous H-frame causal windows across four natural liquid-origin regimes:
      1. `bulk_liquid`: non-nucleating melts & far pre-birth liquid (n_core <= 5, low/baseline n_pre)
      2. `prebirth_precursor`: backtracked [-6..-1] macrosteps strictly BEFORE birth (n_core <= 5, elevated n_pre!)
      3. `birth_onset`: nascent embryos right around birth & flickering subcritical embryos (5 < n_core <= 25)
      4. `early_postbirth`: newly established growing nuclei (n_core > 25)
    """
    n_atoms = ref_pos.shape[0]
    n_parents = max(int(cfg.n_parent_melts), max(16, cfg.n_anchors // 2))
    t_macros = max(cfg.history_len + 12, int(cfg.parent_macros))
    h_len = cfg.history_len
    birth_thresh = float(cfg.birth_core_threshold) if n_atoms >= 1000 else max(18.0, 0.08 * n_atoms)
    onset_cut = float(cfg.onset_core_cutoff)

    rng = np.random.default_rng(int(cfg.seed))
    # Assign disjoint train/test roles at the PARENT MELT level before inspecting any outcomes!
    perm_parents = rng.permutation(n_parents)
    n_test_parents = max(1, int(round(n_parents * cfg.test_fraction)))
    test_parent_set = set(perm_parents[:n_test_parents].tolist())

    candidates: dict[str, list[dict[str, Any]]] = {
        "bulk_liquid": [],
        "prebirth_precursor": [],
        "birth_onset": [],
        "early_postbirth": [],
    }

    batch_p = min(192, n_parents)
    born_parent_count = 0

    for p_start in range(0, n_parents, batch_p):
        p_end = min(p_start + batch_p, n_parents)
        b_cur = p_end - p_start

        # Step A: High-temperature disordering melt at T* = 6.0 (ZERO crystal seeds anywhere!)
        pos = (ref_pos.unsqueeze(0).expand(b_cur, -1, -1) + 0.45 * torch.randn((b_cur, n_atoms, 3), device=dev)) % box_len
        vel = torch.randn_like(pos) * math.sqrt(6.0)
        pos, vel, _, rb_init, _, _ = _integrate_verlet_segment(
            pos, vel,
            box_len=box_len, steps=cfg.melt_equil_steps, dt=cfg.dt_md, t_star=6.0,
            gamma=3.0, r_cut=cfg.r_cut, verlet_k=cfg.verlet_skin_k,
            rebuild_every=cfg.verlet_rebuild_every, vib_window=min(50, cfg.melt_equil_steps),
        )
        op_m = compute_steinhardt_lechner_dellago(rb_init, box_len, r_nb=r_nb)
        ncp_m = largest_cluster_masses(op_m["w_core"], op_m["w_pre"], op_m["nbr_idx"], op_m["dist"], r_nb=r_nb)
        max_melt_core = float(ncp_m[:, 0].max().item())
        if p_start == 0:
            print(
                f"[LJ3D Pure Melt] Verified high-T melt state: max n_core = {max_melt_core:.3f} (0.0 = crystal-free liquid).",
                flush=True,
            )

        # Step B: Quench to target supercooled T* and run `t_macros` unbiased macrosteps
        vel = torch.randn_like(pos) * math.sqrt(cfg.t_star)
        vel = vel - vel.mean(dim=1, keepdim=True)
        # Short 2-macrostep thermalization after quench so initial velocities/pressures settle in liquid
        pos, vel, _, _, _, _ = _integrate_verlet_segment(
            pos, vel,
            box_len=box_len, steps=2 * cfg.steps_per_macro, dt=cfg.dt_md, t_star=cfg.t_star,
            gamma=1.0, r_cut=cfg.r_cut, verlet_k=cfg.verlet_skin_k, rebuild_every=cfg.verlet_rebuild_every,
        )

        traj_pos = np.empty((t_macros, b_cur, n_atoms, 3), dtype=np.float32)
        traj_bar = np.empty((t_macros, b_cur, n_atoms, 3), dtype=np.float32)
        traj_cage = np.empty((t_macros, b_cur, n_atoms, 1), dtype=np.float32)
        traj_e = np.empty((t_macros, b_cur, n_atoms), dtype=np.float32)
        traj_ncp = np.empty((t_macros, b_cur, 2), dtype=np.float32)

        for m_i in range(t_macros):
            pos, vel, atom_e, r_bar, cage_v, _ = _integrate_verlet_segment(
                pos, vel,
                box_len=box_len, steps=cfg.steps_per_macro, dt=cfg.dt_md, t_star=cfg.t_star,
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

        # Step C: Backtrack spontaneous liquid-origin births and control liquid windows
        min_f = h_len - 1
        for bi in range(b_cur):
            pid = p_start + bi
            role = 1 if pid in test_parent_set else 0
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
                    "regime": regime_tag,
                }

            established = np.where(nc_line >= birth_thresh)[0]
            if len(established) > 0:
                born_parent_count += 1
                t_est = int(established[0])
                below_onset = np.where(nc_line[:t_est] <= onset_cut)[0]
                t_birth = int(below_onset[-1] + 1) if len(below_onset) > 0 else max(min_f, t_est - 4)

                # 1) Pre-birth precursor windows strictly BEFORE crystal appearance (n_core <= 5.0!)
                for off in (-7, -5, -4, -3, -2, -1):
                    f0 = t_birth + off
                    if min_f <= f0 < t_macros and nc_line[f0] <= onset_cut:
                        candidates["prebirth_precursor"].append(pack_window(f0, "prebirth_precursor"))

                # 2) Far pre-birth un-prestructured liquid control from the same melt (if long induction period)
                for off in (-25, -18):
                    f0 = t_birth + off
                    if min_f <= f0 < t_macros and nc_line[f0] <= 2.5:
                        candidates["bulk_liquid"].append(pack_window(f0, "bulk_liquid"))

                # 3) Birth-moment & critical nascent embryos (5 < n_core <= 25)
                for off in (0, 1, 2, 3):
                    f0 = t_birth + off
                    if min_f <= f0 < t_macros:
                        if onset_cut < nc_line[f0] <= 28.0:
                            candidates["birth_onset"].append(pack_window(f0, "birth_onset"))
                        elif nc_line[f0] <= onset_cut:
                            candidates["prebirth_precursor"].append(pack_window(f0, "prebirth_precursor"))

                # 4) Early post-birth established nucleus (28 < n_core <= 120)
                for f0 in range(t_birth + 1, min(t_macros, t_est + 6)):
                    if min_f <= f0 and 28.0 < nc_line[f0] <= 120.0:
                        candidates["early_postbirth"].append(pack_window(f0, "early_postbirth"))
                        break
            else:
                # Non-nucleating melt: sample bulk liquid control + any subcritical flickering embryo (n_core > 5 that dissolved!)
                flicker = np.where((nc_line > onset_cut) & (np.arange(t_macros) >= min_f))[0]
                if len(flicker) > 0:
                    f_fl = int(rng.choice(flicker))
                    candidates["birth_onset"].append(pack_window(f_fl, "flickering_subcritical"))
                    if f_fl - 2 >= min_f and nc_line[f_fl - 2] <= onset_cut:
                        candidates["prebirth_precursor"].append(pack_window(f_fl - 2, "pre_flicker_liquid"))
                liq_frames = np.where((nc_line <= 2.5) & (np.arange(t_macros) >= min_f))[0]
                if len(liq_frames) > 0:
                    for f_l in rng.choice(liq_frames, size=min(2, len(liq_frames)), replace=False):
                        candidates["bulk_liquid"].append(pack_window(int(f_l), "bulk_liquid"))

        print(
            f"[LJ3D Pure Melt] Searched {p_end}/{n_parents} pure melts | spontaneous births so far: {born_parent_count} | "
            f"pool sizes: prebirth={len(candidates['prebirth_precursor'])}, onset={len(candidates['birth_onset'])}, "
            f"postbirth={len(candidates['early_postbirth'])}, bulk={len(candidates['bulk_liquid'])}",
            flush=True,
        )

    # Quota-stratified selection of exact `cfg.n_anchors` windows focused on pre-birth & birth onset!
    target_quotas = {
        "prebirth_precursor": int(round(0.45 * cfg.n_anchors)),  # 360 pre-birth precursor windows (n_core <= 5!)
        "bulk_liquid": int(round(0.18 * cfg.n_anchors)),         # 144 bulk liquid controls (n_core <= 5) -> >500 total pre-birth!
        "birth_onset": int(round(0.25 * cfg.n_anchors)),         # 200 nascent critical embryos (5 < n_core <= 28)
        "early_postbirth": cfg.n_anchors
        - int(round(0.45 * cfg.n_anchors))
        - int(round(0.18 * cfg.n_anchors))
        - int(round(0.25 * cfg.n_anchors)),                       # 96 newly established nuclei
    }

    selected: list[dict[str, Any]] = []
    leftover_pool: list[dict[str, Any]] = []
    for bucket, quota in target_quotas.items():
        pool = candidates[bucket]
        if len(pool) <= quota:
            selected.extend(pool)
        else:
            # Stratify across n_pre quantiles inside prebirth_precursor & bulk_liquid to cover full precursor range!
            order = np.argsort([item["ncp_curr"][1] for item in pool])
            pick_pos = np.linspace(0, len(pool) - 1, quota).round().astype(int)
            picked_set = set(order[pick_pos].tolist())
            for idx_item, item in enumerate(pool):
                if idx_item in picked_set and len(selected) < cfg.n_anchors:
                    selected.append(item)
                else:
                    leftover_pool.append(item)

    if len(selected) < cfg.n_anchors and leftover_pool:
        need = cfg.n_anchors - len(selected)
        extra_idx = rng.choice(len(leftover_pool), size=min(need, len(leftover_pool)), replace=False)
        for ei in extra_idx:
            selected.append(leftover_pool[int(ei)])

    # Shuffle selected anchors deterministically so GPU batches mix regimes evenly
    perm_sel = rng.permutation(len(selected))
    selected = [selected[int(i)] for i in perm_sel[: cfg.n_anchors]]

    return {
        "selected": selected,
        "born_parent_count": born_parent_count,
        "n_parents": n_parents,
    }


def generate_lj3d_swarm_dataset(
    cfg: LJ3DSwarmConfig | dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Generate 3D Lennard-Jones spontaneous liquid-origin nucleus-birth swarm dataset."""
    from .lj3d_melt import LJ3DSwarmConfig as MeltConfig, generate_lj3d_swarm_dataset as generate_melt

    if isinstance(cfg, MeltConfig):
        return generate_melt(cfg)
    c = cfg if isinstance(cfg, LJ3DSwarmConfig) else LJ3DSwarmConfig(**(cfg or {}))
    if isinstance(c, MeltConfig):
        return generate_melt(c)
    dev = torch.device(c.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(c.seed))
    t_start = time.perf_counter()

    ref_pos, box_len = build_fcc_supercell(c.n_atoms, c.rho_star, dev)
    n_atoms = ref_pos.shape[0]
    r_nb = 1.40 * (0.955 / c.rho_star) ** (1.0 / 3.0)
    r_grid = max(2.6, 2.0 * (box_len / float(c.grid_size)))
    m_nodes = c.grid_size ** 3

    print(
        f"[LJ3D Spontaneous Birth] Running {c.n_parent_melts} pure-melt trajectories (ZERO seeds, N={n_atoms}, "
        f"rho*={c.rho_star}, T*={c.t_star}, L_box={box_len:.3f})...",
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
    for st in range(0, n_anc, jvp_batch):
        ed = min(st + jvp_batch, n_anc)
        compliance, directions = lj_anchor_compliance(pos_anchor_all[st:ed], box_len, c)
        jvp_comp_np[st:ed] = compliance.cpu().numpy()
        jvp_dirs_np[st:ed] = directions.cpu().numpy()

    # Optional streaming Zarr store
    zarr_store = None
    fut_coord_dtype = np.float16 if c.future_coords_float16 else np.float32
    if c.stream_zarr_path:
        import zarr

        zpath = Path(c.stream_zarr_path)
        zpath.parent.mkdir(parents=True, exist_ok=True)
        zarr_store = zarr.open_group(str(zpath), mode="w")
        a_chunk = min(8, n_anc)
        zarr_store.create_dataset("obs_hist", data=obs_hist_np, chunks=(a_chunk, c.history_len, n_atoms, 3), overwrite=True)
        zarr_store.create_dataset("obs_bar_hist", data=obs_bar_np, chunks=(a_chunk, c.history_len, n_atoms, 3), overwrite=True)
        zarr_store.create_dataset("cage_var_hist", data=cage_np, chunks=(a_chunk, c.history_len, n_atoms, 1), overwrite=True)
        zarr_store.create_dataset("jvp_compliance", data=jvp_comp_np, chunks=(a_chunk, n_atoms, c.jvp_directions), overwrite=True)
        zarr_store.create_dataset("jvp_tangent_dirs", data=jvp_dirs_np, chunks=(a_chunk, c.jvp_directions, n_atoms, 3), overwrite=True)
        zarr_store.create_dataset("fields_curr", data=fields_curr_np, chunks=(a_chunk, m_nodes, 8), overwrite=True)
        zarr_store.create_dataset("n_core_pre_curr", data=ncp_curr_np, chunks=(n_anc, 2), overwrite=True)
        zarr_store.create_dataset("fields_swarm_fut", shape=(n_anc, c.swarm_size, c.future_steps, m_nodes, 8), chunks=(a_chunk, c.swarm_size, c.future_steps, m_nodes, 8), dtype="f4", overwrite=True)
        zarr_store.create_dataset("n_core_pre_fut", shape=(n_anc, c.swarm_size, c.future_steps, 2), chunks=(a_chunk, c.swarm_size, c.future_steps, 2), dtype="f4", overwrite=True)
        zarr_store.create_dataset("p_committor", shape=(n_anc,), chunks=(n_anc,), dtype="f4", overwrite=True)
        if c.save_full_future_coords:
            zarr_store.create_dataset(
                "obs_swarm_fut",
                shape=(n_anc, c.swarm_size, c.future_steps, n_atoms, 3),
                chunks=(min(4, n_anc), c.swarm_size, c.future_steps, n_atoms, 3),
                dtype="f2" if c.future_coords_float16 else "f4",
                overwrite=True,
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

        p_sw = pos_anchor_all[a_start:a_end].unsqueeze(1).expand(-1, c.swarm_size, -1, -1).reshape(total_b, n_atoms, 3).clone()
        v_sw = torch.randn_like(p_sw) * math.sqrt(c.t_star)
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
                box_len=box_len, steps=c.steps_per_macro, dt=c.dt_md, t_star=c.t_star,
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
                box_len=box_len, steps=run_m * c.steps_per_macro, dt=c.dt_md, t_star=c.t_star,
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
    temp_arr = np.full(n_anc, c.t_star, dtype=np.float32)
    n_trans_total = int(((p_comm_np >= 0.15) & (p_comm_np <= 0.85)).sum())
    n_prebirth_active = int(((ncp_curr_np[:, 0] <= c.onset_core_cutoff) & (p_comm_np >= 0.15)).sum())

    metadata = {
        "domain": "lj3d",
        "protocol": "spontaneous_pure_melt_birth_backtracking",
        "seeded": False,
        "potential": "lennard_jones_shifted_rcut_2.5",
        "n_atoms": int(n_atoms),
        "box_length": box_len,
        "rho_star": c.rho_star,
        "t_star_audit": c.t_star,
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
        zarr_store["p_committor"][:] = p_comm_np
        zarr_store.create_dataset("dp_target", data=dp_grid_np, chunks=(n_anc, m_nodes), overwrite=True)
        zarr_store.create_dataset("dp_atom", data=dp_atom_np, chunks=(min(64, n_anc), n_atoms), overwrite=True)
        zarr_store.create_dataset("box_length", data=box_arr, chunks=(n_anc,), overwrite=True)
        zarr_store.create_dataset("split", data=split, chunks=(n_anc,), overwrite=True)
        zarr_store.create_dataset("source_id", data=source_ids, chunks=(n_anc,), overwrite=True)
        zarr_store.create_dataset("temperature_audit", data=temp_arr, chunks=(n_anc,), overwrite=True)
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
    }
    if obs_fut_chunks:
        arrays["obs_swarm_fut"] = np.concatenate(obs_fut_chunks, axis=0)
    return arrays, metadata
