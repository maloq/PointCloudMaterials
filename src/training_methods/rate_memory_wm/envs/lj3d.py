"""Phase 1 3D Shifted Lennard-Jones Swarm Dataset Generator (Verlet-list torch.compile MD + exact JVP + Zarr streaming)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from pathlib import Path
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
    n_atoms: int = 2048                # 4 * 8^3 = 2048 FCC supercell
    rho_star: float = 0.982            # NVT lever-rule density keeping liquid at P* ~ 5.68 (rho_liq ~ 0.955) past n_core=200
    t_star: float = 0.78               # supercooled working point (in 0.78-0.83 window) placing critical n_core* ~ 55
    r_cut: float = 2.50
    dt_md: float = 0.004
    gamma_langevin: float = 0.50       # weak thermostat damping preserving natural inertial/collective dynamics
    n_anchors: int = 800
    swarm_size: int = 32
    history_len: int = 5
    future_steps: int = 12             # K_max = 12 macrosteps (4.8 tau_LJ)
    steps_per_macro: int = 100         # Delta_t = 0.40 tau_LJ (100 MD steps)
    vib_window_steps: int = 50         # tau_vib = 0.20 tau_LJ (50 MD steps)
    committor_extra_macros: int = 38   # up to 50 total macrosteps (20 tau_LJ) with active-only absorption compaction!
    cryst_absorb_threshold: float = 200.0
    melt_absorb_threshold: float = 3.0
    jvp_steps: int = 25                # 0.10 tau_LJ short tangent compliance window
    jvp_directions: int = 4
    grid_size: int = 8                 # 8 x 8 x 8 periodic Eulerian grid (M = 512 nodes)
    equil_steps: int = 400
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
    """Build a cubic FCC lattice matched to target density rho_star (4 * m^3 atoms: 256, 500, 864, 1372, 2048)."""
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
def _prepare_stratified_lj_anchors(
    cfg: LJ3DSwarmConfig,
    fcc_pos: torch.Tensor,
    box_len: float,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Prepare stratified supercooled melt, prestructured-liquid, critical-barrier, and growth initial states.

    For N=2048 (800 anchors):
      - 250 anchors in pure / prestructured liquid (100 pure melt r=0 + 150 dissolving embryos r in [1.6, 2.75] sigma -> n_core < 5, n_pre in [0, 60])
      - 350 anchors across the flickering & critical barrier tube (r in [2.95, 3.85] sigma -> n_core in [5, 90], dense p_B in [0.15, 0.85])
      - 200 anchors on the post-critical growth branch (r in [3.85, 4.45] sigma -> n_core in [90, 250])
    """
    n_anc = cfg.n_anchors
    scale_box = box_len / 12.78  # scale seed radii proportionally if smaller test cell (e.g. N=256/512) is used

    n_pure = int(round(0.125 * n_anc))       # 100 for 800
    n_pre_liq = int(round(0.1875 * n_anc))   # 150 for 800 (total 250 liquid/prestructured)
    n_barrier = int(round(0.4375 * n_anc))   # 350 for 800
    n_growth = max(0, n_anc - n_pure - n_pre_liq - n_barrier)  # 200 for 800

    radii = torch.cat(
        [
            torch.zeros(n_pure, device=dev),
            torch.linspace(1.65 * scale_box, 2.75 * scale_box, max(1, n_pre_liq), device=dev)[:n_pre_liq],
            torch.linspace(2.95 * scale_box, 3.88 * scale_box, max(1, n_barrier), device=dev)[:n_barrier],
            torch.linspace(3.90 * scale_box, 4.48 * scale_box, max(1, n_growth), device=dev)[:n_growth],
        ],
        dim=0,
    )
    regimes = np.array(
        ["liquid"] * n_pure + ["prestructured_liquid"] * n_pre_liq + ["barrier"] * n_barrier + ["growth"] * n_growth
    )

    # Permute anchors deterministically so every streaming chunk mixes regimes evenly on GPU!
    rng = np.random.default_rng(int(cfg.seed))
    perm = rng.permutation(n_anc)
    radii = radii[torch.as_tensor(perm, device=dev)]
    regimes = regimes[perm]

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

    return torch.cat(pos_out, dim=0), torch.cat(vel_out, dim=0), regimes


def generate_lj3d_swarm_dataset(
    cfg: LJ3DSwarmConfig | dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Generate 3D Lennard-Jones nucleation swarm dataset (supports direct Zarr streaming for full 800x32 scale)."""
    c = cfg if isinstance(cfg, LJ3DSwarmConfig) else LJ3DSwarmConfig(**(cfg or {}))
    dev = torch.device(c.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(c.seed))
    rng = np.random.default_rng(int(c.seed))
    t_start = time.perf_counter()

    fcc_pos, box_len = build_fcc_supercell(c.n_atoms, c.rho_star, dev)
    n_atoms = fcc_pos.shape[0]
    r_grid = max(2.6, 2.0 * (box_len / float(c.grid_size)))
    m_nodes = c.grid_size ** 3

    print(
        f"[LJ3D Phase 1] Preparing {c.n_anchors} stratified N={n_atoms} anchors (L_box={box_len:.3f}, T*={c.t_star}, grid={c.grid_size}^3)...",
        flush=True,
    )
    pos_init, vel_init, regimes = _prepare_stratified_lj_anchors(c, fcc_pos, box_len, dev)

    # Disjoint source-group train/test split (groups of 4 anchors share a parent source ID -> 0 leakage)
    group_size = max(1, min(4, c.n_anchors // 5))
    n_groups = math.ceil(c.n_anchors / group_size)
    source_ids = (np.arange(c.n_anchors) // group_size).astype(np.int64)
    perm_g = rng.permutation(n_groups)
    test_groups = set(perm_g[: max(1, int(round(n_groups * c.test_fraction)))].tolist())
    split = np.array([1 if int(g) in test_groups else 0 for g in source_ids], dtype=np.int64)

    # Optional streaming Zarr store so 800x32x12x2048x3 writes directly to disk chunk-by-chunk
    zarr_store = None
    fut_coord_dtype = np.float16 if c.future_coords_float16 else np.float32
    if c.stream_zarr_path:
        import zarr

        zpath = Path(c.stream_zarr_path)
        zpath.parent.mkdir(parents=True, exist_ok=True)
        zarr_store = zarr.open_group(str(zpath), mode="w")
        a_chunk = min(8, c.n_anchors)
        zarr_store.create_dataset("obs_hist", shape=(c.n_anchors, c.history_len, n_atoms, 3), chunks=(a_chunk, c.history_len, n_atoms, 3), dtype="f4", overwrite=True)
        zarr_store.create_dataset("obs_bar_hist", shape=(c.n_anchors, c.history_len, n_atoms, 3), chunks=(a_chunk, c.history_len, n_atoms, 3), dtype="f4", overwrite=True)
        zarr_store.create_dataset("cage_var_hist", shape=(c.n_anchors, c.history_len, n_atoms, 1), chunks=(a_chunk, c.history_len, n_atoms, 1), dtype="f4", overwrite=True)
        zarr_store.create_dataset("jvp_compliance", shape=(c.n_anchors, n_atoms, c.jvp_directions), chunks=(a_chunk, n_atoms, c.jvp_directions), dtype="f4", overwrite=True)
        zarr_store.create_dataset("jvp_tangent_dirs", shape=(c.n_anchors, c.jvp_directions, n_atoms, 3), chunks=(a_chunk, c.jvp_directions, n_atoms, 3), dtype="f4", overwrite=True)
        zarr_store.create_dataset("fields_curr", shape=(c.n_anchors, m_nodes, 8), chunks=(a_chunk, m_nodes, 8), dtype="f4", overwrite=True)
        zarr_store.create_dataset("fields_swarm_fut", shape=(c.n_anchors, c.swarm_size, c.future_steps, m_nodes, 8), chunks=(a_chunk, c.swarm_size, c.future_steps, m_nodes, 8), dtype="f4", overwrite=True)
        zarr_store.create_dataset("n_core_pre_curr", shape=(c.n_anchors, 2), chunks=(c.n_anchors, 2), dtype="f4", overwrite=True)
        zarr_store.create_dataset("n_core_pre_fut", shape=(c.n_anchors, c.swarm_size, c.future_steps, 2), chunks=(a_chunk, c.swarm_size, c.future_steps, 2), dtype="f4", overwrite=True)
        zarr_store.create_dataset("p_committor", shape=(c.n_anchors,), chunks=(c.n_anchors,), dtype="f4", overwrite=True)
        if c.save_full_future_coords:
            zarr_store.create_dataset(
                "obs_swarm_fut",
                shape=(c.n_anchors, c.swarm_size, c.future_steps, n_atoms, 3),
                chunks=(min(4, c.n_anchors), c.swarm_size, c.future_steps, n_atoms, 3),
                dtype="f2" if c.future_coords_float16 else "f4",
                overwrite=True,
            )

    # 1. Causal Pre-History Integration (H unbiased macrosteps at T* -> natural capillary relaxation + causal memory!)
    obs_hist_np = np.empty((c.n_anchors, c.history_len, n_atoms, 3), dtype=np.float32)
    obs_bar_np = np.empty((c.n_anchors, c.history_len, n_atoms, 3), dtype=np.float32)
    cage_np = np.empty((c.n_anchors, c.history_len, n_atoms, 1), dtype=np.float32)
    fields_curr_np = np.empty((c.n_anchors, m_nodes, 8), dtype=np.float32)
    ncp_curr_np = np.empty((c.n_anchors, 2), dtype=np.float32)
    jvp_comp_np = np.empty((c.n_anchors, n_atoms, c.jvp_directions), dtype=np.float32)
    jvp_dirs_np = np.empty((c.n_anchors, c.jvp_directions, n_atoms, 3), dtype=np.float32)
    pos_anchor_all = torch.empty((c.n_anchors, n_atoms, 3), device=dev, dtype=torch.float32)

    hist_batch = min(128, c.n_anchors)
    for st in range(0, c.n_anchors, hist_batch):
        ed = min(st + hist_batch, c.n_anchors)
        p_c, v_c = pos_init[st:ed].clone(), vel_init[st:ed].clone()
        atom_e_c = None
        for h_i in range(c.history_len):
            p_c, v_c, atom_e_c, r_bar_c, cage_c, _ = _integrate_verlet_segment(
                p_c, v_c,
                box_len=box_len, steps=c.steps_per_macro, dt=c.dt_md, t_star=c.t_star,
                gamma=c.gamma_langevin, r_cut=c.r_cut, verlet_k=c.verlet_skin_k,
                rebuild_every=c.verlet_rebuild_every, vib_window=c.vib_window_steps,
            )
            obs_hist_np[st:ed, h_i] = p_c.cpu().numpy()
            obs_bar_np[st:ed, h_i] = r_bar_c.cpu().numpy()
            cage_np[st:ed, h_i] = cage_c.cpu().numpy()

        pos_anchor_all[st:ed] = p_c
        f_c = compute_grid_physical_fields(p_c, box_len, atom_energies=atom_e_c, grid_size=c.grid_size, r_grid=r_grid)
        op_c = compute_steinhardt_lechner_dellago(torch.as_tensor(obs_bar_np[st:ed, -1], device=dev), box_len)
        ncp_c = largest_cluster_masses(op_c["w_core"], op_c["w_pre"], op_c["nbr_idx"], op_c["dist"])
        fields_curr_np[st:ed] = f_c.cpu().numpy()
        ncp_curr_np[st:ed] = ncp_c.cpu().numpy()

    # 2. Exact JVP tangent compliance in small batches (uses dense exact autograd JVP)
    jvp_batch = max(1, 8192 // max(1, n_atoms))
    tau_jvp = c.jvp_steps * c.dt_md

    def short_det_force_flow(r_in: torch.Tensor) -> torch.Tensor:
        f_0, _ = lj_forces_and_energies(r_in, box_len, r_cut=c.r_cut)
        r_mid = r_in + 0.5 * (tau_jvp * tau_jvp) * f_0
        f_1, _ = lj_forces_and_energies(r_mid, box_len, r_cut=c.r_cut)
        return 0.5 * (f_0 + f_1)

    for st in range(0, c.n_anchors, jvp_batch):
        ed = min(st + jvp_batch, c.n_anchors)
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

    if zarr_store is not None:
        zarr_store["obs_hist"][:] = obs_hist_np
        zarr_store["obs_bar_hist"][:] = obs_bar_np
        zarr_store["cage_var_hist"][:] = cage_np
        zarr_store["fields_curr"][:] = fields_curr_np
        zarr_store["n_core_pre_curr"][:] = ncp_curr_np
        zarr_store["jvp_compliance"][:] = jvp_comp_np
        zarr_store["jvp_tangent_dirs"][:] = jvp_dirs_np

    print(
        f"[LJ3D Phase 1] Pre-history & exact JVPs ready in {time.perf_counter()-t_start:.1f}s! "
        f"Anchor n_core quantiles (10/50/90%): {np.quantile(ncp_curr_np[:,0], [0.1, 0.5, 0.9]).round(1).tolist()}. "
        f"Starting {c.n_anchors} x {c.swarm_size} swarm shooting...",
        flush=True,
    )

    # 3. Parallel Swarm Shooting + Active-Only Absorption Tail up to 20-25 tau_LJ
    anchors_per_batch = max(1, c.parallel_trajs // c.swarm_size)
    p_comm_np = np.empty((c.n_anchors,), dtype=np.float32)
    dp_raw_np = np.empty((c.n_anchors, n_atoms), dtype=np.float32)
    fields_fut_chunks: list[np.ndarray] = []
    ncp_fut_chunks: list[np.ndarray] = []
    obs_fut_chunks: list[np.ndarray] = []
    max_quant_err = 0.0

    cryst_abs = float(c.cryst_absorb_threshold) if n_atoms >= 1000 else max(45.0, 0.12 * n_atoms)
    melt_abs = float(c.melt_absorb_threshold)
    dp_macro_idx = min(4, c.future_steps)  # t_0 = 1.6 tau_LJ (4 macrosteps)

    total_chunks = math.ceil(c.n_anchors / anchors_per_batch)
    for chunk_idx, a_start in enumerate(range(0, c.n_anchors, anchors_per_batch)):
        a_end = min(a_start + anchors_per_batch, c.n_anchors)
        b_anc = a_end - a_start
        total_b = b_anc * c.swarm_size

        p_sw = pos_anchor_all[a_start:a_end].unsqueeze(1).expand(-1, c.swarm_size, -1, -1).reshape(total_b, n_atoms, 3).clone()
        v_sw = torch.randn_like(p_sw) * math.sqrt(c.t_star)
        v_sw = v_sw - v_sw.mean(dim=1, keepdim=True)

        unwrapped_sw = torch.zeros_like(p_sw)
        dp_msd = torch.zeros((b_anc, n_atoms), device=dev)
        absorbed_cryst = torch.zeros((b_anc, c.swarm_size), dtype=torch.bool, device=dev)
        absorbed_melt = torch.zeros((b_anc, c.swarm_size), dtype=torch.bool, device=dev)

        c_fields_fut = np.empty((b_anc, c.swarm_size, c.future_steps, m_nodes, 8), dtype=np.float32)
        c_ncp_fut = np.empty((b_anc, c.swarm_size, c.future_steps, 2), dtype=np.float32)
        c_obs_fut = (
            np.empty((b_anc, c.swarm_size, c.future_steps, n_atoms, 3), dtype=fut_coord_dtype)
            if c.save_full_future_coords
            else None
        )

        # Stage A: First K_max = 12 macrosteps saved at exact Delta_t = 0.4 tau_LJ cadence for World Model training
        for m_step in range(c.future_steps):
            p_sw, v_sw, e_sw, p_bar_sw, _, d_seg = _integrate_verlet_segment(
                p_sw, v_sw,
                box_len=box_len, steps=c.steps_per_macro, dt=c.dt_md, t_star=c.t_star,
                gamma=c.gamma_langevin, r_cut=c.r_cut, verlet_k=c.verlet_skin_k,
                rebuild_every=c.verlet_rebuild_every, vib_window=c.vib_window_steps,
            )
            unwrapped_sw = unwrapped_sw + d_seg
            op_sw = compute_steinhardt_lechner_dellago(p_bar_sw, box_len)
            ncp_sw = largest_cluster_masses(
                op_sw["w_core"], op_sw["w_pre"], op_sw["nbr_idx"], op_sw["dist"]
            ).view(b_anc, c.swarm_size, 2)

            ncore_now = ncp_sw[..., 0]
            absorbed_cryst |= (~absorbed_cryst) & (~absorbed_melt) & (ncore_now > cryst_abs)
            if m_step >= 1:
                absorbed_melt |= (~absorbed_cryst) & (~absorbed_melt) & (ncore_now < melt_abs)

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

        # Stage B: Active-only committor continuation up to 25 tau_LJ (checks every 3 macrosteps = 1.2 tau_LJ)
        last_ncore = torch.as_tensor(c_ncp_fut[:, :, -1, 0], device=dev).reshape(-1)
        abs_c_flat = absorbed_cryst.reshape(-1)
        abs_m_flat = absorbed_melt.reshape(-1)
        extra_done = 0
        stride_macros = 3
        while extra_done < c.committor_extra_macros:
            active_idx = (~abs_c_flat & ~abs_m_flat).nonzero().squeeze(-1)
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
            op_a = compute_steinhardt_lechner_dellago(pbar_a, box_len)
            ncp_a = largest_cluster_masses(op_a["w_core"], op_a["w_pre"], op_a["nbr_idx"], op_a["dist"])
            nc_a = ncp_a[:, 0]
            last_ncore[active_idx] = nc_a
            abs_c_flat[active_idx] |= nc_a > cryst_abs
            abs_m_flat[active_idx] |= nc_a < melt_abs
            extra_done += run_m

        absorbed_cryst = abs_c_flat.view(b_anc, c.swarm_size)
        absorbed_melt = abs_m_flat.view(b_anc, c.swarm_size)
        unresolved = (~absorbed_cryst) & (~absorbed_melt)
        soft_tail = torch.sigmoid((last_ncore.view(b_anc, c.swarm_size) - 0.5 * cryst_abs) / max(5.0, 0.12 * cryst_abs))
        p_b = (absorbed_cryst.float() + unresolved.float() * soft_tail).mean(dim=-1)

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

        if (chunk_idx + 1) % max(1, total_chunks // 10) == 0 or a_end == c.n_anchors:
            done_p = p_comm_np[:a_end]
            n_tr = int(((done_p >= 0.15) & (done_p <= 0.85)).sum())
            elapsed = time.perf_counter() - t_start
            print(
                f"[LJ3D Phase 1] Chunk {chunk_idx + 1}/{total_chunks} ({a_end}/{c.n_anchors} anchors) | "
                f"transition p_B in [0.15, 0.85]: {n_tr} | elapsed: {elapsed:.1f}s",
                flush=True,
            )

    # Normalize DP_i by bulk liquid MSD and pool to grid cells
    liq_sel = ncp_curr_np[:, 0] < 5.0
    msd_liq = float(np.mean(dp_raw_np[liq_sel])) if np.any(liq_sel) else float(np.mean(dp_raw_np))
    msd_liq = max(msd_liq, 1e-6)
    dp_atom_np = (dp_raw_np / msd_liq).astype(np.float32)

    dp_grid_np = np.empty((c.n_anchors, m_nodes), dtype=np.float32)
    grid_pos_1 = make_periodic_grid_centers(c.grid_size, box_len, dev, torch.float32).unsqueeze(0)
    for st in range(0, c.n_anchors, 64):
        ed = min(st + 64, c.n_anchors)
        gp = grid_pos_1.expand(ed - st, -1, -1)
        g_idx, _, g_dist = _knn_periodic(gp, pos_anchor_all[st:ed], box_len, 48, r_grid, exclude_self=False)
        w_im = cosine_cutoff(g_dist, r_grid)
        dpa = torch.as_tensor(dp_atom_np[st:ed], device=dev)
        dp_g = torch.gather(dpa.unsqueeze(1).expand(-1, m_nodes, -1), 2, g_idx)
        dp_grid_np[st:ed] = ((w_im * dp_g).sum(dim=-1) / w_im.sum(dim=-1).clamp_min(1e-6)).cpu().numpy()

    box_arr = np.full(c.n_anchors, box_len, dtype=np.float32)
    temp_arr = np.full(c.n_anchors, c.t_star, dtype=np.float32)
    n_trans_total = int(((p_comm_np >= 0.15) & (p_comm_np <= 0.85)).sum())
    n_liq_actual = int((ncp_curr_np[:, 0] < 5.0).sum())
    n_bar_actual = int(((ncp_curr_np[:, 0] >= 5.0) & (ncp_curr_np[:, 0] < 90.0)).sum())
    n_gro_actual = int((ncp_curr_np[:, 0] >= 90.0).sum())

    metadata = {
        "domain": "lj3d",
        "potential": "lennard_jones_shifted_rcut_2.5",
        "n_atoms": int(n_atoms),
        "box_length": box_len,
        "rho_star": c.rho_star,
        "t_star_audit": c.t_star,
        "r_cut": c.r_cut,
        "grid_size": c.grid_size,
        "r_grid": r_grid,
        "num_fields": 8,
        "dt_md": c.dt_md,
        "dt_macro": c.dt_md * c.steps_per_macro,
        "n_anchors": c.n_anchors,
        "swarm_size": c.swarm_size,
        "future_steps": c.future_steps,
        "n_transition_anchors_015_085": n_trans_total,
        "anchor_counts_by_ncore": {
            "liquid_lt_5": n_liq_actual,
            "barrier_5_to_90": n_bar_actual,
            "growth_ge_90": n_gro_actual,
        },
        "future_coords_dtype": "float16" if c.future_coords_float16 else "float32",
        "future_coords_max_quantization_error_sigma": max_quant_err,
        "config": asdict(c),
    }

    if zarr_store is not None:
        zarr_store["p_committor"][:] = p_comm_np
        zarr_store.create_dataset("dp_target", data=dp_grid_np, chunks=(c.n_anchors, m_nodes), overwrite=True)
        zarr_store.create_dataset("dp_atom", data=dp_atom_np, chunks=(min(64, c.n_anchors), n_atoms), overwrite=True)
        zarr_store.create_dataset("box_length", data=box_arr, chunks=(c.n_anchors,), overwrite=True)
        zarr_store.create_dataset("split", data=split, chunks=(c.n_anchors,), overwrite=True)
        zarr_store.create_dataset("source_id", data=source_ids, chunks=(c.n_anchors,), overwrite=True)
        zarr_store.create_dataset("temperature_audit", data=temp_arr, chunks=(c.n_anchors,), overwrite=True)
        zarr_store.attrs["metadata"] = metadata
        # Return lightweight summary arrays without duplicating multi-GB obs_swarm_fut in RAM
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
