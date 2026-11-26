"""Phase 0 Analytical Multiscale Toy Benchmark: 2D Core+Precursor Potential + 50 High-Variance Phonons."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class ToyMultiscaleConfig:
    n_anchors: int = 1000
    n_bath: int = 50
    swarm_size: int = 32
    history_len: int = 5
    future_steps: int = 12
    dt_md: float = 0.005
    steps_per_macro: int = 40          # macrostep Delta_t = 0.20
    vib_window_steps: int = 20         # tau_vib = 0.10 for phonon averaging (M2)
    jvp_steps: int = 10                # tau_resp = 0.05 for tangent compliance (M3)
    jvp_directions: int = 4
    committor_max_macros: int = 50     # rollout horizon to absorption in A (x < 0.05) or B (x > 1.35)
    kbt: float = 0.28                  # thermal energy setting ~15-25% transition barrier sensitivity
    bath_variance_min: float = 1.5
    bath_variance_max: float = 3.5
    bath_omega_min: float = 10.0
    bath_omega_max: float = 28.0
    test_fraction: float = 0.2
    seed: int = 42
    device: str | None = None


def slow_potential_2d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Analytical 2D nucleation potential U_slow(x, y):
    - Core coordinate x in [-0.5, 2.0]: wells at A (x ~ 0.0) and B (x ~ 1.5).
    - Prestructured shell coordinate y in [0, 1]: low equilibrium variance, lowers barrier 3x at y* = 0.8
      so the saddle lies near (x*, y*) ~ (0.7, 0.8).
    """
    s = x / 1.5
    double_well = 11.0 * s.pow(2) * (1.0 - s).pow(2)
    barrier_gate = 3.0 - 2.0 * torch.exp(-0.5 * ((y - 0.8) / 0.24).pow(2))  # 3.0 at y=0, 1.0 at y=0.8
    tilt = -0.35 * s
    # Weak coupling pulling equilibrium y from ~0.18 in pure liquid toward ~0.82 across nucleation
    y_eq = 0.18 + 0.64 * torch.sigmoid((x - 0.45) / 0.22)
    y_confine = 0.5 * ((y - y_eq) / 0.20).pow(2)
    # Soft outer walls preventing runaway excursions
    wall = 0.5 * torch.relu(-x - 0.4).pow(2) + 0.5 * torch.relu(x - 1.9).pow(2)
    return barrier_gate * double_well + tilt + y_confine + 4.0 * wall


def _make_orthogonal_mixing(dim: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 101)
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(mat)
    d = torch.sign(torch.diagonal(r))
    d = torch.where(d == 0, torch.ones_like(d), d)
    return (q * d.unsqueeze(0)).to(device)


def generate_toy_multiscale_dataset(cfg: ToyMultiscaleConfig | dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Generate stratified multiscale anchor points, Langevin swarms, exact committors, and JVPs on GPU."""
    c = cfg if isinstance(cfg, ToyMultiscaleConfig) else ToyMultiscaleConfig(**(cfg or {}))
    dev = torch.device(c.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(c.seed))
    rng = np.random.default_rng(int(c.seed))

    d_total = 2 + c.n_bath
    ortho = _make_orthogonal_mixing(d_total, c.seed, dev)  # X_obs = Z_latent_true @ ortho.T

    # Fast bath parameters: high variance Var(q_i) = kBT / k_i >> Var(y), fast relaxation omega_i = mu_i * k_i >> 1
    bath_vars = torch.linspace(c.bath_variance_min, c.bath_variance_max, c.n_bath, device=dev)
    bath_omegas = torch.linspace(c.bath_omega_min, c.bath_omega_max, c.n_bath, device=dev)
    bath_k = c.kbt / bath_vars
    bath_mob = bath_omegas / bath_k
    mob_vec = torch.cat([torch.tensor([1.0, 0.8], device=dev), bath_mob], dim=0)  # [52]

    def drift_latent(u: torch.Tensor) -> torch.Tensor:
        """Overdamped Langevin drift -M grad U(u) in unmixed coordinates u = [x, y, q_1..q_Nb]."""
        with torch.enable_grad():
            u_req = u if u.requires_grad else u.detach().requires_grad_(True)
            x, y, q = u_req[..., 0], u_req[..., 1], u_req[..., 2:]
            pot_slow = slow_potential_2d(x, y)
            pot_bath = 0.5 * (bath_k * q.pow(2)).sum(dim=-1)
            total_pot = (pot_slow + pot_bath).sum()
            (grad_u,) = torch.autograd.grad(total_pot, (u_req,), create_graph=u.requires_grad)
        return -mob_vec * grad_u

    def step_langevin(
        u: torch.Tensor,
        dt: float,
        stochastic: bool = True,
        umbrella_xy: torch.Tensor | None = None,
        k_umb: float = 8.0,
    ) -> torch.Tensor:
        # Exact exponential update on fast bath modes + Euler-Maruyama on slow 2D subsystem
        with torch.enable_grad():
            xy = u[..., :2].detach().requires_grad_(True)
            pot_s = slow_potential_2d(xy[..., 0], xy[..., 1])
            if umbrella_xy is not None:
                pot_s = pot_s + 0.5 * k_umb * (xy - umbrella_xy).pow(2).sum(dim=-1)
            (grad_xy,) = torch.autograd.grad(pot_s.sum(), (xy,), create_graph=False)
        mob_xy = mob_vec[:2]
        next_xy = u[..., :2] - dt * mob_xy * grad_xy
        if stochastic:
            next_xy = next_xy + torch.sqrt(2.0 * c.kbt * mob_xy * dt) * torch.randn_like(next_xy)

        q = u[..., 2:]
        alpha = torch.exp(-bath_omegas * dt)
        next_q = alpha * q
        if stochastic:
            std_q = torch.sqrt(bath_vars * (1.0 - alpha.pow(2)).clamp_min(1e-12))
            next_q = next_q + std_q * torch.randn_like(q)
        return torch.cat([next_xy, next_q], dim=-1)

    # Stratified sampling of anchors across:
    # (1) pure liquid stratified along precursor y in [0, 1] (30%),
    # (2) flickering & saddle barrier region x in [0.45, 0.95], y in [0.15, 1.0] (50%),
    # (3) post-critical growth region x in [0.95, 1.45] (20%).
    n_liq = int(round(0.30 * c.n_anchors))
    n_bar = int(round(0.50 * c.n_anchors))
    n_gro = c.n_anchors - n_liq - n_bar

    x_liq = rng.uniform(-0.10, 0.42, size=n_liq)
    y_liq = rng.uniform(0.0, 1.05, size=n_liq)
    x_bar = rng.uniform(0.42, 0.96, size=n_bar)
    y_bar = rng.uniform(0.10, 1.05, size=n_bar)
    x_gro = rng.uniform(0.96, 1.48, size=n_gro)
    y_gro = rng.uniform(0.35, 1.05, size=n_gro)

    x_init = np.concatenate([x_liq, x_bar, x_gro]).astype(np.float32)
    y_init = np.concatenate([y_liq, y_bar, y_gro]).astype(np.float32)
    perm_init = rng.permutation(c.n_anchors)
    x_init, y_init = x_init[perm_init], y_init[perm_init]

    q_init = (
        torch.randn((c.n_anchors, c.n_bath), device=dev) * torch.sqrt(bath_vars).unsqueeze(0)
    )
    u_start = torch.cat(
        [
            torch.as_tensor(x_init, device=dev).unsqueeze(-1),
            torch.as_tensor(y_init, device=dev).unsqueeze(-1),
            q_init,
        ],
        dim=-1,
    )
    umb_centers = u_start[:, :2].clone()

    # Equilibrate causal pre-history under umbrella windows (released at t=0 for unbiased swarm shooting!)
    u_hist = []
    u_bar_hist = []
    cage_hist = []
    u_cur = u_start.clone()
    for _ in range(c.history_len):
        vib_frames = []
        for s_idx in range(c.steps_per_macro):
            u_cur = step_langevin(u_cur, c.dt_md, stochastic=True, umbrella_xy=umb_centers, k_umb=8.0)
            if s_idx >= c.steps_per_macro - c.vib_window_steps:
                vib_frames.append(u_cur @ ortho.T)
        vib_stack = torch.stack(vib_frames, dim=1)  # [N, W_vib, 52]
        u_hist.append(vib_stack[:, -1])
        u_bar_hist.append(vib_stack.mean(dim=1))
        cage_hist.append(vib_stack.var(dim=1, unbiased=False))

    # Present anchor state u_0 is the end of the causal history (index -1)
    u_anchor = u_cur.clone()  # [N_anchors, 52] in true coordinates
    obs_hist = torch.stack(u_hist, dim=1)          # [N, H, 52]
    obs_bar_hist = torch.stack(u_bar_hist, dim=1)  # [N, H, 52]
    cage_var_hist = torch.stack(cage_hist, dim=1)  # [N, H, 52]

    # Parallel Swarm Shooting: M_sw trajectories from each u_anchor!
    u_swarm = u_anchor.unsqueeze(1).expand(-1, c.swarm_size, -1).clone()  # [N, M_sw, 52]
    obs_swarm_fut = []
    fields_swarm_fut = []
    n_core_pre_fut = []

    def macro_physical_fields(u_state: torch.Tensor) -> torch.Tensor:
        """Coarse-grained thermodynamic observables [E_slow, x_order, y_shell, bath_T_kin] -> [..., 1, 4]."""
        xs, ys, qs = u_state[..., 0], u_state[..., 1], u_state[..., 2:]
        e_slow = slow_potential_2d(xs, ys)
        cryst_frac = torch.sigmoid((xs - 0.70) / 0.18)
        shell_frac = torch.sigmoid((ys - 0.45) / 0.15)
        bath_e = (0.5 * bath_k * qs.pow(2)).mean(dim=-1)
        return torch.stack([e_slow, cryst_frac, shell_frac, bath_e], dim=-1).unsqueeze(-2)

    def core_pre_masses(u_state: torch.Tensor) -> torch.Tensor:
        """Continuous analogs of (n_core, n_pre) scaled to [0, 100] for unified probe/W2 diagnostics."""
        xs, ys = u_state[..., 0], u_state[..., 1]
        n_core = 100.0 * torch.sigmoid((xs - 0.65) / 0.18)
        n_pre = 60.0 * (1.0 - torch.sigmoid((xs - 1.15) / 0.15)) * torch.sigmoid((ys - 0.45) / 0.14)
        return torch.stack([n_core, n_pre], dim=-1)

    fields_curr = macro_physical_fields(u_anchor)  # [N, 1, 4]
    n_core_pre_curr = core_pre_masses(u_anchor)    # [N, 2]

    absorbed_b = torch.zeros((c.n_anchors, c.swarm_size), dtype=torch.bool, device=dev)
    absorbed_a = torch.zeros((c.n_anchors, c.swarm_size), dtype=torch.bool, device=dev)
    dp_step = min(4, c.future_steps)
    dp_disp_sq = torch.zeros((c.n_anchors, 1), device=dev)

    total_macros = max(c.future_steps, c.committor_max_macros)
    for m_step in range(total_macros):
        for _ in range(c.steps_per_macro):
            u_swarm = step_langevin(u_swarm, c.dt_md, stochastic=True)

        x_now = u_swarm[..., 0]
        newly_b = (~absorbed_a) & (~absorbed_b) & (x_now > 1.30)
        newly_a = (~absorbed_a) & (~absorbed_b) & (x_now < 0.02)
        absorbed_b |= newly_b
        absorbed_a |= newly_a

        if m_step < c.future_steps:
            obs_swarm_fut.append(u_swarm @ ortho.T)
            fields_swarm_fut.append(macro_physical_fields(u_swarm))
            n_core_pre_fut.append(core_pre_masses(u_swarm))

        if m_step + 1 == dp_step:
            # Isoconfigurational propensity along slow manifold (filtered of trivial phonon thermal variance)
            slow_disp = (u_swarm[..., :2] - u_anchor.unsqueeze(1)[..., :2]).pow(2).sum(dim=-1).mean(dim=-1, keepdim=True)
            dp_disp_sq = slow_disp

    # Unabsorbed trajectories at horizon weighted by soft distance to B
    unresolved = (~absorbed_a) & (~absorbed_b)
    soft_tail = torch.sigmoid((u_swarm[..., 0] - 0.70) / 0.15)
    cryst_outcome = absorbed_b.float() + unresolved.float() * soft_tail
    p_committor = cryst_outcome.mean(dim=-1)  # [N_anchors] in [0, 1]

    liq_mask = n_core_pre_curr[:, 0] < 15.0
    msd_liq = dp_disp_sq[liq_mask].mean().clamp_min(1e-6) if liq_mask.any() else dp_disp_sq.mean().clamp_min(1e-6)
    dp_target = dp_disp_sq / msd_liq  # [N_anchors, 1]

    # Exact tangent JVP compliance along P random orthogonal directions in observation space
    obs_anchor = obs_hist[:, -1]  # [N, 52]
    raw_dirs = torch.randn((c.n_anchors, c.jvp_directions, d_total), device=dev)
    q_dirs, _ = torch.linalg.qr(raw_dirs.transpose(1, 2))
    tangent_dirs = q_dirs.transpose(1, 2)  # [N, P, 52] orthonormal per anchor

    def det_short_flow(x_obs: torch.Tensor) -> torch.Tensor:
        u_in = x_obs @ ortho  # inverse of X = U @ ortho.T since ortho is orthogonal!
        d_u = drift_latent(u_in)
        return d_u @ ortho.T

    jvp_norms = []
    for p_idx in range(c.jvp_directions):
        v_p = tangent_dirs[:, p_idx]
        # Project slow-component tangent sensitivity (after fast-mode exponential damping exp(-omega * tau_resp))
        u_v = v_p @ ortho
        damping = torch.cat([torch.ones(2, device=dev), torch.exp(-bath_omegas * (c.jvp_steps * c.dt_md))], dim=0)
        v_filtered = (u_v * damping) @ ortho.T
        _, jvp_out = torch.autograd.functional.jvp(det_short_flow, obs_anchor, v_filtered, create_graph=False)
        jvp_norms.append(torch.sqrt(jvp_out.pow(2).mean(dim=-1) + 1e-8))
    jvp_compliance = torch.stack(jvp_norms, dim=-1)  # [N, P]

    # Train / test split (0 = train, 1 = test)
    perm_split = rng.permutation(c.n_anchors)
    n_test = max(1, int(round(c.n_anchors * c.test_fraction)))
    split = np.zeros(c.n_anchors, dtype=np.int64)
    split[perm_split[:n_test]] = 1

    arrays = {
        "obs_hist": obs_hist.detach().cpu().numpy().astype(np.float32),
        "obs_bar_hist": obs_bar_hist.detach().cpu().numpy().astype(np.float32),
        "cage_var_hist": cage_var_hist.detach().cpu().numpy().astype(np.float32),
        "jvp_compliance": jvp_compliance.detach().cpu().numpy().astype(np.float32),
        "jvp_tangent_dirs": tangent_dirs.detach().cpu().numpy().astype(np.float32),
        "obs_swarm_fut": torch.stack(obs_swarm_fut, dim=2).detach().cpu().numpy().astype(np.float32),
        "fields_curr": fields_curr.detach().cpu().numpy().astype(np.float32),
        "fields_swarm_fut": torch.stack(fields_swarm_fut, dim=2).detach().cpu().numpy().astype(np.float32),
        "p_committor": p_committor.detach().cpu().numpy().astype(np.float32),
        "dp_target": dp_target.detach().cpu().numpy().astype(np.float32),
        "n_core_pre_curr": n_core_pre_curr.detach().cpu().numpy().astype(np.float32),
        "n_core_pre_fut": torch.stack(n_core_pre_fut, dim=2).detach().cpu().numpy().astype(np.float32),
        "true_slow_xy": u_anchor[:, :2].detach().cpu().numpy().astype(np.float32),
        "split": split,
        "temperature_audit": np.full(c.n_anchors, c.kbt, dtype=np.float32),
    }
    n_transition = int(((arrays["p_committor"] >= 0.15) & (arrays["p_committor"] <= 0.85)).sum())
    metadata = {
        "domain": "toy_multiscale",
        "obs_dim": d_total,
        "grid_size": 1,
        "num_fields": 4,
        "dt_macro": c.dt_md * c.steps_per_macro,
        "n_anchors": c.n_anchors,
        "swarm_size": c.swarm_size,
        "future_steps": c.future_steps,
        "n_transition_anchors_015_085": n_transition,
        "ortho_matrix": ortho.detach().cpu().numpy().tolist(),
    }
    return arrays, metadata
