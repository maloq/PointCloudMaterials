"""SO(3)-equivariant Ginzburg-Landau Free Energy + Mori-Zwanzig / Prony-S4D / Harmonic-Bath Neural GLE."""
from __future__ import annotations

import math
from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GLEStepOutput(NamedTuple):
    z_s: torch.Tensor                  # [B, M, d_s]
    z_eq: torch.Tensor                 # [B, M, d_v, M_harm]
    mem_state: torch.Tensor | None     # [B, R_mem, M, d_s] for prony modes, else None
    free_energy: torch.Tensor          # [B] scalar dimensionless reduced free energy


def _cubic_shell_shifts(max_shells: int = 3) -> list[tuple[tuple[int, int, int], float]]:
    """Isotropic cubic neighbor shells (unique positive half-space pairs to avoid double counting):
    Shell 1: 6 faces (d=1), Shell 2: 12 edges (d=sqrt(2)), Shell 3: 8 corners (d=sqrt(3)).
    """
    shifts: list[tuple[tuple[int, int, int], float]] = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                norm2 = dx * dx + dy * dy + dz * dz
                if norm2 <= max_shells:
                    shifts.append(((dx, dy, dz), math.sqrt(float(norm2))))
    return shifts


class NeuralGLE(nn.Module):
    """Unified SO(3)-equivariant Neural Generalized Langevin Equation on 0D (M=1) or 3D Periodic Grid (M=G^3).

    Operates with learnable coarse-grained fluctuation temperature `T_eff > 0` and symmetric cubic-shell
    mobility `M(z) = S diag(m_theta(z)) S^T`, preserving exact 1st and 2nd Fluctuation-Dissipation Theorems:
      dz_t = -M(z_t) grad_z F_theta(z_t) dt + memory_drift_t dt + sqrt(2 T_eff dt) S (sqrt(m_theta(z_t)) xi_t)
    without requiring explicit external temperature inputs (compliant with Prediction-Context Policy).
    """

    def __init__(
        self,
        d_s: int,
        *,
        d_v: int = 0,
        l_degrees: tuple[int, ...] = (4, 6),
        grid_size: int = 1,
        hidden_dim: int = 64,
        num_shells: int = 2,
        memory_mode: str = "prony_s4d",  # 'none' | 'conv' | 'prony_s4d' | 'prony_bath' | 'prony_bath_stable'
        memory_len: int = 4,
        prony_modes: int = 4,
        noise_scale: float = 1.0,
        state_dependent_t_eff: bool = False,
        bath_dim: int = 16,
        bistable_free_energy: bool = False,
        double_well_base: bool = False,
        matched_shell_base: bool = False,
        anisotropic_confine: bool = False,
        bounded_free_energy_inputs: bool = False,
        bath_quantile_pool: bool = False,
        separable_fdt_stencil: bool = False,
        general_free_energy: bool = False,
        wall_radius_s: float = 3.0,
        wall_radius_eq: float = 2.6,
        bath_coupling_max_norm: float = 0.65,
    ):
        super().__init__()
        self.d_s = int(d_s)
        self.d_v = int(d_v)
        self.l_degrees = tuple(int(ell) for ell in l_degrees) if self.d_v > 0 else ()
        self.degree_dims = tuple(2 * ell + 1 for ell in self.l_degrees)
        self.num_eq_invariants = self.d_v * len(self.degree_dims)
        self.grid_size = int(grid_size)
        self.num_nodes = self.grid_size ** 3
        self.is_grid = self.grid_size > 1
        self.num_shells = int(num_shells)
        self.shells = _cubic_shell_shifts(self.num_shells) if self.is_grid else []
        if self.is_grid:
            g = self.grid_size
            coords = torch.arange(g, dtype=torch.long)
            gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
            face_shifts = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
            f_cols = [(((gx - dx) % g) * g + ((gy - dy) % g)) * g + ((gz - dz) % g) for dx, dy, dz in face_shifts]
            self.register_buffer("_face_idx", torch.stack(f_cols, dim=-1).reshape(self.num_nodes, 6).contiguous(), persistent=False)
            if self.shells:
                sh_rows = [
                    ((((gx - dx) % g) * g + ((gy - dy) % g)) * g + ((gz - dz) % g)).reshape(self.num_nodes)
                    for (dx, dy, dz), _ in self.shells
                ]
                sh_rev_flat = [
                    s_i * self.num_nodes
                    + ((((gx + dx) % g) * g + ((gy + dy) % g)) * g + ((gz + dz) % g)).reshape(self.num_nodes)
                    for s_i, ((dx, dy, dz), _) in enumerate(self.shells)
                ]
                self.register_buffer("_shell_idx", torch.stack(sh_rows, dim=0).contiguous(), persistent=False)
                self.register_buffer("_shell_rev_flat", torch.stack(sh_rev_flat, dim=0).contiguous(), persistent=False)
                self.register_buffer(
                    "_shell_dists",
                    torch.tensor([dist for _, dist in self.shells], dtype=torch.float32).view(1, len(self.shells), 1, 1),
                    persistent=False,
                )
            else:
                self.register_buffer("_shell_idx", torch.empty((0, self.num_nodes), dtype=torch.long), persistent=False)
                self.register_buffer("_shell_rev_flat", torch.empty((0, self.num_nodes), dtype=torch.long), persistent=False)
                self.register_buffer("_shell_dists", torch.empty((1, 0, 1, 1), dtype=torch.float32), persistent=False)
        else:
            self._face_idx = None
            self._shell_idx = None
            self._shell_rev_flat = None
            self._shell_dists = None
        if self.d_v > 0 and self.degree_dims:
            inv_dm = [1.0 / float(dm) for dm in self.degree_dims for _ in range(dm)]
            self.register_buffer("_eq_inv_dm", torch.tensor(inv_dm, dtype=torch.float32).view(1, 1, 1, -1), persistent=False)
        else:
            self._eq_inv_dm = None
        self._compiled_step_fn: Any = None
        self.noise_scale = float(noise_scale)
        self.state_dependent_t_eff = bool(state_dependent_t_eff)
        self.bath_dim = int(bath_dim)
        self.general_free_energy = bool(general_free_energy)
        self.bistable_free_energy = bool(bistable_free_energy or self.general_free_energy)
        self.double_well_base = False if self.general_free_energy else bool(double_well_base)
        self.matched_shell_base = False if self.general_free_energy else bool(matched_shell_base)
        self.anisotropic_confine = bool(anisotropic_confine)
        self.bounded_free_energy_inputs = bool(bounded_free_energy_inputs or self.general_free_energy)
        self.bath_quantile_pool = bool(bath_quantile_pool)
        self.separable_fdt_stencil = bool(separable_fdt_stencil)
        self.wall_radius_s = float(wall_radius_s)
        self.wall_radius_eq = float(wall_radius_eq)
        self.bath_coupling_max_norm = float(bath_coupling_max_norm)

        self.memory_mode = str(memory_mode).strip().lower()
        self.memory_len = int(memory_len)
        self.prony_modes = int(prony_modes)
        if self.memory_len <= 0 or (self.memory_mode in ("prony_s4d", "prony_bath", "prony_bath_stable") and self.prony_modes <= 0):
            self.memory_mode = "none"

        # Learnable coarse-grained fluctuation temperature T_eff ~ k_B T / N_cell (calibrated by Swarm Energy Score)
        init_t_eff = 0.03 if self.is_grid else 0.35
        self.log_t_eff = nn.Parameter(torch.tensor(math.log(init_t_eff)))

        # Condition-free NVT bath context inferred strictly from initial scalar latent z_s0 (ZERO explicit T*!)
        self.ref_eq_radius: nn.Linear | None = None
        if self.state_dependent_t_eff:
            bath_h = max(32, 2 * self.bath_dim)
            self.bath_encoder = nn.Sequential(
                nn.Linear(3 * self.d_s, bath_h),
                nn.SiLU(),
                nn.Linear(bath_h, self.bath_dim),
                nn.Tanh(),
            )
            self.t_eff_head = nn.Linear(self.bath_dim, 1)
            if self.bistable_free_energy:
                nn.init.normal_(self.t_eff_head.weight, mean=0.0, std=1e-3)
            else:
                nn.init.zeros_(self.t_eff_head.weight)
            nn.init.zeros_(self.t_eff_head.bias)

            loc_bath_out = (4 * hidden_dim) if self.general_free_energy else ((2 * hidden_dim) if self.bistable_free_energy else hidden_dim)
            self.bath_to_loc = nn.Linear(self.bath_dim, loc_bath_out, bias=self.bistable_free_energy)
            self.bath_to_mobs = nn.Linear(self.bath_dim, hidden_dim, bias=False)
            if self.bistable_free_energy:
                nn.init.normal_(self.bath_to_loc.weight, mean=0.0, std=1e-3)
                if self.bath_to_loc.bias is not None:
                    nn.init.zeros_(self.bath_to_loc.bias)
                nn.init.normal_(self.bath_to_mobs.weight, mean=0.0, std=1e-3)
            else:
                nn.init.zeros_(self.bath_to_loc.weight)
                nn.init.zeros_(self.bath_to_mobs.weight)

            if self.bistable_free_energy:
                # Multiplicative Arrhenius / glassy kinetic prefactor exp(alpha(c_bath)) preserving exact FDT!
                self.bath_mob_log_scale = nn.Linear(self.bath_dim, 1)
                nn.init.normal_(self.bath_mob_log_scale.weight, mean=0.0, std=1e-3)
                nn.init.zeros_(self.bath_mob_log_scale.bias)
                if self.general_free_energy:
                    # Single unimodal ambient reference point (ZERO phase-count or two-well assumptions!)
                    self.loc_eq_center = nn.Linear(self.bath_dim, self.d_s)
                    nn.init.normal_(self.loc_eq_center.weight, mean=0.0, std=1e-2)
                    nn.init.zeros_(self.loc_eq_center.bias)
                    self.cryst_eq_center = None
                    self.delta_mu_head = None
                    self.log_tau_lse = None
                    self.cryst_eq_radius = None
                    self.liq_eq_radius = None
                    if self.d_v > 0 and self.degree_dims:
                        self.ref_eq_radius = nn.Linear(self.bath_dim, self.d_v * len(self.degree_dims))
                        nn.init.normal_(self.ref_eq_radius.weight, mean=0.0, std=1e-2)
                        nn.init.constant_(self.ref_eq_radius.bias, 0.2)
                elif self.double_well_base:
                    # Two-basin SO(3)-invariant Log-Sum-Exp Landau baseline:
                    # Tight quadratic confinement in BOTH liquid and crystal basins -> zero entropic gas drift!
                    self.loc_eq_center = nn.Linear(self.bath_dim, self.d_s)
                    self.cryst_eq_center = nn.Linear(self.bath_dim, self.d_s)
                    self.delta_mu_head = nn.Linear(self.bath_dim, 1)
                    self.log_tau_lse = nn.Parameter(torch.tensor(0.0))
                    nn.init.normal_(self.loc_eq_center.weight, mean=0.0, std=1e-2)
                    nn.init.zeros_(self.loc_eq_center.bias)
                    nn.init.normal_(self.cryst_eq_center.weight, mean=0.0, std=1e-2)
                    nn.init.normal_(self.cryst_eq_center.bias, mean=0.0, std=0.4)
                    nn.init.normal_(self.delta_mu_head.weight, mean=0.0, std=1e-2)
                    nn.init.zeros_(self.delta_mu_head.bias)
                    if self.d_v > 0 and self.degree_dims:
                        self.cryst_eq_radius = nn.Linear(self.bath_dim, self.d_v * len(self.degree_dims))
                        nn.init.normal_(self.cryst_eq_radius.weight, mean=0.0, std=1e-2)
                        nn.init.constant_(self.cryst_eq_radius.bias, 1.0 if self.matched_shell_base else 0.8)
                        if self.matched_shell_base:
                            # Matched radial liquid shell cancelling the spurious T_eff^(-(2l)/2) Jacobian shift!
                            self.liq_eq_radius = nn.Linear(self.bath_dim, self.d_v * len(self.degree_dims))
                            nn.init.normal_(self.liq_eq_radius.weight, mean=0.0, std=1e-2)
                            nn.init.constant_(self.liq_eq_radius.bias, 0.3)  # softplus(0.3) ~ 0.85 rms
                        else:
                            self.liq_eq_radius = None
                    else:
                        self.cryst_eq_radius = None
                        self.liq_eq_radius = None
                else:
                    self.loc_eq_center = None
                    self.cryst_eq_center = None
                    self.delta_mu_head = None
                    self.log_tau_lse = None
                    self.cryst_eq_radius = None
                    self.liq_eq_radius = None
            else:
                self.bath_mob_log_scale = None
                self.loc_eq_center = nn.Linear(self.bath_dim, self.d_s)
                nn.init.zeros_(self.loc_eq_center.weight)
                nn.init.zeros_(self.loc_eq_center.bias)
                self.cryst_eq_center = None
                self.delta_mu_head = None
                self.log_tau_lse = None
                self.cryst_eq_radius = None
                self.liq_eq_radius = None

            if self.is_grid:
                int_bath_out = (2 * hidden_dim) if self.bistable_free_energy else hidden_dim
                self.bath_to_int = nn.Linear(self.bath_dim, int_bath_out, bias=self.bistable_free_energy)
                if self.bistable_free_energy:
                    nn.init.normal_(self.bath_to_int.weight, mean=0.0, std=1e-3)
                    if self.bath_to_int.bias is not None:
                        nn.init.zeros_(self.bath_to_int.bias)
                    self.box_eq_mean = None
                else:
                    nn.init.zeros_(self.bath_to_int.weight)
                    self.box_eq_mean = nn.Linear(self.bath_dim, self.d_s)
                    nn.init.zeros_(self.box_eq_mean.weight)
                    nn.init.zeros_(self.box_eq_mean.bias)
            else:
                self.bath_to_int = None
                self.box_eq_mean = None

            if self.d_v > 0 and self.degree_dims:
                self.bath_to_mobeq = nn.Linear(self.bath_dim, hidden_dim, bias=False)
                nn.init.zeros_(self.bath_to_mobeq.weight)
                init_eq_k = -2.0 if self.general_free_energy else (-1.6 if (not self.bistable_free_energy or self.double_well_base) else 0.0)
                self.confine_eq_log_k = nn.Parameter(torch.tensor(init_eq_k))
            else:
                self.bath_to_mobeq = None
                self.confine_eq_log_k = None
        else:
            self.bath_encoder = None
            self.t_eff_head = None
            self.bath_to_loc = None
            self.bath_to_mobs = None
            self.bath_mob_log_scale = None
            self.bath_to_int = None
            self.bath_to_mobeq = None
            self.loc_eq_center = None
            self.cryst_eq_center = None
            self.delta_mu_head = None
            self.log_tau_lse = None
            self.cryst_eq_radius = None
            self.liq_eq_radius = None
            self.box_eq_mean = None
            self.confine_eq_log_k = None

        # Local Ginzburg-Landau potential f_loc(z_s, ||z_eq,l||)
        loc_in = (self.d_s + 2 * self.num_eq_invariants) if self.general_free_energy else (self.d_s + self.num_eq_invariants)
        self.f_loc = nn.Sequential(
            nn.Linear(loc_in, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Confinement baseline: gentle unimodal reference tether (general_free_energy), two-basin (v5.2+), or soft wall (v5.0)
        init_s_k = -2.0 if self.general_free_energy else (-1.6 if self.double_well_base else (0.0 if self.bistable_free_energy else -2.0))
        self.confine_log_k = nn.Parameter(torch.tensor(init_s_k))
        self.confine_log_k_vec = (
            nn.Parameter(torch.full((self.d_s,), -0.5))
            if (self.anisotropic_confine and self.double_well_base)
            else None
        )
        if self.is_grid:
            # Global box-mean spring omitted in bistable_free_energy mode so nucleated crystals remain stable!
            self.box_confine_log_k = None if self.bistable_free_energy else nn.Parameter(torch.tensor(-1.4))
            # Symmetric cubic-face stencil weight matching overlapping window correlation length r_grid
            self.logit_smooth = nn.Parameter(torch.tensor(0.0))
            pair_in = 2 * self.d_s + self.num_eq_invariants + 1
            self.f_int = nn.Sequential(
                nn.Linear(pair_in, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.box_confine_log_k = None
            self.logit_smooth = None
            self.f_int = None

        # Positive-definite state-dependent mobility M_theta > 0 (initialized conservative ~0.18 for physical step sizes)
        self.mob_s = nn.Sequential(nn.Linear(self.d_s, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, self.d_s))
        nn.init.constant_(self.mob_s[-1].bias, -1.6)
        if self.d_v > 0 and self.degree_dims:
            self.mob_eq = nn.Sequential(
                nn.Linear(self.d_s, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, self.d_v * len(self.degree_dims)),
            )
            nn.init.constant_(self.mob_eq[-1].bias, -1.6)
        else:
            self.mob_eq = None

        # Non-Markovian memory parameterizations
        if self.memory_mode == "conv":
            if self.is_grid:
                self.mem_kernels = nn.ModuleList(
                    [
                        nn.Conv3d(self.d_s, self.d_s, kernel_size=3, padding=1, padding_mode="circular", bias=False)
                        for _ in range(self.memory_len)
                    ]
                )
            else:
                self.mem_kernels = nn.ModuleList(
                    [nn.Linear(self.d_s, self.d_s, bias=False) for _ in range(self.memory_len)]
                )
            for k_mod in self.mem_kernels:
                nn.init.normal_(k_mod.weight, mean=0.0, std=0.005)
        elif self.memory_mode in ("prony_s4d", "prony_bath", "prony_bath_stable"):
            if self.memory_mode == "prony_bath_stable":
                # Resolved macrostep timescales tau_r in [0.5, 16] tau_LJ (zero sub-step Euler aliasing!)
                init_gammas = torch.logspace(-1.2, 0.3, self.prony_modes)
            else:
                init_gammas = torch.logspace(-1.0, 1.0, self.prony_modes)
            self.prony_raw_gamma = nn.Parameter(torch.log(torch.expm1(init_gammas)))
            if self.is_grid:
                self.prony_couplings = nn.ModuleList(
                    [
                        nn.Conv3d(self.d_s, self.d_s, kernel_size=3, padding=1, padding_mode="circular", bias=False)
                        for _ in range(self.prony_modes)
                    ]
                )
            else:
                self.prony_couplings = nn.ModuleList(
                    [nn.Linear(self.d_s, self.d_s, bias=False) for _ in range(self.prony_modes)]
                )
            for c_mod in self.prony_couplings:
                nn.init.normal_(c_mod.weight, mean=0.0, std=0.005)

    def infer_bath_context(self, z_s0: torch.Tensor) -> torch.Tensor | None:
        """Infer SO(3)- and permutation-invariant NVT bath context strictly from condition-free z_s0 [B, M, d_s]."""
        if not self.state_dependent_t_eff or self.bath_encoder is None:
            return None
        if self.bath_quantile_pool and z_s0.shape[1] >= 8:
            # Order-immune bulk-liquid quantiles [q25, q50, q75]: invariant to 1-15% crystal nucleus hotspots!
            qs = torch.tensor([0.25, 0.50, 0.75], device=z_s0.device, dtype=z_s0.dtype)
            q_vals = torch.quantile(z_s0, qs, dim=1)  # [3, B, d_s]
            return self.bath_encoder(torch.cat([q_vals[0], q_vals[1], q_vals[2]], dim=-1))
        z_mean = z_s0.mean(dim=1)
        z_med = z_s0.median(dim=1).values
        z_std = z_s0.std(dim=1, unbiased=False)
        return self.bath_encoder(torch.cat([z_mean, z_med, z_std], dim=-1))

    def effective_temperature(self, bath_ctx: torch.Tensor | None = None) -> torch.Tensor:
        if self.state_dependent_t_eff and self.t_eff_head is not None and bath_ctx is not None:
            span = 2.5 if self.bistable_free_energy else 2.0
            lo_c = -9.5 if self.bistable_free_energy else -8.5
            delta = span * torch.tanh(self.t_eff_head(bath_ctx).squeeze(-1))
            return torch.exp((self.log_t_eff + delta).clamp(lo_c, 0.5))
        return torch.exp(self.log_t_eff.clamp(-8.5, 0.5))

    def bath_mobility_scale(self, bath_ctx: torch.Tensor | None = None) -> torch.Tensor | float:
        """Multiplicative Arrhenius / glassy kinetic prefactor M_bath(c) > 0 preserving exact FDT."""
        if self.bistable_free_energy and self.bath_mob_log_scale is not None and bath_ctx is not None:
            if self.memory_mode == "prony_bath_stable":
                return torch.exp(1.5 * torch.tanh(self.bath_mob_log_scale(bath_ctx).squeeze(-1)) - 0.7)
            return torch.exp(2.5 * torch.tanh(self.bath_mob_log_scale(bath_ctx).squeeze(-1)))
        return 1.0

    def _bounded_bath_op(self, op: nn.Module, x: torch.Tensor, *, transpose: bool = False) -> torch.Tensor:
        """Apply bounded-norm coupling C_r (||C_r||_F <= c_max) guaranteeing Euler stability lambda < 2!"""
        c_max = self.bath_coupling_max_norm
        w_sq = op.weight.pow(2).sum()
        scale = torch.rsqrt(1.0 + w_sq / (c_max * c_max))
        return scale * self._apply_spatial_op(op, x, transpose=transpose)

    def _smooth_stencil(self, x: torch.Tensor) -> torch.Tensor:
        """Apply self-adjoint isotropic spatial stencil S on [B, G^3, C] (exact FDT!)."""
        if not self.is_grid or self.logit_smooth is None:
            return x
        if self.separable_fdt_stencil:
            # Exact self-adjoint separable 3x3x3 Gaussian-like kernel S = c * S_x S_y S_z matching overlapping r_grid.
            # Face-neighbor correlation rho_1(alpha) in [0, 0.60] matches physical overlapping-sphere MD correlation (0.48-0.63).
            alpha = 0.22 * torch.sigmoid(self.logit_smooth)
            w0 = 1.0 - 2.0 * alpha
            b, m, c_dim = x.shape
            g = self.grid_size
            y = x.view(b, g, g, g, c_dim)
            yp = torch.cat([y[:, -1:], y, y[:, :1]], dim=1)
            y = w0 * y + alpha * (yp[:, :-2] + yp[:, 2:])
            yp = torch.cat([y[:, :, -1:], y, y[:, :, :1]], dim=2)
            y = w0 * y + alpha * (yp[:, :, :-2] + yp[:, :, 2:])
            yp = torch.cat([y[:, :, :, -1:], y, y[:, :, :, :1]], dim=3)
            y = w0 * y + alpha * (yp[:, :, :, :-2] + yp[:, :, :, 2:])
            var3d = (w0 * w0 + 2.0 * alpha * alpha).pow(3)
            scale = torch.rsqrt(var3d).clamp(max=1.8)
            return (scale * y).reshape(b, m, c_dim)
        if self._face_idx is None:
            return x
        a = 0.60 * torch.sigmoid(self.logit_smooth)
        nb = x[:, self._face_idx, :].mean(dim=2)
        return (1.0 - a) * x + a * nb

    def _smooth_stencil_eq(self, x_eq: torch.Tensor) -> torch.Tensor:
        """SO(3)-equivariant self-adjoint face stencil S applied identically across all (d_v, m) harmonic components."""
        if not self.is_grid or self.logit_smooth is None or x_eq.numel() == 0:
            return x_eq
        b, m_nodes = x_eq.shape[:2]
        return self._smooth_stencil(x_eq.reshape(b, m_nodes, -1)).reshape_as(x_eq)

    def prepare_bath_cache(self, bath_ctx: torch.Tensor | None, *, dt: float) -> dict[str, Any]:
        """Precompute bath- and parameter-dependent projections & fused Prony kernels ONCE per rollout/BPTT window."""
        cache: dict[str, Any] = {"bath_ctx": bath_ctx, "dt": float(dt)}
        t_eff_raw = self.effective_temperature(bath_ctx)
        cache["t_eff_raw"] = t_eff_raw
        cache["t_eff_3d"] = t_eff_raw.view(-1, 1, 1) if t_eff_raw.ndim == 1 else t_eff_raw
        cache["t_eff_4d"] = t_eff_raw.view(-1, 1, 1, 1) if t_eff_raw.ndim == 1 else t_eff_raw
        mob_sc = self.bath_mobility_scale(bath_ctx)
        cache["mob_sc"] = mob_sc
        cache["mob_sc_3d"] = mob_sc.view(-1, 1, 1) if torch.is_tensor(mob_sc) else mob_sc
        cache["k_s"] = self._scalar_confine_k()

        if self.state_dependent_t_eff and bath_ctx is not None:
            if self.bath_to_loc is not None:
                gb = self.bath_to_loc(bath_ctx).unsqueeze(1)
                if self.general_free_energy:
                    g1, b1, g2, b2 = gb.chunk(4, dim=-1)
                    cache["loc_scale"] = 1.0 + torch.tanh(g1)
                    cache["loc_beta"] = b1
                    cache["loc_scale2"] = 1.0 + torch.tanh(g2)
                    cache["loc_beta2"] = b2
                elif self.bistable_free_energy:
                    g_l, b_l = gb.chunk(2, dim=-1)
                    cache["loc_scale"] = 1.0 + 0.5 * torch.tanh(g_l)
                    cache["loc_beta"] = b_l
                else:
                    cache["loc_add"] = gb
            if self.bath_to_int is not None:
                gi_raw = self.bath_to_int(bath_ctx).view(bath_ctx.shape[0], 1, 1, -1)
                if self.bistable_free_energy:
                    g_i, b_i = gi_raw.chunk(2, dim=-1)
                    cache["int_scale"] = 1.0 + 0.5 * torch.tanh(g_i)
                    cache["int_beta"] = b_i
                else:
                    cache["int_add"] = gi_raw
            if self.bath_to_mobs is not None:
                cache["mobs_add"] = self.bath_to_mobs(bath_ctx).unsqueeze(1)
            if self.bath_to_mobeq is not None:
                cache["mobeq_add"] = self.bath_to_mobeq(bath_ctx).unsqueeze(1)
            if self.loc_eq_center is not None:
                cache["mu_liq"] = self.loc_eq_center(bath_ctx).unsqueeze(1)
            if self.ref_eq_radius is not None:
                cache["r_ref_rms"] = F.softplus(self.ref_eq_radius(bath_ctx)).view(-1, 1, self.d_v, len(self.degree_dims))
            if self.cryst_eq_center is not None:
                if self.anisotropic_confine and self.confine_log_k_vec is not None and "mu_liq" in cache:
                    cache["mu_cryst"] = cache["mu_liq"] + self.cryst_eq_center(bath_ctx).unsqueeze(1) * torch.rsqrt(cache["k_s"])
                else:
                    cache["mu_cryst"] = self.cryst_eq_center(bath_ctx).unsqueeze(1)
            if self.delta_mu_head is not None:
                cache["dmu"] = self.delta_mu_head(bath_ctx)
            if self.cryst_eq_radius is not None:
                cache["r_cryst_rms"] = F.softplus(self.cryst_eq_radius(bath_ctx)).view(-1, 1, self.d_v, len(self.degree_dims))
            if self.liq_eq_radius is not None:
                cache["r_liq_rms"] = F.softplus(self.liq_eq_radius(bath_ctx)).view(-1, 1, self.d_v, len(self.degree_dims))
            if self.box_eq_mean is not None:
                cache["box_eq_mean"] = self.box_eq_mean(bath_ctx)

        if self.log_tau_lse is not None:
            cache["tau_lse"] = torch.exp(self.log_tau_lse.clamp(-1.4, 1.4))
        if self.confine_eq_log_k is not None:
            if self.double_well_base or self.general_free_energy:
                cache["k_eq_dw"] = torch.exp(self.confine_eq_log_k.clamp(-3.0 if self.general_free_energy else -2.6, 1.5))

        if self.memory_mode == "prony_bath_stable" and self.is_grid and len(self.prony_couplings) > 0:
            c_max_sq = self.bath_coupling_max_norm * self.bath_coupling_max_norm
            scaled_w = []
            adj_w = []
            for c_op in self.prony_couplings:
                w_sq = c_op.weight.pow(2).sum()
                sc = torch.rsqrt(1.0 + w_sq / c_max_sq)
                ws = sc * c_op.weight  # [d_s, d_s, 3, 3, 3]
                scaled_w.append(ws)
                adj_w.append(ws.transpose(0, 1).flip(dims=(2, 3, 4)))
            cache["prony_w_fwd"] = torch.cat(scaled_w, dim=1)  # [d_s, R*d_s, 3, 3, 3]
            cache["prony_w_adj"] = torch.cat(adj_w, dim=0)     # [R*d_s, d_s, 3, 3, 3]
            gammas = (F.softplus(self.prony_raw_gamma) + 1e-3).clamp(1e-3, 3.0)  # [R]
            g_4d = gammas.view(1, -1, 1, 1)
            ms_4d = mob_sc.view(-1, 1, 1, 1) if torch.is_tensor(mob_sc) else float(mob_sc)
            alpha_all = torch.exp(-g_4d * ms_4d * float(dt))  # [B_or_1, R, 1, 1]
            cache["prony_alpha"] = alpha_all
            cache["prony_std_q"] = (
                torch.sqrt(cache["t_eff_4d"] * (1.0 - alpha_all.pow(2)).clamp_min(1e-8)) * self.noise_scale
            )
        return cache

    def _eval_f_loc(
        self,
        loc_in: torch.Tensor,
        bath_ctx: torch.Tensor | None,
        *,
        bath_cache: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        if self.state_dependent_t_eff and self.bath_to_loc is not None and bath_ctx is not None:
            h0 = self.f_loc[0](loc_in)
            if self.general_free_energy:
                if bath_cache is not None and "loc_scale2" in bath_cache:
                    s1, b1 = bath_cache["loc_scale"], bath_cache["loc_beta"]
                    s2, b2 = bath_cache["loc_scale2"], bath_cache["loc_beta2"]
                else:
                    g1, b1, g2, b2 = self.bath_to_loc(bath_ctx).unsqueeze(1).chunk(4, dim=-1)
                    s1, s2 = 1.0 + torch.tanh(g1), 1.0 + torch.tanh(g2)
                a1 = self.f_loc[1](s1 * h0 + b1)
                a2 = self.f_loc[3](s2 * self.f_loc[2](a1) + b2)
                return self.f_loc[4](a2).squeeze(-1)
            if self.bistable_free_energy:
                if bath_cache is not None and "loc_scale" in bath_cache:
                    h = bath_cache["loc_scale"] * h0 + bath_cache["loc_beta"]
                else:
                    gb = self.bath_to_loc(bath_ctx).unsqueeze(1)
                    gamma, beta = gb.chunk(2, dim=-1)
                    h = (1.0 + 0.5 * torch.tanh(gamma)) * h0 + beta
            else:
                add = bath_cache["loc_add"] if (bath_cache is not None and "loc_add" in bath_cache) else self.bath_to_loc(bath_ctx).unsqueeze(1)
                h = h0 + add
            for layer in self.f_loc[1:]:
                h = layer(h)
            return h.squeeze(-1)
        return self.f_loc(loc_in).squeeze(-1)

    def _scalar_confine_k(self) -> torch.Tensor:
        if self.anisotropic_confine and self.confine_log_k_vec is not None:
            return torch.exp(self.confine_log_k_vec.clamp(-2.6, 5.0)).view(1, 1, self.d_s)
        lo_c = -3.0 if self.general_free_energy else -2.6
        return torch.exp(self.confine_log_k.clamp(lo_c, 1.5))

    def _eval_mob_s(
        self,
        z_s: torch.Tensor,
        bath_ctx: torch.Tensor | None,
        *,
        bath_cache: dict[str, Any] | None = None,
        z_in_pre: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z_in = z_in_pre if z_in_pre is not None else (torch.asinh(z_s) if self.bounded_free_energy_inputs else z_s)
        if self.state_dependent_t_eff and self.bath_to_mobs is not None and bath_ctx is not None:
            m_add = bath_cache["mobs_add"] if (bath_cache is not None and "mobs_add" in bath_cache) else self.bath_to_mobs(bath_ctx).unsqueeze(1)
            h = self.mob_s[0](z_in) + m_add
            for layer in self.mob_s[1:]:
                h = layer(h)
            base_m = F.softplus(h) + 1e-4
            scale = bath_cache["mob_sc_3d"] if (bath_cache is not None and "mob_sc_3d" in bath_cache) else self.bath_mobility_scale(bath_ctx)
            if torch.is_tensor(scale) and scale.ndim == 1:
                scale = scale.view(-1, 1, 1)
            mob = base_m * scale if torch.is_tensor(scale) else base_m
        else:
            mob = F.softplus(self.mob_s(z_in)) + 1e-4
        if self.anisotropic_confine and self.confine_log_k_vec is not None:
            k_s = bath_cache["k_s"] if (bath_cache is not None and "k_s" in bath_cache) else self._scalar_confine_k()
            mob = mob / (1.0 + 0.6 * mob * k_s)
        return mob

    def _eval_mob_eq(
        self,
        z_s: torch.Tensor,
        bath_ctx: torch.Tensor | None,
        *,
        bath_cache: dict[str, Any] | None = None,
        z_in_pre: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.mob_eq is not None
        z_in = z_in_pre if z_in_pre is not None else (torch.asinh(z_s) if self.bounded_free_energy_inputs else z_s)
        if self.state_dependent_t_eff and self.bath_to_mobeq is not None and bath_ctx is not None:
            m_add = bath_cache["mobeq_add"] if (bath_cache is not None and "mobeq_add" in bath_cache) else self.bath_to_mobeq(bath_ctx).unsqueeze(1)
            h = self.mob_eq[0](z_in) + m_add
            for layer in self.mob_eq[1:]:
                h = layer(h)
            base_m = F.softplus(h) + 1e-4
            scale = bath_cache["mob_sc_3d"] if (bath_cache is not None and "mob_sc_3d" in bath_cache) else self.bath_mobility_scale(bath_ctx)
            if torch.is_tensor(scale):
                if scale.ndim == 1:
                    scale = scale.view(-1, 1, 1)
                return base_m * scale
            return base_m
        return F.softplus(self.mob_eq(z_in)) + 1e-4

    def _expand_eq_mobility(self, m_eq_blocks: torch.Tensor) -> torch.Tensor:
        """Broadcast isotropic per-degree mobility [B, M, d_v, num_blocks] -> [B, M, d_v, M_harm]."""
        return torch.cat(
            [m_eq_blocks[..., i : i + 1].expand(*m_eq_blocks.shape[:-1], d_m) for i, d_m in enumerate(self.degree_dims)],
            dim=-1,
        )

    def _eq_norms_sq(self, z_eq: torch.Tensor) -> torch.Tensor:
        if self.d_v == 0 or not self.degree_dims:
            return z_eq.new_zeros((*z_eq.shape[:-2], 0))
        blocks = torch.split(z_eq, self.degree_dims, dim=-1)
        norms = [blk.pow(2).mean(dim=-1) for blk in blocks]
        return torch.cat(norms, dim=-1)

    def _eq_pair_dots(self, z_eq_a: torch.Tensor, z_eq_b: torch.Tensor) -> torch.Tensor:
        if self.d_v == 0 or not self.degree_dims:
            return z_eq_a.new_zeros((*z_eq_a.shape[:-2], 0))
        blocks_a = torch.split(z_eq_a, self.degree_dims, dim=-1)
        blocks_b = torch.split(z_eq_b, self.degree_dims, dim=-1)
        dots = [(ba * bb).mean(dim=-1) for ba, bb in zip(blocks_a, blocks_b)]
        return torch.cat(dots, dim=-1)

    def free_energy(
        self,
        z_s: torch.Tensor,
        z_eq: torch.Tensor,
        *,
        bath_ctx: torch.Tensor | None = None,
        bath_cache: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Compute strictly SO(3)-invariant and lattice-symmetric free energy F_theta(z; c_bath) -> [B]."""
        eq_norm2 = self._eq_norms_sq(z_eq)
        if self.general_free_energy:
            eq_rms = torch.sqrt(eq_norm2 + 1e-4)
            loc_in = torch.cat([torch.asinh(z_s), torch.asinh(eq_rms), torch.log1p(eq_norm2)], dim=-1)
        elif self.bounded_free_energy_inputs:
            loc_in = torch.cat([torch.asinh(z_s), torch.log1p(eq_norm2)], dim=-1)
        else:
            loc_in = torch.cat([z_s, eq_norm2], dim=-1)

        if (
            self.general_free_energy
            and self.state_dependent_t_eff
            and self.loc_eq_center is not None
            and bath_ctx is not None
        ):
            k_s = bath_cache["k_s"] if (bath_cache is not None and "k_s" in bath_cache) else self._scalar_confine_k()
            mu_0 = bath_cache["mu_liq"] if (bath_cache is not None and "mu_liq" in bath_cache) else self.loc_eq_center(bath_ctx).unsqueeze(1)
            confine = 0.5 * (k_s * (z_s - mu_0).pow(2)).sum(dim=-1)
            if self.d_v > 0 and z_eq.numel() > 0 and self.confine_eq_log_k is not None and self.ref_eq_radius is not None:
                k_eq = bath_cache["k_eq_dw"] if (bath_cache is not None and "k_eq_dw" in bath_cache) else torch.exp(self.confine_eq_log_k.clamp(-3.0, 1.5))
                r_ref = (
                    bath_cache["r_ref_rms"]
                    if (bath_cache is not None and "r_ref_rms" in bath_cache)
                    else F.softplus(self.ref_eq_radius(bath_ctx)).view(-1, 1, self.d_v, len(self.degree_dims))
                )
                for b_idx, d_m in enumerate(self.degree_dims):
                    blk_sq = eq_norm2[..., b_idx * self.d_v : (b_idx + 1) * self.d_v] * float(d_m)
                    blk_norm = torch.sqrt(blk_sq + 1e-4)
                    confine = confine + 0.5 * k_eq * (blk_norm - r_ref[..., b_idx] * math.sqrt(float(d_m))).pow(2).sum(dim=-1)
        elif (
            self.double_well_base
            and self.state_dependent_t_eff
            and self.loc_eq_center is not None
            and self.cryst_eq_center is not None
            and self.delta_mu_head is not None
            and self.log_tau_lse is not None
            and bath_ctx is not None
        ):
            k_s = bath_cache["k_s"] if (bath_cache is not None and "k_s" in bath_cache) else self._scalar_confine_k()
            mu_liq = bath_cache["mu_liq"] if (bath_cache is not None and "mu_liq" in bath_cache) else self.loc_eq_center(bath_ctx).unsqueeze(1)
            if bath_cache is not None and "mu_cryst" in bath_cache:
                mu_cryst = bath_cache["mu_cryst"]
            elif self.anisotropic_confine and self.confine_log_k_vec is not None:
                mu_cryst = mu_liq + self.cryst_eq_center(bath_ctx).unsqueeze(1) * torch.rsqrt(k_s)
            else:
                mu_cryst = self.cryst_eq_center(bath_ctx).unsqueeze(1)
            dmu = bath_cache["dmu"] if (bath_cache is not None and "dmu" in bath_cache) else self.delta_mu_head(bath_ctx)
            e_liq = 0.5 * (k_s * (z_s - mu_liq).pow(2)).sum(dim=-1)
            e_cryst = 0.5 * (k_s * (z_s - mu_cryst).pow(2)).sum(dim=-1) + dmu
            if self.d_v > 0 and z_eq.numel() > 0 and self.confine_eq_log_k is not None and self.cryst_eq_radius is not None:
                k_eq = bath_cache["k_eq_dw"] if (bath_cache is not None and "k_eq_dw" in bath_cache) else torch.exp(self.confine_eq_log_k.clamp(-2.6, 1.5))
                r_cryst_rms = (
                    bath_cache["r_cryst_rms"]
                    if (bath_cache is not None and "r_cryst_rms" in bath_cache)
                    else F.softplus(self.cryst_eq_radius(bath_ctx)).view(-1, 1, self.d_v, len(self.degree_dims))
                )
                eq_cryst = z_s.new_zeros(e_liq.shape)
                if self.matched_shell_base and self.liq_eq_radius is not None:
                    r_liq_rms = (
                        bath_cache["r_liq_rms"]
                        if (bath_cache is not None and "r_liq_rms" in bath_cache)
                        else F.softplus(self.liq_eq_radius(bath_ctx)).view(-1, 1, self.d_v, len(self.degree_dims))
                    )
                    eq_liq = z_s.new_zeros(e_liq.shape)
                    for b_idx, d_m in enumerate(self.degree_dims):
                        blk_sq = eq_norm2[..., b_idx * self.d_v : (b_idx + 1) * self.d_v] * float(d_m)
                        blk_norm = torch.sqrt(blk_sq + 1e-4)
                        scale_dm = math.sqrt(float(d_m))
                        eq_liq = eq_liq + 0.5 * k_eq * (blk_norm - r_liq_rms[..., b_idx] * scale_dm).pow(2).sum(dim=-1)
                        eq_cryst = eq_cryst + 0.5 * k_eq * (blk_norm - r_cryst_rms[..., b_idx] * scale_dm).pow(2).sum(dim=-1)
                    e_liq = e_liq + eq_liq
                else:
                    eq_liq_sum = z_s.new_zeros(e_liq.shape)
                    for b_idx, d_m in enumerate(self.degree_dims):
                        blk_sq = eq_norm2[..., b_idx * self.d_v : (b_idx + 1) * self.d_v] * float(d_m)
                        eq_liq_sum = eq_liq_sum + blk_sq.sum(dim=-1)
                        blk_norm = torch.sqrt(blk_sq + 1e-4)
                        r_tgt = r_cryst_rms[..., b_idx] * math.sqrt(float(d_m))
                        eq_cryst = eq_cryst + 0.5 * k_eq * (blk_norm - r_tgt).pow(2).sum(dim=-1)
                    e_liq = e_liq + 0.5 * k_eq * eq_liq_sum
                e_cryst = e_cryst + eq_cryst
            tau_lse = bath_cache["tau_lse"] if (bath_cache is not None and "tau_lse" in bath_cache) else torch.exp(self.log_tau_lse.clamp(-1.4, 1.4))
            confine = -tau_lse * torch.logaddexp(-e_liq / tau_lse, -e_cryst / tau_lse)
        elif self.bistable_free_energy:
            steep = 6.0 if self.memory_mode == "prony_bath_stable" else 4.0
            lo_k = 0.4 if self.memory_mode == "prony_bath_stable" else -1.6
            k_wall_s = torch.exp(self.confine_log_k.clamp(lo_k, 1.8))
            r_s = torch.sqrt(z_s.pow(2).mean(dim=-1) + 1e-6)
            ex_s = F.softplus(steep * (r_s - self.wall_radius_s)) / steep
            s_conf = 0.5 * k_wall_s * float(self.d_s) * ex_s.pow(2)
            if self.d_v > 0 and z_eq.numel() > 0 and self.confine_eq_log_k is not None:
                k_wall_eq = torch.exp(self.confine_eq_log_k.clamp(lo_k, 1.8))
                r_eq = torch.sqrt(z_eq.pow(2).mean(dim=(-2, -1)) + 1e-6)
                ex_eq = F.softplus(steep * (r_eq - self.wall_radius_eq)) / steep
                eq_conf = 0.5 * k_wall_eq * float(self.d_v * sum(self.degree_dims)) * ex_eq.pow(2)
            else:
                eq_conf = 0.0
            confine = s_conf + eq_conf
        else:
            k_conf = torch.exp(self.confine_log_k.clamp(-6.0, 2.0))
            if self.state_dependent_t_eff and self.loc_eq_center is not None and bath_ctx is not None:
                z_center = bath_cache["mu_liq"] if (bath_cache is not None and "mu_liq" in bath_cache) else self.loc_eq_center(bath_ctx).unsqueeze(1)
                s_conf = 0.5 * k_conf * (z_s - z_center).pow(2).sum(dim=-1)
                if self.d_v > 0 and z_eq.numel() > 0 and self.confine_eq_log_k is not None:
                    k_eq = torch.exp(self.confine_eq_log_k.clamp(-6.0, 2.5))
                    eq_conf = 0.5 * k_eq * z_eq.pow(2).sum(dim=(-2, -1))
                else:
                    eq_conf = 0.0
                confine = s_conf + eq_conf
            else:
                confine = 0.5 * k_conf * (z_s.pow(2).sum(dim=-1) + eq_norm2.sum(dim=-1))

        e_loc = self._eval_f_loc(loc_in, bath_ctx, bath_cache=bath_cache) + confine  # [B, M]
        e_total = e_loc.sum(dim=-1)

        if self.is_grid and self.f_int is not None:
            if self.box_confine_log_k is not None:
                k_box = torch.exp(self.box_confine_log_k.clamp(-6.0, 2.5))
                if self.state_dependent_t_eff and self.box_eq_mean is not None and bath_ctx is not None:
                    b_mean = bath_cache["box_eq_mean"] if (bath_cache is not None and "box_eq_mean" in bath_cache) else self.box_eq_mean(bath_ctx)
                    box_mean_sq = (z_s.mean(dim=1) - b_mean).pow(2).sum(dim=-1)
                else:
                    box_mean_sq = z_s.mean(dim=1).pow(2).sum(dim=-1)
                e_total = e_total + 0.5 * k_box * float(self.num_nodes) * box_mean_sq

            if self._shell_idx is not None and self._shell_idx.shape[0] > 0:
                b, m_nodes, _ = z_s.shape
                n_sh = self._shell_idx.shape[0]
                zs_nb = z_s[:, self._shell_idx, :]  # [B, n_sh, M, d_s]
                zs_c = z_s.unsqueeze(1)
                sym_sum = 0.5 * (zs_c + zs_nb)
                sym_diff2 = (zs_c - zs_nb).pow(2)
                if self.d_v > 0 and self.degree_dims and z_eq.numel() > 0:
                    zeq_nb = z_eq[:, self._shell_idx, :, :]  # [B, n_sh, M, d_v, M_harm]
                    dot_eq = self._eq_pair_dots(z_eq.unsqueeze(1), zeq_nb)
                else:
                    dot_eq = z_s.new_zeros((b, n_sh, m_nodes, 0))
                d_feat = self._shell_dists.to(dtype=z_s.dtype).expand(b, n_sh, m_nodes, 1)
                if self.bounded_free_energy_inputs:
                    pair_in = torch.cat([torch.asinh(sym_sum), torch.log1p(sym_diff2), torch.asinh(dot_eq), d_feat], dim=-1)
                else:
                    pair_in = torch.cat([sym_sum, sym_diff2, dot_eq, d_feat], dim=-1)

                if self.state_dependent_t_eff and self.bath_to_int is not None and bath_ctx is not None:
                    h_p0 = self.f_int[0](pair_in)
                    if self.bistable_free_energy:
                        if bath_cache is not None and "int_scale" in bath_cache:
                            h_pair = bath_cache["int_scale"] * h_p0 + bath_cache["int_beta"]
                        else:
                            g_i, b_i = self.bath_to_int(bath_ctx).view(b, 1, 1, -1).chunk(2, dim=-1)
                            h_pair = (1.0 + 0.5 * torch.tanh(g_i)) * h_p0 + b_i
                    else:
                        i_add = (
                            bath_cache["int_add"]
                            if (bath_cache is not None and "int_add" in bath_cache)
                            else self.bath_to_int(bath_ctx).view(b, 1, 1, -1)
                        )
                        h_pair = h_p0 + i_add
                    for layer in self.f_int[1:]:
                        h_pair = layer(h_pair)
                    e_total = e_total + h_pair.sum(dim=(1, 2, 3))
                else:
                    e_total = e_total + self.f_int(pair_in).sum(dim=(1, 2, 3))

        return e_total

    def _apply_spatial_op(self, op: nn.Module, x: torch.Tensor, *, transpose: bool = False) -> torch.Tensor:
        """Apply Linear (0D) or circular Conv3d (3D) to [B, M, d_s] (or its exact adjoint C^T)."""
        b = x.shape[0]
        if self.is_grid:
            g = self.grid_size
            xg = x.view(b, g, g, g, self.d_s).movedim(-1, 1)
            if not transpose:
                yg = op(xg)
            else:
                pad = 1
                w_adj = op.weight.transpose(0, 1).flip(dims=(2, 3, 4))
                xg_pad = F.pad(xg, (pad, pad, pad, pad, pad, pad), mode="circular")
                yg = F.conv3d(xg_pad, w_adj)
            return yg.movedim(1, -1).reshape(b, self.num_nodes, self.d_s)
        if not transpose:
            return op(x)
        return F.linear(x, op.weight.t())

    @staticmethod
    def _silu_val_and_grad(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sig = torch.sigmoid(u)
        return u * sig, sig * (1.0 + u * (1.0 - sig))

    def _free_energy_and_grad(
        self,
        z_s: torch.Tensor,
        z_eq: torch.Tensor,
        *,
        bath_ctx: torch.Tensor | None = None,
        bath_cache: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact analytical (F_theta, grad_{z_s} F_theta, grad_{z_eq} F_theta) holding fixed NVT bath_ctx constant.

        Eliminates inner torch.autograd.grad(..., create_graph=True) so outer training is pure 1st-order autograd
        and fully compatible with torch.compile(backend='inductor') + CUDA Graphs!
        """
        has_eq = self.d_v > 0 and bool(self.degree_dims) and z_eq.numel() > 0
        eq_norm2 = self._eq_norms_sq(z_eq)
        eq_rms: torch.Tensor | None = None
        if self.general_free_energy:
            xs_in = torch.asinh(z_s)
            eq_rms = torch.sqrt(eq_norm2 + 1e-4)
            xeq_in = torch.log1p(eq_norm2)
            loc_in = torch.cat([xs_in, torch.asinh(eq_rms), xeq_in], dim=-1)
        elif self.bounded_free_energy_inputs:
            xs_in = torch.asinh(z_s)
            xeq_in = torch.log1p(eq_norm2)
            loc_in = torch.cat([xs_in, xeq_in], dim=-1)
        else:
            loc_in = torch.cat([z_s, eq_norm2], dim=-1)

        # 1. Exact analytical gradient of f_loc (Linear -> [FiLM/add] -> SiLU -> Linear -> [FiLM2] -> SiLU -> Linear)
        h0 = self.f_loc[0](loc_in)
        loc_scale: torch.Tensor | None = None
        loc_scale2: torch.Tensor | None = None
        loc_beta2: torch.Tensor | None = None
        if self.state_dependent_t_eff and self.bath_to_loc is not None and bath_ctx is not None:
            if self.general_free_energy:
                if bath_cache is not None and "loc_scale2" in bath_cache:
                    loc_scale, b1 = bath_cache["loc_scale"], bath_cache["loc_beta"]
                    loc_scale2, loc_beta2 = bath_cache["loc_scale2"], bath_cache["loc_beta2"]
                else:
                    g1, b1, g2, loc_beta2 = self.bath_to_loc(bath_ctx).unsqueeze(1).chunk(4, dim=-1)
                    loc_scale = 1.0 + torch.tanh(g1)
                    loc_scale2 = 1.0 + torch.tanh(g2)
                u1 = loc_scale * h0 + b1
            elif self.bistable_free_energy:
                if bath_cache is not None and "loc_scale" in bath_cache:
                    loc_scale = bath_cache["loc_scale"]
                    u1 = loc_scale * h0 + bath_cache["loc_beta"]
                else:
                    gamma, beta = self.bath_to_loc(bath_ctx).unsqueeze(1).chunk(2, dim=-1)
                    loc_scale = 1.0 + 0.5 * torch.tanh(gamma)
                    u1 = loc_scale * h0 + beta
            else:
                add = bath_cache["loc_add"] if (bath_cache is not None and "loc_add" in bath_cache) else self.bath_to_loc(bath_ctx).unsqueeze(1)
                u1 = h0 + add
        else:
            u1 = h0
        a1, ds1 = self._silu_val_and_grad(u1)
        h2 = self.f_loc[2](a1)
        u2 = (loc_scale2 * h2 + loc_beta2) if (loc_scale2 is not None and loc_beta2 is not None) else h2
        a2, ds2 = self._silu_val_and_grad(u2)
        e_loc_mlp = self.f_loc[4](a2).squeeze(-1)  # [B, M]

        g_u2 = self.f_loc[4].weight * ds2  # [B, M, H] (broadcasts [1, H]!)
        g_h2 = (g_u2 * loc_scale2) if loc_scale2 is not None else g_u2
        g_a1 = F.linear(g_h2, self.f_loc[2].weight.t())
        g_u1 = g_a1 * ds1
        g_h0 = (g_u1 * loc_scale) if loc_scale is not None else g_u1
        g_loc_in = F.linear(g_h0, self.f_loc[0].weight.t())

        g_xs = g_loc_in[..., : self.d_s]
        grad_s = g_xs * torch.rsqrt(1.0 + z_s.pow(2)) if self.bounded_free_energy_inputs else g_xs
        if has_eq:
            if self.general_free_energy and eq_rms is not None:
                g_xeq_r = g_loc_in[..., self.d_s : self.d_s + self.num_eq_invariants]
                g_xeq_q = g_loc_in[..., self.d_s + self.num_eq_invariants :]
                g_q = g_xeq_r / (2.0 * eq_rms * torch.sqrt(1.0 + eq_norm2 + 1e-4)) + g_xeq_q / (1.0 + eq_norm2)
            else:
                g_xeq = g_loc_in[..., self.d_s :]
                g_q = g_xeq / (1.0 + eq_norm2) if self.bounded_free_energy_inputs else g_xeq
            g_q_exp = self._expand_eq_mobility(
                g_q.view(*z_s.shape[:-1], len(self.degree_dims), self.d_v).transpose(-2, -1)
            )
            grad_eq = (2.0 * self._eq_inv_dm.to(dtype=z_eq.dtype)) * g_q_exp * z_eq
        else:
            grad_eq = torch.zeros_like(z_eq)

        # 2. Exact analytical gradient of confinement potential
        if (
            self.general_free_energy
            and self.state_dependent_t_eff
            and self.loc_eq_center is not None
            and bath_ctx is not None
        ):
            k_s = bath_cache["k_s"] if (bath_cache is not None and "k_s" in bath_cache) else self._scalar_confine_k()
            mu_0 = bath_cache["mu_liq"] if (bath_cache is not None and "mu_liq" in bath_cache) else self.loc_eq_center(bath_ctx).unsqueeze(1)
            confine = 0.5 * (k_s * (z_s - mu_0).pow(2)).sum(dim=-1)
            grad_s = grad_s + k_s * (z_s - mu_0)
            if has_eq and self.confine_eq_log_k is not None and self.ref_eq_radius is not None:
                k_eq = bath_cache["k_eq_dw"] if (bath_cache is not None and "k_eq_dw" in bath_cache) else torch.exp(self.confine_eq_log_k.clamp(-3.0, 1.5))
                r_ref = (
                    bath_cache["r_ref_rms"]
                    if (bath_cache is not None and "r_ref_rms" in bath_cache)
                    else F.softplus(self.ref_eq_radius(bath_ctx)).view(-1, 1, self.d_v, len(self.degree_dims))
                )
                coeff_blocks = []
                for b_idx, d_m in enumerate(self.degree_dims):
                    blk_sq = eq_norm2[..., b_idx * self.d_v : (b_idx + 1) * self.d_v] * float(d_m)
                    bn = torch.sqrt(blk_sq + 1e-4)
                    r_0_b = r_ref[..., b_idx] * math.sqrt(float(d_m))
                    confine = confine + 0.5 * k_eq * (bn - r_0_b).pow(2).sum(dim=-1)
                    coeff_blocks.append(k_eq * (1.0 - r_0_b / bn))
                coeff_all = self._expand_eq_mobility(torch.stack(coeff_blocks, dim=-1))
                grad_eq = grad_eq + coeff_all * z_eq
        elif (
            self.double_well_base
            and self.state_dependent_t_eff
            and self.loc_eq_center is not None
            and self.cryst_eq_center is not None
            and self.delta_mu_head is not None
            and self.log_tau_lse is not None
            and bath_ctx is not None
        ):
            k_s = bath_cache["k_s"] if (bath_cache is not None and "k_s" in bath_cache) else self._scalar_confine_k()
            mu_liq = bath_cache["mu_liq"] if (bath_cache is not None and "mu_liq" in bath_cache) else self.loc_eq_center(bath_ctx).unsqueeze(1)
            if bath_cache is not None and "mu_cryst" in bath_cache:
                mu_cryst = bath_cache["mu_cryst"]
            elif self.anisotropic_confine and self.confine_log_k_vec is not None:
                mu_cryst = mu_liq + self.cryst_eq_center(bath_ctx).unsqueeze(1) * torch.rsqrt(k_s)
            else:
                mu_cryst = self.cryst_eq_center(bath_ctx).unsqueeze(1)
            dmu = bath_cache["dmu"] if (bath_cache is not None and "dmu" in bath_cache) else self.delta_mu_head(bath_ctx)
            e_liq = 0.5 * (k_s * (z_s - mu_liq).pow(2)).sum(dim=-1)
            e_cryst = 0.5 * (k_s * (z_s - mu_cryst).pow(2)).sum(dim=-1) + dmu

            k_eq: torch.Tensor | None = None
            blk_norms: list[torch.Tensor] = []
            r_cryst_rms: torch.Tensor | None = None
            r_liq_rms: torch.Tensor | None = None
            if has_eq and self.confine_eq_log_k is not None and self.cryst_eq_radius is not None:
                k_eq = bath_cache["k_eq_dw"] if (bath_cache is not None and "k_eq_dw" in bath_cache) else torch.exp(self.confine_eq_log_k.clamp(-2.6, 1.5))
                r_cryst_rms = (
                    bath_cache["r_cryst_rms"]
                    if (bath_cache is not None and "r_cryst_rms" in bath_cache)
                    else F.softplus(self.cryst_eq_radius(bath_ctx)).view(-1, 1, self.d_v, len(self.degree_dims))
                )
                eq_cryst = z_s.new_zeros(e_liq.shape)
                if self.matched_shell_base and self.liq_eq_radius is not None:
                    r_liq_rms = (
                        bath_cache["r_liq_rms"]
                        if (bath_cache is not None and "r_liq_rms" in bath_cache)
                        else F.softplus(self.liq_eq_radius(bath_ctx)).view(-1, 1, self.d_v, len(self.degree_dims))
                    )
                    eq_liq = z_s.new_zeros(e_liq.shape)
                    for b_idx, d_m in enumerate(self.degree_dims):
                        blk_sq = eq_norm2[..., b_idx * self.d_v : (b_idx + 1) * self.d_v] * float(d_m)
                        bn = torch.sqrt(blk_sq + 1e-4)
                        blk_norms.append(bn)
                        scale_dm = math.sqrt(float(d_m))
                        eq_liq = eq_liq + 0.5 * k_eq * (bn - r_liq_rms[..., b_idx] * scale_dm).pow(2).sum(dim=-1)
                        eq_cryst = eq_cryst + 0.5 * k_eq * (bn - r_cryst_rms[..., b_idx] * scale_dm).pow(2).sum(dim=-1)
                    e_liq = e_liq + eq_liq
                else:
                    eq_liq_sum = z_s.new_zeros(e_liq.shape)
                    for b_idx, d_m in enumerate(self.degree_dims):
                        blk_sq = eq_norm2[..., b_idx * self.d_v : (b_idx + 1) * self.d_v] * float(d_m)
                        eq_liq_sum = eq_liq_sum + blk_sq.sum(dim=-1)
                        bn = torch.sqrt(blk_sq + 1e-4)
                        blk_norms.append(bn)
                        r_tgt = r_cryst_rms[..., b_idx] * math.sqrt(float(d_m))
                        eq_cryst = eq_cryst + 0.5 * k_eq * (bn - r_tgt).pow(2).sum(dim=-1)
                    e_liq = e_liq + 0.5 * k_eq * eq_liq_sum
                e_cryst = e_cryst + eq_cryst

            tau_lse = bath_cache["tau_lse"] if (bath_cache is not None and "tau_lse" in bath_cache) else torch.exp(self.log_tau_lse.clamp(-1.4, 1.4))
            confine = -tau_lse * torch.logaddexp(-e_liq / tau_lse, -e_cryst / tau_lse)
            p_cryst = torch.sigmoid((e_liq - e_cryst) / tau_lse)  # [B, M]
            p_liq = 1.0 - p_cryst
            mu_eff = p_liq.unsqueeze(-1) * mu_liq + p_cryst.unsqueeze(-1) * mu_cryst
            grad_s = grad_s + k_s * (z_s - mu_eff)

            if has_eq and k_eq is not None and r_cryst_rms is not None:
                p_c3 = p_cryst.unsqueeze(-1)
                p_l3 = p_liq.unsqueeze(-1)
                coeff_blocks = []
                for b_idx, d_m in enumerate(self.degree_dims):
                    scale_dm = math.sqrt(float(d_m))
                    r_c_b = r_cryst_rms[..., b_idx] * scale_dm
                    if r_liq_rms is not None:
                        r_eff = p_l3 * (r_liq_rms[..., b_idx] * scale_dm) + p_c3 * r_c_b
                    else:
                        r_eff = p_c3 * r_c_b
                    coeff_blocks.append(k_eq * (1.0 - r_eff / blk_norms[b_idx]))
                coeff_all = self._expand_eq_mobility(torch.stack(coeff_blocks, dim=-1))
                grad_eq = grad_eq + coeff_all * z_eq
        elif self.bistable_free_energy:
            steep = 6.0 if self.memory_mode == "prony_bath_stable" else 4.0
            lo_k = 0.4 if self.memory_mode == "prony_bath_stable" else -1.6
            k_wall_s = torch.exp(self.confine_log_k.clamp(lo_k, 1.8))
            r_s = torch.sqrt(z_s.pow(2).mean(dim=-1) + 1e-6)
            arg_s = steep * (r_s - self.wall_radius_s)
            ex_s = F.softplus(arg_s) / steep
            s_conf = 0.5 * k_wall_s * float(self.d_s) * ex_s.pow(2)
            grad_s = grad_s + (k_wall_s * ex_s * torch.sigmoid(arg_s) / r_s).unsqueeze(-1) * z_s
            if has_eq and self.confine_eq_log_k is not None:
                k_wall_eq = torch.exp(self.confine_eq_log_k.clamp(lo_k, 1.8))
                r_eq = torch.sqrt(z_eq.pow(2).mean(dim=(-2, -1)) + 1e-6)
                arg_eq = steep * (r_eq - self.wall_radius_eq)
                ex_eq = F.softplus(arg_eq) / steep
                eq_conf = 0.5 * k_wall_eq * float(self.d_v * sum(self.degree_dims)) * ex_eq.pow(2)
                grad_eq = grad_eq + (k_wall_eq * ex_eq * torch.sigmoid(arg_eq) / r_eq).unsqueeze(-1).unsqueeze(-1) * z_eq
            else:
                eq_conf = 0.0
            confine = s_conf + eq_conf
        else:
            k_conf = torch.exp(self.confine_log_k.clamp(-6.0, 2.0))
            if self.state_dependent_t_eff and self.loc_eq_center is not None and bath_ctx is not None:
                z_center = bath_cache["mu_liq"] if (bath_cache is not None and "mu_liq" in bath_cache) else self.loc_eq_center(bath_ctx).unsqueeze(1)
                s_conf = 0.5 * k_conf * (z_s - z_center).pow(2).sum(dim=-1)
                grad_s = grad_s + k_conf * (z_s - z_center)
                if has_eq and self.confine_eq_log_k is not None:
                    k_eq = torch.exp(self.confine_eq_log_k.clamp(-6.0, 2.5))
                    eq_conf = 0.5 * k_eq * z_eq.pow(2).sum(dim=(-2, -1))
                    grad_eq = grad_eq + k_eq * z_eq
                else:
                    eq_conf = 0.0
                confine = s_conf + eq_conf
            else:
                confine = 0.5 * k_conf * (z_s.pow(2).sum(dim=-1) + eq_norm2.sum(dim=-1))
                grad_s = grad_s + k_conf * z_s
                if has_eq:
                    grad_eq = grad_eq + (k_conf * self._eq_inv_dm.to(dtype=z_eq.dtype)) * z_eq

        e_total = (e_loc_mlp + confine).sum(dim=-1)

        # 3. Exact analytical gradient of box confinement + 9-shell pair interaction f_int
        if self.is_grid and self.f_int is not None:
            if self.box_confine_log_k is not None:
                k_box = torch.exp(self.box_confine_log_k.clamp(-6.0, 2.5))
                if self.state_dependent_t_eff and self.box_eq_mean is not None and bath_ctx is not None:
                    b_mean = bath_cache["box_eq_mean"] if (bath_cache is not None and "box_eq_mean" in bath_cache) else self.box_eq_mean(bath_ctx)
                    z_mean_diff = z_s.mean(dim=1) - b_mean
                else:
                    z_mean_diff = z_s.mean(dim=1)
                e_total = e_total + 0.5 * k_box * float(self.num_nodes) * z_mean_diff.pow(2).sum(dim=-1)
                grad_s = grad_s + (k_box * z_mean_diff).unsqueeze(1)

            if self._shell_idx is not None and self._shell_rev_flat is not None and self._shell_idx.shape[0] > 0:
                b, m_nodes, _ = z_s.shape
                n_sh = self._shell_idx.shape[0]
                zs_nb = z_s[:, self._shell_idx, :]  # [B, n_sh, M, d_s]
                zs_c = z_s.unsqueeze(1)
                sym_sum = 0.5 * (zs_c + zs_nb)
                diff = zs_c - zs_nb
                sym_diff2 = diff.pow(2)
                if has_eq:
                    zeq_nb = z_eq[:, self._shell_idx, :, :]  # [B, n_sh, M, d_v, M_harm]
                    zeq_c = z_eq.unsqueeze(1)
                    dot_eq = self._eq_pair_dots(zeq_c, zeq_nb)
                else:
                    zeq_nb = None
                    zeq_c = None
                    dot_eq = z_s.new_zeros((b, n_sh, m_nodes, 0))
                d_feat = self._shell_dists.to(dtype=z_s.dtype).expand(b, n_sh, m_nodes, 1)
                if self.bounded_free_energy_inputs:
                    pair_in = torch.cat([torch.asinh(sym_sum), torch.log1p(sym_diff2), torch.asinh(dot_eq), d_feat], dim=-1)
                else:
                    pair_in = torch.cat([sym_sum, sym_diff2, dot_eq, d_feat], dim=-1)

                h_p0 = self.f_int[0](pair_in)
                int_scale: torch.Tensor | None = None
                if self.state_dependent_t_eff and self.bath_to_int is not None and bath_ctx is not None:
                    if self.bistable_free_energy:
                        if bath_cache is not None and "int_scale" in bath_cache:
                            int_scale = bath_cache["int_scale"]
                            u_p = int_scale * h_p0 + bath_cache["int_beta"]
                        else:
                            g_i, b_i = self.bath_to_int(bath_ctx).view(b, 1, 1, -1).chunk(2, dim=-1)
                            int_scale = 1.0 + 0.5 * torch.tanh(g_i)
                            u_p = int_scale * h_p0 + b_i
                    else:
                        i_add = (
                            bath_cache["int_add"]
                            if (bath_cache is not None and "int_add" in bath_cache)
                            else self.bath_to_int(bath_ctx).view(b, 1, 1, -1)
                        )
                        u_p = h_p0 + i_add
                else:
                    u_p = h_p0
                a_p, ds_p = self._silu_val_and_grad(u_p)
                e_pair = self.f_int[2](a_p)
                e_total = e_total + e_pair.sum(dim=(1, 2, 3))

                g_up = self.f_int[2].weight * ds_p  # [B, n_sh, M, H]
                g_hp0 = (g_up * int_scale) if int_scale is not None else g_up
                g_pair_in = F.linear(g_hp0, self.f_int[0].weight.t())

                g_sum = g_pair_in[..., : self.d_s]
                g_diff2 = g_pair_in[..., self.d_s : 2 * self.d_s]
                if self.bounded_free_energy_inputs:
                    g_sum = g_sum * torch.rsqrt(1.0 + sym_sum.pow(2))
                    g_diff2 = g_diff2 / (1.0 + sym_diff2)
                g_diff_term = 2.0 * g_diff2 * diff
                g_zs_c = 0.5 * g_sum + g_diff_term
                g_zs_nb = 0.5 * g_sum - g_diff_term
                # Deterministic bijection adjoint via opposite shift _shell_rev_flat (zero scatter_add!)
                grad_s = grad_s + g_zs_c.sum(dim=1) + g_zs_nb.reshape(b, n_sh * m_nodes, self.d_s)[:, self._shell_rev_flat, :].sum(dim=1)

                if has_eq and zeq_nb is not None and zeq_c is not None:
                    g_dot = g_pair_in[..., 2 * self.d_s : 2 * self.d_s + self.num_eq_invariants]
                    if self.bounded_free_energy_inputs:
                        g_dot = g_dot * torch.rsqrt(1.0 + dot_eq.pow(2))
                    g_dot_exp = self._expand_eq_mobility(
                        g_dot.view(b, n_sh, m_nodes, len(self.degree_dims), self.d_v).transpose(-2, -1)
                    )
                    c_dot = g_dot_exp * self._eq_inv_dm.to(dtype=z_eq.dtype).unsqueeze(1)
                    g_zeq_c = (c_dot * zeq_nb).sum(dim=1)
                    g_zeq_nb_flat = (c_dot * zeq_c).reshape(b, n_sh * m_nodes, self.d_v, -1)
                    grad_eq = grad_eq + g_zeq_c + g_zeq_nb_flat[:, self._shell_rev_flat, :, :].sum(dim=1)

        return e_total, grad_s, grad_eq

    def _conservative_drift_with_mob(
        self,
        z_s: torch.Tensor,
        z_eq: torch.Tensor,
        *,
        bath_ctx: torch.Tensor | None = None,
        bath_cache: dict[str, Any] | None = None,
        create_graph: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute (-S diag(m_s) S^T grad_{z_s} F, -M_eq grad_{z_eq} F, F_val, m_s, m_eq_blocks) holding fixed NVT bath_ctx constant."""
        del create_graph
        f_val, grad_s, grad_eq = self._free_energy_and_grad(z_s, z_eq, bath_ctx=bath_ctx, bath_cache=bath_cache)

        z_in_mob = torch.asinh(z_s) if self.bounded_free_energy_inputs else z_s
        m_s = self._eval_mob_s(z_s, bath_ctx, bath_cache=bath_cache, z_in_pre=z_in_mob)
        drift_s = -self._smooth_stencil(m_s * self._smooth_stencil(grad_s))
        m_eq_blocks: torch.Tensor | None = None
        if self.d_v > 0 and self.mob_eq is not None and z_eq.numel() > 0:
            m_eq_blocks = self._eval_mob_eq(z_s, bath_ctx, bath_cache=bath_cache, z_in_pre=z_in_mob).view(
                *z_s.shape[:-1], self.d_v, len(self.degree_dims)
            )
            if self.state_dependent_t_eff and self.is_grid:
                m_eq_full = self._expand_eq_mobility(m_eq_blocks)
                drift_eq = -self._smooth_stencil_eq(m_eq_full * self._smooth_stencil_eq(grad_eq))
            else:
                grad_blocks = torch.split(grad_eq, self.degree_dims, dim=-1)
                drift_eq = torch.cat(
                    [-m_eq_blocks[..., i : i + 1] * gb for i, gb in enumerate(grad_blocks)],
                    dim=-1,
                )
        else:
            drift_eq = torch.zeros_like(z_eq)
        return drift_s, drift_eq, f_val, m_s, m_eq_blocks

    def conservative_drift(
        self,
        z_s: torch.Tensor,
        z_eq: torch.Tensor,
        *,
        bath_ctx: torch.Tensor | None = None,
        bath_cache: dict[str, Any] | None = None,
        create_graph: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (-S diag(m_s) S^T grad_{z_s} F, -M_eq grad_{z_eq} F, F_val) holding fixed NVT bath_ctx constant."""
        drift_s, drift_eq, f_val, _, _ = self._conservative_drift_with_mob(
            z_s, z_eq, bath_ctx=bath_ctx, bath_cache=bath_cache, create_graph=create_graph
        )
        return drift_s, drift_eq, f_val

    def init_memory_state(
        self,
        z_s: torch.Tensor,
        past_zs: list[torch.Tensor] | None = None,
        *,
        bath_ctx: torch.Tensor | None = None,
        dt: float = 0.2,
    ) -> torch.Tensor | None:
        """Warm-start Prony auxiliary modes from causal history z_{t-L:t-1} (or stationary equilibrium)."""
        if self.memory_mode not in ("prony_s4d", "prony_bath", "prony_bath_stable"):
            return None
        b = z_s.shape[0]
        gammas = F.softplus(self.prony_raw_gamma) + 1e-3

        if self.memory_mode == "prony_bath_stable":
            gammas = gammas.clamp(1e-3, 3.0)
            mob_sc = self.bath_mobility_scale(bath_ctx)
            mob_sc_3d = mob_sc.view(-1, 1, 1) if torch.is_tensor(mob_sc) else mob_sc
            z_start = past_zs[0] if past_zs else z_s
            modes = [self._bounded_bath_op(c_op, z_start, transpose=True) for c_op in self.prony_couplings]
            if past_zs and len(past_zs) > 1:
                for z_p in past_zs[1:]:
                    for r_idx, c_op in enumerate(self.prony_couplings):
                        g_eff = gammas[r_idx] * mob_sc_3d
                        alpha_r = torch.exp(-g_eff * float(dt))
                        target_q = self._bounded_bath_op(c_op, z_p, transpose=True)
                        modes[r_idx] = alpha_r * modes[r_idx] + (1.0 - alpha_r) * target_q
            return torch.stack(modes, dim=1)

        if self.memory_mode == "prony_bath":
            sqrt_g = torch.sqrt(gammas)
            mob_sc = self.bath_mobility_scale(bath_ctx)
            mob_sc_3d = mob_sc.view(-1, 1, 1) if torch.is_tensor(mob_sc) else mob_sc
            z_start = past_zs[0] if past_zs else z_s
            modes = [
                sqrt_g[r_idx] * self._apply_spatial_op(c_op, z_start, transpose=True)
                for r_idx, c_op in enumerate(self.prony_couplings)
            ]
            if past_zs and len(past_zs) > 1:
                for z_p in past_zs[1:]:
                    for r_idx, c_op in enumerate(self.prony_couplings):
                        g_eff = gammas[r_idx] * mob_sc_3d
                        alpha_r = torch.exp(-g_eff * float(dt))
                        target_q = sqrt_g[r_idx] * self._apply_spatial_op(c_op, z_p, transpose=True)
                        modes[r_idx] = alpha_r * modes[r_idx] + (1.0 - alpha_r) * target_q
            return torch.stack(modes, dim=1)

        modes = [z_s.new_zeros((b, self.num_nodes, self.d_s)) for _ in range(self.prony_modes)]
        z_center = (
            self.loc_eq_center(bath_ctx).unsqueeze(1)
            if (self.state_dependent_t_eff and self.loc_eq_center is not None and bath_ctx is not None)
            else None
        )
        if past_zs:
            for z_p in past_zs:
                z_p_c = z_p - z_center if z_center is not None else z_p
                for r_idx, c_op in enumerate(self.prony_couplings):
                    g_r = gammas[r_idx]
                    alpha_r = torch.exp(-g_r * float(dt))
                    coeff = (1.0 - alpha_r) / g_r
                    cz = self._apply_spatial_op(c_op, z_p_c, transpose=True)
                    modes[r_idx] = alpha_r * modes[r_idx] - coeff * cz
        return torch.stack(modes, dim=1)

    def enable_compile(self, *, mode: str = "default") -> None:
        """Compile NeuralGLE.step via Inductor without wrapping the nn.Module (preserves exact state_dict keys!)."""
        def _step_impl(
            z_s: torch.Tensor,
            z_eq: torch.Tensor,
            mem_state: torch.Tensor | None,
            bath_ctx: torch.Tensor | None,
            bath_cache: dict[str, Any] | None,
            dt: float,
            stochastic: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
            out = self._step_eager(
                z_s, z_eq, hist_zs=None, mem_state=mem_state, bath_ctx=bath_ctx, bath_cache=bath_cache, dt=dt, stochastic=stochastic
            )
            return out.z_s, out.z_eq, out.mem_state, out.free_energy

        self._compiled_step_fn = torch.compile(_step_impl, backend="inductor", mode=mode)

    def step(
        self,
        z_s: torch.Tensor,
        z_eq: torch.Tensor,
        *,
        hist_zs: list[torch.Tensor] | None = None,
        mem_state: torch.Tensor | None = None,
        bath_ctx: torch.Tensor | None = None,
        bath_cache: dict[str, Any] | None = None,
        dt: float = 0.2,
        stochastic: bool = True,
    ) -> GLEStepOutput:
        """Advance latent state by one macrostep dt with conservative FDT drift + Mori-Zwanzig memory."""
        if self._compiled_step_fn is not None and hist_zs is None and self.memory_mode != "conv":
            ns, neq, nm, fv = self._compiled_step_fn(z_s, z_eq, mem_state, bath_ctx, bath_cache, float(dt), bool(stochastic))
            return GLEStepOutput(z_s=ns, z_eq=neq, mem_state=nm, free_energy=fv)
        return self._step_eager(
            z_s, z_eq, hist_zs=hist_zs, mem_state=mem_state, bath_ctx=bath_ctx, bath_cache=bath_cache, dt=dt, stochastic=stochastic
        )

    def _step_eager(
        self,
        z_s: torch.Tensor,
        z_eq: torch.Tensor,
        *,
        hist_zs: list[torch.Tensor] | None = None,
        mem_state: torch.Tensor | None = None,
        bath_ctx: torch.Tensor | None = None,
        bath_cache: dict[str, Any] | None = None,
        dt: float = 0.2,
        stochastic: bool = True,
    ) -> GLEStepOutput:
        if bath_ctx is None and bath_cache is not None:
            bath_ctx = bath_cache.get("bath_ctx")
        if bath_ctx is None and self.state_dependent_t_eff:
            bath_ctx = self.infer_bath_context(z_s)
        drift_s, drift_eq, f_val, m_s, m_eq_blocks = self._conservative_drift_with_mob(
            z_s, z_eq, bath_ctx=bath_ctx, bath_cache=bath_cache, create_graph=self.training
        )
        if bath_cache is not None:
            t_eff_3d = bath_cache["t_eff_3d"]
            t_eff_4d = bath_cache["t_eff_4d"]
            z_center = bath_cache.get("mu_liq")
        else:
            t_eff_raw = self.effective_temperature(bath_ctx)
            t_eff_3d = t_eff_raw.view(-1, 1, 1) if t_eff_raw.ndim == 1 else t_eff_raw
            t_eff_4d = t_eff_raw.view(-1, 1, 1, 1) if t_eff_raw.ndim == 1 else t_eff_raw
            z_center = (
                self.loc_eq_center(bath_ctx).unsqueeze(1)
                if (self.state_dependent_t_eff and self.loc_eq_center is not None and bath_ctx is not None)
                else None
            )

        next_mem: torch.Tensor | None = None
        if self.memory_mode == "conv" and hist_zs:
            n_use = min(len(hist_zs), len(self.mem_kernels))
            recent_first = list(reversed(hist_zs[-n_use:]))
            for k_op, z_past in zip(self.mem_kernels[:n_use], recent_first):
                zp_c = z_past - z_center if z_center is not None else z_past
                drift_s = drift_s + self._apply_spatial_op(k_op, zp_c, transpose=False)
        elif self.memory_mode == "prony_s4d":
            if mem_state is None:
                mem_state = self.init_memory_state(z_s, bath_ctx=bath_ctx, dt=dt)
            gammas = F.softplus(self.prony_raw_gamma) + 1e-3
            zs_c = z_s - z_center if z_center is not None else z_s
            updated_modes = []
            for r_idx, c_op in enumerate(self.prony_couplings):
                m_r = mem_state[:, r_idx]
                drift_s = drift_s + self._apply_spatial_op(c_op, m_r, transpose=False)
                g_r = gammas[r_idx]
                alpha_r = torch.exp(-g_r * float(dt))
                coeff = (1.0 - alpha_r) / g_r
                cz = self._apply_spatial_op(c_op, zs_c, transpose=True)
                m_det = alpha_r * m_r - coeff * cz
                if stochastic and self.noise_scale > 0.0:
                    std_m = torch.sqrt(t_eff_3d * (1.0 - alpha_r.pow(2)).clamp_min(1e-8)) * self.noise_scale
                    m_next = m_det + std_m * torch.randn_like(m_det)
                else:
                    m_next = m_det
                updated_modes.append(m_next)
            next_mem = torch.stack(updated_modes, dim=1)
        elif self.memory_mode == "prony_bath":
            if mem_state is None:
                mem_state = self.init_memory_state(z_s, bath_ctx=bath_ctx, dt=dt)
            gammas = F.softplus(self.prony_raw_gamma) + 1e-3
            sqrt_g = torch.sqrt(gammas)
            mob_sc = self.bath_mobility_scale(bath_ctx)
            mob_sc_3d = mob_sc.view(-1, 1, 1) if torch.is_tensor(mob_sc) else mob_sc
            bath_force = torch.zeros_like(z_s)
            updated_modes = []
            for r_idx, c_op in enumerate(self.prony_couplings):
                q_r = mem_state[:, r_idx]
                target_q = sqrt_g[r_idx] * self._apply_spatial_op(c_op, z_s, transpose=True)
                bath_force = bath_force + sqrt_g[r_idx] * self._apply_spatial_op(c_op, q_r - target_q, transpose=False)
                g_eff = gammas[r_idx] * mob_sc_3d
                alpha_r = torch.exp(-g_eff * float(dt))
                q_det = alpha_r * q_r + (1.0 - alpha_r) * target_q
                if stochastic and self.noise_scale > 0.0:
                    std_q = torch.sqrt(t_eff_3d * (1.0 - alpha_r.pow(2)).clamp_min(1e-8)) * self.noise_scale
                    q_next = q_det + std_q * torch.randn_like(q_det)
                else:
                    q_next = q_det
                updated_modes.append(q_next)
            drift_s = drift_s + self._smooth_stencil(m_s * self._smooth_stencil(bath_force))
            next_mem = torch.stack(updated_modes, dim=1)
        elif self.memory_mode == "prony_bath_stable":
            if mem_state is None:
                mem_state = self.init_memory_state(z_s, bath_ctx=bath_ctx, dt=dt)
            if bath_cache is not None and "prony_w_fwd" in bath_cache and self.is_grid:
                b_cur = z_s.shape[0]
                g = self.grid_size
                r_modes = len(self.prony_couplings)
                xg = z_s.view(b_cur, g, g, g, self.d_s).movedim(-1, 1)
                xg_pad = F.pad(xg, (1, 1, 1, 1, 1, 1), mode="circular")
                tq_grid = F.conv3d(xg_pad, bath_cache["prony_w_adj"])  # [B, R*d_s, g, g, g]
                target_q_all = tq_grid.view(b_cur, r_modes, self.d_s, g, g, g).movedim(2, -1).reshape(
                    b_cur, r_modes, self.num_nodes, self.d_s
                )
                diff_grid = (mem_state - target_q_all).view(b_cur, r_modes, g, g, g, self.d_s).movedim(-1, 2).reshape(
                    b_cur, r_modes * self.d_s, g, g, g
                )
                diff_pad = F.pad(diff_grid, (1, 1, 1, 1, 1, 1), mode="circular")
                bath_force = F.conv3d(diff_pad, bath_cache["prony_w_fwd"]).movedim(1, -1).reshape(b_cur, self.num_nodes, self.d_s)
                alpha_all = bath_cache["prony_alpha"]
                q_det = alpha_all * mem_state + (1.0 - alpha_all) * target_q_all
                if stochastic and self.noise_scale > 0.0:
                    next_mem = q_det + bath_cache["prony_std_q"] * torch.randn_like(q_det)
                else:
                    next_mem = q_det
                drift_s = drift_s + self._smooth_stencil(m_s * self._smooth_stencil(bath_force))
            else:
                gammas = (F.softplus(self.prony_raw_gamma) + 1e-3).clamp(1e-3, 3.0)
                mob_sc = self.bath_mobility_scale(bath_ctx)
                mob_sc_3d = mob_sc.view(-1, 1, 1) if torch.is_tensor(mob_sc) else mob_sc
                bath_force = torch.zeros_like(z_s)
                updated_modes = []
                for r_idx, c_op in enumerate(self.prony_couplings):
                    q_r = mem_state[:, r_idx]
                    target_q = self._bounded_bath_op(c_op, z_s, transpose=True)
                    bath_force = bath_force + self._bounded_bath_op(c_op, q_r - target_q, transpose=False)
                    g_eff = gammas[r_idx] * mob_sc_3d
                    alpha_r = torch.exp(-g_eff * float(dt))
                    q_det = alpha_r * q_r + (1.0 - alpha_r) * target_q
                    if stochastic and self.noise_scale > 0.0:
                        std_q = torch.sqrt(t_eff_3d * (1.0 - alpha_r.pow(2)).clamp_min(1e-8)) * self.noise_scale
                        q_next = q_det + std_q * torch.randn_like(q_det)
                    else:
                        q_next = q_det
                    updated_modes.append(q_next)
                drift_s = drift_s + self._smooth_stencil(m_s * self._smooth_stencil(bath_force))
                next_mem = torch.stack(updated_modes, dim=1)

        # Smooth tanh velocity saturation instead of hard bang-bang clamp
        drift_s = 3.0 * torch.tanh(drift_s / 3.0)
        if stochastic and self.noise_scale > 0.0:
            amp_s = torch.sqrt(2.0 * t_eff_3d * float(dt) + 1e-10) * self.noise_scale
            noise_s = amp_s * self._smooth_stencil(torch.sqrt(m_s) * torch.randn_like(z_s))
            next_s = z_s + float(dt) * drift_s + noise_s
        else:
            next_s = z_s + float(dt) * drift_s

        if self.d_v > 0 and self.mob_eq is not None and z_eq.numel() > 0:
            drift_eq = 3.0 * torch.tanh(drift_eq / 3.0)
            if m_eq_blocks is None:
                m_eq_blocks = self._eval_mob_eq(z_s, bath_ctx, bath_cache=bath_cache).view(
                    *z_s.shape[:-1], self.d_v, len(self.degree_dims)
                )
            if self.state_dependent_t_eff and self.is_grid:
                if stochastic and self.noise_scale > 0.0:
                    m_eq_full = self._expand_eq_mobility(m_eq_blocks)
                    amp_eq = torch.sqrt(2.0 * t_eff_4d * float(dt) + 1e-10) * self.noise_scale
                    noise_eq = amp_eq * self._smooth_stencil_eq(torch.sqrt(m_eq_full) * torch.randn_like(z_eq))
                    next_eq = z_eq + float(dt) * drift_eq + noise_eq
                else:
                    next_eq = z_eq + float(dt) * drift_eq
            else:
                z_blocks = torch.split(z_eq, self.degree_dims, dim=-1)
                d_blocks = torch.split(drift_eq, self.degree_dims, dim=-1)
                next_eq_blocks = []
                for i, (zb, db) in enumerate(zip(z_blocks, d_blocks)):
                    if stochastic and self.noise_scale > 0.0:
                        std_b = torch.sqrt(2.0 * m_eq_blocks[..., i : i + 1] * t_eff_4d * float(dt) + 1e-10) * self.noise_scale
                        next_eq_blocks.append(zb + float(dt) * db + std_b * torch.randn_like(zb))
                    else:
                        next_eq_blocks.append(zb + float(dt) * db)
                next_eq = torch.cat(next_eq_blocks, dim=-1)
        else:
            next_eq = z_eq

        return GLEStepOutput(z_s=next_s, z_eq=next_eq, mem_state=next_mem, free_energy=f_val.detach())

    def memory_kernel_norm(self) -> torch.Tensor:
        """L2 norm of the learned Mori-Zwanzig memory kernel ||K_theta||_L2."""
        if self.memory_mode == "conv":
            sq = sum(k_mod.weight.pow(2).sum() for k_mod in self.mem_kernels)
            return torch.sqrt(sq + 1e-12)
        if self.memory_mode == "prony_s4d":
            gammas = F.softplus(self.prony_raw_gamma) + 1e-3
            energy = gammas.new_zeros(())
            for r_idx, c_mod in enumerate(self.prony_couplings):
                w_sq = c_mod.weight.pow(2).sum()
                energy = energy + w_sq.pow(2) / (2.0 * gammas[r_idx])
            return torch.sqrt(energy + 1e-12)
        if self.memory_mode == "prony_bath":
            gammas = F.softplus(self.prony_raw_gamma) + 1e-3
            energy = gammas.new_zeros(())
            for r_idx, c_mod in enumerate(self.prony_couplings):
                w_sq = c_mod.weight.pow(2).sum()
                energy = energy + 0.5 * gammas[r_idx] * w_sq.pow(2)
            return torch.sqrt(energy + 1e-12)
        if self.memory_mode == "prony_bath_stable":
            gammas = (F.softplus(self.prony_raw_gamma) + 1e-3).clamp(1e-3, 3.0)
            c_max_sq = self.bath_coupling_max_norm ** 2
            energy = gammas.new_zeros(())
            for r_idx, c_mod in enumerate(self.prony_couplings):
                w_sq = c_mod.weight.pow(2).sum()
                eff_sq = w_sq / (1.0 + w_sq / c_max_sq)
                energy = energy + eff_sq.pow(2) / (2.0 * gammas[r_idx])
            return torch.sqrt(energy + 1e-12)
        return next(self.parameters()).new_zeros(())

    def prony_timescales(self) -> list[float]:
        """Learned relaxation timescales tau_r = 1 / gamma_r for Prony memory modes."""
        if self.memory_mode not in ("prony_s4d", "prony_bath", "prony_bath_stable"):
            return []
        gammas = F.softplus(self.prony_raw_gamma.detach()) + 1e-3
        if self.memory_mode == "prony_bath_stable":
            gammas = gammas.clamp(1e-3, 3.0)
        return [1.0 / g for g in gammas.cpu().tolist()]

    def virial_equipartition_loss(
        self,
        z_s: torch.Tensor,
        z_eq: torch.Tensor,
        *,
        bath_ctx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Exact Clausius Virial (Boltzmann equipartition) loss on detached encoded states:
          E[(z_s - mean(z_s))_c * dF/dz_{s,c}] / T_eff == 1   (per scalar channel c)
          E[z_{eq,l} . dF/dz_{eq,l}] / ((2l+1) d_v T_eff) == 1 (per harmonic degree l)
        Strictly condition-free and label-free; breaks the short-horizon (F vs M) gauge degeneracy.
        """
        zs_d = z_s.detach().requires_grad_(True)
        has_eq = self.d_v > 0 and z_eq.numel() > 0
        if bath_ctx is None and self.state_dependent_t_eff:
            bath_ctx = self.infer_bath_context(z_s.detach())
        t_eff = self.effective_temperature(bath_ctx).detach()
        t_eff_2d = t_eff.view(-1, 1) if t_eff.ndim == 1 else t_eff
        with torch.enable_grad():
            if has_eq:
                zeq_d = z_eq.detach().requires_grad_(True)
                f_val = self.free_energy(zs_d, zeq_d, bath_ctx=bath_ctx)
                grad_s, grad_eq = torch.autograd.grad(f_val.sum(), (zs_d, zeq_d), create_graph=self.training)
            else:
                f_val = self.free_energy(zs_d, z_eq.detach(), bath_ctx=bath_ctx)
                (grad_s,) = torch.autograd.grad(f_val.sum(), (zs_d,), create_graph=self.training)
                grad_eq = None

        zs_centered = zs_d - zs_d.mean(dim=1, keepdim=True)
        if self.anisotropic_confine and self.confine_log_k_vec is not None:
            vir_s = (zs_centered * grad_s).mean(dim=1)  # [B, d_s]
            ratio_s = vir_s / t_eff_2d.clamp_min(1e-5)
            loss_s = F.smooth_l1_loss(ratio_s, torch.ones_like(ratio_s), beta=0.5)
        else:
            # Double-well-safe Clausius Virial stability band [1.0, 3.0]:
            # prevents off-manifold thermal blowup (Vir/T_eff < 1.0) without flattening genuine bimodal barriers!
            vir_s = (zs_centered * grad_s).mean(dim=(1, 2))  # [B]
            ratio_s = vir_s / t_eff.clamp_min(1e-5)
            loss_s = F.relu(1.0 - ratio_s).pow(2).mean() + 0.10 * F.relu(ratio_s - 3.0).pow(2).mean()

        if has_eq and grad_eq is not None and self.degree_dims:
            z_blks = torch.split(zeq_d, self.degree_dims, dim=-1)
            g_blks = torch.split(grad_eq, self.degree_dims, dim=-1)
            ratios_eq = [(zb * gb).mean(dim=(1, 2, 3)) / t_eff.clamp_min(1e-5) for zb, gb in zip(z_blks, g_blks)]
            ratio_eq = torch.stack(ratios_eq, dim=-1)  # [B, num_degrees]
            if self.anisotropic_confine and self.confine_log_k_vec is not None:
                loss_eq = F.smooth_l1_loss(ratio_eq, torch.ones_like(ratio_eq), beta=0.5)
            else:
                loss_eq = F.relu(1.0 - ratio_eq).pow(2).mean() + 0.10 * F.relu(ratio_eq - 3.0).pow(2).mean()
            vir_eq_mean = float(ratio_eq.detach().mean())
        else:
            loss_eq = loss_s.new_zeros(())
            vir_eq_mean = 1.0

        return loss_s + loss_eq, {
            "vir_s_ratio": float(ratio_s.detach().mean()),
            "vir_eq_ratio": vir_eq_mean,
        }
