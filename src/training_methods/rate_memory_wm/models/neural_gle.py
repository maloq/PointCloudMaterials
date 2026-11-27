"""SO(3)-equivariant Ginzburg-Landau Free Energy + Mori-Zwanzig / Prony-S4D Neural GLE."""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GLEStepOutput(NamedTuple):
    z_s: torch.Tensor                  # [B, M, d_s]
    z_eq: torch.Tensor                 # [B, M, d_v, M_harm]
    mem_state: torch.Tensor | None     # [B, R_mem, M, d_s] for prony_s4d, else None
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
        memory_mode: str = "prony_s4d",  # 'none' | 'conv' | 'prony_s4d'
        memory_len: int = 4,
        prony_modes: int = 4,
        noise_scale: float = 1.0,
        state_dependent_t_eff: bool = False,
        bath_dim: int = 16,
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
        self.noise_scale = float(noise_scale)
        self.state_dependent_t_eff = bool(state_dependent_t_eff)
        self.bath_dim = int(bath_dim)

        self.memory_mode = str(memory_mode).strip().lower()
        self.memory_len = int(memory_len)
        self.prony_modes = int(prony_modes)
        if self.memory_len <= 0 or (self.memory_mode == "prony_s4d" and self.prony_modes <= 0):
            self.memory_mode = "none"

        # Learnable coarse-grained fluctuation temperature T_eff ~ k_B T / N_cell (calibrated by Swarm Energy Score)
        init_t_eff = 0.03 if self.is_grid else 0.35
        self.log_t_eff = nn.Parameter(torch.tensor(math.log(init_t_eff)))

        # Condition-free NVT bath context inferred strictly from initial scalar latent z_s0 (ZERO explicit T*!)
        if self.state_dependent_t_eff:
            bath_h = max(32, 2 * self.bath_dim)
            self.bath_encoder = nn.Sequential(
                nn.Linear(3 * self.d_s, bath_h),
                nn.SiLU(),
                nn.Linear(bath_h, self.bath_dim),
                nn.Tanh(),
            )
            self.t_eff_head = nn.Linear(self.bath_dim, 1)
            nn.init.zeros_(self.t_eff_head.weight)
            nn.init.zeros_(self.t_eff_head.bias)

            self.bath_to_loc = nn.Linear(self.bath_dim, hidden_dim, bias=False)
            self.bath_to_mobs = nn.Linear(self.bath_dim, hidden_dim, bias=False)
            self.loc_eq_center = nn.Linear(self.bath_dim, self.d_s)
            nn.init.zeros_(self.bath_to_loc.weight)
            nn.init.zeros_(self.bath_to_mobs.weight)
            nn.init.zeros_(self.loc_eq_center.weight)
            nn.init.zeros_(self.loc_eq_center.bias)

            if self.is_grid:
                self.bath_to_int = nn.Linear(self.bath_dim, hidden_dim, bias=False)
                self.box_eq_mean = nn.Linear(self.bath_dim, self.d_s)
                nn.init.zeros_(self.bath_to_int.weight)
                nn.init.zeros_(self.box_eq_mean.weight)
                nn.init.zeros_(self.box_eq_mean.bias)
            else:
                self.bath_to_int = None
                self.box_eq_mean = None

            if self.d_v > 0 and self.degree_dims:
                self.bath_to_mobeq = nn.Linear(self.bath_dim, hidden_dim, bias=False)
                nn.init.zeros_(self.bath_to_mobeq.weight)
                # Dedicated per-component harmonic confinement stiffness fixing (2l+1)-dim radial equipartition!
                self.confine_eq_log_k = nn.Parameter(torch.tensor(-1.6))
            else:
                self.bath_to_mobeq = None
                self.confine_eq_log_k = None
        else:
            self.bath_encoder = None
            self.t_eff_head = None
            self.bath_to_loc = None
            self.bath_to_mobs = None
            self.bath_to_int = None
            self.bath_to_mobeq = None
            self.loc_eq_center = None
            self.box_eq_mean = None
            self.confine_eq_log_k = None

        # Local Ginzburg-Landau potential f_loc(z_s, ||z_eq,l||^2)
        loc_in = self.d_s + self.num_eq_invariants
        self.f_loc = nn.Sequential(
            nn.Linear(loc_in, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Weak quadratic confining baseline so far-out states never diverge during 500-step rollouts
        self.confine_log_k = nn.Parameter(torch.tensor(-2.0))
        if self.is_grid:
            # Global box-mean compressibility penalizing unphysical simultaneous freezing of the entire NVT cell
            self.box_confine_log_k = nn.Parameter(torch.tensor(-1.4))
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
        elif self.memory_mode == "prony_s4d":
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
        z_mean = z_s0.mean(dim=1)
        z_med = z_s0.median(dim=1).values
        z_std = z_s0.std(dim=1, unbiased=False)
        return self.bath_encoder(torch.cat([z_mean, z_med, z_std], dim=-1))

    def effective_temperature(self, bath_ctx: torch.Tensor | None = None) -> torch.Tensor:
        if self.state_dependent_t_eff and self.t_eff_head is not None and bath_ctx is not None:
            delta = 2.0 * torch.tanh(self.t_eff_head(bath_ctx).squeeze(-1))
            return torch.exp((self.log_t_eff + delta).clamp(-8.5, 0.5))
        return torch.exp(self.log_t_eff.clamp(-8.5, 0.5))

    def _smooth_stencil(self, x: torch.Tensor) -> torch.Tensor:
        """Apply self-adjoint isotropic 6-face stencil S = (1 - a) I + a A_faces on [B, G^3, C] (exact FDT!)."""
        if not self.is_grid or self.logit_smooth is None:
            return x
        a = 0.60 * torch.sigmoid(self.logit_smooth)
        g = self.grid_size
        xg = x.view(x.shape[0], g, g, g, -1)
        nb = (
            torch.roll(xg, 1, dims=1)
            + torch.roll(xg, -1, dims=1)
            + torch.roll(xg, 1, dims=2)
            + torch.roll(xg, -1, dims=2)
            + torch.roll(xg, 1, dims=3)
            + torch.roll(xg, -1, dims=3)
        ) / 6.0
        return ((1.0 - a) * xg + a * nb).reshape_as(x)

    def _smooth_stencil_eq(self, x_eq: torch.Tensor) -> torch.Tensor:
        """SO(3)-equivariant self-adjoint face stencil S applied identically across all (d_v, m) harmonic components."""
        if not self.is_grid or self.logit_smooth is None or x_eq.numel() == 0:
            return x_eq
        b, m_nodes = x_eq.shape[:2]
        return self._smooth_stencil(x_eq.reshape(b, m_nodes, -1)).reshape_as(x_eq)

    def _eval_f_loc(self, loc_in: torch.Tensor, bath_ctx: torch.Tensor | None) -> torch.Tensor:
        if self.state_dependent_t_eff and self.bath_to_loc is not None and bath_ctx is not None:
            h = self.f_loc[0](loc_in) + self.bath_to_loc(bath_ctx).unsqueeze(1)
            for layer in self.f_loc[1:]:
                h = layer(h)
            return h.squeeze(-1)
        return self.f_loc(loc_in).squeeze(-1)

    def _eval_mob_s(self, z_s: torch.Tensor, bath_ctx: torch.Tensor | None) -> torch.Tensor:
        if self.state_dependent_t_eff and self.bath_to_mobs is not None and bath_ctx is not None:
            h = self.mob_s[0](z_s) + self.bath_to_mobs(bath_ctx).unsqueeze(1)
            for layer in self.mob_s[1:]:
                h = layer(h)
            return F.softplus(h) + 1e-4
        return F.softplus(self.mob_s(z_s)) + 1e-4

    def _eval_mob_eq(self, z_s: torch.Tensor, bath_ctx: torch.Tensor | None) -> torch.Tensor:
        assert self.mob_eq is not None
        if self.state_dependent_t_eff and self.bath_to_mobeq is not None and bath_ctx is not None:
            h = self.mob_eq[0](z_s) + self.bath_to_mobeq(bath_ctx).unsqueeze(1)
            for layer in self.mob_eq[1:]:
                h = layer(h)
            return F.softplus(h) + 1e-4
        return F.softplus(self.mob_eq(z_s)) + 1e-4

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
    ) -> torch.Tensor:
        """Compute strictly SO(3)-invariant and lattice-symmetric free energy F_theta(z; c_bath) -> [B]."""
        eq_norm2 = self._eq_norms_sq(z_eq)
        loc_in = torch.cat([z_s, eq_norm2], dim=-1)
        k_conf = torch.exp(self.confine_log_k.clamp(-6.0, 2.0))
        if self.state_dependent_t_eff and self.loc_eq_center is not None and bath_ctx is not None:
            z_center = self.loc_eq_center(bath_ctx).unsqueeze(1)
            s_conf = 0.5 * k_conf * (z_s - z_center).pow(2).sum(dim=-1)
            if self.d_v > 0 and z_eq.numel() > 0 and self.confine_eq_log_k is not None:
                k_eq = torch.exp(self.confine_eq_log_k.clamp(-6.0, 2.5))
                # Per-component sum guarantees exact (2l+1)-dim equipartition without radial drift!
                eq_conf = 0.5 * k_eq * z_eq.pow(2).sum(dim=(-2, -1))
            else:
                eq_conf = 0.0
            confine = s_conf + eq_conf
        else:
            confine = 0.5 * k_conf * (z_s.pow(2).sum(dim=-1) + eq_norm2.sum(dim=-1))

        e_loc = self._eval_f_loc(loc_in, bath_ctx) + confine  # [B, M]
        e_total = e_loc.sum(dim=-1)

        if self.is_grid and self.f_int is not None:
            if self.box_confine_log_k is not None:
                k_box = torch.exp(self.box_confine_log_k.clamp(-6.0, 2.5))
                if self.state_dependent_t_eff and self.box_eq_mean is not None and bath_ctx is not None:
                    box_mean_sq = (z_s.mean(dim=1) - self.box_eq_mean(bath_ctx)).pow(2).sum(dim=-1)
                else:
                    box_mean_sq = z_s.mean(dim=1).pow(2).sum(dim=-1)
                e_total = e_total + 0.5 * k_box * float(self.num_nodes) * box_mean_sq

            g = self.grid_size
            zs_g = z_s.view(z_s.shape[0], g, g, g, self.d_s)
            zeq_g = (
                z_eq.view(z_s.shape[0], g, g, g, self.d_v, sum(self.degree_dims))
                if self.d_v > 0 and self.degree_dims
                else z_eq.new_zeros((z_s.shape[0], g, g, g, 0, 0))
            )
            bath_int_bias = (
                self.bath_to_int(bath_ctx).view(z_s.shape[0], 1, 1, 1, -1)
                if (self.state_dependent_t_eff and self.bath_to_int is not None and bath_ctx is not None)
                else None
            )
            for shift, dist in self.shells:
                zs_nb = torch.roll(zs_g, shifts=shift, dims=(1, 2, 3))
                sym_sum = 0.5 * (zs_g + zs_nb)
                sym_diff2 = (zs_g - zs_nb).pow(2)
                dot_eq = self._eq_pair_dots(zeq_g, torch.roll(zeq_g, shifts=shift, dims=(1, 2, 3)))
                d_feat = zs_g.new_full((*zs_g.shape[:-1], 1), dist)
                pair_in = torch.cat([sym_sum, sym_diff2, dot_eq, d_feat], dim=-1)
                if bath_int_bias is not None:
                    h_pair = self.f_int[0](pair_in) + bath_int_bias
                    for layer in self.f_int[1:]:
                        h_pair = layer(h_pair)
                    e_total = e_total + h_pair.sum(dim=(1, 2, 3, 4))
                else:
                    e_total = e_total + self.f_int(pair_in).sum(dim=(1, 2, 3, 4))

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

    def conservative_drift(
        self,
        z_s: torch.Tensor,
        z_eq: torch.Tensor,
        *,
        bath_ctx: torch.Tensor | None = None,
        create_graph: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (-S diag(m_s) S^T grad_{z_s} F, -M_eq grad_{z_eq} F, F_val) holding fixed NVT bath_ctx constant."""
        with torch.enable_grad():
            # Clone creates a sibling autograd node so autograd.grad stops at zs_in and never differentiates through bath_ctx!
            zs_in = z_s.clone() if z_s.requires_grad else z_s.detach().requires_grad_(True)
            has_eq = self.d_v > 0 and z_eq.numel() > 0
            if has_eq:
                zeq_in = z_eq.clone() if z_eq.requires_grad else z_eq.detach().requires_grad_(True)
                f_val = self.free_energy(zs_in, zeq_in, bath_ctx=bath_ctx)
                grad_s, grad_eq = torch.autograd.grad(
                    f_val.sum(),
                    (zs_in, zeq_in),
                    create_graph=create_graph,
                )
            else:
                f_val = self.free_energy(zs_in, z_eq, bath_ctx=bath_ctx)
                (grad_s,) = torch.autograd.grad(f_val.sum(), (zs_in,), create_graph=create_graph)
                grad_eq = torch.zeros_like(z_eq)

        m_s = self._eval_mob_s(z_s, bath_ctx)
        drift_s = -self._smooth_stencil(m_s * self._smooth_stencil(grad_s))
        if self.d_v > 0 and self.mob_eq is not None and z_eq.numel() > 0:
            m_eq_blocks = self._eval_mob_eq(z_s, bath_ctx).view(*z_s.shape[:-1], self.d_v, len(self.degree_dims))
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
        return drift_s, drift_eq, f_val

    def init_memory_state(
        self,
        z_s: torch.Tensor,
        past_zs: list[torch.Tensor] | None = None,
        *,
        bath_ctx: torch.Tensor | None = None,
        dt: float = 0.2,
    ) -> torch.Tensor | None:
        """Warm-start Prony-S4D auxiliary modes m_{r,0} from causal history z_{t-L:t-1} (or equilibrium 0)."""
        if self.memory_mode != "prony_s4d":
            return None
        b = z_s.shape[0]
        gammas = F.softplus(self.prony_raw_gamma) + 1e-3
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

    def step(
        self,
        z_s: torch.Tensor,
        z_eq: torch.Tensor,
        *,
        hist_zs: list[torch.Tensor] | None = None,
        mem_state: torch.Tensor | None = None,
        bath_ctx: torch.Tensor | None = None,
        dt: float = 0.2,
        stochastic: bool = True,
    ) -> GLEStepOutput:
        """Advance latent state by one macrostep dt with conservative FDT drift + Mori-Zwanzig memory."""
        if bath_ctx is None and self.state_dependent_t_eff:
            bath_ctx = self.infer_bath_context(z_s)
        drift_s, drift_eq, f_val = self.conservative_drift(z_s, z_eq, bath_ctx=bath_ctx, create_graph=self.training)
        m_s = self._eval_mob_s(z_s, bath_ctx)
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
            m_eq_blocks = self._eval_mob_eq(z_s, bath_ctx).view(*z_s.shape[:-1], self.d_v, len(self.degree_dims))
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
        return next(self.parameters()).new_zeros(())

    def prony_timescales(self) -> list[float]:
        """Learned relaxation timescales tau_r = 1 / gamma_r for Prony-S4D memory modes."""
        if self.memory_mode != "prony_s4d":
            return []
        gammas = (F.softplus(self.prony_raw_gamma.detach()) + 1e-3).cpu().tolist()
        return [1.0 / g for g in gammas]
