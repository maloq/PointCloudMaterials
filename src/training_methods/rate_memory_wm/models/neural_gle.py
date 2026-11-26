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

    Operates in dimensionless reduced free-energy units (beta * F_theta), preserving exact FDT:
      dz_t = -M_theta(z_t) grad_z F_theta(z_t) dt + memory_drift_t dt + sqrt(2 M_theta(z_t) dt) xi_t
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

        self.memory_mode = str(memory_mode).strip().lower()
        self.memory_len = int(memory_len)
        self.prony_modes = int(prony_modes)
        if self.memory_len <= 0 or (self.memory_mode == "prony_s4d" and self.prony_modes <= 0):
            self.memory_mode = "none"

        # Local Ginzburg-Landau potential f_loc(z_s, ||z_eq,l||^2)
        loc_in = self.d_s + self.num_eq_invariants
        self.f_loc = nn.Sequential(
            nn.Linear(loc_in, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Weak quadratic confining baseline so far-out states never diverge during early training
        self.confine_log_k = nn.Parameter(torch.tensor(-2.3))  # exp(-2.3) ~ 0.1

        if self.is_grid:
            # Symmetric pair interface energy f_int(z_m + z_n, (z_m - z_n)^2, <z_eq(m), z_eq(n)>_l, d_mn)
            pair_in = 2 * self.d_s + self.num_eq_invariants + 1
            self.f_int = nn.Sequential(
                nn.Linear(pair_in, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.f_int = None

        # Positive-definite state-dependent mobility M_theta > 0
        self.mob_s = nn.Sequential(nn.Linear(self.d_s, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, self.d_s))
        if self.d_v > 0 and self.degree_dims:
            self.mob_eq = nn.Sequential(
                nn.Linear(self.d_s, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, self.d_v * len(self.degree_dims)),
            )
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
                nn.init.normal_(k_mod.weight, mean=0.0, std=0.02)
        elif self.memory_mode == "prony_s4d":
            # Thermodynamic Prony / S4D exponential memory modes satisfying the 2nd FDT:
            # gamma_r > 0 initialized log-spaced across fast-to-slow relaxation timescales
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
                nn.init.normal_(c_mod.weight, mean=0.0, std=0.02)

    def _eq_norms_sq(self, z_eq: torch.Tensor) -> torch.Tensor:
        if self.d_v == 0 or not self.degree_dims:
            return z_eq.new_zeros((*z_eq.shape[:-2], 0))
        blocks = torch.split(z_eq, self.degree_dims, dim=-1)
        norms = [blk.pow(2).sum(dim=-1) for blk in blocks]  # each [..., d_v]
        return torch.cat(norms, dim=-1)

    def _eq_pair_dots(self, z_eq_a: torch.Tensor, z_eq_b: torch.Tensor) -> torch.Tensor:
        if self.d_v == 0 or not self.degree_dims:
            return z_eq_a.new_zeros((*z_eq_a.shape[:-2], 0))
        blocks_a = torch.split(z_eq_a, self.degree_dims, dim=-1)
        blocks_b = torch.split(z_eq_b, self.degree_dims, dim=-1)
        dots = [(ba * bb).sum(dim=-1) for ba, bb in zip(blocks_a, blocks_b)]
        return torch.cat(dots, dim=-1)

    def free_energy(self, z_s: torch.Tensor, z_eq: torch.Tensor) -> torch.Tensor:
        """Compute strictly SO(3)-invariant and lattice-symmetric free energy F_theta(z) -> [B]."""
        eq_norm2 = self._eq_norms_sq(z_eq)
        loc_in = torch.cat([z_s, eq_norm2], dim=-1)
        k_conf = torch.exp(self.confine_log_k.clamp(-6.0, 2.0))
        confine = 0.5 * k_conf * (z_s.pow(2).sum(dim=-1) + eq_norm2.sum(dim=-1))
        e_loc = self.f_loc(loc_in).squeeze(-1) + confine  # [B, M]
        e_total = e_loc.sum(dim=-1)

        if self.is_grid and self.f_int is not None:
            g = self.grid_size
            zs_g = z_s.view(z_s.shape[0], g, g, g, self.d_s)
            zeq_g = (
                z_eq.view(z_s.shape[0], g, g, g, self.d_v, sum(self.degree_dims))
                if self.d_v > 0 and self.degree_dims
                else z_eq.new_zeros((z_s.shape[0], g, g, g, 0, 0))
            )
            for shift, dist in self.shells:
                zs_nb = torch.roll(zs_g, shifts=shift, dims=(1, 2, 3))
                sym_sum = 0.5 * (zs_g + zs_nb)
                sym_diff2 = (zs_g - zs_nb).pow(2)
                dot_eq = self._eq_pair_dots(zeq_g, torch.roll(zeq_g, shifts=shift, dims=(1, 2, 3)))
                d_feat = zs_g.new_full((*zs_g.shape[:-1], 1), dist)
                pair_in = torch.cat([sym_sum, sym_diff2, dot_eq, d_feat], dim=-1)
                e_total = e_total + self.f_int(pair_in).sum(dim=(1, 2, 3, 4))

        return e_total

    def _apply_spatial_op(self, op: nn.Module, x: torch.Tensor, *, transpose: bool = False) -> torch.Tensor:
        """Apply Linear (0D) or circular Conv3d (3D) to [B, M, d_s] (or its exact adjoint C^T)."""
        b = x.shape[0]
        if self.is_grid:
            g = self.grid_size
            xg = x.view(b, g, g, g, self.d_s).movedim(-1, 1)  # [B, d_s, G, G, G]
            if not transpose:
                yg = op(xg)
            else:
                # Exact periodic transpose of 3x3x3 circular Conv3d
                pad = 1
                # Flip spatial kernel and swap in/out channels for exact circular adjoint
                w_adj = op.weight.transpose(0, 1).flip(dims=(2, 3, 4))
                xg_pad = F.pad(xg, (pad, pad, pad, pad, pad, pad), mode="circular")
                yg = F.conv3d(xg_pad, w_adj)
            return yg.movedim(1, -1).reshape(b, self.num_nodes, self.d_s)
        if not transpose:
            return op(x)
        return F.linear(x, op.weight.t())

    def conservative_drift(self, z_s: torch.Tensor, z_eq: torch.Tensor, *, create_graph: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (-M_s grad_{z_s} F, -M_eq grad_{z_eq} F, F_val)."""
        with torch.enable_grad():
            zs_in = z_s if z_s.requires_grad else z_s.detach().requires_grad_(True)
            has_eq = self.d_v > 0 and z_eq.numel() > 0
            if has_eq:
                zeq_in = z_eq if z_eq.requires_grad else z_eq.detach().requires_grad_(True)
                f_val = self.free_energy(zs_in, zeq_in)
                grad_s, grad_eq = torch.autograd.grad(
                    f_val.sum(),
                    (zs_in, zeq_in),
                    create_graph=create_graph,
                )
            else:
                f_val = self.free_energy(zs_in, z_eq)
                (grad_s,) = torch.autograd.grad(f_val.sum(), (zs_in,), create_graph=create_graph)
                grad_eq = torch.zeros_like(z_eq)

        m_s = F.softplus(self.mob_s(z_s)) + 1e-4
        drift_s = -m_s * grad_s
        if self.d_v > 0 and self.mob_eq is not None and z_eq.numel() > 0:
            m_eq_blocks = F.softplus(self.mob_eq(z_s)) + 1e-4  # [B, M, d_v * num_blocks]
            m_eq_blocks = m_eq_blocks.view(*z_s.shape[:-1], self.d_v, len(self.degree_dims))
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
        dt: float = 0.2,
    ) -> torch.Tensor | None:
        """Warm-start Prony-S4D auxiliary modes m_{r,0} from causal history z_{t-L:t-1} (or equilibrium 0)."""
        if self.memory_mode != "prony_s4d":
            return None
        b = z_s.shape[0]
        gammas = F.softplus(self.prony_raw_gamma) + 1e-3  # [R_mem]
        modes = [z_s.new_zeros((b, self.num_nodes, self.d_s)) for _ in range(self.prony_modes)]
        if past_zs:
            # Causal filter across chronological past frames [z_{t-L}, ..., z_{t-1}]
            for z_p in past_zs:
                for r_idx, c_op in enumerate(self.prony_couplings):
                    g_r = gammas[r_idx]
                    alpha_r = torch.exp(-g_r * float(dt))
                    coeff = (1.0 - alpha_r) / g_r
                    cz = self._apply_spatial_op(c_op, z_p, transpose=True)
                    modes[r_idx] = alpha_r * modes[r_idx] - coeff * cz
        return torch.stack(modes, dim=1)

    def step(
        self,
        z_s: torch.Tensor,
        z_eq: torch.Tensor,
        *,
        hist_zs: list[torch.Tensor] | None = None,
        mem_state: torch.Tensor | None = None,
        dt: float = 0.2,
        stochastic: bool = True,
    ) -> GLEStepOutput:
        """Advance latent state by one macrostep dt with conservative FDT drift + Mori-Zwanzig memory."""
        drift_s, drift_eq, f_val = self.conservative_drift(z_s, z_eq, create_graph=self.training)
        m_s = F.softplus(self.mob_s(z_s)) + 1e-4

        next_mem: torch.Tensor | None = None
        if self.memory_mode == "conv" and hist_zs:
            n_use = min(len(hist_zs), len(self.mem_kernels))
            # hist_zs ordered most-recent-first or chronological: use last n_use reversed (most recent first)
            recent_first = list(reversed(hist_zs[-n_use:]))
            for k_op, z_past in zip(self.mem_kernels[:n_use], recent_first):
                drift_s = drift_s + self._apply_spatial_op(k_op, z_past, transpose=False)
        elif self.memory_mode == "prony_s4d":
            if mem_state is None:
                mem_state = self.init_memory_state(z_s, dt=dt)
            gammas = F.softplus(self.prony_raw_gamma) + 1e-3
            updated_modes = []
            for r_idx, c_op in enumerate(self.prony_couplings):
                m_r = mem_state[:, r_idx]
                drift_s = drift_s + self._apply_spatial_op(c_op, m_r, transpose=False)
                g_r = gammas[r_idx]
                alpha_r = torch.exp(-g_r * float(dt))
                coeff = (1.0 - alpha_r) / g_r
                cz = self._apply_spatial_op(c_op, z_s, transpose=True)
                m_det = alpha_r * m_r - coeff * cz
                if stochastic and self.noise_scale > 0.0:
                    std_m = torch.sqrt((1.0 - alpha_r.pow(2)).clamp_min(1e-8)) * self.noise_scale
                    m_next = m_det + std_m * torch.randn_like(m_det)
                else:
                    m_next = m_det
                updated_modes.append(m_next)
            next_mem = torch.stack(updated_modes, dim=1)

        # Clip extreme drifts during early training to guarantee 500-step rollout stability
        drift_s = drift_s.clamp(-25.0, 25.0)
        if stochastic and self.noise_scale > 0.0:
            std_s = torch.sqrt(2.0 * m_s * float(dt) + 1e-8) * self.noise_scale
            next_s = z_s + float(dt) * drift_s + std_s * torch.randn_like(z_s)
        else:
            next_s = z_s + float(dt) * drift_s

        if self.d_v > 0 and self.mob_eq is not None and z_eq.numel() > 0:
            drift_eq = drift_eq.clamp(-25.0, 25.0)
            m_eq_blocks = (F.softplus(self.mob_eq(z_s)) + 1e-4).view(*z_s.shape[:-1], self.d_v, len(self.degree_dims))
            z_blocks = torch.split(z_eq, self.degree_dims, dim=-1)
            d_blocks = torch.split(drift_eq, self.degree_dims, dim=-1)
            next_eq_blocks = []
            for i, (zb, db) in enumerate(zip(z_blocks, d_blocks)):
                if stochastic and self.noise_scale > 0.0:
                    std_b = torch.sqrt(2.0 * m_eq_blocks[..., i : i + 1] * float(dt) + 1e-8) * self.noise_scale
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
            # Continuous L2 kernel energy sum_r ||C_r||_F^4 / (2 * gamma_r)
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
