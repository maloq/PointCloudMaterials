"""SO(3)-compatible Information Bottlenecks: Equivariant VIB, FSQ, and Matryoshka Residual FSQ."""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LN2 = math.log(2.0)


class BottleneckOutput(NamedTuple):
    z_s: torch.Tensor                  # [B, M, d_s]
    z_eq: torch.Tensor                 # [B, M, d_v, M_harm]
    rate_bits_per_node: torch.Tensor   # scalar tensor (differentiable for VIB, empirical entropy for FSQ)
    kl_per_node_bits: torch.Tensor     # [B, M] per-node rate diagnostic
    mu_s: torch.Tensor                 # [B, M, d_s] deterministic invariant center (for EMA targets)
    mu_eq: torch.Tensor                # [B, M, d_v, M_harm] deterministic equivariant center


class ChannelStandardizer(nn.Module):
    """Affine-free channel-wise standardization across (B, M) supporting arbitrary-order autograd/JVP."""

    def __init__(self, dim: int, eps: float = 1e-5, momentum: float = 0.05):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.register_buffer("running_mean", torch.zeros(self.dim))
        self.register_buffer("running_var", torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, self.dim)
        if self.training and flat.shape[0] > 1:
            mean = flat.mean(dim=0)
            var = (flat - mean).pow(2).mean(dim=0)
            with torch.no_grad():
                self.running_mean.mul_(1.0 - self.momentum).add_(mean.detach(), alpha=self.momentum)
                self.running_var.mul_(1.0 - self.momentum).add_(var.detach(), alpha=self.momentum)
            return ((flat - mean) * torch.rsqrt(var + self.eps)).reshape(shape)
        return ((flat - self.running_mean) * torch.rsqrt(self.running_var + self.eps)).reshape(shape)


class EquivariantRMSNorm(nn.Module):
    """SO(3)-equivariant RMS normalization with running statistics so eval preserves crystal-vs-liquid amplitude."""

    def __init__(self, num_blocks: int = 2, eps: float = 1e-6, momentum: float = 0.05):
        super().__init__()
        self.num_blocks = int(num_blocks)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.register_buffer("running_msq", torch.ones(max(1, self.num_blocks)))

    def forward(self, h_eq: torch.Tensor, degree_dims: tuple[int, ...]) -> torch.Tensor:
        if h_eq.numel() == 0 or not degree_dims:
            return h_eq
        blocks = torch.split(h_eq, degree_dims, dim=-1)
        normed = []
        for b_idx, blk in enumerate(blocks):
            if self.training and blk.shape[0] * (blk.shape[1] if blk.ndim >= 4 else 1) > 1:
                msq = blk.pow(2).mean()
                with torch.no_grad():
                    if b_idx < self.running_msq.numel():
                        self.running_msq[b_idx].mul_(1.0 - self.momentum).add_(msq.detach(), alpha=self.momentum)
                scale = torch.rsqrt(msq + self.eps)
            else:
                r_msq = self.running_msq[b_idx] if b_idx < self.running_msq.numel() else blk.pow(2).mean()
                scale = torch.rsqrt(r_msq + self.eps)
            normed.append(blk * scale)
        return torch.cat(normed, dim=-1)


class EquivariantVIB(nn.Module):
    """Variational Information Bottleneck preserving exact SO(3) symmetry across l=0 and l in {4, 6}."""

    def __init__(
        self,
        hidden_s: int,
        d_s: int,
        d_v: int = 0,
        l_degrees: tuple[int, ...] = (4, 6),
    ):
        super().__init__()
        self.d_s = int(d_s)
        self.d_v = int(d_v)
        self.l_degrees = tuple(int(ell) for ell in l_degrees) if self.d_v > 0 else ()
        self.degree_dims = tuple(2 * ell + 1 for ell in self.l_degrees)
        self.m_total = sum(self.degree_dims)
        self.num_blocks = len(self.degree_dims)

        self.proj_mu_s = nn.Linear(hidden_s, self.d_s)
        self.proj_logvar_s = nn.Linear(hidden_s, self.d_s)
        self.norm_s = ChannelStandardizer(self.d_s)

        if self.d_v > 0 and self.num_blocks > 0:
            self.proj_gate_eq = nn.Linear(hidden_s, self.d_v * self.num_blocks)
            self.proj_logvar_eq = nn.Linear(hidden_s, self.d_v * self.num_blocks)
            self.norm_eq = EquivariantRMSNorm(num_blocks=self.num_blocks)
            self.out_norm_eq = EquivariantRMSNorm(num_blocks=self.num_blocks)
        else:
            self.proj_gate_eq = None
            self.proj_logvar_eq = None
            self.norm_eq = None
            self.out_norm_eq = None

    def forward(self, h_s: torch.Tensor, h_eq: torch.Tensor, *, deterministic: bool = False) -> BottleneckOutput:
        mu_s = self.norm_s(self.proj_mu_s(h_s))
        logvar_s = self.proj_logvar_s(h_s).clamp(-8.0, 4.0)
        sample_noise = self.training and not deterministic

        if sample_noise:
            z_s = mu_s + torch.exp(0.5 * logvar_s) * torch.randn_like(mu_s)
        else:
            z_s = mu_s

        kl_s = 0.5 * (mu_s.pow(2) + logvar_s.exp() - 1.0 - logvar_s).sum(dim=-1)

        if self.d_v > 0 and self.num_blocks > 0:
            gates = F.softplus(self.proj_gate_eq(h_s)).view(*h_s.shape[:-1], self.d_v, self.num_blocks)
            logvar_eq = self.proj_logvar_eq(h_s).clamp(-8.0, 2.0).view(*h_s.shape[:-1], self.d_v, self.num_blocks)
            h_eq_norm = self.norm_eq(h_eq, self.degree_dims)
            raw_blocks = torch.split(h_eq_norm, self.degree_dims, dim=-1)
            gated_raw = torch.cat([gates[..., i : i + 1] * blk for i, blk in enumerate(raw_blocks)], dim=-1)
            # Affine-free SO(3)-equivariant standardization AFTER gating prevents l=4,6 collapse under any beta!
            mu_eq = self.out_norm_eq(gated_raw, self.degree_dims)
            blocks = torch.split(mu_eq, self.degree_dims, dim=-1)

            z_eq_blocks = []
            kl_eq = torch.zeros_like(kl_s)
            for b_idx, (mu_b, m_dim) in enumerate(zip(blocks, self.degree_dims)):
                del m_dim
                lv_b = logvar_eq[..., b_idx : b_idx + 1]
                if sample_noise:
                    z_eq_blocks.append(mu_b + torch.exp(0.5 * lv_b) * torch.randn_like(mu_b))
                else:
                    z_eq_blocks.append(mu_b)
                norm_sq = mu_b.pow(2).mean(dim=-1)
                kl_blk = 0.5 * (norm_sq + (lv_b.squeeze(-1).exp() - 1.0 - lv_b.squeeze(-1)))
                kl_eq = kl_eq + kl_blk.sum(dim=-1)

            z_eq = torch.cat(z_eq_blocks, dim=-1)
        else:
            empty = h_s.new_zeros((*h_s.shape[:-1], 0, 0))
            z_eq = empty
            mu_eq = empty
            kl_eq = torch.zeros_like(kl_s)

        kl_bits = (kl_s + kl_eq) / LN2
        return BottleneckOutput(
            z_s=z_s,
            z_eq=z_eq,
            rate_bits_per_node=kl_bits.mean(),
            kl_per_node_bits=kl_bits.detach(),
            mu_s=mu_s,
            mu_eq=mu_eq,
        )


def _fsq_quantize(u: torch.Tensor, levels: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """Finite Scalar Quantization with straight-through estimator and integer code indices."""
    lvl = torch.tensor(levels, device=u.device, dtype=u.dtype)
    half = (lvl - 1.0) * 0.5
    bounded = torch.tanh(u)
    scaled = (bounded + 1.0) * half  # in [0, L_i - 1]
    rounded = scaled + (torch.round(scaled) - scaled).detach()
    quant = rounded / half.clamp_min(0.5) - 1.0  # in [-1, 1]

    # Radix-encoded discrete index per node for exact empirical entropy calculation
    radices = [1]
    for l_i in levels[:-1]:
        radices.append(radices[-1] * int(l_i))
    radix_t = torch.tensor(radices, device=u.device, dtype=torch.long)
    digits = torch.round(scaled.detach()).long()
    code_idx = (digits * radix_t).sum(dim=-1)
    return quant, code_idx


def empirical_entropy_bits(code_indices: torch.Tensor) -> torch.Tensor:
    """Empirical Shannon entropy H(Z) = -sum_k p_k log2 p_k in bits per node."""
    flat = code_indices.reshape(-1)
    if flat.numel() == 0:
        return code_indices.new_zeros((), dtype=torch.float32)
    _, counts = torch.unique(flat, return_counts=True)
    probs = counts.float() / float(flat.numel())
    return -(probs * torch.log2(probs.clamp_min(1e-12))).sum()


class EquivariantFSQ(nn.Module):
    """Finite Scalar Quantization bottleneck preserving continuous SO(3) orientation symmetry."""

    def __init__(
        self,
        hidden_s: int,
        d_s: int,
        levels: list[int] | tuple[int, ...] = (4, 4, 4),
        d_v: int = 0,
        l_degrees: tuple[int, ...] = (4, 6),
    ):
        super().__init__()
        self.d_s = int(d_s)
        self.levels = tuple(int(x) for x in levels)
        self.d_fsq = len(self.levels)
        self.d_v = int(d_v)
        self.l_degrees = tuple(int(ell) for ell in l_degrees) if self.d_v > 0 else ()
        self.degree_dims = tuple(2 * ell + 1 for ell in self.l_degrees)
        self.num_blocks = len(self.degree_dims)

        self.in_proj = nn.Linear(hidden_s, self.d_fsq)
        self.pre_norm = ChannelStandardizer(self.d_fsq)
        self.out_proj = nn.Linear(self.d_fsq, self.d_s)
        self.norm_s = ChannelStandardizer(self.d_s)

        if self.d_v > 0 and self.num_blocks > 0:
            # Quantized scalar amplitude gates continuous unit-norm SO(3) orientation tensors
            self.eq_amp_proj = nn.Linear(self.d_fsq, self.d_v * self.num_blocks)
        else:
            self.eq_amp_proj = None

    def forward(self, h_s: torch.Tensor, h_eq: torch.Tensor, *, deterministic: bool = False) -> BottleneckOutput:
        del deterministic
        q_code, code_idx = _fsq_quantize(self.pre_norm(self.in_proj(h_s)), self.levels)
        z_s = self.norm_s(self.out_proj(q_code))
        ent_bits = empirical_entropy_bits(code_idx)

        if self.d_v > 0 and self.num_blocks > 0:
            amps = torch.sigmoid(self.eq_amp_proj(q_code)).view(*h_s.shape[:-1], self.d_v, self.num_blocks)
            blocks = torch.split(h_eq, self.degree_dims, dim=-1)
            z_eq_blocks = []
            for b_idx, blk in enumerate(blocks):
                unit_blk = blk / (blk.norm(dim=-1, keepdim=True) + 1e-6)
                z_eq_blocks.append(amps[..., b_idx : b_idx + 1] * unit_blk)
            z_eq = torch.cat(z_eq_blocks, dim=-1)
        else:
            z_eq = h_s.new_zeros((*h_s.shape[:-1], 0, 0))

        per_node = torch.full(h_s.shape[:-1], float(ent_bits.detach()), device=h_s.device, dtype=h_s.dtype)
        return BottleneckOutput(
            z_s=z_s,
            z_eq=z_eq,
            rate_bits_per_node=ent_bits,
            kl_per_node_bits=per_node,
            mu_s=z_s,
            mu_eq=z_eq,
        )


class MatryoshkaRFSQ(nn.Module):
    """Residual FSQ with Ordered Nested Dropout ('Matryoshka of Bits') for single-run rate curves."""

    def __init__(
        self,
        hidden_s: int,
        d_s: int,
        levels: list[int] | tuple[int, ...] = (4, 4),
        num_stages: int = 4,
        stage_decay: float = 0.5,
        nested_dropout: bool = True,
        d_v: int = 0,
        l_degrees: tuple[int, ...] = (4, 6),
    ):
        super().__init__()
        self.d_s = int(d_s)
        self.levels = tuple(int(x) for x in levels)
        self.d_fsq = len(self.levels)
        self.num_stages = int(num_stages)
        self.stage_decay = float(stage_decay)
        self.nested_dropout = bool(nested_dropout)
        self.d_v = int(d_v)
        self.l_degrees = tuple(int(ell) for ell in l_degrees) if self.d_v > 0 else ()
        self.degree_dims = tuple(2 * ell + 1 for ell in self.l_degrees)
        self.num_blocks = len(self.degree_dims)

        self.in_proj = nn.Linear(hidden_s, self.d_fsq)
        self.pre_norm = ChannelStandardizer(self.d_fsq)
        self.out_proj = nn.Linear(self.d_fsq, self.d_s)
        self.norm_s = ChannelStandardizer(self.d_s)
        self.eq_amp_proj = nn.Linear(self.d_fsq, self.d_v * self.num_blocks) if (self.d_v > 0 and self.num_blocks > 0) else None

    def forward(
        self,
        h_s: torch.Tensor,
        h_eq: torch.Tensor,
        *,
        deterministic: bool = False,
        active_stages: int | None = None,
    ) -> BottleneckOutput:
        residual = self.pre_norm(self.in_proj(h_s))
        b_size = h_s.shape[0]
        if active_stages is not None:
            k_keep = torch.full((b_size,), int(active_stages), device=h_s.device, dtype=torch.long)
        elif self.training and self.nested_dropout and not deterministic:
            k_keep = torch.randint(1, self.num_stages + 1, (b_size,), device=h_s.device)
        else:
            k_keep = torch.full((b_size,), self.num_stages, device=h_s.device, dtype=torch.long)

        accum = torch.zeros_like(residual)
        ent_sum = h_s.new_zeros(())
        max_active = int(k_keep.max().item()) if b_size > 0 else self.num_stages
        view_shape = (b_size,) + (1,) * (residual.ndim - 1)

        for stage in range(max_active):
            scale = self.stage_decay ** stage
            q_stage, code_idx = _fsq_quantize(residual / scale, self.levels)
            step_val = q_stage * scale
            mask = (k_keep > stage).to(residual.dtype).view(view_shape)
            accum = accum + mask * step_val
            residual = residual - step_val
            ent_sum = ent_sum + empirical_entropy_bits(code_idx[k_keep > stage])

        z_s = self.norm_s(self.out_proj(accum))
        if self.d_v > 0 and self.num_blocks > 0:
            amps = torch.sigmoid(self.eq_amp_proj(accum)).view(*h_s.shape[:-1], self.d_v, self.num_blocks)
            blocks = torch.split(h_eq, self.degree_dims, dim=-1)
            z_eq = torch.cat(
                [amps[..., i : i + 1] * (blk / (blk.norm(dim=-1, keepdim=True) + 1e-6)) for i, blk in enumerate(blocks)],
                dim=-1,
            )
        else:
            z_eq = h_s.new_zeros((*h_s.shape[:-1], 0, 0))

        per_node = torch.full(h_s.shape[:-1], float(ent_sum.detach()), device=h_s.device, dtype=h_s.dtype)
        return BottleneckOutput(
            z_s=z_s,
            z_eq=z_eq,
            rate_bits_per_node=ent_sum,
            kl_per_node_bits=per_node,
            mu_s=z_s,
            mu_eq=z_eq,
        )


def build_bottleneck(
    kind: str,
    *,
    hidden_s: int,
    d_s: int,
    d_v: int = 0,
    l_degrees: tuple[int, ...] = (4, 6),
    fsq_levels: list[int] | tuple[int, ...] = (4, 4, 4),
    rfsq_stages: int = 4,
    nested_dropout: bool = True,
) -> nn.Module:
    mode = str(kind).strip().lower()
    if mode == "vib":
        return EquivariantVIB(hidden_s=hidden_s, d_s=d_s, d_v=d_v, l_degrees=l_degrees)
    if mode == "fsq":
        return EquivariantFSQ(hidden_s=hidden_s, d_s=d_s, levels=fsq_levels, d_v=d_v, l_degrees=l_degrees)
    if mode in ("rfsq", "matryoshka", "matryoshka_fsq"):
        return MatryoshkaRFSQ(
            hidden_s=hidden_s,
            d_s=d_s,
            levels=fsq_levels,
            num_stages=rfsq_stages,
            nested_dropout=nested_dropout,
            d_v=d_v,
            l_degrees=l_degrees,
        )
    raise ValueError(f"Unknown bottleneck kind {kind!r}; expected 'vib', 'fsq', or 'rfsq'.")
