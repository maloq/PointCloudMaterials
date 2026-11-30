"""Pole-free real spherical harmonics (l=4, 6), radial Bessel basis, and periodic windows."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def real_spherical_harmonics(unit_vecs: torch.Tensor, degrees: tuple[int, ...] = (4, 6)) -> list[torch.Tensor]:
    """Compute Racah-normalized real spherical harmonics Y_l(u) for unit vectors u [..., 3].

    Under Racah normalization, <Y_l(u), Y_l(v)> = P_l(u . v) and ||Y_l(u)||_2^2 = 1 for ||u||=1.
    Uses pure Cartesian polynomials (no trig/pole singularities), making it smooth for autograd/JVP.
    """
    if not degrees:
        return []
    max_l = max(degrees)
    x, y, z = unit_vecs.unbind(dim=-1)
    r2 = x * x + y * y + z * z

    # Complex solid harmonic powers (x + i y)^m = C_m + i S_m
    c_m = [torch.ones_like(x)]
    s_m = [torch.zeros_like(x)]
    for _ in range(1, max_l + 1):
        c_prev, s_prev = c_m[-1], s_m[-1]
        c_m.append(x * c_prev - y * s_prev)
        s_m.append(y * c_prev + x * s_prev)

    # Scaled Associated Legendre polynomials P_l^m(z) / (1 - z^2)^(m/2)
    p_lm: dict[tuple[int, int], torch.Tensor] = {}
    double_fact = 1.0
    for m in range(max_l + 1):
        if m > 0:
            double_fact *= 2 * m - 1
        p_mm = torch.full_like(z, double_fact) if m > 0 else torch.ones_like(z)
        p_lm[(m, m)] = p_mm
        if m + 1 <= max_l:
            p_lm[(m + 1, m)] = (2 * m + 1) * z * p_mm
        for ell in range(m + 2, max_l + 1):
            p_lm[(ell, m)] = (
                (2 * ell - 1) * z * p_lm[(ell - 1, m)] - (ell + m - 1) * r2 * p_lm[(ell - 2, m)]
            ) / float(ell - m)

    outputs: list[torch.Tensor] = []
    for ell in degrees:
        comps = [p_lm[(ell, 0)]]
        for m in range(1, ell + 1):
            scale = math.sqrt(2.0 * math.factorial(ell - m) / math.factorial(ell + m))
            plm = scale * p_lm[(ell, m)]
            comps.append(plm * c_m[m])
            comps.append(plm * s_m[m])
        outputs.append(torch.stack(comps, dim=-1))
    return outputs


def cosine_cutoff(dist: torch.Tensor, r_cut: float) -> torch.Tensor:
    """Smooth cosine envelope 0.5 * (1 + cos(pi * d / r_cut)) * I(d < r_cut)."""
    scaled = (dist / float(r_cut)).clamp(0.0, 1.0)
    return 0.5 * (1.0 + torch.cos(math.pi * scaled)) * (dist < float(r_cut)).to(dist.dtype)


class RadialBesselBasis(nn.Module):
    """Smooth radial Bessel basis functions sin(n * pi * d / r_cut) / d with cosine cutoff."""

    def __init__(self, num_radial: int = 8, r_cut: float = 1.8):
        super().__init__()
        self.num_radial = int(num_radial)
        self.r_cut = float(r_cut)
        freqs = torch.arange(1, self.num_radial + 1, dtype=torch.float32) * (math.pi / self.r_cut)
        self.register_buffer("freqs", freqs)

    def forward(self, dist: torch.Tensor, *, env: torch.Tensor | None = None) -> torch.Tensor:
        d = dist.unsqueeze(-1).clamp_min(1e-6)
        env_u = (env if env is not None else cosine_cutoff(dist, self.r_cut)).unsqueeze(-1)
        norm = math.sqrt(2.0 / self.r_cut)
        return norm * (torch.sin(d * self.freqs) / d) * env_u


def periodic_displacement(pos_dst: torch.Tensor, pos_src: torch.Tensor, box_length: float | torch.Tensor) -> torch.Tensor:
    """Minimum-image displacement pos_src - pos_dst in a cubic/orthorhombic periodic cell."""
    delta = pos_src - pos_dst
    if torch.is_tensor(box_length):
        b = box_length.to(delta.dtype)
        if b.ndim == 1:
            b = b.view(-1, *([1] * (delta.ndim - 1)))
        else:
            while b.ndim < delta.ndim:
                b = b.unsqueeze(-2)
    else:
        b = float(box_length)
    shifts = torch.round((delta / b).detach())
    return delta - b * shifts
