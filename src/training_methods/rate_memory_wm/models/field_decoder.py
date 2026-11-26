"""Pointwise physical field decoder anchoring latent units against beta-collapse."""
from __future__ import annotations

import torch
import torch.nn as nn


class FieldDecoder(nn.Module):
    """2-layer pointwise MLP mapping (z_inv^(m), ||z_eq,l^(m)||_2) -> physical fields [rho, u, g(r)]^(m)."""

    def __init__(
        self,
        d_s: int,
        out_fields: int = 8,
        *,
        d_v: int = 0,
        l_degrees: tuple[int, ...] = (4, 6),
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.d_s = int(d_s)
        self.out_fields = int(out_fields)
        self.d_v = int(d_v)
        self.l_degrees = tuple(int(ell) for ell in l_degrees) if self.d_v > 0 else ()
        self.degree_dims = tuple(2 * ell + 1 for ell in self.l_degrees)
        in_dim = self.d_s + self.d_v * len(self.degree_dims)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.out_fields),
        )

    def forward(self, z_s: torch.Tensor, z_eq: torch.Tensor) -> torch.Tensor:
        if self.d_v > 0 and self.degree_dims and z_eq.numel() > 0:
            blocks = torch.split(z_eq, self.degree_dims, dim=-1)
            eq_norms = torch.cat([ torch.sqrt(blk.pow(2).sum(dim=-1) + 1e-8) for blk in blocks ], dim=-1)
            inp = torch.cat([z_s, eq_norms], dim=-1)
        else:
            inp = z_s
        return self.net(inp)
