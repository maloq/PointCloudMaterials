"""SO(3)- and lattice-invariant physical field decoder anchoring latent units against beta-collapse."""
from __future__ import annotations

import torch
import torch.nn as nn


_FACE_INDEX_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _get_face_indices(g: int, device: torch.device) -> torch.Tensor:
    key = (g, device)
    cached = _FACE_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    coords = torch.arange(g, device=device)
    gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
    shifts = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    cols = [(((gx - dx) % g) * g + ((gy - dy) % g)) * g + ((gz - dz) % g) for dx, dy, dz in shifts]
    idx = torch.stack(cols, dim=-1).reshape(g * g * g, 6).contiguous()
    _FACE_INDEX_CACHE[key] = idx
    return idx


class FieldDecoder(nn.Module):
    """2-layer MLP mapping local + cubic-face-shell (z_inv^(m), ||z_eq,l^(m)||_2) -> physical fields [rho, u, g(r)]^(m)."""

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
        node_dim = self.d_s + self.d_v * len(self.degree_dims)
        self.node_dim = node_dim
        self.net = nn.Sequential(
            nn.Linear(2 * node_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.out_fields),
        )

    @staticmethod
    def _face_shell_mean(inp: torch.Tensor) -> torch.Tensor:
        if inp.ndim < 3:
            return inp
        m_nodes = inp.shape[-2]
        g = round(m_nodes ** (1.0 / 3.0))
        if g <= 1 or g * g * g != m_nodes:
            return inp
        face_idx = _get_face_indices(g, inp.device)
        return inp[..., face_idx, :].mean(dim=-2)

    def decode_from_invariants(self, inp: torch.Tensor) -> torch.Tensor:
        nb_mean = self._face_shell_mean(inp)
        return self.net(torch.cat([inp, nb_mean], dim=-1))

    def forward(self, z_s: torch.Tensor, z_eq: torch.Tensor) -> torch.Tensor:
        if self.d_v > 0 and self.degree_dims and z_eq.numel() > 0:
            blocks = torch.split(z_eq, self.degree_dims, dim=-1)
            eq_norms = torch.cat([torch.sqrt(blk.pow(2).mean(dim=-1) + 1e-8) for blk in blocks], dim=-1)
            inp = torch.cat([z_s, eq_norms], dim=-1)
        else:
            inp = z_s
        return self.decode_from_invariants(inp)
