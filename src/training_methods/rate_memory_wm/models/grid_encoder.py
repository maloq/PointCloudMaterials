"""Encoders mapping multiscale vector observations (0D Toy) or 3D periodic atomic cells to Eulerian grid latents."""
from __future__ import annotations

import torch
import torch.nn as nn

from .harmonics import RadialBesselBasis, cosine_cutoff, periodic_displacement, real_spherical_harmonics


class ToyMultiscaleEncoder(nn.Module):
    """MLP encoder for 0D/vector multiscale benchmarks -> single node M=1 scalar hidden features."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, out_hidden_s: int = 64, aux_dim: int = 0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.aux_dim = int(aux_dim)
        self.out_hidden_s = int(out_hidden_s)
        self.in_proj = nn.Linear(self.in_dim, hidden_dim)
        self.aux_proj = nn.Linear(self.aux_dim, hidden_dim, bias=False) if self.aux_dim > 0 else None
        if self.aux_proj is not None:
            nn.init.zeros_(self.aux_proj.weight)
        self.trunk = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.out_hidden_s),
        )

    def forward(
        self,
        obs: torch.Tensor,
        *,
        atom_aux: torch.Tensor | None = None,
        box_length: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del box_length
        x = obs.unsqueeze(1) if obs.ndim == 2 else obs
        h = self.in_proj(x)
        if atom_aux is not None and self.aux_proj is not None:
            a = atom_aux.unsqueeze(1) if atom_aux.ndim == 2 else atom_aux
            h = h + self.aux_proj(a[..., : self.aux_dim])
        h_s = self.trunk(h)
        h_eq = h_s.new_zeros((*h_s.shape[:-1], 0, 0))
        return h_s, h_eq


def make_periodic_grid_centers(grid_size: int, box_length: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Centers of an Eulerian G x G x G grid inside [0, L_box)^3 -> [G^3, 3]."""
    dx = float(box_length) / float(grid_size)
    coords_1d = (torch.arange(grid_size, device=device, dtype=dtype) + 0.5) * dx
    gx, gy, gz = torch.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)


def _knn_periodic(
    pos_dst: torch.Tensor,
    pos_src: torch.Tensor,
    box_length: float | torch.Tensor,
    max_neighbors: int,
    r_cut: float,
    *,
    exclude_self: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked memory-safe periodic kNN graph returning (nbr_idx [B, N_dst, K], disp [B, N_dst, K, 3], dist [B, N_dst, K])."""
    b, n_dst, _ = pos_dst.shape
    n_src = pos_src.shape[1]
    k = min(int(max_neighbors), n_src - (1 if exclude_self else 0))
    k = max(k, 1)

    # Chunk over destination points (~400 MB cap so N=32,000 EAM-Ni stays safe while N=2,048 runs in single/few GPU kernels)
    chunk_size = max(1, min(n_dst, 33_554_432 // max(1, b * n_src)))
    idx_chunks, disp_chunks, dist_chunks = [], [], []
    if torch.is_tensor(box_length) and box_length.ndim == 1:
        b_val: float | torch.Tensor = box_length.view(b, 1, 1, 1)
    elif torch.is_tensor(box_length) and box_length.ndim >= 2:
        b_val = box_length.view(b, 1, 1, -1)
    else:
        b_val = box_length

    for start in range(0, n_dst, chunk_size):
        end = min(start + chunk_size, n_dst)
        dst_c = pos_dst[:, start:end, None, :]  # [B, C, 1, 3]
        src_e = pos_src[:, None, :, :]          # [B, 1, N_src, 3]
        disp = periodic_displacement(dst_c, src_e, b_val)  # [B, C, N_src, 3]
        with torch.no_grad():
            d2 = disp.detach().pow(2).sum(dim=-1)
            if exclude_self and n_dst == n_src:
                arange_c = torch.arange(start, end, device=pos_dst.device).view(1, -1, 1)
                arange_s = torch.arange(n_src, device=pos_dst.device).view(1, 1, -1)
                d2 = d2.masked_fill(arange_c == arange_s, float("inf"))
            top_idx = torch.topk(d2, k=k, dim=-1, largest=False).indices

        gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
        top_disp = torch.gather(disp, 2, gather_idx)
        top_dist = torch.sqrt(top_disp.pow(2).sum(dim=-1) + 1e-12)
        idx_chunks.append(top_idx)
        disp_chunks.append(top_disp)
        dist_chunks.append(top_dist)

    del r_cut
    return (
        torch.cat(idx_chunks, dim=1),
        torch.cat(disp_chunks, dim=1),
        torch.cat(dist_chunks, dim=1),
    )


class EquivariantAtomLayer(nn.Module):
    """Lightweight SO(3)-equivariant atom message-passing layer over l=0 scalars and l in {4, 6} harmonics."""

    def __init__(
        self,
        hidden_s: int,
        d_v: int,
        l_degrees: tuple[int, ...],
        num_radial: int = 8,
        r_cut: float = 1.8,
    ):
        super().__init__()
        self.hidden_s = int(hidden_s)
        self.d_v = int(d_v)
        self.l_degrees = tuple(int(ell) for ell in l_degrees) if self.d_v > 0 else ()
        self.degree_dims = tuple(2 * ell + 1 for ell in self.l_degrees)
        self.r_cut = float(r_cut)

        self.radial = RadialBesselBasis(num_radial=num_radial, r_cut=self.r_cut)
        self.edge_s = nn.Sequential(
            nn.Linear(2 * hidden_s + num_radial, hidden_s),
            nn.SiLU(),
            nn.Linear(hidden_s, hidden_s),
        )
        self.node_upd = nn.Sequential(
            nn.Linear(2 * hidden_s + self.d_v * len(self.degree_dims), hidden_s),
            nn.SiLU(),
            nn.Linear(hidden_s, hidden_s),
        )
        self.norm_weight = nn.Parameter(torch.ones(hidden_s))
        self.norm_bias = nn.Parameter(torch.zeros(hidden_s))

        if self.d_v > 0 and self.degree_dims:
            self.edge_eq_weights = nn.Sequential(
                nn.Linear(2 * hidden_s + num_radial, hidden_s),
                nn.SiLU(),
                nn.Linear(hidden_s, self.d_v * len(self.degree_dims)),
            )
        else:
            self.edge_eq_weights = None

    def forward(
        self,
        h_s: torch.Tensor,
        h_eq: torch.Tensor,
        nbr_idx: torch.Tensor,
        disp: torch.Tensor,
        dist: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n_atoms, k = nbr_idx.shape
        rad_feat = self.radial(dist)  # [B, N, K, R]
        env = cosine_cutoff(dist, self.r_cut).unsqueeze(-1)  # [B, N, K, 1]

        hs_i = h_s.unsqueeze(2).expand(-1, -1, k, -1)
        hs_j = torch.gather(
            h_s.unsqueeze(1).expand(-1, n_atoms, -1, -1),
            2,
            nbr_idx.unsqueeze(-1).expand(-1, -1, -1, self.hidden_s),
        )
        edge_in = torch.cat([hs_i, hs_j, rad_feat], dim=-1)
        msg_s = (self.edge_s(edge_in) * env).sum(dim=2) / float(max(k, 1))

        if self.d_v > 0 and self.degree_dims and self.edge_eq_weights is not None:
            unit_vec = disp / dist.unsqueeze(-1).clamp_min(1e-6)
            harm_list = real_spherical_harmonics(unit_vec, self.l_degrees)
            eq_w = (self.edge_eq_weights(edge_in) * env).view(b, n_atoms, k, self.d_v, len(self.degree_dims))
            prev_blocks = (
                torch.split(h_eq, self.degree_dims, dim=-1)
                if h_eq.numel() > 0
                else [h_s.new_zeros((b, n_atoms, self.d_v, d_m)) for d_m in self.degree_dims]
            )
            upd_blocks = []
            inv_norms = []
            for blk_idx, (ylm, prev_b) in enumerate(zip(harm_list, prev_blocks)):
                # ylm: [B, N, K, 2l+1], w_b: [B, N, K, d_v, 1]
                w_b = eq_w[..., blk_idx].unsqueeze(-1)
                agg_b = (w_b * ylm.unsqueeze(-2)).sum(dim=2) / float(max(k, 1))
                cur_b = prev_b + agg_b
                upd_blocks.append(cur_b)
                inv_norms.append(torch.sqrt(cur_b.pow(2).sum(dim=-1) + 1e-8))  # [B, N, d_v] SO(3)-invariant!
            new_eq = torch.cat(upd_blocks, dim=-1)
            eq_inv = torch.cat(inv_norms, dim=-1)
        else:
            new_eq = h_eq
            eq_inv = h_s.new_zeros((b, n_atoms, 0))

        raw_s = h_s + self.node_upd(torch.cat([h_s, msg_s, eq_inv], dim=-1))
        mean_s = raw_s.mean(dim=-1, keepdim=True)
        var_s = (raw_s - mean_s).pow(2).mean(dim=-1, keepdim=True)
        new_s = (raw_s - mean_s) * torch.rsqrt(var_s + 1e-5) * self.norm_weight + self.norm_bias
        return new_s, new_eq


class EquivariantGridEncoder3D(nn.Module):
    """SO(3)-equivariant Atom -> Periodic Eulerian 3D Grid encoder (geometry-only constant atom channel + optional M2/M3 aux)."""

    def __init__(
        self,
        *,
        grid_size: int = 8,
        box_length: float = 12.90,
        atom_in_dim: int = 1,
        hidden_s: int = 32,
        d_v: int = 4,
        l_degrees: tuple[int, ...] = (4, 6),
        num_gnn_layers: int = 2,
        r_atom: float = 1.80,
        r_grid: float = 3.20,
        max_atom_neighbors: int = 20,
        max_grid_atoms: int = 48,
        num_radial: int = 8,
        normalize_aux: bool = False,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.num_nodes = self.grid_size ** 3
        self.default_box_length = float(box_length)
        self.atom_in_dim = int(atom_in_dim)
        self.hidden_s = int(hidden_s)
        self.d_v = int(d_v)
        self.l_degrees = tuple(int(ell) for ell in l_degrees) if self.d_v > 0 else ()
        self.degree_dims = tuple(2 * ell + 1 for ell in self.l_degrees)
        self.r_atom = float(r_atom)
        self.r_grid = float(r_grid)
        self.max_atom_neighbors = int(max_atom_neighbors)
        self.max_grid_atoms = int(max_grid_atoms)
        self.normalize_aux = bool(normalize_aux)

        # Geometry-only constant channel = 1.0 (optional M2/M3 aux enters as zero-initialized residual)
        self.atom_embed = nn.Sequential(
            nn.Linear(1, self.hidden_s),
            nn.SiLU(),
            nn.Linear(self.hidden_s, self.hidden_s),
        )
        self.aux_dim = max(0, self.atom_in_dim - 1)
        self.aux_proj = nn.Linear(self.aux_dim, self.hidden_s, bias=False) if self.aux_dim > 0 else None
        if self.aux_proj is not None:
            nn.init.zeros_(self.aux_proj.weight)
        if self.normalize_aux and self.aux_dim > 0:
            self.register_buffer("aux_mean", torch.zeros(self.aux_dim))
            self.register_buffer("aux_std", torch.ones(self.aux_dim))
            self.register_buffer("aux_fitted", torch.tensor(False))
        else:
            self.aux_mean = None
            self.aux_std = None
            self.aux_fitted = None
        self.layers = nn.ModuleList(
            [
                EquivariantAtomLayer(
                    hidden_s=self.hidden_s,
                    d_v=self.d_v,
                    l_degrees=self.l_degrees,
                    num_radial=num_radial,
                    r_cut=self.r_atom,
                )
                for _ in range(int(num_gnn_layers))
            ]
        )
        self.grid_radial = RadialBesselBasis(num_radial=num_radial, r_cut=self.r_grid)
        self.grid_s_proj = nn.Sequential(
            nn.Linear(self.hidden_s + num_radial + 1, self.hidden_s),
            nn.SiLU(),
            nn.Linear(self.hidden_s, self.hidden_s),
        )
        if self.d_v > 0 and self.degree_dims:
            self.grid_eq_gate = nn.Sequential(
                nn.Linear(self.hidden_s + num_radial, self.d_v * len(self.degree_dims)),
                nn.Tanh(),
            )
        else:
            self.grid_eq_gate = None

    @staticmethod
    def transform_atom_aux(atom_aux: torch.Tensor) -> torch.Tensor:
        """Log-compress atomic cage variance (ch 0: log sigma_cage^2 ~ log T - log kappa) and JVP magnitudes (ch 1:)."""
        x = atom_aux.float()
        if x.shape[-1] == 0:
            return x
        ch0 = torch.log(x[..., :1].clamp_min(1e-6))
        if x.shape[-1] == 1:
            return ch0
        rest = torch.log1p(x[..., 1:].clamp_min(0.0))
        return torch.cat([ch0, rest], dim=-1)

    def forward(
        self,
        positions: torch.Tensor,
        *,
        atom_aux: torch.Tensor | None = None,
        box_length: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [B, N, 3] atomic coordinates into [B, G^3, hidden_s] and [B, G^3, d_v, M_harm]."""
        b, n_atoms, _ = positions.shape
        pos = positions.float()
        if box_length is None:
            b_len: float | torch.Tensor = self.default_box_length
        elif torch.is_tensor(box_length):
            # Support per-sample cubic/orthorhombic cell sizes [B] or [B, 3]
            b_len = box_length.float()
        else:
            b_len = float(box_length)

        ones = pos.new_ones((b, n_atoms, 1))
        h_s = self.atom_embed(ones)
        if atom_aux is not None and self.aux_proj is not None:
            aux_in = atom_aux.float()[..., : self.aux_dim]
            if self.normalize_aux and self.aux_fitted is not None and bool(self.aux_fitted.item()):
                aux_t = self.transform_atom_aux(aux_in)
                aux_in = (aux_t - self.aux_mean) / self.aux_std.clamp_min(1e-5)
            h_s = h_s + self.aux_proj(aux_in)
        h_eq = pos.new_zeros((b, n_atoms, self.d_v, sum(self.degree_dims))) if self.d_v > 0 else pos.new_zeros((b, n_atoms, 0, 0))

        nbr_idx, disp, dist = _knn_periodic(
            pos, pos, b_len, self.max_atom_neighbors, self.r_atom, exclude_self=True
        )
        for layer in self.layers:
            h_s, h_eq = layer(h_s, h_eq, nbr_idx, disp, dist)

        # Bipartite periodic aggregation: Atoms -> G x G x G grid nodes with smooth cosine window w_{im}
        if torch.is_tensor(b_len):
            # Fractional unit grid scaled per-sample by box_length
            unit_grid = make_periodic_grid_centers(self.grid_size, 1.0, pos.device, pos.dtype)  # [M, 3]
            scale = b_len.view(b, 1, -1) if b_len.ndim > 1 else b_len.view(b, 1, 1)
            grid_pos = unit_grid.unsqueeze(0) * scale
        else:
            grid_pos = make_periodic_grid_centers(self.grid_size, b_len, pos.device, pos.dtype).unsqueeze(0).expand(b, -1, -1)

        g_idx, g_disp, g_dist = _knn_periodic(
            grid_pos, pos, b_len, self.max_grid_atoms, self.r_grid, exclude_self=False
        )
        w_im = cosine_cutoff(g_dist, self.r_grid).unsqueeze(-1)  # [B, M, K_g, 1]
        g_rad = self.grid_radial(g_dist)  # [B, M, K_g, R]

        hs_atoms = torch.gather(
            h_s.unsqueeze(1).expand(-1, self.num_nodes, -1, -1),
            2,
            g_idx.unsqueeze(-1).expand(-1, -1, -1, self.hidden_s),
        )
        w_sum = w_im.sum(dim=2).clamp_min(1e-6)  # [B, M, 1] local smooth atom count proxy
        pooled_s = (w_im * hs_atoms).sum(dim=2) / w_sum
        pooled_rad = (w_im * g_rad).sum(dim=2) / w_sum
        density_hint = w_im.sum(dim=2) / float(max(self.max_grid_atoms, 1))
        grid_s = self.grid_s_proj(torch.cat([pooled_s, pooled_rad, density_hint], dim=-1))

        if self.d_v > 0 and self.degree_dims and self.grid_eq_gate is not None:
            total_m = sum(self.degree_dims)
            heq_atoms = torch.gather(
                h_eq.reshape(b, 1, n_atoms, self.d_v * total_m).expand(-1, self.num_nodes, -1, -1),
                2,
                g_idx.unsqueeze(-1).expand(-1, -1, -1, self.d_v * total_m),
            ).view(b, self.num_nodes, g_idx.shape[2], self.d_v, total_m)
            # Combine pooled atom orientation tensors + grid-to-atom relative bond harmonics
            unit_ga = g_disp / g_dist.unsqueeze(-1).clamp_min(1e-6)
            ga_harms = real_spherical_harmonics(unit_ga, self.l_degrees)
            gates = self.grid_eq_gate(torch.cat([hs_atoms, g_rad], dim=-1)).view(
                b, self.num_nodes, g_idx.shape[2], self.d_v, len(self.degree_dims)
            )
            atom_blocks = torch.split(heq_atoms, self.degree_dims, dim=-1)
            grid_blocks = []
            for blk_idx, (a_blk, ga_ylm) in enumerate(zip(atom_blocks, ga_harms)):
                comb = a_blk + gates[..., blk_idx : blk_idx + 1] * ga_ylm.unsqueeze(-2)
                agg = (w_im.unsqueeze(-1) * comb).sum(dim=2) / w_sum.unsqueeze(-1)
                grid_blocks.append(agg)
            grid_eq = torch.cat(grid_blocks, dim=-1)
        else:
            grid_eq = pos.new_zeros((b, self.num_nodes, 0, 0))

        return grid_s, grid_eq
