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


def _batch_gather_nodes(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather x [B, N_src, ...] at neighbor indices idx [B, N_dst, K] without quadratic [B, N_dst, N_src, ...] backward workspaces."""
    b, n_src = x.shape[:2]
    rest = x.shape[2:]
    offsets = (torch.arange(b, device=idx.device, dtype=idx.dtype) * n_src).view(b, 1, 1)
    flat_idx = (idx + offsets).reshape(-1)
    gathered = x.reshape(b * n_src, *rest).index_select(0, flat_idx)
    return gathered.view(b, idx.shape[1], idx.shape[2], *rest)


def _edges_from_indices(
    pos_dst: torch.Tensor,
    pos_src: torch.Tensor,
    box_length: float | torch.Tensor,
    top_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute differentiable minimum-image (disp, dist) strictly on the K selected edges [B, N_dst, K]."""
    b = pos_dst.shape[0]
    if torch.is_tensor(box_length) and box_length.ndim == 1:
        b_val: float | torch.Tensor = box_length.view(b, 1, 1, 1)
    elif torch.is_tensor(box_length) and box_length.ndim >= 2:
        b_val = box_length.view(b, 1, 1, -1)
    else:
        b_val = box_length
    src_sel = _batch_gather_nodes(pos_src, top_idx)  # [B, N_dst, K, 3]
    disp = periodic_displacement(pos_dst.unsqueeze(2), src_sel, b_val)
    dist = torch.sqrt(disp.pow(2).sum(dim=-1) + 1e-12)
    return disp, dist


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
    idx_chunks = []
    if torch.is_tensor(box_length) and box_length.ndim == 1:
        b_val: float | torch.Tensor = box_length.view(b, 1, 1, 1)
    elif torch.is_tensor(box_length) and box_length.ndim >= 2:
        b_val = box_length.view(b, 1, 1, -1)
    else:
        b_val = box_length

    # Run O(N_dst * N_src) distance selection strictly under no_grad; build autograd edges only on the K selected neighbors!
    with torch.no_grad():
        dst_det = pos_dst.detach()
        src_det = pos_src.detach()
        b_det = b_val.detach() if torch.is_tensor(b_val) else b_val
        arange_s = torch.arange(n_src, device=pos_dst.device).view(1, 1, -1) if (exclude_self and n_dst == n_src) else None
        for start in range(0, n_dst, chunk_size):
            end = min(start + chunk_size, n_dst)
            dst_c = dst_det[:, start:end, None, :]  # [B, C, 1, 3]
            src_e = src_det[:, None, :, :]          # [B, 1, N_src, 3]
            disp_c = periodic_displacement(dst_c, src_e, b_det)
            d2 = disp_c.pow(2).sum(dim=-1)
            if arange_s is not None:
                arange_c = torch.arange(start, end, device=pos_dst.device).view(1, -1, 1)
                d2 = d2.masked_fill(arange_c == arange_s, float("inf"))
            idx_chunks.append(torch.topk(d2, k=k, dim=-1, largest=False).indices)
        top_idx = torch.cat(idx_chunks, dim=1)

    del r_cut
    top_disp, top_dist = _edges_from_indices(pos_dst, pos_src, box_length, top_idx)
    return top_idx, top_disp, top_dist


def compute_velocity_flow_features(
    v_curr: torch.Tensor,
    v_prev: torch.Tensor,
    nbr_idx: torch.Tensor,
    disp: torch.Tensor,
    dist: torch.Tensor,
    r_cut: float,
    *,
    env: torch.Tensor | None = None,
    unit_r: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly SO(3)-invariant atomic continuum flow descriptors (7) and directional edge flow features (4).

    Uses an exact closed-form 3x3 symmetric inverse of the weighted local neighbor covariance matrix
    M_i = (1/W) sum_j w_ij dr_ij dr_ij^T + 0.05 I_3 so the velocity gradient tensor G_i = B_i M_i^{-1}
    is C^inf smooth and supports both forward-mode JVP and double-backward autograd.
    """
    b, n_atoms, k = nbr_idx.shape
    w = env if env is not None else cosine_cutoff(dist, r_cut)  # [B, N, K]
    w_sum = w.sum(dim=2).clamp_min(1e-4)  # [B, N]
    wn = w / w_sum.unsqueeze(-1)  # [B, N, K]

    vj = _batch_gather_nodes(v_curr, nbr_idx)  # [B, N, K, 3]
    dv = vj - v_curr.unsqueeze(2)  # [B, N, K, 3]

    # Weighted 3x3 moment matrix M = sum wn dr dr^T + 0.05 I and cross-moment B = sum wn dv dr^T
    w_dr = wn.unsqueeze(-1) * disp  # [B, N, K, 3]
    m_mat = torch.einsum("bnki,bnkj->bnij", w_dr, disp)
    eye3 = torch.eye(3, device=disp.device, dtype=disp.dtype).view(1, 1, 3, 3)
    m_mat = m_mat + 0.05 * eye3
    b_mat = torch.einsum("bnki,bnkj->bnij", wn.unsqueeze(-1) * dv, disp)

    # Exact closed-form 3x3 symmetric inverse (fast on GPU & JVP-safe)
    m00, m01, m02 = m_mat[..., 0, 0], m_mat[..., 0, 1], m_mat[..., 0, 2]
    m11, m12, m22 = m_mat[..., 1, 1], m_mat[..., 1, 2], m_mat[..., 2, 2]
    c00 = m11 * m22 - m12 * m12
    c01 = m02 * m12 - m01 * m22
    c02 = m01 * m12 - m02 * m11
    c11 = m00 * m22 - m02 * m02
    c12 = m01 * m02 - m00 * m12
    c22 = m00 * m11 - m01 * m01
    det = (m00 * c00 + m01 * c01 + m02 * c02).clamp_min(1e-6)
    inv_det = 1.0 / det
    row0 = torch.stack([c00, c01, c02], dim=-1)
    row1 = torch.stack([c01, c11, c12], dim=-1)
    row2 = torch.stack([c02, c12, c22], dim=-1)
    m_inv = torch.stack([row0, row1, row2], dim=-2) * inv_det.unsqueeze(-1).unsqueeze(-1)

    # Local velocity gradient G_ab = d v_a / d x_b (transforms as R G R^T under SO(3)!)
    g_mat = torch.matmul(b_mat, m_inv)

    # 7 strictly SO(3)-invariant atomic continuum descriptors
    v_norm = torch.sqrt(v_curr.pow(2).sum(dim=-1) + 1e-8)
    vp_norm = torch.sqrt(v_prev.pow(2).sum(dim=-1) + 1e-8)
    speed = torch.log1p(v_norm)
    persist = (v_curr * v_prev).sum(dim=-1) / ((v_norm + 1e-4) * (vp_norm + 1e-4))
    accel = torch.log1p(torch.sqrt((v_curr - v_prev).pow(2).sum(dim=-1) + 1e-8))

    div_raw = g_mat[..., 0, 0] + g_mat[..., 1, 1] + g_mat[..., 2, 2]
    div_feat = torch.asinh(div_raw)

    curl_x = g_mat[..., 2, 1] - g_mat[..., 1, 2]
    curl_y = g_mat[..., 0, 2] - g_mat[..., 2, 0]
    curl_z = g_mat[..., 1, 0] - g_mat[..., 0, 1]
    curl_feat = torch.log1p(torch.sqrt(curl_x.pow(2) + curl_y.pow(2) + curl_z.pow(2) + 1e-8))

    sym_g = 0.5 * (g_mat + g_mat.transpose(-1, -2))
    s_dev = sym_g - (div_raw / 3.0).unsqueeze(-1).unsqueeze(-1) * eye3
    shear_feat = torch.log1p(torch.sqrt(s_dev.pow(2).sum(dim=(-2, -1)) + 1e-8))

    v_hat = v_curr / (v_norm + 1e-4).unsqueeze(-1)
    long_strain = torch.asinh(torch.einsum("bni,bnij,bnj->bn", v_hat, sym_g, v_hat))

    atom_flow = torch.stack([speed, persist, accel, div_feat, curl_feat, shear_feat, long_strain], dim=-1)  # [B, N, 7]

    # 4 strictly SO(3)-invariant directional edge velocity features
    u_r = unit_r if unit_r is not None else (disp / dist.unsqueeze(-1).clamp_min(1e-6))
    vi_exp = v_curr.unsqueeze(2).expand(-1, -1, k, -1)
    vi_dot_r = torch.asinh((vi_exp * u_r).sum(dim=-1))
    vj_dot_r = torch.asinh((vj * u_r).sum(dim=-1))
    vi_dot_vj = torch.asinh((vi_exp * vj).sum(dim=-1))
    dv_norm = torch.log1p(torch.sqrt(dv.pow(2).sum(dim=-1) + 1e-8))
    edge_flow = torch.stack([vi_dot_r, vj_dot_r, vi_dot_vj, dv_norm], dim=-1)  # [B, N, K, 4]
    return atom_flow, edge_flow


class EquivariantAtomLayer(nn.Module):
    """Lightweight SO(3)-equivariant atom message-passing layer over l=0 scalars and l in {4, 6} harmonics."""

    def __init__(
        self,
        hidden_s: int,
        d_v: int,
        l_degrees: tuple[int, ...],
        num_radial: int = 8,
        r_cut: float = 1.8,
        edge_extra_dim: int = 0,
    ):
        super().__init__()
        self.hidden_s = int(hidden_s)
        self.d_v = int(d_v)
        self.l_degrees = tuple(int(ell) for ell in l_degrees) if self.d_v > 0 else ()
        self.degree_dims = tuple(2 * ell + 1 for ell in self.l_degrees)
        self.r_cut = float(r_cut)
        self.edge_extra_dim = int(edge_extra_dim)

        self.radial = RadialBesselBasis(num_radial=num_radial, r_cut=self.r_cut)
        edge_in_dim = 2 * hidden_s + num_radial + self.edge_extra_dim
        self.edge_s = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_s),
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
                nn.Linear(edge_in_dim, hidden_s),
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
        edge_extra: torch.Tensor | None = None,
        *,
        rad_feat: torch.Tensor | None = None,
        env: torch.Tensor | None = None,
        harm_list: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n_atoms, k = nbr_idx.shape
        env_raw = env if env is not None else cosine_cutoff(dist, self.r_cut)
        env_u = env_raw.unsqueeze(-1)  # [B, N, K, 1]
        rad_f = rad_feat if rad_feat is not None else self.radial(dist, env=env_raw)  # [B, N, K, R]

        hs_i = h_s.unsqueeze(2).expand(-1, -1, k, -1)
        hs_j = _batch_gather_nodes(h_s, nbr_idx)
        if self.edge_extra_dim > 0:
            ex = edge_extra if edge_extra is not None else rad_f.new_zeros((b, n_atoms, k, self.edge_extra_dim))
            edge_in = torch.cat([hs_i, hs_j, rad_f, ex], dim=-1)
        else:
            edge_in = torch.cat([hs_i, hs_j, rad_f], dim=-1)
        msg_s = (self.edge_s(edge_in) * env_u).sum(dim=2) / float(max(k, 1))

        if self.d_v > 0 and self.degree_dims and self.edge_eq_weights is not None:
            if harm_list is None:
                unit_vec = disp / dist.unsqueeze(-1).clamp_min(1e-6)
                harm_list = real_spherical_harmonics(unit_vec, self.l_degrees)
            eq_w = (self.edge_eq_weights(edge_in) * env_u).view(b, n_atoms, k, self.d_v, len(self.degree_dims))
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
        velocity_flow_features: bool = False,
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
        self.velocity_flow_features = bool(velocity_flow_features)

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
        self._aux_fitted_py: bool = False
        self._flow_fitted_py: bool = False
        if self.normalize_aux and self.aux_dim > 0:
            self.register_buffer("aux_mean", torch.zeros(self.aux_dim))
            self.register_buffer("aux_std", torch.ones(self.aux_dim))
            self.register_buffer("aux_fitted", torch.tensor(False))
        else:
            self.aux_mean = None
            self.aux_std = None
            self.aux_fitted = None
        if self.velocity_flow_features:
            self.flow_dim = 7
            self.edge_flow_dim = 4
            self.flow_proj = nn.Linear(self.flow_dim, self.hidden_s, bias=False)
            nn.init.zeros_(self.flow_proj.weight)
            self.register_buffer("flow_mean", torch.zeros(self.flow_dim))
            self.register_buffer("flow_std", torch.ones(self.flow_dim))
            self.register_buffer("flow_fitted", torch.tensor(False))
        else:
            self.flow_dim = 0
            self.edge_flow_dim = 0
            self.flow_proj = None
            self.flow_mean = None
            self.flow_std = None
            self.flow_fitted = None
        self.register_buffer(
            "_unit_grid",
            make_periodic_grid_centers(self.grid_size, 1.0, torch.device("cpu"), torch.float32),
            persistent=False,
        )
        self.layers = nn.ModuleList(
            [
                EquivariantAtomLayer(
                    hidden_s=self.hidden_s,
                    d_v=self.d_v,
                    l_degrees=self.l_degrees,
                    num_radial=num_radial,
                    r_cut=self.r_atom,
                    edge_extra_dim=self.edge_flow_dim,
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

    def set_aux_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if self.aux_mean is not None and self.aux_std is not None and self.aux_fitted is not None:
            self.aux_mean.copy_(mean)
            self.aux_std.copy_(std)
            self.aux_fitted.fill_(True)
            self._aux_fitted_py = True

    def set_flow_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if self.flow_mean is not None and self.flow_std is not None and self.flow_fitted is not None:
            self.flow_mean.copy_(mean)
            self.flow_std.copy_(std)
            self.flow_fitted.fill_(True)
            self._flow_fitted_py = True

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._aux_fitted_py = bool(self.aux_fitted.item()) if self.aux_fitted is not None else False
        self._flow_fitted_py = bool(self.flow_fitted.item()) if self.flow_fitted is not None else False

    def forward(
        self,
        positions: torch.Tensor,
        *,
        atom_aux: torch.Tensor | None = None,
        box_length: float | torch.Tensor | None = None,
        precomputed_idx: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_idx: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Encode [B, N, 3] atomic coordinates into [B, G^3, hidden_s] and [B, G^3, d_v, M_harm]."""
        b, n_atoms, _ = positions.shape
        pos = positions.float()
        if box_length is None:
            b_len: float | torch.Tensor = self.default_box_length
        elif torch.is_tensor(box_length):
            b_len = box_length.float()
        else:
            b_len = float(box_length)

        ones = pos.new_ones((b, n_atoms, 1))
        h_s = self.atom_embed(ones)
        if atom_aux is not None and self.aux_proj is not None:
            aux_in = atom_aux.float()[..., : self.aux_dim]
            if self.normalize_aux and self._aux_fitted_py:
                aux_t = self.transform_atom_aux(aux_in)
                aux_in = (aux_t - self.aux_mean) / self.aux_std.clamp_min(1e-5)
            h_s = h_s + self.aux_proj(aux_in)
        h_eq = pos.new_zeros((b, n_atoms, self.d_v, sum(self.degree_dims))) if self.d_v > 0 else pos.new_zeros((b, n_atoms, 0, 0))

        if precomputed_idx is not None:
            nbr_idx, g_idx_pre = precomputed_idx
            disp, dist = _edges_from_indices(pos, pos, b_len, nbr_idx)
        else:
            nbr_idx, disp, dist = _knn_periodic(
                pos, pos, b_len, self.max_atom_neighbors, self.r_atom, exclude_self=True
            )
            g_idx_pre = None

        # Compute shared atom-graph cutoff, radial Bessel basis, unit vectors, and l=4,6 harmonics ONCE across all layers!
        atom_env = cosine_cutoff(dist, self.r_atom)
        atom_unit = disp / dist.unsqueeze(-1).clamp_min(1e-6)
        atom_rad = self.layers[0].radial(dist, env=atom_env) if len(self.layers) > 0 else None
        atom_harms = (
            real_spherical_harmonics(atom_unit, self.l_degrees)
            if (self.d_v > 0 and self.degree_dims and len(self.layers) > 0)
            else None
        )

        edge_flow: torch.Tensor | None = None
        if (
            self.velocity_flow_features
            and self.flow_proj is not None
            and atom_aux is not None
            and atom_aux.shape[-1] >= self.aux_dim + 6
        ):
            vel_block = atom_aux.float()[..., self.aux_dim : self.aux_dim + 6]
            v_curr, v_prev = vel_block[..., :3], vel_block[..., 3:6]
            atom_flow, edge_flow = compute_velocity_flow_features(
                v_curr, v_prev, nbr_idx, disp, dist, self.r_atom, env=atom_env, unit_r=atom_unit
            )
            if self._flow_fitted_py:
                atom_flow = (atom_flow - self.flow_mean) / self.flow_std.clamp_min(1e-5)
            h_s = h_s + self.flow_proj(atom_flow)

        for layer in self.layers:
            h_s, h_eq = layer(
                h_s,
                h_eq,
                nbr_idx,
                disp,
                dist,
                edge_extra=edge_flow,
                rad_feat=atom_rad,
                env=atom_env,
                harm_list=atom_harms,
            )

        # Bipartite periodic aggregation: Atoms -> G x G x G grid nodes with smooth cosine window w_{im}
        unit_grid = self._unit_grid.to(device=pos.device, dtype=pos.dtype)
        if torch.is_tensor(b_len):
            scale = b_len.view(b, 1, -1) if b_len.ndim > 1 else b_len.view(b, 1, 1)
            grid_pos = unit_grid.unsqueeze(0) * scale
        else:
            grid_pos = (unit_grid * float(b_len)).unsqueeze(0).expand(b, -1, -1)

        if g_idx_pre is not None:
            g_idx = g_idx_pre
            g_disp, g_dist = _edges_from_indices(grid_pos, pos, b_len, g_idx)
        else:
            g_idx, g_disp, g_dist = _knn_periodic(
                grid_pos, pos, b_len, self.max_grid_atoms, self.r_grid, exclude_self=False
            )
        g_env = cosine_cutoff(g_dist, self.r_grid)
        w_im = g_env.unsqueeze(-1)  # [B, M, K_g, 1]
        g_rad = self.grid_radial(g_dist, env=g_env)  # [B, M, K_g, R]

        hs_atoms = _batch_gather_nodes(h_s, g_idx)
        w_sum = w_im.sum(dim=2).clamp_min(1e-6)  # [B, M, 1] local smooth atom count proxy
        pooled_s = (w_im * hs_atoms).sum(dim=2) / w_sum
        pooled_rad = (w_im * g_rad).sum(dim=2) / w_sum
        density_hint = w_im.sum(dim=2) / float(max(self.max_grid_atoms, 1))
        grid_s = self.grid_s_proj(torch.cat([pooled_s, pooled_rad, density_hint], dim=-1))

        if self.d_v > 0 and self.degree_dims and self.grid_eq_gate is not None:
            total_m = sum(self.degree_dims)
            heq_atoms = _batch_gather_nodes(h_eq.reshape(b, n_atoms, self.d_v * total_m), g_idx).view(
                b, self.num_nodes, g_idx.shape[2], self.d_v, total_m
            )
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

        if return_idx:
            return grid_s, grid_eq, (nbr_idx, g_idx)
        return grid_s, grid_eq
