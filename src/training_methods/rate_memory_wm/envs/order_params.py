"""Differentiable GPU Steinhardt q4/q6, Ten Wolde-Frenkel bonds, Lechner-Dellago q_bar, cluster (n_core, n_pre), and 3D grid fields."""
from __future__ import annotations

import torch

from ..models.grid_encoder import _knn_periodic, make_periodic_grid_centers
from ..models.harmonics import cosine_cutoff, real_spherical_harmonics


def compute_steinhardt_lechner_dellago(
    positions: torch.Tensor,
    box_length: float | torch.Tensor,
    *,
    r_nb: float = 1.40,
    max_neighbors: int = 18,
    xi_threshold: float = 6.5,
    q6_core_threshold: float = 0.40,
    q6_pre_threshold: float = 0.27,
) -> dict[str, torch.Tensor]:
    """Compute per-atom Steinhardt q4/q6, Ten Wolde-Frenkel xi_i, Lechner-Dellago q_bar6/4, and soft (w_core, w_pre).

    Note: Using real Racah-normalized spherical harmonics Y_l, the inner product sum_m Y_lm(u) Y_lm(v)
    equals the exact complex inner product Re sum_m Y_lm^{complex}(u) Y_lm^{complex*}(v) by SO(3) orthogonality!
    """
    b, n_atoms, _ = positions.shape
    nbr_idx, disp, dist = _knn_periodic(
        positions.float(), positions.float(), box_length, max_neighbors, r_nb * 1.15, exclude_self=True
    )
    # Smooth neighbor mask inside first minimum of g(r)
    w_nb = torch.sigmoid((float(r_nb) - dist) / 0.04)  # [B, N, K]
    w_sum = w_nb.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    unit_vec = disp / dist.unsqueeze(-1).clamp_min(1e-6)

    y4, y6 = real_spherical_harmonics(unit_vec, degrees=(4, 6))  # [B, N, K, 9], [B, N, K, 13]
    q4_vec = (w_nb.unsqueeze(-1) * y4).sum(dim=2) / w_sum        # [B, N, 9]
    q6_vec = (w_nb.unsqueeze(-1) * y6).sum(dim=2) / w_sum        # [B, N, 13]

    # Normalized q6 tilde for Ten Wolde-Frenkel bond coherence c_ij
    q6_tilde = q6_vec / (q6_vec.norm(dim=-1, keepdim=True) + 1e-8)
    q6_nbr = torch.gather(
        q6_tilde.unsqueeze(1).expand(-1, n_atoms, -1, -1),
        2,
        nbr_idx.unsqueeze(-1).expand(-1, -1, -1, 13),
    )
    c_ij = (q6_tilde.unsqueeze(2) * q6_nbr).sum(dim=-1)  # [B, N, K]
    xi = (w_nb * torch.sigmoid((c_ij - 0.50) / 0.05)).sum(dim=-1)  # [B, N]

    # Lechner-Dellago locally averaged order parameter q_bar_l(i) including self + neighbor shell
    q6_neighbors = torch.gather(
        q6_vec.unsqueeze(1).expand(-1, n_atoms, -1, -1),
        2,
        nbr_idx.unsqueeze(-1).expand(-1, -1, -1, 13),
    )
    q4_neighbors = torch.gather(
        q4_vec.unsqueeze(1).expand(-1, n_atoms, -1, -1),
        2,
        nbr_idx.unsqueeze(-1).expand(-1, -1, -1, 9),
    )
    denom = 1.0 + w_nb.sum(dim=-1, keepdim=True)
    q6_bar_vec = (q6_vec + (w_nb.unsqueeze(-1) * q6_neighbors).sum(dim=2)) / denom
    q4_bar_vec = (q4_vec + (w_nb.unsqueeze(-1) * q4_neighbors).sum(dim=2)) / denom
    q6_bar = torch.sqrt(q6_bar_vec.pow(2).sum(dim=-1) + 1e-12)
    q4_bar = torch.sqrt(q4_bar_vec.pow(2).sum(dim=-1) + 1e-12)

    w_core = torch.sigmoid((xi - float(xi_threshold)) / 0.50) * torch.sigmoid((q6_bar - float(q6_core_threshold)) / 0.02)
    w_pre = (1.0 - w_core) * torch.sigmoid((q6_bar - float(q6_pre_threshold)) / 0.02)

    return {
        "xi": xi,
        "q6_bar": q6_bar,
        "q4_bar": q4_bar,
        "w_core": w_core,
        "w_pre": w_pre,
        "nbr_idx": nbr_idx,
        "dist": dist,
    }


@torch.no_grad()
def largest_cluster_membership(
    w_core: torch.Tensor,
    w_pre: torch.Tensor,
    nbr_idx: torch.Tensor,
    dist: torch.Tensor,
    *,
    r_nb: float = 1.40,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return masses, the largest component mask, and component IDs (zero for liquid)."""
    b, n_atoms, k = nbr_idx.shape
    dev = w_core.device
    w_tot = w_core + w_pre
    active = w_tot > 0.50  # [B, N]

    active_nbr = torch.gather(active, 1, nbr_idx.reshape(b, -1)).view(b, n_atoms, k)
    edge_mask = active.unsqueeze(-1) & active_nbr & (dist < float(r_nb))  # [B, N, K]

    atom_labels = torch.arange(1, n_atoms + 1, device=dev, dtype=torch.int64).unsqueeze(0).expand(b, -1)
    labels = torch.where(active, atom_labels, torch.zeros_like(atom_labels))
    flat_nbr = nbr_idx.reshape(b, -1)

    for step in range(n_atoms):
        prev = labels
        nbr_lbl = torch.gather(labels, 1, flat_nbr).view(b, n_atoms, k)
        fwd_max = torch.where(edge_mask, nbr_lbl, torch.zeros_like(nbr_lbl)).amax(dim=-1)
        next_lbl = torch.maximum(labels, fwd_max)
        src_rep = torch.where(edge_mask, next_lbl.unsqueeze(-1).expand_as(nbr_lbl), torch.zeros_like(nbr_lbl))
        next_lbl = next_lbl.scatter_reduce(1, flat_nbr, src_rep.reshape(b, -1), reduce="amax", include_self=True)
        labels = torch.where(active, next_lbl, torch.zeros_like(next_lbl))
        if (step + 1) % 6 == 0 and torch.equal(labels, prev):
            break

    core_bins = w_core.new_zeros((b, n_atoms + 1))
    pre_bins = w_pre.new_zeros((b, n_atoms + 1))
    core_bins.scatter_add_(1, labels, w_core * active.to(w_core.dtype))
    pre_bins.scatter_add_(1, labels, w_pre * active.to(w_pre.dtype))

    comp_tot = core_bins[:, 1:] + pre_bins[:, 1:]
    has_any = active.any(dim=-1)
    best_idx = comp_tot.argmax(dim=-1, keepdim=True)
    best_core = torch.gather(core_bins[:, 1:], 1, best_idx).squeeze(-1)
    best_pre = torch.gather(pre_bins[:, 1:], 1, best_idx).squeeze(-1)

    liq_core = w_core.sum(dim=-1)
    liq_pre = w_pre.sum(dim=-1)
    masses = torch.stack(
        [
            torch.where(has_any, best_core, liq_core),
            torch.where(has_any, best_pre, liq_pre),
        ],
        dim=-1,
    )

    return masses, active & (labels == best_idx + 1), labels


def largest_cluster_masses(
    w_core: torch.Tensor, w_pre: torch.Tensor, nbr_idx: torch.Tensor, dist: torch.Tensor, *, r_nb: float = 1.40,
) -> torch.Tensor:
    return largest_cluster_membership(w_core, w_pre, nbr_idx, dist, r_nb=r_nb)[0]


def compute_grid_physical_fields(
    positions: torch.Tensor,
    box_length: float | torch.Tensor,
    *,
    atom_energies: torch.Tensor | None = None,
    grid_size: int = 8,
    r_grid: float = 3.20,
    r_pair_min: float = 0.90,
    r_pair_max: float = 2.20,
    num_g_bins: int = 6,
    max_atom_neighbors: int = 24,
    max_grid_atoms: int = 48,
) -> torch.Tensor:
    """Compute 8 physical anchor observables per grid cell [B, G^3, 8]:
    [rho^(m), u^(m), g_1^(m), ..., g_6^(m)] with fixed physical units.
    """
    b, n_atoms, _ = positions.shape
    pos = positions.float()
    if torch.is_tensor(box_length):
        b_len = box_length.float()
        vol_cell = (b_len.prod(dim=-1) if b_len.ndim > 1 else b_len.pow(3)).view(b, 1, 1) / float(grid_size ** 3)
        unit_grid = make_periodic_grid_centers(grid_size, 1.0, pos.device, pos.dtype)
        scale = b_len.view(b, 1, -1) if b_len.ndim > 1 else b_len.view(b, 1, 1)
        grid_pos = unit_grid.unsqueeze(0) * scale
    else:
        b_len = float(box_length)
        vol_cell = (b_len ** 3) / float(grid_size ** 3)
        grid_pos = make_periodic_grid_centers(grid_size, b_len, pos.device, pos.dtype).unsqueeze(0).expand(b, -1, -1)

    # Atom-atom pair distances for local g(r) bins (and shifted LJ proxy energy if atom_energies not supplied)
    _, _, aa_dist = _knn_periodic(pos, pos, b_len, max_atom_neighbors, r_pair_max * 1.15, exclude_self=True)
    centers = torch.linspace(r_pair_min, r_pair_max, num_g_bins, device=pos.device, dtype=pos.dtype)
    sigma_bin = (r_pair_max - r_pair_min) / float(max(num_g_bins - 1, 1))
    # [B, N, K, 6] -> sum over neighbors -> [B, N, 6]
    valid = (aa_dist < r_pair_max * 1.10).unsqueeze(-1).to(pos.dtype)
    g_atom = (
        torch.exp(-0.5 * ((aa_dist.unsqueeze(-1) - centers) / sigma_bin).pow(2)) * valid
    ).sum(dim=2)

    if atom_energies is None:
        # Smooth repulsive-attractive pair energy proxy in dimensionless units
        d_clamp = aa_dist.clamp_min(0.82)
        inv6 = (1.0 / d_clamp).pow(6)
        lj_pair = 4.0 * (inv6.pow(2) - inv6) * (aa_dist < 2.50).to(pos.dtype)
        u_atom = 0.5 * lj_pair.sum(dim=-1, keepdim=True)  # [B, N, 1]
    else:
        u_atom = atom_energies.float().view(b, n_atoms, 1)

    # Smooth cosine window pooling onto G x G x G grid nodes
    m_nodes = grid_size ** 3
    g_idx, _, g_dist = _knn_periodic(grid_pos, pos, b_len, max_grid_atoms, r_grid, exclude_self=False)
    w_im = cosine_cutoff(g_dist, r_grid).unsqueeze(-1)  # [B, M, K_g, 1]
    w_sum = w_im.sum(dim=2).clamp_min(1e-6)

    # Normalize local density rho^(m) so average over cell matches bulk number density N / V
    raw_rho = w_im.sum(dim=2)  # [B, M, 1]
    mean_rho = raw_rho.mean(dim=1, keepdim=True).clamp_min(1e-6)
    bulk_rho = float(n_atoms) / (vol_cell * float(m_nodes)) if torch.is_tensor(vol_cell) else float(n_atoms) / (vol_cell * float(m_nodes))
    rho_m = raw_rho / mean_rho * bulk_rho

    atom_pack = torch.cat([u_atom, g_atom], dim=-1)  # [B, N, 7]
    gathered = torch.gather(
        atom_pack.unsqueeze(1).expand(-1, m_nodes, -1, -1),
        2,
        g_idx.unsqueeze(-1).expand(-1, -1, -1, 1 + num_g_bins),
    )
    ug_m = (w_im * gathered).sum(dim=2) / w_sum  # [B, M, 7]
    return torch.cat([rho_m, ug_m], dim=-1)      # [B, M, 8]
