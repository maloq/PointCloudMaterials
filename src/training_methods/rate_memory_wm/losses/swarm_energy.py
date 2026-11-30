"""Multi-scale Two-Sample alpha-Energy Score over global trajectories, 3D patches, and hotspot contrast profiles."""
from __future__ import annotations

import torch


def _pairwise_alpha_distance(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0, eps: float = 1e-8) -> torch.Tensor:
    """Smooth pairwise ||x_i - y_j||_2^alpha for x [B, N, D], y [B, M, D] (safe gradients near 0)."""
    diff_sq = (x.unsqueeze(2) - y.unsqueeze(1)).pow(2).sum(dim=-1)
    if abs(alpha - 2.0) < 1e-6:
        return diff_sq
    dist = torch.sqrt(diff_sq + eps)
    if abs(alpha - 1.0) < 1e-6:
        return dist
    return dist.pow(float(alpha))


def swarm_energy_score(
    pred_swarm: torch.Tensor,
    target_swarm: torch.Tensor,
    *,
    alpha: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute strictly proper Two-Sample alpha-Energy Score for [B, S, D] vs [B, M_sw, D].

    When S == 1, reduces cleanly to E||Z_hat - Z_MD||^alpha (deterministic / single-sample limit).
    """
    b, s, d = pred_swarm.shape
    scale = max(float(d), 1.0) ** 0.5
    p = pred_swarm.float() / scale
    t = target_swarm.float() / scale

    cross_dist = _pairwise_alpha_distance(p, t, alpha=alpha).mean(dim=(1, 2))
    if s > 1:
        pair_dist = _pairwise_alpha_distance(p, p, alpha=alpha)
        mask = ~torch.eye(s, dtype=torch.bool, device=pred_swarm.device)
        self_repel = pair_dist[:, mask].mean(dim=-1)
    else:
        self_repel = torch.zeros_like(cross_dist)

    score = (cross_dist - 0.5 * self_repel).mean()
    return score, {
        "attract": cross_dist.mean().detach(),
        "repel": self_repel.mean().detach(),
    }


def _alpha_from_sq(diff_sq: torch.Tensor, alpha: float, eps: float = 1e-8) -> torch.Tensor:
    if abs(alpha - 2.0) < 1e-6:
        return diff_sq
    dist = torch.sqrt(diff_sq + eps)
    if abs(alpha - 1.0) < 1e-6:
        return dist
    return dist.pow(float(alpha))


def _flat_traj_es(
    p_t: torch.Tensor,
    t_t: torch.Tensor,
    *,
    alpha: float,
    joint_weight: float,
    marginal_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Evaluate Joint + Marginal Swarm Energy Score on [B, S, K, D_feat] vs [B, M_sw, K, D_feat].

    Computes per-timestep squared feature distances ONCE and reuses them for both marginal and joint scores
    (exact mathematical identity, 2x less memory and compute!).
    """
    b, s, k = p_t.shape[:3]
    m_sw = t_t.shape[1]
    p_k = p_t.reshape(b, s, k, -1).float().movedim(2, 1)  # [B, K, S, D]
    t_k = t_t.reshape(b, m_sw, k, -1).float().movedim(2, 1)  # [B, K, M_sw, D]
    d_feat = max(float(p_k.shape[-1]), 1.0)

    cross_sq_k = (p_k.unsqueeze(3) - t_k.unsqueeze(2)).pow(2).sum(dim=-1)  # [B, K, S, M_sw]
    if s > 1:
        self_sq_k = (p_k.unsqueeze(3) - p_k.unsqueeze(2)).pow(2).sum(dim=-1)  # [B, K, S, S]
        off_mask = ~torch.eye(s, dtype=torch.bool, device=p_t.device)
    else:
        self_sq_k = None
        off_mask = None

    total = p_t.new_zeros((), dtype=torch.float32)
    stats: dict[str, torch.Tensor] = {}

    if joint_weight > 0.0:
        scale_j_sq = float(k) * d_feat
        cross_j = _alpha_from_sq(cross_sq_k.sum(dim=1) / scale_j_sq, alpha).mean(dim=(1, 2))
        if self_sq_k is not None and off_mask is not None:
            repel_j = _alpha_from_sq(self_sq_k.sum(dim=1) / scale_j_sq, alpha)[:, off_mask].mean(dim=-1)
        else:
            repel_j = torch.zeros_like(cross_j)
        j_loss = (cross_j - 0.5 * repel_j).mean()
        total = total + float(joint_weight) * j_loss
        stats["joint_es"] = j_loss.detach()
        stats["attract"] = cross_j.mean().detach()
        stats["repel"] = repel_j.mean().detach()

    if marginal_weight > 0.0:
        cross_m = _alpha_from_sq(cross_sq_k / d_feat, alpha).mean(dim=(2, 3))  # [B, K]
        if self_sq_k is not None and off_mask is not None:
            repel_m = _alpha_from_sq(self_sq_k / d_feat, alpha)[:, :, off_mask].mean(dim=-1)  # [B, K]
        else:
            repel_m = torch.zeros_like(cross_m)
        m_loss = (cross_m - 0.5 * repel_m).mean()
        total = total + float(marginal_weight) * m_loss
        stats["marginal_es"] = m_loss.detach()
        stats.setdefault("attract", cross_m.mean().detach())
        stats.setdefault("repel", repel_m.mean().detach())

    return total, stats


def _spatial_hotspot_profile(
    traj_grid: torch.Tensor,
    *,
    include_spatial_coherence: bool = False,
    uniform_quantiles: bool = False,
) -> torch.Tensor:
    """Extract spatial distribution & coherence profile `[B, S, K, n_stats * C]` across M grid cells.

    - `uniform_quantiles=True` (n_stats=9, completely domain-agnostic):
        [mean, std, q10, q25, q50, q75, q90, locally-smoothed q90, 6-neighbor Moran's I].
    - `include_spatial_coherence=True` (n_stats=7):
        [mean, std, top-6% mean, bottom-6% mean, median, locally-smoothed top-6%, Moran's I].
    - Default (n_stats=5):
        [mean, std, top-6% mean, bottom-6% mean, median].
    """
    m_nodes = traj_grid.shape[3]
    mean_m = traj_grid.mean(dim=3)
    var_m = traj_grid.var(dim=3, unbiased=False)
    std_m = torch.sqrt(var_m + 1e-6)
    s_vals = torch.sort(traj_grid, dim=3).values

    if not include_spatial_coherence and not uniform_quantiles:
        k_hot = max(1, m_nodes // 16)
        bot_cold = s_vals[:, :, :, :k_hot, :].mean(dim=3)
        top_hot = s_vals[:, :, :, -k_hot:, :].mean(dim=3)
        med_bulk = s_vals[:, :, :, (m_nodes - 1) // 2, :]
        return torch.cat([mean_m, std_m, top_hot, bot_cold, med_bulk], dim=-1)

    b, s, k, _, c = traj_grid.shape
    g = round(m_nodes ** (1.0 / 3.0))
    if g * g * g != m_nodes or g < 3:
        raise ValueError(f"Spatial coherence / quantile profile requires a cubic G^3 grid (G>=3), got M={m_nodes}")
    xg = traj_grid.view(b, s, k, g, g, g, c)
    px = torch.cat([xg[:, :, :, -1:], xg, xg[:, :, :, :1]], dim=3)
    py = torch.cat([xg[:, :, :, :, -1:], xg, xg[:, :, :, :, :1]], dim=4)
    pz = torch.cat([xg[:, :, :, :, :, -1:], xg, xg[:, :, :, :, :, :1]], dim=5)
    nb_mean = (
        px[:, :, :, :-2] + px[:, :, :, 2:]
        + py[:, :, :, :, :-2] + py[:, :, :, :, 2:]
        + pz[:, :, :, :, :, :-2] + pz[:, :, :, :, :, 2:]
    ) * (1.0 / 6.0)
    nb_flat = nb_mean.reshape(b, s, k, m_nodes, c)
    smooth_flat = (traj_grid + 6.0 * nb_flat) * (1.0 / 7.0)
    smooth_sorted = torch.sort(smooth_flat, dim=3).values
    x0 = traj_grid - mean_m.unsqueeze(3)
    nb0 = nb_flat - mean_m.unsqueeze(3)
    face_corr = (x0 * nb0).mean(dim=3) / (var_m + 1e-3)

    if uniform_quantiles:
        idx_q = [int(round(q * (m_nodes - 1))) for q in (0.10, 0.25, 0.50, 0.75, 0.90)]
        qs = [s_vals[:, :, :, iq, :] for iq in idx_q]
        smooth_q90 = smooth_sorted[:, :, :, idx_q[-1], :]
        return torch.cat([mean_m, std_m, *qs, smooth_q90, face_corr], dim=-1)

    k_hot = max(1, m_nodes // 16)
    bot_cold = s_vals[:, :, :, :k_hot, :].mean(dim=3)
    top_hot = s_vals[:, :, :, -k_hot:, :].mean(dim=3)
    med_bulk = s_vals[:, :, :, (m_nodes - 1) // 2, :]
    smooth_top = smooth_sorted[:, :, :, -k_hot:, :].mean(dim=3)
    return torch.cat([mean_m, std_m, top_hot, bot_cold, med_bulk, smooth_top, face_corr], dim=-1)


def trajectory_swarm_energy_loss(
    pred_traj: torch.Tensor,
    target_traj: torch.Tensor,
    *,
    alpha: float = 1.0,
    joint_weight: float = 0.5,
    marginal_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Multi-scale Joint + Marginal Swarm alpha-Energy Score.

    For 3D spatial grids `[B, S, K, M_nodes, C]` (with M_nodes = G^3 >= 8), combines:
      1. Global box trajectory Energy Score (correlated whole-box bifurcation),
      2. Local 2x2x2 subvolume Patch Energy Score (pins nucleation to the true 3D prestructured pocket),
      3. Spatial Hotspot/Contrast Profile Energy Score (preserves sharp nucleus-vs-melt phase boundary).
    """
    global_loss, stats = _flat_traj_es(
        pred_traj,
        target_traj,
        alpha=alpha,
        joint_weight=joint_weight,
        marginal_weight=marginal_weight,
    )

    if pred_traj.ndim != 5 or pred_traj.shape[3] < 8:
        return global_loss, stats

    b, s, k, m_nodes, c = pred_traj.shape
    m_sw = target_traj.shape[1]
    g = round(m_nodes ** (1.0 / 3.0))

    # Hotspot contrast profile Energy Score (blocks uniform box brightening!)
    prof_pred = _spatial_hotspot_profile(pred_traj)
    prof_tgt = _spatial_hotspot_profile(target_traj)
    prof_loss, _ = _flat_traj_es(
        prof_pred,
        prof_tgt,
        alpha=alpha,
        joint_weight=joint_weight,
        marginal_weight=marginal_weight,
    )

    if g >= 4 and g % 2 == 0 and g * g * g == m_nodes:
        gh = g // 2
        # Pool 2x2x2 subvolumes -> N_patches = gh^3 (64 subvolumes of ~3.2 sigma each)
        p_patch = (
            pred_traj.view(b, s, k, gh, 2, gh, 2, gh, 2, c)
            .mean(dim=(4, 6, 8))
            .reshape(b, s, k, gh**3, c)
            .permute(0, 3, 1, 2, 4)
            .reshape(b * (gh**3), s, k, c)
        )
        t_patch = (
            target_traj.view(b, m_sw, k, gh, 2, gh, 2, gh, 2, c)
            .mean(dim=(4, 6, 8))
            .reshape(b, m_sw, k, gh**3, c)
            .permute(0, 3, 1, 2, 4)
            .reshape(b * (gh**3), m_sw, k, c)
        )
        patch_loss, _ = _flat_traj_es(
            p_patch,
            t_patch,
            alpha=alpha,
            joint_weight=joint_weight,
            marginal_weight=marginal_weight,
        )
        total = 0.35 * global_loss + 0.35 * patch_loss + 0.30 * prof_loss
        stats["patch_es"] = patch_loss.detach()
        stats["contrast_es"] = prof_loss.detach()
        return total, stats

    total = 0.55 * global_loss + 0.45 * prof_loss
    stats["contrast_es"] = prof_loss.detach()
    return total, stats
