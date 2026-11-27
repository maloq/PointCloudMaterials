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


def _flat_traj_es(
    p_t: torch.Tensor,
    t_t: torch.Tensor,
    *,
    alpha: float,
    joint_weight: float,
    marginal_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Evaluate Joint + Marginal Swarm Energy Score on [B, S, K, D_feat] vs [B, M_sw, K, D_feat]."""
    b, s, k = p_t.shape[:3]
    m_sw = t_t.shape[1]
    total = p_t.new_zeros((), dtype=torch.float32)
    stats: dict[str, torch.Tensor] = {}

    if joint_weight > 0.0:
        j_loss, j_info = swarm_energy_score(p_t.reshape(b, s, -1), t_t.reshape(b, m_sw, -1), alpha=alpha)
        total = total + float(joint_weight) * j_loss
        stats["joint_es"] = j_loss.detach()
        stats["attract"] = j_info["attract"]
        stats["repel"] = j_info["repel"]

    if marginal_weight > 0.0:
        m_loss, m_info = swarm_energy_score(
            p_t.movedim(2, 0).reshape(k * b, s, -1),
            t_t.movedim(2, 0).reshape(k * b, m_sw, -1),
            alpha=alpha,
        )
        total = total + float(marginal_weight) * m_loss
        stats["marginal_es"] = m_loss.detach()
        stats.setdefault("attract", m_info["attract"])
        stats.setdefault("repel", m_info["repel"])

    return total, stats


def _spatial_hotspot_profile(traj_grid: torch.Tensor) -> torch.Tensor:
    """Extract permutation-invariant droplet-vs-bulk contrast profile [B, S, K, 5 * C] across M grid cells.

    Statistics per channel: [mean, std, top-6% hotspot mean, bottom-6% coldspot mean, bulk median].
    Prevents uniform whole-box brightening and enforces sharp solid-droplet vs liquid-bulk contrast!
    """
    m_nodes = traj_grid.shape[3]
    k_hot = max(1, m_nodes // 16)  # 32 cells on 8^3=512 (~critical nucleus + prestructured shell volume)
    mean_m = traj_grid.mean(dim=3)
    std_m = torch.sqrt(traj_grid.var(dim=3, unbiased=False) + 1e-6)
    top_hot = torch.topk(traj_grid, k=k_hot, dim=3, largest=True).values.mean(dim=3)
    bot_cold = -torch.topk(-traj_grid, k=k_hot, dim=3, largest=True).values.mean(dim=3)
    med_bulk = traj_grid.median(dim=3).values
    return torch.cat([mean_m, std_m, top_hot, bot_cold, med_bulk], dim=-1)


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
