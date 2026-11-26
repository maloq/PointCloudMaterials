"""Two-Sample alpha-Energy Score over marginal states and joint rollout trajectories."""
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


def trajectory_swarm_energy_loss(
    pred_traj: torch.Tensor,
    target_traj: torch.Tensor,
    *,
    alpha: float = 1.0,
    joint_weight: float = 0.5,
    marginal_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Combine Joint Trajectory alpha-Energy Score and per-step Marginal Energy Score.

    Args:
        pred_traj: [B, S, K, ...] model rollout swarm over K macrosteps.
        target_traj: [B, M_sw, K, ...] MD ground-truth swarm over K macrosteps.
    """
    b, s, k = pred_traj.shape[:3]
    m_sw = target_traj.shape[1]

    total = pred_traj.new_zeros((), dtype=torch.float32)
    stats: dict[str, torch.Tensor] = {}

    if joint_weight > 0.0:
        p_joint = pred_traj.reshape(b, s, -1)
        t_joint = target_traj.reshape(b, m_sw, -1)
        j_loss, j_info = swarm_energy_score(p_joint, t_joint, alpha=alpha)
        total = total + float(joint_weight) * j_loss
        stats["joint_es"] = j_loss.detach()
        stats["attract"] = j_info["attract"]
        stats["repel"] = j_info["repel"]

    if marginal_weight > 0.0:
        p_steps = pred_traj.movedim(2, 0).reshape(k * b, s, -1)
        t_steps = target_traj.movedim(2, 0).reshape(k * b, m_sw, -1)
        m_loss, m_info = swarm_energy_score(p_steps, t_steps, alpha=alpha)
        total = total + float(marginal_weight) * m_loss
        stats["marginal_es"] = m_loss.detach()
        stats.setdefault("attract", m_info["attract"])
        stats.setdefault("repel", m_info["repel"])

    return total, stats
