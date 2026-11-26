"""Sobolev / tangent response regularization aligning latent drift sensitivity with simulator JVPs."""
from __future__ import annotations

from typing import Callable

import torch


def sobolev_jvp_loss(
    encode_drift_fn: Callable[[torch.Tensor], torch.Tensor],
    obs: torch.Tensor,
    tangent_dirs: torch.Tensor,
    target_compliance: torch.Tensor,
    compliance_head: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Regularize tangent response of conservative drift along simulator perturbation directions.

    Args:
        encode_drift_fn: maps primary coordinates `obs` [B, ...] -> drift vector [B, D_z].
        obs: [B, ...] primary coordinates X_t.
        tangent_dirs: [B, P, ...] orthogonal perturbation directions V_p in observation space,
            OR None when using compliance summary supervision only.
        target_compliance: [B, P] or [B, ..., P] ground-truth simulator JVP response magnitudes / projections.
        compliance_head: optional linear/MLP head mapping directional JVP norms or latent state to target shape.
    """
    b = obs.shape[0]
    p_dirs = tangent_dirs.shape[1]
    dir_idx = int(torch.randint(0, p_dirs, (), device=obs.device).item())
    v_dir = tangent_dirs[:, dir_idx]

    _, jvp_drift = torch.autograd.functional.jvp(
        encode_drift_fn,
        obs.float(),
        v_dir.float(),
        create_graph=True,
    )
    # Directional response energy per sample: log-stabilized RMS tangent norm ||J_drift(X_t) v_p||_2
    jvp_flat = jvp_drift.reshape(b, -1)
    pred_mag = torch.sqrt(jvp_flat.pow(2).mean(dim=-1) + 1e-8)

    tgt = target_compliance.float()
    if tgt.ndim == 2 and tgt.shape[1] == p_dirs:
        tgt_mag = tgt[:, dir_idx]
    else:
        # Atom-wise compliance [B, N, P] -> global RMS compliance along direction dir_idx
        tgt_mag = torch.sqrt(tgt[..., dir_idx].reshape(b, -1).pow(2).mean(dim=-1) + 1e-8)

    if compliance_head is not None:
        pred_mag = compliance_head(pred_mag.unsqueeze(-1)).squeeze(-1)

    # Scale-normalized cosine + amplitude MSE so latent compliance tracks true Hessian/barrier softness
    pred_std = (pred_mag - pred_mag.mean()) / (pred_mag.std() + 1e-6)
    tgt_std = (tgt_mag - tgt_mag.mean()) / (tgt_mag.std() + 1e-6)
    loss = (pred_std - tgt_std).pow(2).mean() + 0.1 * (pred_mag - tgt_mag).pow(2).mean()
    corr = (pred_std * tgt_std).mean().detach()
    return loss, {"jvp_loss": loss.detach(), "jvp_corr": corr}
