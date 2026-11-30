"""Scale-invariant Sobolev / tangent response regularization aligning latent drift sensitivity with simulator JVPs."""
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
    """Regularize relative tangent response of conservative drift along simulator perturbation directions.

    Strictly invariant to global rescaling `drift -> c * drift` (by using log-space standardization),
    guaranteeing zero artificial inflation of the conservative drift magnitude `|-M grad F_theta|`.
    """
    b = obs.shape[0]
    p_dirs = tangent_dirs.shape[1]
    # Sample on CPU to avoid GPU-CPU synchronization stall inside the training step
    dir_idx = int(torch.randint(0, p_dirs, ()).item())
    v_dir = tangent_dirs[:, dir_idx]

    # Exact forward-mode AD JVP (avoids double-backward trick in autograd.functional.jvp and unlocks torch.compile!)
    with torch.autograd.forward_ad.dual_level():
        dual_in = torch.autograd.forward_ad.make_dual(obs.float(), v_dir.float())
        dual_out = encode_drift_fn(dual_in)
        jvp_drift = torch.autograd.forward_ad.unpack_dual(dual_out).tangent
        if jvp_drift is None:
            jvp_drift = torch.zeros_like(torch.autograd.forward_ad.unpack_dual(dual_out).primal)
    jvp_flat = jvp_drift.reshape(b, -1)
    pred_mag = torch.sqrt(jvp_flat.pow(2).mean(dim=-1) + 1e-10)

    tgt = target_compliance.float()
    if tgt.ndim == 2 and tgt.shape[1] == p_dirs:
        tgt_mag = tgt[:, dir_idx].abs()
    else:
        tgt_mag = torch.sqrt(tgt[..., dir_idx].reshape(b, -1).pow(2).mean(dim=-1) + 1e-10)

    if compliance_head is not None:
        pred_mag = compliance_head(pred_mag.unsqueeze(-1)).squeeze(-1).abs()

    # Log-domain z-score alignment: 100% invariant to multiplicative scale factor between atomic & latent units!
    pred_log = torch.log(pred_mag + 1e-6)
    tgt_log = torch.log(tgt_mag + 1e-6)
    pred_std = (pred_log - pred_log.mean()) / (pred_log.std(unbiased=False) + 1e-5)
    tgt_std = (tgt_log - tgt_log.mean()) / (tgt_log.std(unbiased=False) + 1e-5)
    corr = (pred_std * tgt_std).mean()
    loss = 1.0 - corr
    return loss, {"jvp_loss": loss.detach(), "jvp_corr": corr.detach()}
