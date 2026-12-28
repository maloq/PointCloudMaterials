"""Physical inputs are in angstrom and ps. Internal positions are fractional."""
from typing import NamedTuple
import torch
from torch import Tensor
from . import STEP_PS, HISTORY
from .neighbors import checked_graph, gather, image, spacing


class ParticleState(NamedTuple):
    q: Tensor
    v: Tensor
    h: Tensor
    dx: Tensor
    length: Tensor
    dl: Tensor
    dl_ema: Tensor
    rms: Tensor
    l0: Tensor
    types: Tensor | None
    species_sig: Tensor

    def detach(self):
        return ParticleState(*(x.detach() if x is not None else None for x in self))


def physical(s):
    return s.q * s.length, s.v * s.rms, s.length.flatten(1).expand(-1, 3)


def zero_mean(x):
    return x - x.mean(-2, keepdim=True)


center = zero_mean


def zero_momentum(v, species_sig=None):
    if species_sig is None:
        return zero_mean(v)
    m = (-2 * species_sig[..., :1]).exp()
    return v - (m * v).sum(-2, keepdim=True) / m.sum(-2, keepdim=True)


def lengths(box):
    return box.reshape(*box.shape[:2], 1, -1)[..., :1].float()


def type_batch(types, q):
    if types is None:
        return None
    return torch.as_tensor(types, device=q.device, dtype=torch.int32).expand(len(q), q.size(-2))


@torch.no_grad()
def compute_prefix_species_sig(q_hist, v_hist, L_hist, types, cutoff=1.32, *, fast=True):
    """Aggregate anonymous class statistics on the observed physical prefix only."""
    from .geometry import geometry_and_weights

    out = q_hist.new_zeros(len(q_hist), q_hist.size(2), 4, dtype=torch.float32)
    types = type_batch(types, q_hist)
    if types is None:
        return out
    L = lengths(L_hist)[:, :HISTORY + 1]
    frac = q_hist[:, :HISTORY + 1].float() / L
    energy = center(v_hist[:, :HISTORY + 1].float()).square().mean((1, 3))
    for b, tags in enumerate(types):
        classes = tags.unique()
        if len(classes) == 1:
            continue
        sums = out[b].clone()
        for x in frac[b].split(max(1, 32768 // len(tags))):
            idx = checked_graph(x, fast, radius=cutoff)
            _, r, w, _ = geometry_and_weights(x, idx, fast)
            same = tags[idx.long()] == tags[:, None]
            like = w * same[..., None]
            other = w * (~same)[..., None]
            sums += torch.cat([z.sum((0, 2)) for z in (like, like*r, other, other*r)], -1)
        a, ar, c, cr = sums.sum(0)
        ref = (ar + cr) / (a + c).clamp_min(1e-8)
        for tag in classes:
            mask = tags == tag
            a, ar, c, cr = sums[mask].sum(0)
            f = c / (a + c).clamp_min(1e-8)
            log_ratio = 0.5 * ((energy[b, mask].mean() + 1e-12) / (energy[b].mean() + 1e-12)).log()
            out[b, mask] = torch.stack((log_ratio, torch.where(a > 0, ar/a - ref, 0.),
                                        f * (cr/c.clamp_min(1e-8) - ref), f))
    return out


def dimensionless_context(s, v_step_ref, strain_ref, dl_drift_ref):
    step = (s.rms * STEP_PS) / (s.length * spacing(s.q.size(1)))
    ratio = (s.v.square().mean((1, 2), keepdim=True) + 1e-8).sqrt() - 1
    return torch.cat((step, (step / v_step_ref).clamp_min(1e-4).log(), ratio,
                      (s.length / s.l0).log() / strain_ref, s.dl_ema / dl_drift_ref), -1)


def reduced_history(q, v, L, sig):
    q = (q.float() / L).remainder(1)
    v = zero_momentum(v.float(), sig[:, None])
    rms = v.square().mean((1, 2, 3), keepdim=True).clamp_min(1e-12).sqrt()
    d = zero_momentum(image(q[:, 1:] - q[:, :-1]), sig[:, None]) * L[:, 1:] / (rms * STEP_PS)
    return q, v / rms, torch.cat((torch.zeros_like(q[:, :1]), d), 1), rms[:, 0]
