"""One cubic, periodic frame. q is fractional, v is in instantaneous RMS units."""
from typing import NamedTuple

import torch
from torch import Tensor
from lagwm.neighbors import spacing
from lagwm.state import physical, type_batch, zero_momentum


class PhaseState(NamedTuple):
    q: Tensor
    v: Tensor
    length: Tensor
    rms: Tensor
    types: Tensor | None = None
    species_sig: Tensor | None = None

    @property
    def ell(self):
        return self.length * spacing(self.q.size(1))

    def detach(self):
        return PhaseState(*(None if x is None else x.detach() for x in self))

    def repeat(self, draws):
        return PhaseState(*(None if x is None else x.repeat(draws, *([1]*(x.ndim-1)))
                            for x in self))

    @staticmethod
    def cat(states):
        return PhaseState(*(None if col[0] is None else torch.cat(col) for col in zip(*states)))


def make_state(q, v, length, types=None):
    """Convert physical [B,N,3] positions and velocities, with scalar or cubic boxes."""
    if q.ndim != 3 or v.shape != q.shape or q.size(-1) != 3:
        raise ValueError("Expected one aligned frame [B,N,3]")
    q, v = q.float(), v.float()
    box = torch.as_tensor(length, device=q.device, dtype=q.dtype)
    if box.numel() == 1:
        box = box.reshape(1).expand(len(q))
    if box.numel() not in (len(q), 3*len(q)):
        raise ValueError("Expected one length or three cubic box sides per replica")
    L = box.reshape(len(q), 1, -1)[..., :1]
    torch._assert_async(((L > 0) & (box.reshape(len(q), 1, -1) == L)).all(), "Expected cubic box")
    tags = type_batch(types, q)
    sig = None
    if tags is not None:
        # Anonymous class speed ratios, estimated once on this frame.
        energy = zero_momentum(v).square().mean(-1)
        sig = torch.zeros_like(energy[..., None])
        for b, ids in enumerate(tags):
            _, inv, count = ids.unique(return_inverse=True, return_counts=True)
            means = energy[b].new_zeros(len(count)).scatter_add_(0, inv, energy[b]) / count
            ratio = means[inv] / energy[b].mean().clamp_min(1e-30)
            sig[b, :, 0] = .5 * ratio.clamp_min(1e-6).log()
    vel = zero_momentum(v, sig)
    rms = vel.square().mean((-2, -1), keepdim=True).clamp_min(1e-12).sqrt()
    return PhaseState((q/L).remainder(1), vel/rms, L, rms, tags, sig)


def batch_value(s, value):
    return torch.as_tensor(value, dtype=s.q.dtype, device=s.q.device).reshape(-1).expand(len(s.q))


def tau_kin(state):
    return (state.ell / state.rms).flatten()


def u_from_dt(state, dt):
    return batch_value(state, dt) / tau_kin(state)


def dt_from_u(state, u):
    return batch_value(state, u) * tau_kin(state)
