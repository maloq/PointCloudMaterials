"""Atom 1.3. A single energy score on phase-space paths from one step to the whole run."""

import math

import torch

from . import HISTORY, HORIZON, STEP_PS
from .neighbors import radius_graph
from .trajectory import ScaleAtom, observed, patch_distance


def scales(steps):
    """Nested equal-sized intervals with no discarded, padded or oversampled tail."""
    if steps < 1:
        raise ValueError("Positive horizon required")
    result = [1]
    factor = 2
    while steps > 1:
        if steps % factor:
            factor += 1
        else:
            result.append(result[-1] * factor)
            steps //= factor
    return tuple(result)


SCALES = tuple(sorted(set(scales(HORIZON)) | {2**i for i in range(HORIZON.bit_length())}))
METRICS = (
    "loss",
    "distance_to_md",
    "draw_distance",
    "memory_grad_max",
    "memory_clipped",
    "overflow",
)


def features(x):
    dx, v, dl = observed(x)
    return torch.cat((dx, v, dl.expand(-1, -1, v.size(2), -1)), -1)


def predict(model, state, noise, *, residuals=None, return_residuals=False, return_kl=False):
    rows, bad, cache = [], [], []
    kwargs = {}
    if residuals is not None or return_residuals:
        kwargs = dict(residuals=residuals, return_residuals=return_residuals)
    if return_kl:
        kwargs["return_kl"] = True
        kls = []
    for result in model.rollout(state, len(noise), noise, **kwargs):
        z, error = result[:2]
        if return_residuals:
            cache.append(result[2].detach())
        if return_kl:
            kls.append(result[-1])
        rows.append(
            torch.cat((z.dx * z.rms * STEP_PS, z.v * z.rms, z.dl.expand(-1, z.q.size(1), -1)), -1)
        )
        bad.append(error)
    out = z, torch.stack(rows, 1), torch.stack(bad).any()
    if return_residuals:
        out = (*out, torch.stack(cache))
    return (*out, torch.stack(kls).mean()) if return_kl else out


class MemoryAtom(ScaleAtom):
    """The memory gates can learn fast and slow times from the same atomic observations."""

    version = "1.3"
    transition = "atom.path.memory.1"

    def __init__(self, width=64, fast=True, sweeps=2, floor=0.67):
        super().__init__(width, fast, sweeps=sweeps, floor=floor)
        self.register_buffer("time_units", torch.ones(len(SCALES), 7))
        with torch.no_grad():
            # Only an initialization. All channels, half-lives and couplings can change.
            tau = torch.linspace(0, math.log(HORIZON), width).exp()
            self.update[1][-1].bias[width:].copy_(1 + torch.expm1(tau.reciprocal()).log())

    @torch.no_grad()
    def calibrate(self, training_bank):
        moments = []
        for batch in training_bank.split(2):
            x = batch.to(self.units.device, non_blocking=True)
            data = features(x[:, HISTORY:] if x.size(1) > HISTORY + 1 else x)
            # Window sums from training parents only, shared over all three axes.
            acc = torch.nn.functional.pad(data.cumsum(1), (0, 0, 0, 0, 1, 0))
            rms = []
            for length in SCALES:
                k = min(length, data.size(1))
                sums = acc[:, k::k] - acc[:, :-k:k]
                v = sums.square().mean((1, 2))
                rms.append(torch.cat((
                    v[:, :3].mean(-1, keepdim=True).expand(-1, 3),
                    v[:, 3:6].mean(-1, keepdim=True).expand(-1, 3),
                    v[:, 6:],
                ), -1))
            moments.append(torch.stack(rms, 1))
        units = torch.cat(moments).mean(0).sqrt()
        if not (torch.isfinite(units).all() and (units > 0).all()):
            raise ValueError("Invalid training scales")
        self.time_units.copy_(units)
        self.units.copy_(units[0, [0, 3, 6]])


def score(model, path, truth, origin):
    """A Euclidean metric on the concatenated, invertible multiresolution observations."""
    idx, over = radius_graph(origin[:, :-1, :3] / origin[:, -1:, :1], model.fast)
    md = features(truth)
    a, b = path.chunk(2)
    diff = torch.stack((a - md, b - md, a - b), -2)
    levels = scales(diff.size(1))
    total = 0
    prev = 1
    for length in levels:
        if length > prev:
            diff = diff.unflatten(1, (-1, length // prev)).sum(2)
        units = model.time_units[SCALES.index(length)]
        total = total + (diff / units).square().mean((1, 4))
        prev = length
    d1, d2, spread = patch_distance(total / len(levels), idx).unbind()
    fit = 0.5 * (d1 + d2)
    return torch.stack((fit - 0.5 * spread, fit, spread)), over
