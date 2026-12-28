"""Atom 1.1 and 1.2. Learn the joint distribution of observed phase-space paths."""

import torch
from torch import nn

from . import STEP_PS
from .model import Atom, center, limit, mlp
from .neighbors import gather, image, radius_graph, spacing


METRICS = ("loss", "distance_to_md", "draw_distance", "overflow")


def observed(x):
    """Three invertible increments/observations modulo periodicity and COM translation."""
    length = x[:, :, -1:, :1]
    q = x[:, :, :-1, :3] / length
    dx = center(image(q[:, 1:] - q[:, :-1])) * length[:, 1:]
    v = center(x[:, 1:, :-1, 3:])
    dl = (length[:, 1:] / length[:, :-1]).log()
    return dx, v, dl


class TrajectoryAtom(Atom):
    version = "1.1"
    transition = "atom.path.1"

    def __init__(self, width=64, fast=True, sweeps=2, floor=0.67):
        super().__init__(width, fast, sweeps=sweeps, floor=floor)
        self.barostat = mlp(width + 8, 32, 2)
        self.register_buffer("units", torch.ones(3))
        with torch.no_grad():
            self.barostat[-1].weight.mul_(0.1)
            self.barostat[-1].bias.copy_(torch.tensor([0.0, 1.0]))
            # Identity noise factor at initialization. All four entries are trainable.
            self.read.bias[12:].copy_(torch.tensor([1.0, 0.0, 0.0, 1.0]))

    @torch.no_grad()
    def calibrate(self, training_bank):
        # Shared axes for all three Cartesian components, no per-test normalization.
        moments = []
        for batch in training_bank.split(2):
            x = batch.to(self.units.device, non_blocking=True)
            moments.append(torch.stack([a.square().flatten(1).mean(1) for a in observed(x)], -1))
        units = torch.cat(moments).mean(0).sqrt()
        if not (torch.isfinite(units).all() and (units > 0).all()):
            raise ValueError("Degenerate training units")
        self.units.copy_(units)

    def extra(self, w, r, u, edge):
        # Three more learned invariant summaries, no short-range push in the proposal.
        # Keep the learned units independent of the number of padded graph slots.
        return edge[..., 8:11].sum(-2) / 32

    def context(self, s):
        # No species ID, temperature, cooling schedule or elapsed time.
        _, sv, sl = self.units.unbind()
        return torch.cat(
            (
                s.rms / sv,
                s.rms * STEP_PS / (s.length * spacing(s.q.size(1))),
                (s.length / s.l0).log(),
                s.dl / sl,
                s.length * spacing(s.q.size(1)),
                s.v.square().mean((1, 2), keepdim=True),
                s.dx.square().mean((1, 2), keepdim=True),
                (s.dx * s.v).mean((1, 2), keepdim=True),
            ),
            -1,
        )

    def local_motion(self, means, y, noise):
        # A learned 2x2 factor, identical on x/y/z, couples displacement and velocity.
        # The model learns their means, variances, sign and scale of their covariance.
        b, n, _ = y.shape
        factor = y[..., 12:].reshape(b, n, 2, 2)
        eps = noise[:, :-1].reshape(b, n, 2, 3)
        return (means + (factor @ eps).float()).unbind(-2)

    def sample(self, s, means, y, box, noise, aux):
        sx, sv, sl = self.units.unbind()
        dx, v = self.local_motion(means, y, noise)
        delta = dx * (s.rms / sv) * sx
        v = center(limit(v, 7.0))
        # Mean and dispersion of the box increment, with no prescribed momentum decay.
        mu, sigma = box.chunk(2, -1)
        dl = sl * (mu + sigma * noise[:, -1:, :1])
        length = s.l0 * ((s.length / s.l0).log() + dl).clamp(-0.12, 0.12).exp()
        return delta, v, length


class ScaleAtom(TrajectoryAtom):
    """Equivariant shape at each site and a predicted global amplitude for each vector."""

    version = "1.2"
    transition = "atom.path.scale.1"

    def __init__(self, width=64, fast=True, sweeps=2, floor=0.67):
        super().__init__(width, fast, sweeps=sweeps, floor=floor)
        self.update = nn.Sequential(nn.LayerNorm(width + 32), self.update)
        self.barostat = mlp(width + 8, 32, 4)
        with torch.no_grad():
            self.barostat[-1].weight.mul_(0.1)
            unit_bias = torch.expm1(torch.tensor(1.0)).log()
            self.barostat[-1].bias[:2].copy_(torch.tensor([0.0, 1.0]))
            self.barostat[-1].bias[2:].fill_(unit_bias)

    @staticmethod
    def direction(x):
        y = center(x)
        return y * torch.rsqrt(y.square().mean((1, 2), keepdim=True) + 1.0e-7)

    def sample(self, s, means, y, box, noise, aux):
        sx, sv, sl = self.units.unbind()
        dx, v = self.local_motion(means, y, noise)
        mu, sigma, gx, gv = box.chunk(4, -1)
        # Both gains are learned entirely through the same patch score as 1.1.
        delta = self.direction(dx) * nn.functional.softplus(gx) * s.rms * (sx / sv)
        v = self.direction(v) * nn.functional.softplus(gv)
        dl = sl * (mu + sigma * noise[:, -1:, :1])
        length = s.l0 * ((s.length / s.l0).log() + dl).clamp(-0.12, 0.12).exp()
        return delta, v, length


def patch_distance(distance2, idx):
    """Euclidean metric over a spacetime patch, with the center counted exactly once."""
    n = idx.size(1)
    valid = idx != torch.arange(n, device=idx.device, dtype=idx.dtype)[None, :, None]
    around = gather(distance2, idx)
    d2 = distance2 + (around * valid[..., None]).sum(-2)
    return (d2 / (1 + valid.sum(-1, keepdim=True)) + 1.0e-10).sqrt().mean((0, 1))


def path_loss(model, s, truth, origin, age, noise=None):
    """One energy score on raw paths. Pair neighborhoods depend only on the prefix."""
    b, t = len(truth), truth.size(1) - 1
    if len(s.q) != 2 * b or age.shape != (t,):
        raise ValueError("Two draws per path and one target per step required")
    idx, bad = radius_graph(origin[:, :-1, :3] / origin[:, -1:, :1], model.fast)
    seq = []
    failures = [bad]
    for z, over in model.rollout(s, t, noise):
        seq.append((z.dx * z.rms * STEP_PS, z.v * z.rms, z.dl))
        failures.append(over)
    dist2 = []
    for sims, target, unit in zip(zip(*seq), observed(truth), model.units.unbind(), strict=True):
        a, bpred = torch.stack(sims, 1).chunk(2)
        diff = torch.stack((a - target, bpred - target, a - bpred), -1) / unit
        dist2.append(diff.square().sum((1, 3)))
    # dx, v and log L are coordinates of one observation per atom, not separate losses.
    da, db, dab = patch_distance(sum(dist2) / (7 * t), idx).unbind()
    fit = 0.5 * (da + db)
    return z, torch.stack((fit - 0.5 * dab, fit, dab, torch.stack(failures).any()))
