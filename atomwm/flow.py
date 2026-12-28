"""Atom 1.5. Conditional flow on four consecutive NPT increments per operator step.

Flow time is dimensionless. Physical time is the ordered knot index. A generated
sample specifies a complete trajectory, including its coarse coordinates.
"""

import torch
from torch import nn

from . import STEP_PS
from .equivariant import StableAtom, SelectiveAtom, SCALAR, VECTOR, geometry, gram, mix, split
from .model import State, mlp
from .neighbors import gather, image, radius_graph

KNOTS = 4
FLOW_STEPS = 4


def zero_mean(x):
    return x - x.mean(1, keepdim=True)


def haar(x):
    """Sum plus zero-sum temporal details. Input [batch, sites, four knots, features]."""
    a, b, c, d = x.unbind(-2)
    return torch.stack((a + b + c + d, a + b - c - d, a - b, c - d), -2)


def inverse(y):
    total, halves, ab, cd = y.unbind(-2)
    p, q = (total + halves) / 4, (total - halves) / 4
    return torch.stack((p + ab / 2, p - ab / 2, q + cd / 2, q - cd / 2), -2)


def encode_path(s, units, path):
    """Fractional increments telescope for a changing box, even across periodic boundaries."""
    if path.size(1) != KNOTS + 1:
        raise ValueError("Expected the origin and all four MD knots")
    sx, sv, sl = units.unbind()
    length = path[:, :, -1:, :1]
    q = path[:, :, :-1, :3] / length
    dx = (
        zero_mean(image(q.diff(dim=1)).transpose(1, 2))
        * (s.length / (s.rms * (sx / sv)))[:, :, None]
    )
    v = zero_mean(path[:, 1:, :-1, 3:].transpose(1, 2)) / (s.rms * KNOTS)[:, :, None]
    dl = (length[:, 1:] / length[:, :-1]).log().transpose(1, 2) / sl
    return haar(torch.cat((dx, v), -1)).unflatten(-1, (2, 3)).flatten(2, 3), haar(dl).squeeze(-1)


def decode_path(s, units, y, box):
    """Return successive nonaffine fractional steps, physical velocities and log-box steps."""
    sx, sv, sl = units.unbind()
    raw = inverse(y.reshape(*y.shape[:2], KNOTS, 6))
    dq = zero_mean(raw[..., :3]) * (s.rms * (sx / sv) / s.length)[:, :, None]
    v = zero_mean(raw[..., 3:]) * (s.rms * KNOTS)[:, :, None]
    dl = inverse(box.unsqueeze(-1)) * sl
    return dq, v, dl


class FlowAtom(StableAtom):
    version = "1.5"
    transition = "atom.flow.haar.1"
    noise_width = KNOTS * 6

    def _build_decoder(self):
        # Four frames, one orthogonal change of temporal basis, two distinct readouts.
        self.base = nn.Linear(3 * VECTOR + 2, VECTOR, bias=False)
        self.cond = nn.Sequential(nn.LayerNorm(4 * SCALAR + 8), mlp(4 * SCALAR + 8, 96, 64))
        channels = VECTOR + 2 * KNOTS + 2
        invariants = channels**2
        self.angular = nn.Sequential(nn.LayerNorm(invariants), nn.Linear(invariants, 64))
        self.flow = nn.Sequential(nn.Linear(64 + 64 + 1 + KNOTS, 96), nn.SiLU())
        self.coarse = nn.Linear(96, 2 * channels)
        self.details = nn.Linear(96, 2 * (KNOTS - 1) * channels)
        self.volume = mlp(64 + KNOTS + 1, 64, KNOTS)
        with torch.no_grad():
            for last in (self.coarse, self.details, self.volume[-1]):
                last.weight.mul_(last.in_features**-0.5)
                last.bias.zero_()

    def condition(self, s):
        ctx = self.context(s)
        a, bad = self.current(s.q, s.v, s.dx, s.h, ctx, self.fast)
        b, bad2 = self.proposed(s.q, s.v, s.dx, a, ctx, self.fast)
        h = self.memory(s.h, a, b)
        u0, _ = split(s.h)
        u1, v1 = split(a)
        u2, v2 = split(b)
        um, vm = split(h)
        scalar = self.cond(torch.cat((u0, u1, u2, um, ctx.expand(-1, s.q.size(1), -1)), -1)).float()
        basis = mix(self.base, torch.cat((vm, v1, v2, s.v.unsqueeze(-2), s.dx.unsqueeze(-2)), -2))
        basis = basis * torch.rsqrt(1 + basis.square().mean((-1, -2), keepdim=True))
        # The flow field can correlate noise between neighbors during integration.
        idx, over = radius_graph(s.q, self.fast)
        _, _, w = geometry(s.q, idx)
        w = w / w.sum(-2, keepdim=True).clamp_min(1e-12)
        return (scalar, basis, idx, w), h, bad | bad2 | over

    @staticmethod
    def source(noise):
        y = noise[:, :-1].unflatten(-1, (2 * KNOTS, 3))
        return zero_mean(y), noise[:, -1:, :KNOTS]

    def field(self, cond, y, box, t):
        scalar, basis, idx, weight = cond
        b, n = y.shape[:2]
        around = (gather(y[:, :, :2].flatten(-2), idx) * weight).sum(-2).view(b, n, 2, 3)
        vec = torch.cat((basis, y, around), -2)
        angular = self.angular(gram(vec)).float()
        shared = torch.cat((box, t), -1)
        z = self.flow(torch.cat((scalar, angular, shared.expand(-1, n, -1)), -1))
        gates = torch.cat((self.coarse(z), self.details(z)), -1).view(b, n, 2 * KNOTS, -1)
        field = zero_mean((gates @ vec).float())
        cell = self.volume(torch.cat((scalar.mean(1, keepdim=True), shared), -1)).float()
        return field, cell

    def match(self, s, path, noise, t, *, motion_only=False, replicas=None):
        # Conditional flow matching for the entire four-knot path. Targets never enter step().
        cond, _, bad = self.condition(s)
        y, cell = self.source(noise)
        x, box = encode_path(s, self.units, path)
        u = t.unsqueeze(-1)
        # In the motion control, do not teach or condition on the fork barostat.
        # The box head learns from archived free paths in the other training update.
        cell_input = cell if motion_only else torch.lerp(cell, box, t)
        f, g = self.field(cond, torch.lerp(y, x, u), cell_input, t)
        error = (f - (x - y)).square().unflatten(2, (KNOTS, 2))
        # One scalar for each box coefficient and six for the vector pair, as in the path score.
        atom = error.sum((-1, -2)).mean(1)
        if motion_only:
            per_band = atom / 6
        else:
            per_band = (atom + (g - (box - cell)).square().squeeze(1)) / 7
        return per_band.mean(), per_band.detach().mean(0), bad

    def sample_path(self, s, noise):
        cond, h, bad = self.condition(s)
        y, box = self.integrate(cond, noise)
        return y, box, h, bad

    def integrate(self, cond, noise):
        y, box = self.source(noise)
        for i in range(FLOW_STEPS):
            t = torch.full_like(box[..., :1], i / FLOW_STEPS)
            f, g = self.field(cond, y, box, t)
            y = y + f / FLOW_STEPS
            box = box + g / FLOW_STEPS
        return y, box

    def step(self, s, noise=None):
        if noise is None:
            b, n, _ = s.q.shape
            noise = s.q.new_empty(b, n + 1, self.noise_width).normal_()
        y, box, h, bad = self.sample_path(s, noise)
        dq, velocity, dlog = decode_path(s, self.units, y, box)
        dl = dlog.sum(2)
        length = s.length * dl.exp()
        delta = dq.sum(2)
        return State(
            (s.q + delta).remainder(1),
            velocity[:, :, -1] / s.rms,
            h,
            delta * length / (s.rms * STEP_PS),
            length,
            dl,
            s.rms,
            s.l0,
            s.species,
        ), bad


class CenteredFlow(FlowAtom, SelectiveAtom):
    """Atom 1.5.1. A common motion and a conditional flow of replica deviations."""

    version = "1.5.1"
    transition = "atom.flow.centered.1"

    def _build_decoder(self):
        FlowAtom._build_decoder(self)
        self._init_memory()
        self.common = nn.Linear(64, 2 * KNOTS * VECTOR)
        # Per temporal band and observable, isotropic across Cartesian axes.
        self.register_buffer("fork_variance", torch.ones(2 * KNOTS, 1))
        self.register_buffer("fork_updates", torch.zeros((), dtype=torch.int64))

    def common_motion(self, cond):
        scalar, basis, _, _ = cond
        weights = self.common(scalar).unflatten(-1, (2 * KNOTS, VECTOR))
        return zero_mean((weights @ basis).float())

    def match(self, s, path, noise, t, *, motion_only, replicas):
        if not motion_only or replicas < 2 or len(path) % replicas:
            raise ValueError("Centered flow requires grouped replicas and archive-only volume")
        cond, _, bad = self.condition(s)
        x, _ = encode_path(s, self.units, path)
        grouped = x.unflatten(0, (-1, replicas))
        avg = grouped.mean(1, keepdim=True)
        # Correct the loss of sample variance from estimating the mean on the same replicas.
        residual = ((grouped - avg) * (replicas / (replicas - 1)) ** 0.5).flatten(0, 1)
        with torch.no_grad():
            moment = residual.square().mean((0, 1, 3)).unsqueeze(-1)
            self.fork_updates.add_(1)
            self.fork_variance.lerp_(moment, self.fork_updates.float().reciprocal())
        y, cell = self.source(noise)
        target = residual / self.fork_variance.sqrt()
        field, _ = self.field(cond, torch.lerp(y, target, t.unsqueeze(-1)), cell, t)
        # One Euclidean velocity regression in two coordinates. The common path
        # starts at zero and the standardized residual path starts at Gaussian noise.
        systematic = self.common_motion(cond) - avg.expand_as(grouped).flatten(0, 1)
        err = torch.stack((systematic, field - (target - y)))
        bands = err.square().unflatten(-2, (KNOTS, 2)).mean((0, 1, 2, 4, 5))
        return bands.mean(), bands.detach(), bad

    def integrate(self, cond, noise):
        residual, box = super().integrate(cond, noise)
        return self.common_motion(cond) + residual * self.fork_variance.sqrt(), box
