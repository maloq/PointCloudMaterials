"""Causal memory of local changes. All components live in the sampled code."""

import torch
from torch import nn
from .codes import ANGULAR, DIMS, GROUPS, Irreps, network

LAGS = (1, 2, 4, 8, 15)
SCALARS = 4


def powers(x):
    return torch.stack([b.square().sum(-1) for b in x.split(DIMS, -1)], -1)


def increment_variance(x):
    # Never difference across a window or source boundary.
    if x.shape[1] <= max(LAGS):
        raise ValueError("Motion needs at least 16 fields per source")
    return torch.stack(
        [(x[:, k:].float() - x[:, :-k].float()).square().mean((0, 1, 2)) for k in LAGS]
    )


def increment_scale(variance):
    var = variance.clone()
    i = 4
    for size in DIMS:
        group = var[..., i : i + size]
        group.copy_(group.mean(-1, keepdim=True).expand_as(group))
        i += size
    return var.clamp_min(1.0e-10).sqrt()


class MotionHistory(Irreps):
    def __init__(self, cfg):
        super().__init__()
        self.mode = cfg.motion
        self.angular = self.mode == "equivariant"
        n = len(LAGS)
        extra = (2 * n + 1) * GROUPS if self.angular else 0
        self.net = network(n * (8 + 10 * GROUPS), cfg.width, 2 * SCALARS + extra)

    def forward(self, x, scale):
        if x.shape[1] <= max(LAGS):
            raise ValueError("Need a 16-field causal prefix")
        last = x[:, -1]
        past = torch.stack([x[:, -1 - k] for k in LAGS], 1)
        # Batch, lag, site, scale, channel. Control sees lagged levels, with the
        # same network size and the same ordinary encoder of the initial state.
        changes = past if self.mode == "control" else (last[:, None] - past) / scale[:, None]
        short, wide = changes[..., 4:].unbind(-2)
        now = last[..., 4:].unbind(-2)
        a, b = [t[:, None].expand_as(short) for t in now]
        h = torch.cat([changes[..., :4].flatten(-2), self.invariants((short, wide, a, b))], -1)
        out = self.net(h.transpose(1, 2).flatten(-2))
        mean, log = out[..., :SCALARS], out[..., SCALARS : 2 * SCALARS]
        if self.angular:
            terms = short.unbind(1) + wide.unbind(1)
            w = out[..., 2 * SCALARS : -GROUPS].tanh()
            value = self.combine(w, terms) / len(terms) ** 0.5
            mean = torch.cat((mean, value), -1)
            log = torch.cat((log, self.expand(out[..., -GROUPS:])), -1)
        return mean, log


class MotionStep(Irreps):
    """Update a signed trend and feed the previous sampled trend into the field."""

    def __init__(self, cfg, feature_size):
        super().__init__()
        self.control = cfg.motion == "control"
        self.angular = cfg.motion == "equivariant"
        self.d = cfg.scalars
        groups = SCALARS + (GROUPS if self.angular else 0)
        self.splits = [groups, groups, groups, self.d + GROUPS]
        self.head = network(
            feature_size + 2 * SCALARS + (5 * GROUPS if self.angular else 0),
            cfg.width,
            sum(self.splits),
        )
        self.mix = nn.Linear(2 * SCALARS, self.d + GROUPS, bias=False)

    def forward(self, v, near_v, e, near_e, features, core_mu):
        scalar = torch.cat((v[..., :SCALARS], near_v[..., :SCALARS]), -1)
        parts = [features, scalar]
        if self.angular:
            u, w = v[..., SCALARS:], near_v[..., SCALARS:]
            parts.extend(
                (
                    self.power(u),
                    self.power(w),
                    (u * w) @ self.mean,
                    (u * e) @ self.mean,
                    (w * near_e) @ self.mean,
                )
            )
        retain, force, log, gates = self.head(torch.cat(parts, -1)).split(self.splits, -1)
        # Ordinary relaxation in the level control. Signed AR coefficients for trends.
        keep = retain.sigmoid() if self.control else 0.995 * retain.tanh()
        q = keep[..., :SCALARS]
        drive = force[..., :SCALARS].tanh()
        mean = q * v[..., :SCALARS] + (1 - q if self.control else 1.0) * drive
        ls = log[..., :SCALARS]
        flow = self.mix(scalar).tanh() * gates.sigmoid()
        ds, amp = flow.split([self.d, GROUPS], -1)
        de = self.expand(amp) * e
        if self.angular:
            # Coefficients and standard deviations shared by every m in a given ell.
            vel = self.expand(keep[..., SCALARS:]) * u + self.expand(
                force[..., SCALARS:].tanh()
            ) * (e - near_e)
            vel = vel * self.expand(torch.rsqrt(1 + self.power(vel) / 16.0))
            mean = torch.cat((mean, vel), -1)
            ls = torch.cat((ls, self.expand(log[..., SCALARS:])), -1)
            de = de + self.expand(gates[..., self.d :].sigmoid()) * u
        step = torch.cat((ds, de), -1)
        fast, slow = core_mu.split((self.d + ANGULAR, core_mu.shape[-1] - self.d - ANGULAR), -1)
        # One joint draw downstream, no retained posterior means.
        return torch.cat((fast + 0.1 * step, slow, mean), -1), -1.5 + 2.5 * ls.tanh()


def descriptors(x):
    # Scalar changes and changes of multipole magnitudes on both sphere scales.
    angular = powers(x[..., 4:]).clamp_min(1.0e-12).sqrt()
    return torch.cat((x[..., :4], angular), -1).flatten(-2)


def statistics(fields):
    # Spatial centering independently in each frame, then average over all time origins.
    d = descriptors(fields).diff(dim=1)
    d = d - d.mean(2, keepdim=True)
    corr = []
    for k in (1, 2, 4, 8, 16):
        if k >= d.shape[1]:
            continue
        x, y = d[:, k:], d[:, :-k]
        norm = (x.square().mean((1, 2)) * y.square().mean((1, 2))).clamp_min(1.0e-14).sqrt()
        corr.append((x * y).mean((1, 2)) / norm)
    if not corr:
        raise ValueError("Increment correlations require at least two forecast steps")
    left = d[:, :-1].flatten(1, 2)
    right = d[:, 1:].flatten(1, 2)

    def unit(a):
        return a * torch.rsqrt(a.square().sum(1, keepdim=True) + 1.0e-8)

    cross = unit(left).transpose(1, 2) @ unit(right)
    return torch.cat(corr, -1), cross.flatten(1)


def scores(decoded, target, scale, reduce=torch.mean):
    def score(x, y, axis):
        a, b = x.chunk(2)

        def norm(t):
            return (t.square().mean(axis) + 1.0e-8).sqrt()

        return 0.5 * reduce(norm(a - y) + norm(b - y) - norm(a - b))

    # Each step, including the first prediction, contributes a difference.
    delta = score(decoded.diff(dim=1) / scale, target.diff(dim=1) / scale, (-1, -2))
    t, c = statistics(torch.cat([decoded, target]))
    n = len(target)
    return delta, score(t[: 2 * n], t[2 * n :], -1), score(c[: 2 * n], c[2 * n :], -1)


SPACE_LAGS = (0, 1, 4, 16)


def shell_statistics(fields, geo):
    """Correlate simultaneous and delayed increments on concentric periodic kernels."""
    d = descriptors(fields).diff(dim=1)
    d = d - d.mean(2, keepdim=True)
    stats = []
    for near in (geo.inner_neighbors(d), geo.neighbors(d)):
        for lag in SPACE_LAGS:
            if lag >= d.shape[1]:
                continue
            x = d[:, lag:]
            # Normalize by unsmoothed fluctuations at both times. Keep the
            # attenuation due to incoherent neighboring increments measurable.
            y = d[:, : x.shape[1]]
            norm = (x.square().mean((1, 2)) * y.square().mean((1, 2))).clamp_min(1e-14).sqrt()
            stats.append((x * near[:, : x.shape[1]]).mean((1, 2)) / norm)
    return torch.stack(stats, 1)


def shell_score(decoded, target, geo, reduce=torch.mean):
    n = len(target)
    ref = geo._replace(radial=geo.radial[:n], inner=geo.inner[:n], color=geo.color[:n])
    truth = shell_statistics(target, ref)
    a, b = shell_statistics(decoded, geo).chunk(2)

    def norm(x):
        return (x.square().mean((1, 2)) + 1e-8).sqrt()

    return 0.5 * reduce(norm(a - truth) + norm(b - truth) - norm(a - b))
