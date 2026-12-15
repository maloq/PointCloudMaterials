"""Rotation-invariant two-time correlations of the observed fields."""

import math
import torch
from .codes import DIMS

LAGS = (1, 4, 16, 80)
TRAJECTORY_LAGS = (1, 2, 4, 8, 16, 40, 80, 160, 320, 640)
PATCH_OFFSETS = (0, 1, 4, 16, 80, 240)


def horizon_weights(steps, like):
    t = torch.arange(1, steps + 1, device=like.device, dtype=like.dtype)
    inverse = (t + 4).reciprocal()
    return .5 + .5 * inverse / inverse.mean()


def _ensemble_score(x, axes):
    """Two draws and their target along dimension one. Keep the batch axis."""
    a, b, y = x.unbind(1)

    def norm(v):
        return torch.linalg.vector_norm(v, dim=axes) / math.sqrt(math.prod(v.size(i) for i in axes))

    return .5 * (norm(a - y) + norm(b - y) - norm(a - b))


def _increment_score(left, right, scale):
    delta = (right - left) * scale
    return _ensemble_score(delta, (-1, -2)).mean(-1).sum(-1)


def _lag_score(x, origins, k, geo):
    """Pool centered contractions over sampled time origins and all sites."""
    # Include the terminal endpoint for levels, and only valid pairs for differences.
    def endpoints(t):
        u = x.index_select(2, t)
        return u - u.mean(-3, keepdim=True)

    def correlate(u, v, views):
        def dot(a, b):
            return (a * b).mean((2, 3))

        def blocks(p):
            return torch.cat([p[..., :4], *(q.sum(-1, keepdim=True)
                              for q in p[..., 4:].split(DIMS, -1))], -1)

        denom = (blocks(dot(u, u)) * blocks(dot(v, v))).clamp_min(1e-16).sqrt()
        return torch.stack([blocks(dot(u, w)) / denom for w in views], 2)

    n = len(origins)
    # For the last pair t+k=T there is no subsequent increment.
    t = torch.cat((origins, origins[:-1] + 1))
    u, v = endpoints(t), endpoints(t + k)
    views = [v, *(q.view_as(v) for q in geo.shells(v.flatten(-2)))]
    values = [correlate(u[:, :, :n], v[:, :, :n], [w[:, :, :n] for w in views])]
    if n > 1:
        def diff(a):
            return a[:, :, n:] - a[:, :, :n-1]
        values.append(correlate(diff(u), diff(v), [diff(w) for w in views]))
    return _ensemble_score(torch.stack(values, 2), (-1, -2, -3)).mean(-1)


def _path_frames(x, times):
    # Origins are unique within each offset, even where paths overlap.
    if times.size(0) == 1:
        return x.index_select(2, times.flatten())
    columns = [x.index_select(2, t) for t in times.unbind(1)]
    return torch.stack(columns, 3).flatten(2, 3)


def _path_score(x, times, geo):
    u = _path_frames(x, times)
    views = [u, *(q.view_as(u) for q in geo.shells(u.flatten(-2)))]
    products = [irrep_dot(a, b) for i, a in enumerate(views) for b in views[i:]]
    # [batch, draw/truth, origin, offset, site, patch channels]
    patch = torch.cat([*views, *products], -1).flatten(-2).unflatten(2, times.shape)
    return _ensemble_score(patch, (-3, -1)).mean(-1)


def trajectory_scores(truth, decoded, geometry, reduce=torch.mean):
    """Multi-lag increment, level/increment correlation and fixed-site path ES."""
    truth, decoded = truth.float(), decoded.float()
    batch, steps = len(truth), truth.size(1) - 1
    if steps < 1 or decoded.shape != (2 * batch, *truth.shape[1:]):
        raise ValueError("Expected two forecasts and at least one future frame")
    geo = geometry._replace(inner=geometry.inner[:batch], radial=geometry.radial[:batch])
    a, b = decoded.chunk(2)
    # An ensemble axis lets all three trajectories use the very same geometry.
    future = torch.stack((a[:, 1:], b[:, 1:], truth[:, 1:]), 1)
    x = torch.cat((truth[:, None, :1].expand(-1, 3, -1, -1, -1, -1), future), 2)
    del future
    # Fields already have training-only per-component RMS. Equalize block mass
    # without estimating a scale from any of the scored trajectories.
    dims = (1,) * 4 + DIMS
    scale = torch.cat([x.new_full((d,), math.sqrt(x.size(-1) / (len(dims) * d))) for d in dims])

    def run(fn, *args):
        if steps > 64 and x.requires_grad:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
        return fn(*args)

    def origins(last, limit):
        stride = max(1, math.ceil(last / limit)) if steps > 64 else 1
        indices = torch.arange(0, last + 1, stride, device=x.device)
        if last % stride:
            indices = torch.cat((indices, indices.new_full((1,), last)))
        return indices

    increments, correlations = [], []
    for k in TRAJECTORY_LAGS:
        if k > steps:
            break
        # Every increment contributes, including the final one at every lag.
        left, right = x[:, :, :-k], x[:, :, k:]
        parts = [run(_increment_score, u, v, scale)
                 for u, v in zip(left.split(64, 2), right.split(64, 2))]
        increments.append(sum(parts) / (steps + 1 - k))
        correlations.append(run(_lag_score, x, origins(steps - k, 24), k, geo))

    offsets = [k for k in PATCH_OFFSETS if k <= steps]
    start = origins(steps - offsets[-1], 24)
    times = torch.stack([start + k for k in offsets], 1)
    paths = [run(_path_score, x, part, geo) for part in times.split(8)]
    return (reduce(torch.stack(increments, 1)), reduce(torch.stack(correlations, 1)),
            reduce(torch.cat(paths, 1)))


def correlations(origin, future, geo):
    """[B,lag,3,2,10] for local and two periodic shells, both sphere scales.

    Each entry is a spatially centered cross moment divided by the RMS at
    each endpoint before radial smoothing. Angular components share a norm.
    """

    def centered(x):
        return x - x.mean(-3, keepdim=True)

    def dot(a, b):
        prod = (a * b).mean(-3)
        return torch.cat(
            [prod[..., :4]] + [v.sum(-1, keepdim=True) for v in prod[..., 4:].split(DIMS, -1)], -1
        )

    x = centered(origin.float())
    y = centered(future.float())
    flat = x.flatten(-2)
    views = torch.stack((x, *(v.view_as(x) for v in geo.shells(flat))), 1)
    xy = dot(views[:, None], y[:, :, None])
    scale = (dot(x, x)[:, None] * dot(y, y)).clamp_min(1.0e-16).sqrt()
    return xy / scale[:, :, None].clamp_min(1.0e-8)


def correlation_score(truth, decoded, geometry, reduce=torch.mean):
    # Both samples condition on the last observed frame. No future is fed back.
    lags = [lag for lag in LAGS if lag < truth.shape[1]]

    def select(a):
        return torch.stack([a[:, k] for k in lags], 1)

    both = torch.cat((select(decoded), select(truth).repeat(2, 1, 1, 1, 1)), dim=1)
    c = correlations(truth[:, 0].repeat(2, 1, 1, 1), both, geometry)
    pred, actual = c.chunk(2, dim=1)
    a, b = pred.chunk(2)
    target = actual[: len(a)]

    def error(u, v):
        return ((u - v).square().mean((-1, -2, -3)) + 1.0e-8).sqrt()

    return reduce(0.5 * (error(a, target) + error(b, target) - error(a, b)))


def irrep_dot(x, y):
    """Four scalar products and six invariant contractions per radial scale."""
    p = x * y
    return torch.cat([p[..., :4]] + [
        block.sum(-1, keepdim=True) / math.sqrt(d)
        for block, d in zip(p[..., 4:].split(DIMS, -1), DIMS)
    ], -1)


def _spatial_profile(u, geo):
    power = irrep_dot(u, u)
    flat = u.flatten(-2)
    box = u.mean(2)
    magnitude = torch.cat((u[..., :4], (power[..., 4:] + 1e-8).sqrt()), -1)
    top = magnitude.topk(max(1, u.size(2) // 8), dim=2).values.mean(2)
    inner, outer = geo.shells(flat)
    return torch.stack((
        power.mean(2),
        irrep_dot(u, inner.view_as(u)).mean(2),
        irrep_dot(u, outer.view_as(u)).mean(2),
        irrep_dot(box, box),
        magnitude.std(2, unbiased=False),
        top,
    ), 2).flatten(2)


def spatial_coherence_score(truth, decoded, geometry, reduce=torch.mean):
    """Energy scores for instantaneous domains and their joint growth profile."""
    truth, decoded = truth.float(), decoded.float()
    batch, steps = len(truth), truth.size(1) - 1
    if steps < 1 or decoded.shape != (2 * batch, *truth.shape[1:]):
        raise ValueError("Expected two forecasts and at least one future frame")
    # Both draws use the same pitch. Training passes the repeated geometry.
    geo = geometry._replace(radial=geometry.radial[:batch], inner=geometry.inner[:batch],
                            color=geometry.color[:batch], pitch=geometry.pitch[:batch])

    def profile(x):
        chunks = x[:, 1:].split(64, 1)
        if steps > 64 and x.requires_grad:
            # Keep only the small profiles live across long BPTT windows.
            from torch.utils.checkpoint import checkpoint
            return torch.cat([checkpoint(_spatial_profile, u, geo, use_reentrant=False,
                                         preserve_rng_state=False) for u in chunks], 1)
        return torch.cat([_spatial_profile(u, geo) for u in chunks], 1)

    def score(a, b, y):
        def distance(u, v):
            return torch.linalg.vector_norm(u - v, dim=-1) / math.sqrt(u.size(-1))
        return 0.5 * (distance(a, y) + distance(b, y) - distance(a, b))

    profiles = [profile(u) for u in (*decoded.chunk(2), truth)]
    per_example = score(*profiles).mean(1)
    if steps >= 16:
        stride = max(1, steps // 32)
        per_example = per_example + score(*(p[:, ::stride].flatten(1) for p in profiles))
    return reduce(per_example)
