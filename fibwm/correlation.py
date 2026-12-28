"""Rotation-invariant two-time correlations of the observed fields."""

from functools import lru_cache
import math
import torch
from .codes import ANGULAR, DIMS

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


def block_features(x):
    """Signed scalars and one invariant magnitude per irrep, at every scale."""
    norms = [(v.square().mean(-1, keepdim=True) + 1e-8).sqrt()
             for v in x[..., -ANGULAR:].split(DIMS, -1)]
    return torch.cat((x[..., :-ANGULAR], *norms), -1).flatten(-2)


def distributional_score(truth, decoded, geometry, reduce=torch.mean, *, law_ib=False):
    """Joint site quantiles of structure, interface sharpness and optional velocities."""
    batch, steps = len(truth), truth.size(1) - 1
    if steps < 1 or decoded.shape != (2 * batch, *truth.shape[1:]):
        raise ValueError("Expected two forecasts and at least one future frame")
    idx = torch.linspace(1, steps, min(steps, 24), device=truth.device).round().long()
    a, b = decoded.index_select(1, idx).chunk(2)
    y = truth.detach().index_select(1, idx)
    x = torch.stack((a, b, y), 1).float()
    geo = geometry._replace(inner=geometry.inner[:batch], radial=geometry.radial[:batch])
    if law_ib:
        values = block_features(x)
        near = geo.inner_neighbors(values)
        inv = torch.cat((values, (values - near).abs(), values * near), -1)
        curves = inv.sort(dim=-2).values
        return reduce(_ensemble_score(curves, (-2, -1)).mean(-1, keepdim=True))
    scalars = x.size(-1) - 40
    q4 = (x[..., -25:-16].square().mean(-1) + 1e-6).sqrt()
    q6 = (x[..., -16:-3].square().mean(-1) + 1e-6).sqrt()
    compact = q6[..., :1]
    near, _ = geo.shells(compact)
    inv = torch.cat((x[..., 0], x[..., 1], x[..., 0, 2:4], q4, q6,
                     (compact - near).abs(), compact * near), -1)
    if scalars >= 10:
        inv = torch.cat((inv, x[..., scalars-6:scalars].flatten(-2)), -1)
    curves = inv.sort(dim=-2).values
    return reduce(_ensemble_score(curves, (-2, -1)).mean(-1, keepdim=True))


def _increment_score(left, right, scale):
    # The three pairwise residuals are formed once, before checkpointing.
    # Differencing a residual gives the difference of the two increments.
    delta = (right - left) * scale
    a, b, ab = torch.linalg.vector_norm(delta, dim=(-1, -2)).unbind(1)
    return (.5 / math.sqrt(delta.size(-1) * delta.size(-2))) * (a + b - ab).mean(-1).sum(-1)


@lru_cache(maxsize=32)
def _trajectory_plan(steps, device):
    """Build static gather indices before CUDA graph capture, without GPU unique."""
    def origins(last):
        stride = max(1, math.ceil(last / 24)) if steps > 64 else 1
        return [*range(0, last, stride), last]

    pairs = []
    offsets = [k for k in PATCH_OFFSETS if k <= steps]
    paths = [[i + k for k in offsets] for i in origins(steps - offsets[-1])]
    needed = {t for row in paths for t in row}
    for k in TRAJECTORY_LAGS:
        if k > steps:
            break
        t = origins(steps - k)
        left = t + [i + 1 for i in t[:-1]]
        right = [i + k for i in left]
        pairs.append((left, right))
        needed.update(right)
    times = sorted(needed)
    index = {t: i for i, t in enumerate(times)}

    def ids(values):
        return torch.tensor(values, device=device)

    with torch.inference_mode(False):
        return (ids(times), [(ids(u), ids([index[t] for t in v])) for u, v in pairs],
                ids([[index[t] for t in row] for row in paths]))


def _lag_features(x, views, left, right):
    """Pool centered contractions over sampled time origins and all sites."""
    def centered(t):
        return t - t.mean(-3, keepdim=True)

    def correlate(u, v, views):
        def dot(a, b):
            return (a * b).mean((2, 3))

        def blocks(p):
            return torch.cat([p[..., :4], *(q.sum(-1, keepdim=True)
                              for q in p[..., 4:].split(DIMS, -1))], -1)

        denom = (blocks(dot(u, u)) * blocks(dot(v, v))).clamp_min(1e-16).sqrt()
        return torch.stack([blocks(dot(u, w)) / denom for w in views], 2)

    n = (len(left) + 1) // 2
    u = centered(x.index_select(2, left))
    # Centering commutes with the periodic shell convolutions.
    views = [centered(w.index_select(2, right)) for w in views]
    v = views[0]
    values = [correlate(u[:, :, :n], v[:, :, :n], [w[:, :, :n] for w in views])]
    if n > 1:
        def diff(a):
            return a[:, :, n:] - a[:, :, :n-1]
        values.append(correlate(diff(u), diff(v), [diff(w) for w in views]))
    return torch.stack(values, 2)


def _path_frames(x, times):
    # Origins are unique within each offset, even where paths overlap.
    if times.size(0) == 1:
        return x.index_select(2, times.flatten())
    columns = [x.index_select(2, t) for t in times.unbind(1)]
    return torch.stack(columns, 3).flatten(2, 3)


def _path_features(views, times):
    views = [_path_frames(v, times) for v in views]
    products = [irrep_dot(a, b) for i, a in enumerate(views) for b in views[i:]]
    # [batch, draw/truth, origin, offset, site, patch channels]
    return torch.cat([*views, *products], -1).flatten(-2).unflatten(2, times.shape)


def trajectory_scores(truth, decoded, geometry, reduce=torch.mean, *, prev_decoded=None):
    """Multi-lag increment, level/increment correlation and fixed-site path ES."""
    truth, decoded = truth.detach().float(), decoded.float()
    batch, steps = len(truth), truth.size(1) - 1
    if steps < 1 or decoded.shape != (2 * batch, *truth.shape[1:]):
        raise ValueError("Expected two forecasts and at least one future frame")
    geo = geometry._replace(inner=geometry.inner[:batch], radial=geometry.radial[:batch])
    a, b = decoded[:, 1:].chunk(2)
    future = torch.stack((a, b), 1)
    origin = (truth[:, None, :1].expand(-1, 2, -1, -1, -1, -1) if prev_decoded is None
              else torch.stack(prev_decoded.chunk(2), 1).unsqueeze(2))
    x = torch.cat((origin, future), 2)
    del future
    dims = (1,) * 4 + DIMS
    scale = torch.cat([x.new_full((d,), math.sqrt(x.size(-1) / (len(dims) * d))) for d in dims])

    def run(fn, *args):
        if steps > 64 and x.requires_grad:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
        return fn(*args)

    times, pairs, paths = _trajectory_plan(steps, x.device)
    increments = []
    a, b = x.unbind(1)
    residuals = torch.stack((a - truth, b - truth, a - b), 1)
    width = max(128, 524288 // (batch * x.size(3)))
    for k in TRAJECTORY_LAGS[:len(pairs)]:
        left, right = residuals[:, :, :-k], residuals[:, :, k:]
        parts = [run(_increment_score, u, v, scale)
                 for u, v in zip(left.split(width, 2), right.split(width, 2))]
        increments.append(sum(parts) / (steps + 1 - k))

    def views(fields):
        u = fields.index_select(2, times)
        return (u, *(w.view_as(u) for w in geo.shells(u.flatten(-2))))

    def lag_score(x, shells, left, right, target):
        pred = _lag_features(x, shells, left, right)
        return _ensemble_score(torch.cat((pred, target), 1), (-1, -2, -3)).mean(-1)

    def path_score(shells, indices, target):
        pred = _path_features(shells, indices)
        return _ensemble_score(torch.cat((pred, target), 1), (-3, -1)).mean(-1)

    y = truth[:, None]
    with torch.no_grad():
        actual = views(y)
    predicted = views(x)
    correlations, patches = [], []
    for left, right in pairs:
        with torch.no_grad():
            target = _lag_features(y, actual, left, right)
        correlations.append(run(lag_score, x, predicted, left, right, target))
    for part in paths.split(8):
        with torch.no_grad():
            target = _path_features(actual, part)
        patches.append(run(path_score, predicted, part, target))
    return (reduce(torch.stack(increments, 1)), reduce(torch.stack(correlations, 1)),
            reduce(torch.cat(patches, 1)))


def correlations(origin, future, geo):
    """[B,lag,3,2,10] for local and two periodic shells, both sphere scales.

    Each entry is a spatially centered cross moment divided by the RMS at
    each endpoint before radial smoothing. Angular components share a norm.
    """

    return _correlate(*_origin_views(origin, geo), future)


def _dot(a, b):
    prod = (a * b).mean(-3)
    return torch.cat(
        [prod[..., :4]] + [v.sum(-1, keepdim=True) for v in prod[..., 4:].split(DIMS, -1)], -1
    )


def _origin_views(origin, geo):
    x = origin.float()
    x = x - x.mean(-3, keepdim=True)
    views = torch.stack((x, *(v.view_as(x) for v in geo.shells(x.flatten(-2)))), 1)
    return views, _dot(x, x)


def _correlate(views, power, future):
    y = future.float()
    y = y - y.mean(-3, keepdim=True)
    xy = _dot(views[:, None], y[:, :, None])
    scale = (power[:, None] * _dot(y, y)).clamp_min(1.0e-16).sqrt()
    return xy / scale[:, :, None].clamp_min(1.0e-8)


def correlation_score(truth, decoded, geometry, reduce=torch.mean, *, prev_decoded=None):
    # Both samples condition on the last observed frame. No future is fed back.
    lags = [lag for lag in LAGS if lag < truth.shape[1]]

    def select(a):
        return torch.stack([a[:, k] for k in lags], 1)

    batch = len(truth)
    geo = geometry._replace(inner=geometry.inner[:batch], radial=geometry.radial[:batch])
    with torch.no_grad():
        origin, scale = _origin_views(truth[:, 0], geo)
    target = _correlate(origin, scale, select(truth))
    if prev_decoded is None:
        a, b = select(decoded).chunk(2)
        a, b = _correlate(origin, scale, torch.cat((a, b), 1)).chunk(2, 1)
    else:
        a, b = (correlations(u, v, geo) for u, v in
                zip(prev_decoded.chunk(2), select(decoded).chunk(2), strict=True))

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
    geo = geometry._replace(radial=geometry.radial[:batch], inner=geometry.inner[:batch])
    width = min(256, max(1, 262144 // (batch * truth.size(2))))

    def profile(x, masks):
        chunks = x[:, 1:].split(width, 1)
        if steps > 64 and torch.is_grad_enabled() and x.requires_grad:
            from torch.utils.checkpoint import checkpoint
            return torch.cat([checkpoint(_spatial_profile, u, masks, use_reentrant=False,
                                         preserve_rng_state=False) for u in chunks], 1)
        return torch.cat([_spatial_profile(u, masks) for u in chunks], 1)

    def score(a, b, y):
        def distance(u, v):
            return torch.linalg.vector_norm(u - v, dim=-1) / math.sqrt(u.size(-1))
        return 0.5 * (distance(a, y) + distance(b, y) - distance(a, b))

    with torch.no_grad():
        target = profile(truth, geo)
    draws = geo._replace(inner=geo.inner.repeat(2, 1, 1, 1, 1),
                         radial=geo.radial.repeat(2, 1, 1, 1, 1))
    profiles = (*profile(decoded, draws).chunk(2), target)
    per_example = score(*profiles).mean(1)
    if steps >= 16:
        stride = max(1, steps // 32)
        per_example = per_example + score(*(p[:, ::stride].flatten(1) for p in profiles))
    return reduce(per_example)
