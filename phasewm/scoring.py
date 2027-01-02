"""Two independent forecasts, one observed trajectory and a fixed characteristic kernel."""
from functools import lru_cache
import math

import torch
from torch.utils.checkpoint import checkpoint

from .config import PhaseConfig
from .graph import _distances, gather, image, radial_basis, radius_graph


@lru_cache(maxsize=32)
def _frequencies(width, device, dtype):
    """Same Fourier map for every draw, DDP rank and evaluation batch."""
    with torch.inference_mode(False):
        rng = torch.Generator(device="cpu").manual_seed(9017)
        base = torch.randn(width, 32, generator=rng, device="cpu", dtype=torch.float32)/math.sqrt(width)
        return torch.cat((base/4, base, 4*base), 1).to(device=device, dtype=dtype)


def _rff_mean(phi):
    angles = phi @ _frequencies(phi.size(-1), phi.device, phi.dtype)
    return torch.cat((angles.cos().mean(-2), angles.sin().mean(-2)), -1)


def _patches(q, features, idx, cutoff):
    dr, r, w = _distances(q, idx, cutoff)
    degree = w.sum(2)
    moment = (dr*w).sum(2).norm(dim=-1, keepdim=True)
    shells = (w*radial_basis(r, cutoff)).sum(2)/(1+degree)
    f = torch.cat((features, shells, degree.log1p(), moment/(1+degree)), -1)
    hops = [f]
    for _ in range(3):
        f = (f+(w*gather(f, idx)).sum(2))/(1+degree)
        hops.append(f)
    contrast = (hops[1]-hops[0]).norm(dim=-1, keepdim=True)
    return _rff_mean(torch.cat((*hops, contrast), -1))


def patch_embedding(q, features, cfg=PhaseConfig()):
    """Mean Fourier features of periodic 0..3-hop patches for each [B,N,d] field."""
    if features.ndim == 2:
        features = features.unsqueeze(-1)
    if features.shape[:2] != q.shape[:2] or features.ndim != 3:
        raise ValueError("Expected one scalar feature vector per particle")
    # Bound gathered edge activations independently of the rollout duration.
    size = max(1, 8192//q.size(1))
    out = []
    for x, f in zip(q.split(size), features.split(size), strict=True):
        idx = radius_graph(x, cfg.cutoff, cfg.max_neighbors)
        if torch.is_grad_enabled() and (x.requires_grad or f.requires_grad) and idx.numel() > 32768:
            y = checkpoint(_patches, x, f, idx, cfg.cutoff, use_reentrant=False, preserve_rng_state=False)
        else:
            y = _patches(x, f, idx, cfg.cutoff)
        out.append(y)
    return torch.cat(out)


@lru_cache(maxsize=32)
def _frequency_shells(g, device, dtype):
    """Average over wavevectors of equal squared norm, including the DC shell."""
    with torch.inference_mode(False):
        k = torch.arange(g, device="cpu")
        k2 = torch.minimum(k, g-k).square()
        r2 = (k2[:, None, None]+k2[None, :, None]+k2).flatten()
        mask = (r2.unique()[:, None] == r2).to(dtype)
        return (mask/mask.sum(1, True)).to(device)


def _field_features(path, scales=None):
    from .hierarchy import face_average, field_channels

    b, t, g = path.shells.shape[:3]
    if t < 2:
        raise ValueError("Include the conditioning field and at least one future field")
    fields = field_channels(path)
    dl_s = dk_s = 1.
    if scales is not None:
        s = scales.to(fields).clamp_min(1e-5)
        base = fields[:, :1].mean((2, 3, 4), keepdim=True)
        fields = (fields-base)/s[:-2]
        dl_s, dk_s = s[-2:]
    u = fields[:, 1:]
    u1 = face_average(u)
    contrast = (u1-u).norm(dim=-1, keepdim=True)*path.inv_h()[:, 1:]
    change = fields.diff(dim=1)
    patches = torch.cat((u, u1, face_average(u1), contrast, change), -1)
    pooled = _rff_mean(patches.flatten(2, 4))

    x = u[..., :path.shells.size(-1)+path.kin.size(-1)]
    std, mean = torch.std_mean(x, dim=(2, 3, 4), correction=0)
    mean_std_curve = torch.cat((mean, std), -1)
    # Normalize Fourier amplitudes by cell count. Compress the dynamic range
    # of the averaged powers so large displacements do not saturate the kernel.
    work = x if x.dtype == torch.float64 else x.float()
    power = torch.fft.fftn(work, dim=(-4, -3, -2), norm="forward").abs().square()
    spectrum = (_frequency_shells(g, power.device, power.dtype) @ power.flatten(2, 4)).to(x.dtype)
    morph_spectrum_rff = torch.cat((pooled, spectrum.flatten(-2).log1p()), -1)
    log_l = path.length.reshape(b, t).clamp_min(1e-12).log()
    log_k = path.K.reshape(b, t).clamp_min(1e-12).log()
    global_path = torch.stack(((log_l - log_l[:, :1]) / dl_s,
                               (log_k - log_k[:, :1]) / dk_s,
                               path.dlogL.reshape(b, t) / dl_s), -1)[:, 1:]
    return change[:, 0], mean_std_curve, morph_spectrum_rff, global_path


def _encode(path, cfg, scales=None):
    if isinstance(path, torch.Tensor):
        return (path.reshape(-1, 1) if path.ndim < 2 else path,)
    if hasattr(path, "shells"):
        return _field_features(path, scales)
    b, t, n, _ = path.q.shape
    if t < 2:
        raise ValueError("Include the conditioning frame and at least one future frame")
    dq = image(path.q.diff(dim=1))*n**(1/3)
    kinetic = path.v.square().mean((2, 3))
    scale = kinetic[:, :1].clamp_min(1e-12).sqrt()
    vector = path.v/scale[:, :, None, None]
    joint = torch.cat((dq, vector.diff(dim=1)), -1)
    local = torch.cat((dq.norm(dim=-1, keepdim=True),
                       vector[:, 1:].norm(dim=-1, keepdim=True)), -1)

    log_l = path.length.reshape(b, t).log()
    log_k = (kinetic+1e-12).log()
    global_path = torch.stack((log_l[:, 1:], log_k[:, 1:]), -1)
    # Autocorrelations are computed before pooling, along each particle's path.
    corr = (vector[:, 1:]*vector[:, :-1]).mean(-1, keepdim=True)
    origin = (vector[:, 1:]*vector[:, :1]).mean(-1, keepdim=True)
    descriptors = torch.cat((local, corr, origin), -1)
    patches = patch_embedding(path.q[:, 1:].flatten(0, 1), descriptors.flatten(0, 1), cfg)
    return joint, joint[:, 0], patches.view(b, t-1, -1), global_path


def _rbf(d2):
    return -((-8*d2).expm1()+(-.5*d2).expm1()+(-d2/32).expm1())/3


def _distance(d2):
    # Combine multi-bandwidth Gaussian RBF with smoothed Energy distance so both
    # drift and innovation variance receive O(1) proper-score gradients across scales.
    energy = (d2.clamp_min(0.)+1e-6).sqrt()-1e-3
    return .5*(_rbf(d2)+energy)


def _kernel_distance(x, y, *, distance=_distance):
    if len(x) == 1:
        return distance((x[0]-y[0]).square().flatten(1).mean(1))
    if x[0].ndim == 5:  # Aligned [B,G,G,G,C] field increment.
        first = (x[0]-y[0]).square().flatten(1).mean(1, keepdim=True)
        curves = [(u-v).square().mean(-1) for u, v in zip(x[1:], y[1:], strict=True)]
        # Equal weight per component at every lag. The joint term also sees
        # dependencies across components and time, including the first increment.
        d2 = torch.stack((first.expand_as(curves[0]), *curves), -1)
        return .5*(distance(d2).mean((1, 2))+distance(d2.mean((1, 2))))
    h = x[0].size(1)
    full, first, patches, macro = ((u-v).square() for u, v in zip(x, y, strict=True))
    global_dist = macro.mean((1, 2))
    joint = distance(full.flatten(1).mean(1)+global_dist)
    aligned = distance(first.mean(-1)).mean(1)
    spatial = distance(patches.mean((1, 2)))
    global_score = distance(global_dist)
    # Long trajectories primarily compare the evolution of empirical spatial
    # distributions, without requiring the same particles to move together.
    return (joint+aligned+h*(spatial+global_score))/(2+2*h)


def kernel_value(x, y, *, cfg=PhaseConfig(), scales=None):
    """One unit-diagonal positive-definite joint kernel value per common origin."""
    return 1-_kernel_distance(_encode(x, cfg, scales), _encode(y, cfg, scales), distance=_rbf)


@torch.no_grad()
def kernel_gram(paths, *, cfg=PhaseConfig(), scales=None):
    """Positive-definite RKHS Gram matrix for orthogonal error decomposition."""
    features = _encode(paths, cfg, scales)
    n = len(features[0])
    gram = torch.eye(n, dtype=features[0].dtype, device=features[0].device)
    for i in range(1, n):
        row = _kernel_distance(tuple(x[:i] for x in features), tuple(x[i:i+1] for x in features), distance=_rbf)
        gram[i, :i] = gram[:i, i] = 1-row
    return gram


def multiscale_kernel_score(draw_a, draw_b, target, *, cfg=PhaseConfig(), scales=None, per_window=False):
    """Strictly proper two-draw score for the joint law of encoded observations.

    Physical paths and stacked records include the same frame zero. Draws must
    be conditionally independent. Expected excess score equals squared MMD.
    After the first field increment, only spatially invariant features enter
    the score, so it cannot identify locations discarded by that projection.
    """
    a, b, y = (_encode(x, cfg, scales) for x in (draw_a, draw_b, target))
    score = _kernel_distance(a, y)+_kernel_distance(b, y)-_kernel_distance(a, b)
    return score if per_window else score.mean()
