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
    phi = torch.cat((*hops, contrast), -1)
    angles = phi @ _frequencies(phi.size(-1), phi.device, phi.dtype)
    return torch.cat((angles.cos().mean(1), angles.sin().mean(1)), -1)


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


def _encode(path, cfg):
    if isinstance(path, torch.Tensor):
        return (path.reshape(-1, 1) if path.ndim < 2 else path,)
    b, t, n, _ = path.q.shape
    if t < 2:
        raise ValueError("Include the conditioning frame and at least one future frame")
    dq = image(path.q.diff(dim=1))*n**(1/3)
    if hasattr(path, "D"):
        kinetic = path.K.reshape(b, t)
        aligned = torch.cat((path.D[:, 1:], path.A.diff(dim=1), path.mu[:, 1:]), -1)
        # Include the observed endpoints even when D includes periodic windings.
        joint = torch.cat((dq, aligned), -1)
        vector = path.D
        local = torch.cat((path.mu[:, 1:], path.A[:, 1:]), -1)
    else:
        kinetic = path.v.square().mean((2, 3))
        scale = kinetic[:, :1].clamp_min(1e-12).sqrt()
        vector = path.v/scale[:, :, None, None]
        joint = aligned = torch.cat((dq, vector.diff(dim=1)), -1)
        local = torch.cat((dq.norm(dim=-1, keepdim=True),
                           vector[:, 1:].norm(dim=-1, keepdim=True)), -1)

    log_l = path.length.reshape(b, t).log()
    log_k = (kinetic+1e-12).log()
    global_path = torch.stack((log_l[:, 1:], log_k[:, 1:]), -1)
    if hasattr(path, "D"):
        global_path = torch.cat((global_path, path.dlogL[:, 1:].reshape(b, t-1, 1)), -1)
    # Autocorrelations are computed before pooling, along each particle's path.
    corr = (vector[:, 1:]*vector[:, :-1]).mean(-1, keepdim=True)
    origin = (vector[:, 1:]*vector[:, :1]).mean(-1, keepdim=True)
    descriptors = torch.cat((local, corr, origin), -1)
    patches = patch_embedding(path.q[:, 1:].flatten(0, 1), descriptors.flatten(0, 1), cfg)
    return joint, aligned[:, 0], patches.view(b, t-1, -1), global_path


def _distance(d2):
    # 1 - k without subtracting nearly equal floats for close predictions.
    return -((-8*d2).expm1()+(-.5*d2).expm1()+(-d2/32).expm1())/3


def _kernel_distance(x, y):
    # A Gaussian on the complete, invertible increment representation is
    # characteristic conditional on the common origin. A finite Fourier map
    # alone would identify only a projection of the trajectory distribution.
    if len(x) == 1:
        return _distance((x[0]-y[0]).square().flatten(1).mean(1))
    h = x[0].size(1)
    full, first, patches, macro = ((u-v).square() for u, v in zip(x, y, strict=True))
    global_dist = macro.mean((1, 2))
    joint = _distance(full.flatten(1).mean(1)+global_dist)
    aligned = _distance(first.mean(-1)).mean(1)
    spatial = _distance(patches.mean((1, 2)))
    global_score = _distance(global_dist)
    # Long trajectories primarily compare the evolution of empirical spatial
    # distributions, without requiring the same particles to move together.
    return (joint+aligned+h*(spatial+global_score))/(2+2*h)


def kernel_value(x, y, *, cfg=PhaseConfig()):
    """One unit-diagonal joint kernel value per common conditioning origin."""
    return 1-_kernel_distance(_encode(x, cfg), _encode(y, cfg))


@torch.no_grad()
def kernel_gram(paths, *, cfg=PhaseConfig()):
    """Empirical diagnostics on a small sample. Build the spatial patches only once."""
    features = _encode(paths, cfg)
    n = len(features[0])
    gram = torch.eye(n, dtype=features[0].dtype, device=features[0].device)
    for i in range(1, n):
        row = _kernel_distance(tuple(x[:i] for x in features), tuple(x[i:i+1] for x in features))
        gram[i, :i] = gram[:i, i] = 1-row
    return gram


def multiscale_kernel_score(draw_a, draw_b, target, *, cfg=PhaseConfig(), per_window=False):
    """Strictly proper two-draw score on physical paths, temporal records or tensors.

    Physical paths and stacked records include the same frame zero. Draws must
    be conditionally independent. Expected excess score equals squared MMD.
    """
    a, b, y = (_encode(x, cfg) for x in (draw_a, draw_b, target))
    score = _kernel_distance(a, y)+_kernel_distance(b, y)-_kernel_distance(a, b)
    return score if per_window else score.mean()
