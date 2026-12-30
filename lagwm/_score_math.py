"""Local geometry, slow modes and multiscale trajectory distances."""
import math
from itertools import pairwise

import torch
from torch.nn import functional as F

from ._primitives import SCALES, scales, _monomials, _isotropic
from .neighbors import CUTOFF, gather

K_SLOW = 8
K_LINK = 14
SPLITS = (0.0, 0.005, 0.02, 0.08, 0.25, 0.50, 0.75, 0.92, 0.98, 0.995, 1.0)


def lag_pairs(x, lag):
    # Remove static between-melt offsets, including a constant bath temperature.
    # No time pair crosses a parent boundary. Centering is for fitting/correlation only.
    if x.ndim != 3 or x.size(1) <= lag or lag < 1:
        raise ValueError("Lag must fit inside each path")
    y = x - x.mean(1, keepdim=True)
    return y[:, :-lag].flatten(0, 1), y[:, lag:].flatten(0, 1)


def _fit_slow(obs, obs_rms, lag):
    """Regularized training tICA in dimensionless descriptor coordinates."""
    identity = torch.eye(obs.size(-1), K_SLOW, device=obs.device)
    if obs.size(1) <= 2:
        return identity
    x_norm = obs.double() / obs_rms.double()
    a, b = lag_pairs(x_norm, lag)
    if not len(a):
        return identity
    c = 0.5 * (a.T @ a + b.T @ b) / len(a)
    d = 0.5 * (a.T @ b + b.T @ a) / len(a)
    # Centering a constant empty-bin standard deviation can leave rounding noise.
    active = c.diag() > 1e-4
    if not active.any():
        return identity
    c_sub = c[active][:, active]
    d_sub = d[active][:, active]
    std_sub = c_sub.diag().sqrt()
    corr = c_sub / (std_sub[:, None] * std_sub[None, :])
    eye = torch.eye(len(corr), device=corr.device, dtype=corr.dtype)
    val, vec = torch.linalg.eigh(0.99 * corr + 0.01 * eye)
    keep = val > 1e-2 * val.max()
    white = (vec[:, keep] * val[keep].rsqrt()) / std_sub[:, None]
    _, proj = torch.linalg.eigh(white.T @ d_sub @ white)
    modes = white @ proj[:, -K_SLOW:].flip(1)
    basis = torch.zeros_like(identity)
    basis[active, : modes.size(1)] = modes.to(basis.dtype)
    return basis


def _windows(x, k):
    stop = x.size(1) // k * k
    return x[:, :stop].unflatten(1, (-1, k)).sum(2)


def _moments(vectors):
    norm2 = vectors.square().sum(-1)
    return torch.stack(
        (
            (norm2.mean(-1) + 1e-8).sqrt(),
            (norm2.square().mean(-1) + 1e-12).pow(0.25),
        ),
        -1,
    )


def _differences(x):
    a, b, md = x.chunk(3)
    return torch.stack((a - md, b - md, a - b), -1)


def _distance2(x):
    # Keep starts independent until after taking the joint Euclidean norm.
    return _differences(x).square().mean((1, 2))


def _scale_at(units, lag):
    # Subsampling a 960-frame path gives a 15-frame stride. Interpolate the
    # calibrated squared units at the actual physical lag, without rounding it.
    if lag in SCALES:
        return units[SCALES.index(lag)]
    i = next(i for i, k in enumerate(SCALES) if k > lag)
    alpha = (lag - SCALES[i - 1]) / (SCALES[i] - SCALES[i - 1])
    return torch.lerp(units[i - 1].square(), units[i].square(), alpha).sqrt()


def _slow_terms(model, normalized, stride):
    z = normalized @ model.slow_basis
    terms = [_distance2(normalized), _distance2(z / model.slow_rms)]
    increments = []
    lag = 1
    while lag < z.size(1):
        delta = z[:, lag:] - z[:, :-lag]
        increments.append(_distance2(delta / _scale_at(model.slow_delta_rms, lag * stride)))
        lag *= 2
    if increments:
        terms.append(torch.stack(increments).mean(0))
    return terms


def _nearest(dr, r, valid, limit):
    # A finite padding distance keeps powers and their derivatives finite.
    distances = r.squeeze(-1).masked_fill(~valid, CUTOFF * 4.0)
    rk, slots = distances.topk(min(limit, distances.size(-1)), dim=-1, largest=False)
    mask = valid.gather(-1, slots).float()
    vectors = dr.gather(-2, slots.unsqueeze(-1).expand(-1, -1, -1, 3))
    return rk, slots, mask, vectors


def _link(dr, r, w, valid):
    rk, slots, mask, uk = _nearest(dr, r, valid, K_LINK)
    wk = w.squeeze(-1).gather(-1, slots)
    scale = rk[..., :6].mean(-1, keepdim=True).clamp_min(0.25)
    nu = mask * wk / (1.0 + (rk / (1.30 * scale)).pow(6))
    dab = ((uk.unsqueeze(-2) - uk.unsqueeze(-3)).square().sum(-1) + 1e-8).sqrt()
    off_diag = 1.0 - torch.eye(rk.size(-1), device=dr.device, dtype=dab.dtype)
    root = (nu + 1e-12).sqrt() * mask
    a = off_diag * (root.unsqueeze(-1) * root.unsqueeze(-2)) / (
        1.0 + (dab / (1.25 * scale.unsqueeze(-1))).pow(6)
    )
    a2 = a @ a
    squared = a * a
    # Subtract walks that use the same intermediate vertex twice.
    distinct = (a2.square() - squared @ squared).clamp_min(0.0)
    vertices = nu.sum(-1) + 1e-4
    edges = 0.5 * a.sum((-1, -2))
    triangles = (a2 * a).sum((-1, -2)) / 6.0
    squares = (off_diag * (1.0 - a) * distinct).sum((-1, -2)) / (4.0 * vertices)
    return torch.stack(
        (2.0 * edges / vertices, triangles / vertices, squares, vertices - edges + triangles),
        -1,
    )


def _multipoles(u, wn):
    """Symmetric bond tensors in the multinomial metric, minus the spherical mean."""
    one = torch.ones_like(wn)
    powers = [[one, x] for x in u.unbind(-1)]
    for p in powers:
        for _ in range(2, 5):
            p.append(p[-1] * p[1])
    x, y, z = powers
    wz = [wn] + [wn * power for power in z[1:]]
    xy = [[x[a] * y[b] for b in range(5 - a)] for a in range(5)]
    mass = wn.sum(-1, keepdim=True)
    for degree in (1, 2, 3, 4):
        terms = list(_monomials(degree))
        phi = torch.stack([(xy[a][b] * wz[c]).sum(-1) * coeff for a, b, c, coeff in terms], -1)
        iso = _constants(wn, [_isotropic(*term) for term in terms])
        yield phi - mass * iso


def _constants(x, values):
    if x.is_cuda:
        return torch.stack([x.new_full((), value) for value in values])
    return x.new_tensor(values)


def _atoms_from_geometry(v, length, idx, dr, r, w, link):
    n = idx.size(1)
    valid = idx != torch.arange(n, device=idx.device)[None, :, None]
    r_valid = r.squeeze(-1).masked_fill(~valid, CUTOFF)
    k = min(8, r_valid.size(-1))
    knn = r_valid.topk(k, dim=-1, largest=False).values
    if k < 8:
        knn = F.pad(knn, (0, 8 - k), value=CUTOFF)
    centers = _constants(r, [0.65, 0.85, 1.05, 1.22])
    shells = (w * (-((r - centers) / 0.15).square()).exp()).sum(-2)

    wn = w.squeeze(-1)
    wn = wn / (wn.sum(-1, keepdim=True) + 1e-6)
    local, averaged = [], []
    for degree, phi in enumerate(_multipoles(dr / r, wn), 1):
        local.append((phi.square().sum(-1) + 1e-8).sqrt())
        if degree in (2, 4):
            coarse = (gather(phi, idx) * wn[..., None]).sum(-2)
            averaged.append((coarse.square().sum(-1) + 1e-8).sqrt())
    angles = torch.stack(local + averaged, -1)
    speed = (v.square().sum(-1, keepdim=True) + 1e-8).sqrt()
    dv2 = (gather(v, idx) - v[:, :, None]).square().sum(-1)
    rel_speed = ((wn * dv2).sum(-1, keepdim=True) + 1e-8).sqrt()
    atoms = torch.cat((knn, shells, angles, speed, rel_speed), -1).float()
    if link is not None:
        atoms = torch.cat((atoms, link(dr, r, w, valid)), -1).float()
    log_rho = (n / length.flatten(1).pow(3)).log()
    return atoms, log_rho


def _quantile_bands(sorted_x):
    n = sorted_x.size(-2)
    bands = []
    for p0, p1 in pairwise(SPLITS):
        lo = min(n - 1, int(p0 * n))
        hi = max(lo + 1, min(n, math.ceil(p1 * n)))
        bands.append(sorted_x[..., lo:hi, :].mean(-2))
    return torch.cat(bands, -1)


def _windowed_positions(q0, dq, window):
    """Keep the exact _step_positions rounding and differentiate the last window steps."""
    cs = torch.cat((torch.zeros_like(q0), dq.cumsum(1)), 1)
    idx_end = torch.arange(1, dq.size(1) + 1, device=dq.device)
    start = cs[:, (idx_end - window).clamp_min(0)]
    # Subtract the old prefix only in backward. Regrouping the forward sum changes FP32.
    prev = cs[:, :-1] + (start.detach() - start)
    return (q0 + prev + dq).remainder(1)


def _cloud_and_core2(model, atoms, log_rho, shape, stride):
    atoms = atoms.unflatten(0, shape)
    atoms_norm = (atoms - model.atom_mean) / model.atom_rms
    log_rho = log_rho.unflatten(0, shape)
    proj_sorted = (atoms_norm @ model.sw_proj).sort(dim=-2).values
    sw2 = _distance2(proj_sorted.flatten(-2))
    coords = proj_sorted[..., : model.atom_mean.numel()]
    cloud = torch.cat((_quantile_bands(coords), log_rho), -1)
    terms = _slow_terms(model, cloud / model.cloud_rms, stride)
    cloud2 = torch.stack([sw2, *terms]).mean(0)

    r_ord = atoms[..., 0].sort(dim=-1).values
    md_r = r_ord.chunk(3)[2].detach()
    r_ref = md_r.mean((-1, -2), keepdim=True).clamp_min(0.4)
    r_std = md_r.std((-1, -2), keepdim=True).clamp_min(0.025)
    c_full = _distance2(r_ord / r_std.repeat(3, 1, 1))
    k_tail = max(1, r_ord.size(-1) // 8)
    r_tail = r_ord[..., :k_tail]
    phi_tail = -((r_tail / r_ref.repeat(3, 1, 1)) + 0.12).log()
    c_tail = _distance2(phi_tail / 0.06)
    core2 = 0.5 * (c_full + c_tail)
    return cloud2, core2


def _speed2(path, v):
    """Compare RMS speeds at every step and speed quantiles on a coarser grid."""
    vel_all = torch.cat((path[..., 3:6], v), 0)
    v_rms = (vel_all.square().sum(-1).mean(-1) + 1e-6).sqrt()
    sigma_v = v_rms.chunk(3)[2].mean(-1, keepdim=True).detach().clamp_min(0.05)
    e_temp = _distance2(((v_rms / sigma_v.repeat(3, 1)) / 0.06).unsqueeze(-1))
    stride_v = max(1, path.size(1) // 32)
    vel_sub = vel_all[:, ::stride_v]
    s_ord = (vel_sub.square().sum(-1) + 1e-6).sqrt().sort(dim=-1).values
    s_norm = s_ord / sigma_v.unsqueeze(-1).repeat(3, 1, 1)
    e_maxwell = 0.5 * (_distance2(s_norm / 0.10) + _distance2((s_norm + 0.05).log() / 0.10))
    return 0.5 * (e_temp + e_maxwell)


def _balanced_van_hove2(disp):
    """Normalize each lag before comparing both linear and log displacement quantiles."""
    steps = disp.size(1) - 1
    terms = []
    for k in scales(steps):
        stride = max(1, (steps - k) // 15)
        starts = torch.arange(0, steps - k + 1, stride, device=disp.device)[:16]
        dr = disp[:, starts + k] - disp[:, starts]
        radii = (dr.square().sum(-1) + 1e-6).sqrt().sort(dim=-1).values
        md = radii.chunk(3)[2].detach()
        sigma = (md.square().mean((-1, -2), keepdim=True) + 0.05**2).sqrt()
        u_rad = radii / sigma.repeat(3, 1, 1)
        linear = _distance2(u_rad)
        log = _distance2((u_rad + 0.15).log() / 0.35)
        terms.append(0.5 * (linear + log))
    return torch.stack(terms).mean(0)
