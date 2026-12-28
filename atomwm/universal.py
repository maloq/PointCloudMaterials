"""Atom 1.7. Inertial velocity, polar regression and transport of local environments."""

import math
from itertools import pairwise

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .coupled import (
    K_SLOW,
    CoupledAtom,
    _distance2,
    _moments,
    _monomials,
    _path_score,
    _selected_frames,
    _slow_terms,
)
from .equivariant import geometry
from .flow import KNOTS, inverse, zero_mean
from .neighbors import CUTOFF, gather, radius_graph

D_ATOM = 20
SW_SLICES = 48
SPLITS = (0.0, 0.005, 0.02, 0.08, 0.25, 0.50, 0.75, 0.92, 0.98, 0.995, 1.0)
N_BANDS = len(SPLITS) - 1
CLOUD_OBS = N_BANDS * D_ATOM + 1
POLAR_EPS = 0.05


def _radius(u, eps):
    return (u.square().sum(-1) + eps * eps).sqrt()


def _polar_loss(u_hat, u, eps=POLAR_EPS):
    """Compare radii and directions in the smooth embedding (u, eps)."""
    r_hat, r = _radius(u_hat, eps), _radius(u, eps)
    cos_gap = (1.0 - ((u_hat * u).sum(-1) + eps * eps) / (r_hat * r)).clamp_min(0.0)
    return ((r_hat - r).square() + 2.0 * r.square() * cos_gap) / 3.0


def _mag_w2(u_hat, u, eps=POLAR_EPS):
    r_hat, r = _radius(u_hat, eps), _radius(u, eps)
    return (r_hat.sort(dim=1).values - r.sort(dim=1).values).square() / 3.0


def _double_fact(n):
    return math.prod(range(n, 0, -2))


def _isotropic(a, b, c, coeff):
    if a % 2 or b % 2 or c % 2:
        return 0.0
    return coeff * math.prod(_double_fact(k - 1) for k in (a, b, c)) / _double_fact(a + b + c + 1)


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


def _atom_chunk(q, v, length, fast, link=None):
    idx, over = radius_graph(q, fast)
    dr, r, w = geometry(q, idx)
    atoms, log_rho = _atoms_from_geometry(v, length, idx, dr, r, w, link)
    return atoms, log_rho, over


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


def universal_atoms(q, v, length, fast=True):
    """Return invariant site features and log density, replaying at most 32 frames at once."""
    return _atom_chunks(q, v, length, fast, _atom_chunk)


def _atom_chunks(q, v, length, fast, chunk):
    replay = (
        torch.is_grad_enabled() and len(q) > 32 and any(x.requires_grad for x in (q, v, length))
    )
    chunks = []
    for xyz, vel, cell in zip(q.split(32), v.split(32), length.split(32), strict=True):
        if replay:
            result = checkpoint(
                chunk, xyz, vel, cell, fast, use_reentrant=False, preserve_rng_state=False
            )
        else:
            result = chunk(xyz, vel, cell, fast)
        chunks.append(result)
    atoms, density, errors = zip(*chunks, strict=True)
    return torch.cat(atoms), torch.cat(density), torch.stack(errors).any()


def _quantile_bands(sorted_x):
    n = sorted_x.size(-2)
    bands = []
    for p0, p1 in pairwise(SPLITS):
        lo = min(n - 1, int(p0 * n))
        hi = max(lo + 1, min(n, math.ceil(p1 * n)))
        bands.append(sorted_x[..., lo:hi, :].mean(-2))
    return torch.cat(bands, -1)


class UniversalAtom(CoupledAtom):
    version = "1.7"
    transition = "atom.universal.1"
    _atoms = staticmethod(universal_atoms)

    def _build_decoder(self):
        super()._build_decoder()
        with torch.no_grad():
            self.draft[-1][-1].bias.view(4, 18)[2:].zero_()
        generator = torch.Generator(device="cpu").manual_seed(1701)
        extra = torch.randn(D_ATOM, SW_SLICES - D_ATOM, generator=generator, device="cpu")
        proj = torch.cat((torch.eye(D_ATOM, device="cpu"), F.normalize(extra, dim=0)), 1)
        self.register_buffer("sw_proj", proj)
        self.register_buffer("atom_mean", torch.zeros(D_ATOM))
        self.register_buffer("atom_rms", torch.ones(D_ATOM))
        self.register_buffer("cloud_rms", torch.ones(CLOUD_OBS))
        self.register_buffer("speed_rms", torch.ones(2))
        # Replace the 1.6 observation buffers. Slow and increment scales are inherited.
        del self.obs_rms
        self.slow_basis = torch.eye(CLOUD_OBS, K_SLOW)

    def _draft_motion(self, s, weights, base1):
        raw_draft = super()._draft_motion(s, weights, base1)
        v_inertia = (zero_mean(s.v) / KNOTS).unsqueeze(-2)
        return torch.cat((raw_draft[:, :, :2], zero_mean(raw_draft[:, :, 2:] + v_inertia)), -2)

    @staticmethod
    def _displacement_losses(common, mean_path, draft, true_raw):
        dx_haar = (common[:, :, 0::2] - mean_path[:, :, 0::2]).square().mean((0, 1, 3))
        draft_dx = (draft[:, :, :2] - true_raw[:, :, :2, :3]).square().mean()
        return dx_haar, draft_dx

    def match(self, s, path, noise, t, *, motion_only=True, replicas=None):
        cond, mean_path, flow_mse, bad = self._match_replicas(
            s, path, noise, t, motion_only, replicas
        )
        common, draft = cond[4:6]
        pred_raw = inverse(common.reshape(*mean_path.shape[:2], KNOTS, 6))
        true_raw = inverse(mean_path.reshape(*mean_path.shape[:2], KNOTS, 6))
        dx_haar, draft_dx = self._displacement_losses(common, mean_path, draft, true_raw)
        dx_w2 = _mag_w2(pred_raw[..., :3].sum(-2), true_raw[..., :3].sum(-2)).mean()
        pred_v, true_v = pred_raw[..., 3:] * KNOTS, true_raw[..., 3:] * KNOTS
        v_knot = 0.25 * (_polar_loss(pred_v, true_v) + 0.5 * _mag_w2(pred_v, true_v)).mean((0, 1))
        draft_v = 0.25 * _polar_loss(draft[:, :, 2:] * KNOTS, true_v[:, :, :2]).mean()
        draft_loss = 0.5 * (draft_dx + draft_v)
        flow_band = flow_mse.unflatten(-2, (KNOTS, 2)).mean((0, 1, 3, 4))
        bands = 0.5 * (dx_haar + v_knot) + flow_band + 0.25 * draft_loss + 0.125 * dx_w2
        return bands.mean(), bands.detach(), bad

    @torch.no_grad()
    def calibrate(self, training_bank):
        means, variances, bands, densities, speeds = [], [], [], [], []
        for q, v, length in self._calibration_batches(training_bank):
            atoms, log_rho, over = self._atoms(
                q.flatten(0, 1), v.flatten(0, 1), length.flatten(0, 1), self.fast
            )
            if over or not atoms.isfinite().all() or not log_rho.isfinite().all():
                raise FloatingPointError("Invalid training observations")
            atoms = atoms.unflatten(0, q.shape[:2])
            # Positive affine scaling commutes with sorting and band means. Center
            # locally and retain only per-parent moments and bands, not the full bank.
            mean = atoms.mean((1, 2))
            centered = atoms - mean[:, None, None]
            means.append(mean)
            variances.append(centered.square().mean((1, 2)))
            bands.append(_quantile_bands(centered.sort(dim=-2).values))
            densities.append(log_rho.unflatten(0, q.shape[:2]))
            speeds.append(_moments(v))

        means = torch.cat(means)
        self.atom_mean.copy_(means.mean(0))
        offset = means - self.atom_mean
        variance = (torch.cat(variances) + offset.square()).mean(0)
        self.atom_rms.copy_(variance.sqrt().clamp_min(1e-2))
        self.speed_rms.copy_(torch.cat(speeds).square().mean((0, 1)).sqrt().clamp_min(1e-2))
        pooled = torch.cat(bands).unflatten(-1, (N_BANDS, self.atom_mean.numel()))
        normalized = (pooled + offset[:, None, None]) / self.atom_rms
        cloud = torch.cat((normalized.flatten(-2), torch.cat(densities)), -1)
        self._calibrate_slow(cloud, self.cloud_rms)


def _cloud_distance2(model, path, truth, origin):
    q, v, length, stride = _selected_frames(path, truth, origin)
    atoms, log_rho, over = model._atoms(
        q.flatten(0, 1), v.flatten(0, 1), length.flatten(0, 1), model.fast
    )
    atoms_norm = (atoms.unflatten(0, q.shape[:2]) - model.atom_mean) / model.atom_rms
    log_rho = log_rho.unflatten(0, q.shape[:2])
    # Identity columns give all coordinate quantiles in the same sort as the random slices.
    proj_sorted = (atoms_norm @ model.sw_proj).sort(dim=-2).values
    sw2 = _distance2(proj_sorted.flatten(-2))
    coords = proj_sorted[..., : model.atom_mean.numel()]
    cloud = torch.cat((_quantile_bands(coords), log_rho), -1)
    terms = _slow_terms(model, cloud / model.cloud_rms, stride)
    return torch.stack([sw2, *terms]).mean(0), over


def universal_score(model, path, truth, origin):
    """Joint energy score on local motion, transport and distributions of environments."""
    with torch.autocast(path.device.type, enabled=False):
        return _path_score(model, path, truth, origin, model.speed_rms, _cloud_distance2)
