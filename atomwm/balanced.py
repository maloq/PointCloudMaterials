"""Atom 1.9. Parent-relative speed and contact distributions with spatial memory."""

import torch
from torch.nn import functional as F

from .coupled import _distance2, _micro, _mobility, _moments, _scale_at, _slow_terms, _windows
from .model import center
from .multiscale import scales
from .neighbors import radius_graph
from .topological import TopologicalAtom, _cage2
from .trajectory import observed
from .universal import _quantile_bands


class BalancedAtom(TopologicalAtom):
    version = "1.9"
    transition = "atom.balanced.1"


def _windowed_positions(q0, dq, window):
    """Keep the exact _step_positions rounding and differentiate the last window steps."""
    cs = torch.cat((torch.zeros_like(q0), dq.cumsum(1)), 1)
    idx_end = torch.arange(1, dq.size(1) + 1, device=dq.device)
    start = cs[:, (idx_end - window).clamp_min(0)]
    # Subtract the old prefix only in backward. Regrouping the forward sum changes FP32.
    prev = cs[:, :-1] + (start.detach() - start)
    return (q0 + prev + dq).remainder(1)


def _windowed_selected_frames(path, truth, origin):
    steps = path.size(1)
    stride = max(1, steps // 64)
    window = min(16, max(4, stride))
    sel = torch.arange(0, steps, stride, device=path.device)
    l0 = origin[:, None, -1:, :1]
    q0 = origin[:, None, :-1, :3] / l0
    length = l0.repeat(2, 1, 1, 1) * path[:, :, :1, 6:].cumsum(1).exp()
    q = _windowed_positions(q0.repeat(2, 1, 1, 1), path[..., :3] / length, window)
    real = truth[:, 1:].index_select(1, sel)
    cell = real[:, :, -1:, :1]
    positions = torch.cat((q.index_select(1, sel), real[:, :, :-1, :3] / cell))
    velocity = torch.cat((path[..., 3:6].index_select(1, sel), center(real[:, :, :-1, 3:])))
    lengths = torch.cat((length.index_select(1, sel), cell))
    return positions, velocity, lengths, stride


def _balanced_cloud_and_core2(model, path, truth, origin):
    """Use one set of environment descriptors for both cloud and contact distances."""
    q, v, length, stride = _windowed_selected_frames(path, truth, origin)
    atoms, log_rho, over = model._atoms(
        q.flatten(0, 1), v.flatten(0, 1), length.flatten(0, 1), model.fast
    )
    cloud2, core2 = _cloud_and_core2(model, atoms, log_rho, q.shape[:2], stride)
    return cloud2, core2, over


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


def balanced_score(model, path, truth, origin):
    """Combine motion, environments, speed, contacts and transport before the pairwise norm."""
    with torch.autocast(path.device.type, enabled=False):
        steps = path.size(1)
        idx, over = radius_graph(origin[:, :-1, :3] / origin[:, -1:, :1], model.fast)
        dx, v, dl = observed(truth)
        micro = _micro(model, path, dx, v, dl, idx)
        motion = torch.cat((path[..., :3], dx))
        strain = torch.cat((path[:, :, :1, 6:], dl))
        kin = [_distance2(_moments(torch.cat((path[..., 3:6], v))) / model.speed_rms)]
        for k in scales(steps):
            mob = _mobility(_windows(motion, k), _windows(strain, k))
            kin.append(_distance2(mob / _scale_at(model.mob_units, k)))
        kin2 = torch.stack(kin).mean(0)
        cloud2, core2, over_cloud = _balanced_cloud_and_core2(model, path, truth, origin)
        speed2 = _speed2(path, v)
        disp = F.pad(motion.cumsum(1), (0, 0, 0, 0, 1, 0))
        vh2 = _balanced_van_hove2(disp)
        cage2, over_cage = _cage2(disp, path, truth, origin, model.fast)
        transport2 = 0.5 * (vh2 + 0.5 * cage2)
        total = (
            min(1.0, 4.0 / steps) * micro.square()
            + kin2
            + cloud2
            + 0.75 * speed2
            + 0.75 * core2
            + transport2
        )
        d1, d2, spread = (total + 1e-10).sqrt().mean(0).unbind()
        fit = 0.5 * (d1 + d2)
        return torch.stack((fit - 0.5 * spread, fit, spread)), over | over_cloud | over_cage
