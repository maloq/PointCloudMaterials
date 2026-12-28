"""Proper two-draw archive objective and conditional local predictive-state probes."""
from pathlib import Path
import math
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from atomwm.balanced import (_balanced_van_hove2, _cloud_and_core2, _speed2,
                             _windowed_positions)
from atomwm.coupled import _distance2, _differences, _fit_slow, _moments, _windows
from atomwm.multiscale import SCALES, scales
from atomwm.topological import _link, _nearest
from atomwm.universal import _atoms_from_geometry, _quantile_bands
from . import STEP_PS, HISTORY
from .data import Archive, read_archive
from .state import lengths, reduced_history, compute_prefix_species_sig, type_batch
from .geometry import geometry_and_weights, csro, order_features_and_entropy
from .neighbors import checked_graph, gather, spacing
from .partition import spatial_weights_at


def _environment(q, v, d, length, types, model, calibrating=False):
    idx = checked_graph(q, model.fast, model.cfg.graph_capacity)
    dr, r, w, wn = geometry_and_weights(q, idx, model.fast)
    feat = order_features_and_entropy(q, v, d, idx, dr, r, w, wn, model.fast,
        grid=model.current.s2_grid, only_node=not calibrating, return_raw=False)
    chem = csro(types, idx, r, wn, model.fast)[1]
    atoms, density = _atoms_from_geometry(v, length, idx, dr, r, w, _link)
    base = torch.cat((atoms, chem), -1), density, torch.cat((feat.geom_order, chem), -1)
    if not calibrating:
        return base
    steer = feat.steers.unflatten(-1, (3, 3))
    energy = (steer.square().mean(-1) * wn).sum(-2)
    return *base, torch.cat((feat.local_inv, chem), -1), energy


def _batches(data, device):
    if isinstance(data, (Archive, str, Path, torch.Tensor)):
        data = [data]
    for item in data:
        if isinstance(item, (str, Path)):
            item = read_archive(item)
        if isinstance(item, torch.Tensor):
            item = Archive(item[..., :-1, :3], item[..., :-1, 3:], item[..., -1, :3])
        q, v, box, *rest = item
        tags = rest[0] if rest else None
        if q.ndim == 3:
            q, v, box = q[None], v[None], box[None]
        for i in range(len(q)):
            if q.shape[1] < HISTORY + 1:
                raise ValueError("Calibration requires a full prefix")
            take = slice(0, HISTORY+1)
            x, vel, L = (a[i:i+1, take].to(device) for a in (q, v, box))
            yield x, vel, lengths(L), type_batch(None if tags is None else (
                tags[i] if tags.ndim == 2 else tags), x)


@torch.no_grad()
def calibrate_model(model, archives_or_batches):
    """Fit on training windows only. Every window contributes equal total mass."""
    stats, bands = [], []
    device = model.units.device
    for q, v, L, tags in _batches(archives_or_batches, device):
        n = q.size(2)
        if not model.cfg.relational_species:
            tags = None
        sig = compute_prefix_species_sig(q, v, L, tags, fast=model.fast)
        q, v, d, rms = reduced_history(q, v, L, sig)
        dl = (L[:, 1:]/L[:, :-1]).log()
        drift = dl.mean()
        strain = (L/L[:, :1]).log()
        step = rms * STEP_PS / (spacing(n)*L[:, -1])
        units = torch.stack((d[:, 1:].square().mean(), (v[:, 1:]-v[:, :-1]).square().mean()))
        velocity_corr = (v[:, 1:]*v[:, :-1]).mean()/v[:, :-1].square().mean().clamp_min(1e-8)
        measurements = torch.stack((step.mean(), strain.square().mean(), drift.square(),
                                    n*(dl-drift).square().mean(), velocity_corr))
        pieces = []
        for start in range(0, HISTORY+1, max(1, 8192//n)):
            sl = slice(start, start+max(1, 8192//n))
            x = q[0, sl]
            tag = None if tags is None else tags.expand(len(x), -1)
            pieces.append(_environment(x, v[0, sl], d[0, sl], L[0, sl]/(L[0, 0]*spacing(n)),
                                       tag, model, True))
        atoms, rho, order, obs, energy = [torch.cat(a) for a in zip(*pieces)]
        stats.append((measurements, units, order[..., :10].square().mean((0, 1)),
                      obs.mean((0, 1)), obs.square().mean((0, 1)), energy.mean((0, 1)),
                      atoms.mean((0, 1)), atoms.square().mean((0, 1))))
        bands.append((_quantile_bands(atoms.sort(1).values), rho))
    if not stats:
        raise ValueError("Empty calibration bank")
    bath, units, order, mean, second, steer, am, a2 = (torch.stack(x).mean(0) for x in zip(*stats))
    drift, fluct = bath[2:4].sqrt().clamp_min(1e-6)
    for layer in (model.current, model.proposed):
        layer.v_step_ref.copy_(bath[0].clamp_min(1e-5))
        layer.strain_ref.copy_(bath[1].sqrt().clamp_min(1e-4))
        layer.dl_drift_ref.copy_(drift.clamp_min(1e-5))
        layer.order_rms.copy_(order.sqrt().clamp_min(.01))
        layer.steer_log_scale.copy_((.5 * (steer+1e-6).rsqrt()).log())
    model.units.copy_(units.sqrt().clamp_min(.01))
    # Match the leading velocity autocorrelation across the shared substeps.
    # This is initialization only. Neither velocity nor kinetic energy is projected.
    persistence = bath[4].clamp(0, .9999).pow(1/model.cfg.substeps)
    model.velocity_retention.copy_(persistence)
    noise = torch.stack((model.units[0]/math.sqrt(model.cfg.substeps),
                         (1-persistence.square()).sqrt()))
    model.transport.log_noise_scale.copy_(noise.log())
    model.barostat.s_L_fluct.copy_(fluct)
    model.barostat.s_L_drift.copy_(drift)
    model.psr_head.psr_mean.copy_(mean)
    model.psr_head.psr_std.copy_((second-mean.square()).clamp_min(1e-4).sqrt())
    model.atom_mean.copy_(am)
    model.atom_rms.copy_((a2-am.square()).clamp_min(1e-4).sqrt())
    cloud = torch.stack([torch.cat((((x.unflatten(-1, (10, 27))-am)/model.atom_rms).flatten(-2),
                                    rho), -1) for x, rho in bands])
    def rms(x):
        return x.square().mean((0, 1)).sqrt().clamp_min(.05)
    model.cloud_rms.copy_(rms(cloud))
    model.slow_basis.copy_(_fit_slow(cloud, model.cloud_rms, lag=HISTORY))
    z = (cloud/model.cloud_rms) @ model.slow_basis
    model.slow_rms.copy_(rms(z))
    for i, lag in enumerate(SCALES):
        k = min(lag, HISTORY)
        model.slow_delta_rms[i].copy_(torch.maximum(rms(z[:, k:]-z[:, :-k]), .05*model.slow_rms))
    return model


def _geometry_distance(order, anchors, model):
    ordered = order.sort(-2).values
    n = order.size(-2)
    sizes = [max(1, n//k) for k in (40, 10, 4)]
    bands = torch.cat([*(ordered[..., :k, :].mean(-2) for k in sizes), ordered.mean(-2),
                       *(ordered[..., -k:, :].mean(-2) for k in reversed(sizes))], -1)
    levels, joint = [_distance2(bands)], []
    lag = 1
    while lag < order.size(1):
        levels.append(_distance2(bands[:, lag:] - bands[:, :-lag]))
        start = order[:, :-lag]
        r2 = (anchors[:, lag:] - anchors[:, :-lag]).square().sum(-1)
        ref = r2.chunk(3)[2].mean((1, 2), keepdim=True).detach().clamp_min(1e-6)
        mobility = (r2/ref.repeat(3, 1, 1) + .05).log()
        vec = torch.cat((start, order[:, lag:]-start, 2*mobility.unsqueeze(-1)), -1)
        joint.append(_distance2((vec @ model.joint_proj).sort(-2).values.flatten(-2)))
        lag *= 2
    return (_distance2(ordered.flatten(-2)) + torch.stack(levels).mean(0)
            + (torch.stack(joint).mean(0) if joint else 0))


def _cage(q, L, disp, model):
    t = q.size(1)
    ids = torch.linspace(0, t-1, min(17, t), device=q.device).round().long()
    with torch.no_grad():
        x = q[:, ids[:-1]].flatten(0, 1)
        idx = checked_graph(x, model.fast, model.cfg.graph_capacity)
        dr, r, _, _ = geometry_and_weights(x, idx, model.fast)
        valid = idx != torch.arange(x.size(1), device=q.device)[:, None]
        _, slot, mask, bonds = _nearest(dr, r, valid, min(12, idx.size(-1)))
        shape = (len(q), len(ids)-1)
        nbr = idx.gather(-1, slot).unflatten(0, shape)
        mask = mask.unflatten(0, shape)
        bonds = bonds.unflatten(0, shape) * (L[:, ids[:-1], None]*spacing(x.size(1)))
        norm = bonds.norm(dim=-1)
        scale = 1.25*norm[..., :6].mean(-1, keepdim=True).clamp_min(.5)
        k0 = mask / (1 + (norm/scale)**4)
    points = disp[:, ids]
    terms = []
    for lag in (1, 2, 4, 8, 16):
        if lag >= len(ids):
            break
        u = points[:, lag:] - points[:, :-lag]
        k = u.size(1)
        other = gather(u.flatten(0, 1), nbr[:, :k].flatten(0, 1)).unflatten(0, u.shape[:2])
        norm = (bonds[:, :k] + other - u.unsqueeze(-2)).norm(dim=-1)
        kt = mask[:, :k] / (1 + (norm/scale[:, :k])**4)
        overlap = (k0[:, :k]*kt).sum(-1) / k0[:, :k].sum(-1).clamp_min(1e-6)
        terms.append(_distance2(overlap.sort(-1).values / .15))
    return torch.stack(terms).mean(0)


def _van_hove(disp, types):
    if types is None:
        return _balanced_van_hove2(disp)
    rows = []
    for tags, draws in zip(types, disp.unflatten(0, (3, -1)).transpose(0, 1)):
        scores = [_balanced_van_hove2(draws[:, :, tags == c]) for c in tags.unique()]
        rows.append(torch.stack(scores).double().mean(0).float())
    return torch.cat(rows)


def archive_multiscale_score(pred, truth, origin, L_pred=None, L_truth=None, types=None,
                             spatial_w0=None, model=None, *, return_terms=False):
    """Inputs store (dx_A, v_A_ps, dl). Origin is a ParticleState, an AtomWM frame,
    or fractional [B,N,3] with explicit physical lengths. Returns scalar ES by default.
    """
    if model is None:
        from .model import LagrangianWorldModel
        with torch.random.fork_rng(devices=[]):
            model = LagrangianWorldModel().to(pred.device)
    b, t, n, _ = truth.shape
    if pred.shape != (2*b, t, n, 7) or truth.shape[-1] != 7:
        raise ValueError("Need two draws per parent, followed by aligned physical targets")
    all_x = torch.cat((pred, truth)).float()
    strain = all_x[..., 6:].mean(2, keepdim=True)
    if hasattr(origin, "q"):
        q0, l0, rms = origin.q, origin.length, origin.rms
        if types is None:
            types = origin.types
    else:
        if origin.size(1) == n+1:
            l0 = origin[:, -1:, :1]
            q0 = origin[:, :-1, :3]/l0
        else:
            q0 = origin
            l0 = lengths(L_truth)[:, 0] / truth[:, 0, :1, 6:].exp()
        rms = truth[..., 3:6].square().mean((1, 2, 3)).clamp_min(1e-10).sqrt()[:, None, None]
    tags = type_batch(types, q0) if model.cfg.relational_species else None
    scale = l0 * spacing(n)
    l0 = l0.repeat(3, 1, 1)[:, None]
    L = l0 * strain.cumsum(1).exp()
    if L_pred is not None and L_truth is not None:
        L = torch.cat((lengths(L_pred)[:, -t:], lengths(L_truth)[:, -t:]))
    stride = max(1, t//64)
    base = q0.repeat(3, 1, 1)[:, None]
    q = _windowed_positions(base, all_x[..., :3]/L, min(16, max(4, stride)))
    L = L / scale.repeat(3, 1, 1)[:, None]
    unit = rms.repeat(3, 1, 1)[:, None]
    move = all_x[..., :3] / scale.repeat(3, 1, 1)[:, None]
    v = all_x[..., 3:6] / unit
    d = all_x[..., :3] / (unit * STEP_PS)
    def box_unit(k):
        return (k * model.barostat.s_L_fluct.square()/n + (k*model.barostat.s_L_drift)**2).sqrt()
    idx = checked_graph(q0, model.fast, model.cfg.graph_capacity)
    early = min(8, t)
    weight = torch.softmax(-torch.arange(early, device=q.device)/1.5, 0)
    micro = torch.cat((d[:, :early]/model.units[0], v[:, :early],
                       strain[:, :early].expand(-1, -1, n, -1)/box_unit(1)), -1)
    err = (_differences(micro).square().mean(-2)*weight[:, None, None]).sum(1)
    mask = (idx != torch.arange(n, device=q.device)[:, None])[..., None]
    patch = (err + (gather(err, idx)*mask).sum(-2)) / (1 + mask.sum(-2))
    if spatial_w0 is not None:
        patch = patch * spatial_w0[..., None]
    kin = [_distance2(_moments(v))]
    for k in scales(t):
        values = torch.cat((_moments(_windows(d, k))/math.sqrt(k),
                            _windows(strain, k).squeeze(-1)/box_unit(k)), -1)
        kin.append(_distance2(values))
    disp = F.pad(move.cumsum(1), (0, 0, 0, 0, 1, 0))
    cage = _cage(torch.cat((base, q), 1), torch.cat((l0/(scale.repeat(3, 1, 1)[:, None]), L), 1),
                 disp, model)
    selected = [x[:, ::stride].flatten(0, 1) for x in (q, v, d, L)]
    frames = q[:, ::stride].shape[:2]
    all_tags = None if tags is None else tags.repeat(3, 1).repeat_interleave(frames[1], 0)
    chunks = []
    block = max(1, (32768 if pred.is_cuda else 2048)//n)
    for i in range(0, len(selected[0]), block):
        sl = slice(i, i+block)
        args = (*(x[sl] for x in selected), None if all_tags is None else all_tags[sl], model)
        if len(selected[0]) > block and torch.is_grad_enabled():
            chunks.append(checkpoint(_environment, *args, use_reentrant=False, preserve_rng_state=False))
        else:
            chunks.append(_environment(*args))
    atoms, rho, order = [torch.cat(a) for a in zip(*chunks)]
    cloud, core = _cloud_and_core2(model, atoms, rho, frames, stride)
    order_unit = torch.cat((model.current.order_rms, model.psr_head.psr_std[-3:]))
    geom = _geometry_distance(order.unflatten(0, frames)/order_unit, disp[:, 1::stride], model)
    terms = dict(d_micro_w=patch.mean(1), d_kin=torch.stack(kin).mean(0),
                 d_speed=_speed2(torch.cat((d[:2*b], v[:2*b]), -1), v[2*b:]),
                 d_cloud=cloud, d_core=core, d_transport=.5*_van_hove(disp, tags)+.25*cage, d_geom=geom)
    factors = (min(1., 4/t), .35, .75, 1., 1., .75, 1.5)
    total = sum(w*x for w, x in zip(factors, terms.values(), strict=True))
    ay, by, ab = (total+1e-10).sqrt().unbind(-1)
    loss = .5*(ay+by-ab).mean()
    return (loss, terms) if return_terms else loss


def unbiased_local_psr_loss(psr_preds, obs_seq_pred, obs_seq_truth, psr_head, anchors, lags,
                            spatial_w0, mmd_weight=.25, alpha_min=.35, decay_steps=64.):
    """Dense tensors start at t=0 for predictions and t=1 for observations.
    Sparse mappings use absolute frame numbers for both.
    """
    def get(x, t, start):
        if isinstance(x, dict):
            return x.get(t)
        return x[:, t-start] if t-start < x.size(1) else None

    loss = spatial_w0.new_zeros(())
    for t in anchors:
        preds = get(psr_preds, t, 0)
        w = spatial_weights_at(spatial_w0, t, alpha_min, decay_steps)
        for j, lag in enumerate(lags):
            future = get(obs_seq_pred, t+lag, 1)
            if future is None:
                continue
            phi = psr_head.phi(future)
            m = preds[..., j, :]
            def fit(target):
                return ((m-target).square().sum(-1)*w.repeat(2, 1)).mean()
            loss = loss + fit(phi.detach())/len(anchors)
            if t == 0:
                y = psr_head.phi(get(obs_seq_truth, lag, 1)).detach()
                a, b = phi.chunk(2)
                loss = loss + fit(y.repeat(2, 1, 1)) + mmd_weight*((a-y)*(b-y)).sum(-1).mul(w).mean()
    return loss
