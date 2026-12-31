"""Short conditional drift and replica spread, then collective path scoring."""
import math
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

from .config import PhaseConfig, PhaseState, controls, side
from .graph import gather, geometry, image, radius_graph
from .model import mlp


class Path(NamedTuple):
    """Frame zero conditions the forecast. Velocities and lengths are physical."""
    q: torch.Tensor
    v: torch.Tensor
    length: torch.Tensor

    def select(self, index):
        return Path(*(x[index] for x in self))

    def detach(self):
        return Path(*(x.detach() for x in self))

    def increments(self):
        return (image(self.q.diff(dim=1))*self.length[:, 1:], self.v.diff(dim=1),
                (self.length[:, 1:]/self.length[:, :-1]).log())


def physical_path(q, v, box):
    length = side(box, q)
    return Path((q/length).remainder(1), v, length)


def state_path(states):
    frames = [(s.q, s.v*s.v_ref, s.length) for s in states]
    return Path(*(torch.stack(xs, 1) for xs in zip(*frames)))


@torch.no_grad()
def calibrate_scales(train_prefix):
    return tuple(x.square().mean().sqrt().clamp_min(1e-6) for x in train_prefix.increments())


def _neighbors(q, cfg):
    """First twelve distances per particle, then order statistics over particles."""
    n = q.size(1)
    k = min(12, n-1)
    idx = radius_graph(q, max(cfg.cutoff, 1.9), 32, min_neighbors=k)
    distances = image(gather(q, idx)-q[:, :, None]).norm(dim=-1)*n**(1/3)
    padding = idx == torch.arange(n, device=q.device)[None, :, None]
    ranks = distances.masked_fill(padding, torch.inf).topk(k, largest=False).values
    return ranks.sort(dim=1).values


def _collective(path, scales, v_ref, cfg, kinetic_scale):
    sx, _, sl = scales
    dx, _, dl = path.increments()
    b, k, n, _ = dx.shape
    lag = torch.arange(1, k+1, device=dx.device, dtype=dx.dtype).sqrt()
    if n > 1:
        ranks = _neighbors(path.q[:, 1:].flatten(0, 1), cfg).view(b, k, n, -1)
        yield ranks/.08
        yield ranks[:, :, :max(1, n//16), :2]/.05
    speed = path.v/v_ref.reshape(b, 1, 1, 1)
    displacement = dx.cumsum(1)
    yield speed[:, 1:].norm(dim=-1).sort(-1).values
    yield displacement.norm(dim=-1).sort(-1).values/(sx*lag[:, None])
    # Atom-averaged VACF and unwrapped MSD at every lag, in component RMS units.
    yield (speed[:, :1]*speed[:, 1:]).mean((2, 3))
    yield displacement.square().mean((2, 3))/(sx*lag).square()
    kinetic = speed.square().mean((2, 3))
    change = (kinetic[:, 1:]-kinetic[:, :1])/(kinetic_scale*lag)
    strain = (path.length[:, 1:]/path.length[:, :1]).log().view(b, k)
    yield torch.stack((dl.view(b, k)/sl, strain/(sl*lag), change), -1)


def collective_energy_score(x1, x2, y, scales, v_ref, cfg=PhaseConfig(), kinetic_scale=.1, *, per_window=False):
    """Two-draw unbiased energy score on each joint projection across ALL steps."""
    views = [_collective(p, scales, v_ref, cfg, kinetic_scale) for p in (x1, x2, y)]
    terms = []
    for a, b, t in zip(*views, strict=True):
        def distance(u, v):
            return (u-v).flatten(1).norm(dim=1)/math.sqrt(u[0].numel())
        term = distance(a, t)+distance(b, t)-distance(a, b)
        terms.append(.5*(term if per_window else term.mean()))
    return sum(terms)/len(terms)


def _coherent(path, scales, steps):
    dx, dv, _ = path.select((slice(None), slice(steps+1))).increments()
    return torch.cat((dx/scales[0], dv/scales[1]), -1)


def _box_drift(path, scale, steps):
    length = path.length[:, :steps+1].flatten(1)
    dl = (length[:, 1:]/length[:, :-1]).log()
    if steps > 1:
        strain = (length[:, 1:]/length[:, :1]).log()
        dl = torch.cat((dl, strain), 1)
    return dl/scale


def _spread(a, b):
    diff = (a[:, 0]-b[:, 0]).unflatten(-1, (2, 3))
    return diff.norm(dim=(1, 3))/math.sqrt(3*diff.size(1))


@torch.no_grad()
def _cage_ratio(a, b, scales, spread):
    """Estimate first-step cage attenuation from the two existing draws."""
    actual_micro = _spread(_coherent(a, scales, 1), _coherent(b, scales, 1))
    return (actual_micro.mean(0)/spread.mean(0).clamp_min(1e-6)).clamp(.25, 1.5)


def _macro_spread(a, b, v_ref, scales, kinetic_scale):
    def changes(path):
        ke = (path.v[:, :2]/v_ref[:, None]).square().mean((2, 3))
        dl = (path.length[:, 1]/path.length[:, 0]).log().flatten()
        return torch.stack(((ke[:, 1]-ke[:, 0])/kinetic_scale, dl/scales[2]), -1)
    return (changes(a)-changes(b)).abs()


def phase_loss(model, state, target, scales=(1., 1., 1.), protocol=None, z_law=None, *,
               paired=None, checkpointed=True, noise=None, probe_target=None, probe_paired=None,
               probe_substeps=2, defer_ema=False, rollout_substeps=None, per_window=False):
    """Score one archive path or two same-origin oracle paths.

    With defer_ema, return (loss, detached spread means or None) for a single
    global update after gradient reduction and finite checks.
    With per_window, preserve the batch axis for competitive assignment.
    """
    def average(x):
        return x.flatten(1).mean(1) if per_window else x.mean()

    def smooth(x, y):
        if per_window:
            return average(F.smooth_l1_loss(x, y, reduction="none"))
        return F.smooth_l1_loss(x, y)

    horizon = target.q.size(1)-1
    if horizon < 1:
        raise ValueError("A forecast must include the origin and at least one future frame")
    if paired is not None and paired.q.shape != target.q.shape:
        raise ValueError("Replica paths must have matching shapes")
    steps = 1 if paired is not None else min(2, horizon)

    batch, n, _ = state.q.shape
    if noise is not None and noise.shape != (2, horizon, batch, n+1, model.noise_width):
        raise ValueError("Expected two complete draw-major noise trajectories")
    if probe_paired is not None and probe_target is None:
        raise ValueError("A paired probe requires a probe target")
    zeros = state.q.new_zeros(steps, batch, n+1, model.noise_width)
    p = controls(protocol, state.q, state.t_ref)
    deterministic = model.rollout(state, steps, p, z_law, checkpointed=checkpointed, noise=zeros,
                                  substeps=rollout_substeps)
    drift = _coherent(state_path([state, *deterministic]), scales, steps)

    # Draw-major layout matches the supplied [2, H, B, N+1, 6] innovations.
    def twice(x):
        return None if x is None else torch.cat((x, x))

    initial = PhaseState(*map(twice, state))
    eps = None if noise is None else noise.transpose(0, 1).flatten(1, 2)
    draws = model.rollout(initial, horizon, twice(p), twice(z_law), checkpointed=checkpointed, noise=eps,
                          substeps=rollout_substeps)
    both = state_path([initial, *draws])
    a, b = both.select(slice(batch)), both.select(slice(batch, None))
    micro, global_spread = model.predict_noise_spread(state, p, z_law)
    spread = torch.stack((micro[:, 0]/scales[0], micro[:, 1]/scales[1]), -1)
    m_spread = torch.stack((global_spread[:, 0]/model.s_dk, global_spread[:, 1]/scales[2]), -1)
    macro = (state.v_ref, scales, model.s_dk)
    mean = _coherent(target, scales, steps)
    spread_means = None
    if paired is not None:
        other = _coherent(paired, scales, 1)
        obs_spread = _spread(mean, other)
        obs_m = _macro_spread(target, paired, *macro)
        if defer_ema or (model.training and torch.is_grad_enabled()):
            spread_means = torch.cat((obs_spread.mean().reshape(1), obs_m.mean(0))).detach()
            if not defer_ema:
                model.update_spread_(spread_means)
        calibration = average((spread-obs_spread).abs())+average((m_spread-obs_m).abs())
        mean = .5*(mean+other)
    else:
        calibration = .25*(average((spread-model.aleatoric_spread).abs())
                           +average((m_spread-model.macro_spread_target).abs()))
    truths = [target] if paired is None else [target, paired]
    score = sum(collective_energy_score(a, b, y, scales, state.v_ref, model.cfg, model.s_dk,
                                        per_window=per_window)
                for y in truths)/len(truths)
    loss = smooth(drift, mean)+calibration+score
    if probe_target is not None:
        if probe_target.q.shape != target.q[:, :2].shape or (
                probe_paired is not None and probe_paired.q.shape != probe_target.q.shape):
            raise ValueError("A probe must contain the origin and one synchronized snapshot")
        fraction = probe_substeps/model.cfg.substeps
        probe_scales = tuple(x*fraction for x in scales[:2])
        end = model.step(state, p, zeros[0], z_law, substeps=probe_substeps, checkpointed=checkpointed)
        predicted = _coherent(state_path([state, end]), probe_scales, 1)
        observed = _coherent(probe_target, probe_scales, 1)
        if probe_paired is not None:
            observed = .5*(observed+_coherent(probe_paired, probe_scales, 1))
        loss = loss+smooth(predicted, observed)
    return (loss, spread_means) if defer_ema else loss


def greybox_mechanics_loss(force, pe, virial, true_force, true_pe, true_virial, scales):
    n = force.size(1)
    target = true_pe.mean(1) if true_pe.ndim == 2 else true_pe/n
    diffs = (force-true_force, pe.mean(1)-target, (virial-true_virial)/n)
    return sum(F.smooth_l1_loss(x/scale, torch.zeros_like(x)) for x, scale in zip(diffs, scales, strict=True))


class ContinuationCritic(nn.Module):
    """Invariant MD-suffix logit. Only the handoff value is differentiated through WM."""
    def __init__(self, cfg=PhaseConfig(), snapshots=4):
        super().__init__()
        self.cfg, self.snapshots = cfg, snapshots
        self.edge = mlp(4, 24, 12)
        self.node = mlp(13, 32, 16)
        self.out = mlp(50*(2*snapshots-1), cfg.hidden, 1)

    def forward(self, path):
        if path.q.ndim == 3:
            path = state_path([path])
        b, t, n, _ = path.q.shape
        ids = torch.linspace(0, t-1, self.snapshots, device=path.q.device).round().long()
        q, v, length = (x.index_select(1, ids).flatten(0, 1) for x in path)
        idx, dr, r, w = geometry(q, self.cfg)
        ke = v.square().mean((1, 2), keepdim=True).clamp_min(1e-12)
        u = v/ke.sqrt()
        dv = gather(u, idx)-u[:, :, None]
        edge = torch.cat((r, r.square(), (dr*dv).sum(-1, True), dv.square().sum(-1, True)), -1)
        h = self.node(torch.cat(((self.edge(edge)*w).sum(2), u.square().mean(-1, True)), -1))
        summary = torch.cat((h.mean(1), h.std(1, unbiased=False), h.amax(1),
                             ke[:, 0].log(), (length[:, 0]/n**(1/3)).log()), -1)
        series = summary.view(b, self.snapshots, -1)
        return self.out(torch.cat((series, series.diff(dim=1)), 1).flatten(1)).squeeze(-1)


class ContinuationValue(ContinuationCritic):
    def __init__(self, cfg=PhaseConfig()):
        super().__init__(cfg, snapshots=1)
