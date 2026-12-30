"""Short conditional drift and replica spread, then collective path scoring."""
import math
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

from .config import PhaseConfig, PhaseState, side
from .graph import cell_list, gather, geometry, image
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
    """Expand only the diagnostic search radius if the 12th rank is missing."""
    n = q.size(1)
    k = min(12, n-1)
    radius = cfg.cutoff
    while True:
        idx = cell_list(q, radius, k)
        if radius >= n**(1/3) or not (idx[..., -1] == torch.arange(n, device=q.device)).any():
            break
        radius *= 1.4
    distances = image(gather(q, idx)-q[:, :, None]).norm(dim=-1)*n**(1/3)
    return distances.sort(dim=1).values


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
    yield speed[:, 1:].norm(dim=-1).sort(-1).values
    yield dx.cumsum(1).norm(dim=-1).sort(-1).values/(sx*lag[:, None])
    kinetic = speed.square().mean((2, 3))
    change = (kinetic[:, 1:]-kinetic[:, :1])/(kinetic_scale*lag)
    strain = (path.length[:, 1:]/path.length[:, :1]).log().view(b, k)
    yield torch.stack((dl.view(b, k)/sl, strain/(sl*lag), change), -1)


def collective_energy_score(x1, x2, y, scales, v_ref, cfg=PhaseConfig(), kinetic_scale=.1):
    """Two-draw unbiased energy score on each joint projection across ALL steps."""
    views = [_collective(p, scales, v_ref, cfg, kinetic_scale) for p in (x1, x2, y)]
    terms = []
    for a, b, t in zip(*views, strict=True):
        def distance(u, v):
            return (u-v).flatten(1).norm(dim=1)/math.sqrt(u[0].numel())
        terms.append(.5*(distance(a, t)+distance(b, t)-distance(a, b)).mean())
    return sum(terms)/len(terms)


def _coherent(path, scales, steps):
    dx, dv, _ = path.select((slice(None), slice(steps+1))).increments()
    return torch.cat((dx/scales[0], dv/scales[1]), -1)


def _spread(a, b):
    diff = (a[:, 0]-b[:, 0]).unflatten(-1, (2, 3))
    return diff.norm(dim=(1, 3))/math.sqrt(3*diff.size(1))


def _macro_spread(a, b, v_ref, scales, kinetic_scale):
    def changes(path):
        ke = (path.v[:, :2]/v_ref[:, None]).square().mean((2, 3))
        dl = (path.length[:, 1]/path.length[:, 0]).log().flatten()
        return torch.stack(((ke[:, 1]-ke[:, 0])/kinetic_scale, dl/scales[2]), -1)
    return (changes(a)-changes(b)).abs()


def phase_loss(model, state, target, scales=(1., 1., 1.), protocol=None, z_law=None, *,
               paired=None, checkpointed=True, noise=None):
    """Provide one archive Path or two same-origin oracle Paths (target, paired)."""
    horizon = target.q.size(1)-1
    if horizon < 1:
        raise ValueError("A forecast must include the origin and at least one future frame")
    if paired is not None and paired.q.shape != target.q.shape:
        raise ValueError("Replica paths must have matching shapes")
    steps = 1 if paired is not None else min(2, horizon)

    def simulate(k, eps):
        return state_path([state, *model.rollout(state, k, protocol, z_law,
                                                 checkpointed=checkpointed, noise=eps)])

    zeros = state.q.new_zeros(steps, len(state.q), state.q.size(1)+1, model.noise_width)
    drift = _coherent(simulate(steps, zeros), scales, steps)
    a, b = [simulate(horizon, None if noise is None else noise[i]) for i in range(2)]
    spread = _spread(_coherent(a, scales, 1), _coherent(b, scales, 1))
    mean = _coherent(target, scales, steps)
    if paired is not None:
        other = _coherent(paired, scales, 1)
        calibration = (spread-_spread(mean, other)).abs().mean()
        # Match the two global innovations separately. A biased kinetic drift
        # must not reward a wider thermostat distribution on identical forks.
        macro = (state.v_ref, scales, model.s_dk)
        calibration = calibration+(_macro_spread(a, b, *macro)-_macro_spread(target, paired, *macro)).abs().mean()
        mean = .5*(mean+other)
    else:
        calibration = .05*F.relu(spread-math.sqrt(2)).square().mean()
    truths = [target] if paired is None else [target, paired]
    score = sum(collective_energy_score(a, b, y, scales, state.v_ref, model.cfg, model.s_dk)
                for y in truths)/len(truths)
    return F.smooth_l1_loss(drift, mean)+calibration+score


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
        if isinstance(path, PhaseState):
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
