"""Joint trajectory scoring in physical units. Paths include the conditioning frame."""
import math
from typing import NamedTuple
import torch
from torch.nn import functional as F
from .config import CleanConfig
from .model import geometry
from .state import image, compute_step_increments, side


class Path(NamedTuple):
    q: torch.Tensor
    v: torch.Tensor
    length: torch.Tensor

    def select(self, index):
        return Path(*(x[index] for x in self))

    def detach(self):
        return Path(*(x.detach() for x in self))

    def increments(self):
        return compute_step_increments(*(x[:, :-1] for x in self), *(x[:, 1:] for x in self))


def physical_path(q, v, box):
    L = side(box, q)
    return Path((q/L).remainder(1), v, L)


def state_path(states):
    states = list(states)
    return Path(*(torch.stack(xs, 1) for xs in zip(*[(s.q, s.v*s.v_ref, s.length) for s in states])))


@torch.no_grad()
def calibrate_scales(train_prefix):
    return tuple(x.square().mean().sqrt().clamp_min(1e-8) for x in train_prefix.increments())


def _distances(q, cfg):
    """Order statistics per neighbor rank, initially in instantaneous reduced units."""
    n = q.size(1)
    m = min(12, n-1)
    if n <= 64:
        distances = image(q[:, None]-q[:, :, None]).norm(dim=-1)*n**(1/3)
        distances = distances.masked_fill(torch.eye(n, dtype=torch.bool, device=q.device), torch.inf)
    else:
        _, _, r, w = geometry(q, cfg)
        distances = r.squeeze(-1).masked_fill(w.squeeze(-1) == 0, cfg.cutoff)
    return distances.topk(m, dim=-1, largest=False).values.sort(dim=1).values


def _representations(path, scales, v_ref, cfg):
    dx, dv, dl = path.increments()
    b, k, n, _ = dx.shape
    sx, sv, sl = scales
    if not k:
        raise ValueError("Empty forecast")
    local = torch.cat((dx[:, :2]/sx, dv[:, :2]/sv), -1)
    if k >= 2:
        endpoint = torch.cat((dx[:, :2].sum(1)/sx, (path.v[:, 2]-path.v[:, 0])/sv), -1)
        local = torch.cat((local, endpoint[:, None]/math.sqrt(2)), 1)
    yield 2.5*local

    coh_lags = [t for t in (1, 2) if t <= k]
    disp = torch.stack([dx[:, :t].sum(1).norm(dim=-1).sort(-1).values/(sx*math.sqrt(t))
                        for t in coh_lags], 1)
    yield disp.flatten(1)

    ids = sorted({1, max(1, k//4), max(1, k//2), k})
    if n > 1:
        ranks = _distances(path.q[:, ids].flatten(0, 1), cfg).reshape(b, len(ids), n, -1)
        # Convert physical distances to units of the initial length per particle.
        ranks = ranks*(path.length[:, ids]/path.length[:, :1])
        yield .6*(ranks.flatten(1)/.08)
        yield .65*(ranks[:, :, :max(4, n//16), :2].flatten(1)/.05)
    v = path.v[:, ids]
    yield (v.norm(dim=-1)/v_ref[:, None, None]).sort(-1).values.flatten(1)/.25
    scale = sl*math.sqrt(k)
    energy = v.square().mean((2, 3))-path.v[:, :1].square().mean((2, 3))
    yield torch.cat((dl.flatten(1)/scale, (path.length[:, -1]/path.length[:, 0]).log().flatten(1)/scale,
                     energy/(v_ref[:, None].square()*.15*math.sqrt(len(ids)))), -1)*.25


def raw_joint_energy_score(x1, x2, y, scales=(1., 1., 1.), v_ref=None, *,
                           cutoff=1.45, max_neighbors=64):
    """Sum proper Euclidean scores on fixed projections of the conditional path."""
    paths = [p if isinstance(p, Path) else state_path(p) for p in (x1, x2, y)]
    truth = paths[-1]
    if v_ref is None:
        v_ref = truth.v[:, 0].square().sum(-1).mean(1).sqrt()
    ref = torch.as_tensor(v_ref, device=truth.v.device).reshape(-1).clamp_min(1e-8)
    cfg = CleanConfig(cutoff=cutoff, max_neighbors=max(12, max_neighbors))
    groups = [_representations(p, scales, ref, cfg) for p in paths]
    terms = []
    for a, b, t in zip(*groups, strict=True):
        distance = (a-t).norm(dim=-1)+(b-t).norm(dim=-1)-(a-b).norm(dim=-1)
        terms.append(.5*distance.mean()/math.sqrt(a.size(-1)))
    return sum(terms)


def greybox_mechanical_loss(pred_F, pred_PE, pred_W, true_F, true_PE, true_W, scales):
    n = pred_F.size(1)
    target = true_PE.mean(1) if true_PE.ndim == 2 else true_PE/n
    residuals = (pred_F-true_F, pred_PE.mean(1)-target, (pred_W-true_W)/n)
    return sum(F.smooth_l1_loss(x/scale, torch.zeros_like(x)) for x, scale in zip(residuals, scales, strict=True))
