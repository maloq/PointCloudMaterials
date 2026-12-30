"""Invariant discriminators of raw physical continuations and their handoff states."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm
from atomwm.neighbors import gather

from .config import CleanConfig
from .state import CleanState, side
from .model import geometry, invariants, mlp
from .objectives import Path, state_path


class _Readout(nn.Module):
    def __init__(self, cfg, snapshots):
        super().__init__()
        self.cfg, self.snapshots = cfg, snapshots
        self.edge = mlp(4, 24, 12)
        self.node = mlp(13, 32, 16)
        self.out = nn.Sequential(spectral_norm(nn.Linear(66*(2*snapshots-1), cfg.hidden)),
                                 nn.SiLU(), spectral_norm(nn.Linear(cfg.hidden, 1)))

    def forward(self, path, v_phys=None, box=None):
        """Accept states or fractional (q, v_phys, box), with optional time axis."""
        if v_phys is not None:
            path = Path(path, v_phys, box)
        if isinstance(path, CleanState):
            path = state_path([path])
        if not isinstance(path, Path):
            path = Path(*path)
        if path.q.ndim == 3:
            path = Path(path.q[:, None], path.v[:, None], side(path.length, path.q)[:, None])
        elif self.snapshots == 1 and path.q.size(1) != 1:
            raise ValueError("A value prediction uses a single handoff frame")
        else:
            path = Path(path.q, path.v, side(path.length, path.q))
        b, t, n, _ = path.q.shape
        ids = torch.linspace(0, t-1, self.snapshots, device=path.q.device).round().long()
        q, v, L = (x.index_select(1, ids).flatten(0, 1) for x in path)
        idx, dr, r, w = geometry(q, self.cfg)
        ke = v.square().mean((1, 2), keepdim=True).clamp_min(1e-12)
        u = v/ke.sqrt()
        dv = gather(u, idx)-u[:, :, None]
        pooled = (self.edge(invariants(dr, r, dv))*w).sum(2)
        h = self.node(torch.cat((pooled, u.square().mean(-1, keepdim=True)), -1))
        high = h.topk(math.ceil(.05*n), dim=1).values.mean(1)
        features = torch.cat((h.mean(1), h.std(1, unbiased=False), h.amax(1), high,
                              ke.log().reshape(-1, 1), L.reshape(b*self.snapshots, -1)[:, :1].log()), -1)
        series = features.reshape(b, self.snapshots, -1)
        x = torch.cat((series, series.diff(dim=1)), 1).flatten(1)
        return self.out(x).squeeze(-1).sigmoid()


class ContinuationCritic(_Readout):
    def __init__(self, cfg=CleanConfig(), snapshots=4):
        super().__init__(cfg, snapshots)


class ContinuationValuePredictor(_Readout):
    def __init__(self, cfg=CleanConfig()):
        super().__init__(cfg, 1)


def critic_loss(critic, tau_a, tau_b, reg=.1):
    # Score both classes with the same spectral normalization buffers.
    pair = Path(*(torch.cat((a.detach(), b.detach())) for a, b in zip(tau_a, tau_b)))
    a, b = critic(pair).split((len(tau_a.q), len(tau_b.q)))
    loss = b.mean()-a.mean()+.5*reg*(a.square().mean()+b.square().mean())
    return loss, float((a.mean()-b.mean()).detach().abs())


def value_loss(value, critic, state_a, state_b, tau_a, tau_b):
    with torch.no_grad():
        ta, tb = critic(tau_a), critic(tau_b)
    return .5*(F.mse_loss(value(state_a.detach()), ta)+F.mse_loss(value(state_b.detach()), tb))


def wm_continuation_loss(model, value, state, target_V_A, protocol=None, b_steps=4,
                         z_law=None, noise=None):
    if b_steps < 1:
        raise ValueError("Expected a positive handoff horizon")
    for end in model.rollout(state, b_steps, protocol, z_law, checkpointed=True, noise=noise):
        pass
    flags = [p.requires_grad for p in value.parameters()]
    training = value.training
    try:
        value.eval().requires_grad_(False)
        return F.mse_loss(value(end), target_V_A.detach())
    finally:
        value.train(training)
        for p, flag in zip(value.parameters(), flags):
            p.requires_grad_(flag)
