"""Source-only structural readout for small clusters, growth and five-frame survival."""

import torch
from torch import nn
from torch.nn import functional as F

from tools.growth.reference import N


def descriptors(x, geo):
    """Rotation invariants of the two l=4,6 fields, with a causal five-frame window.

    x includes four context fields. There is no temperature, phase label, elapsed
    time, velocity, system identifier or measured cluster input.
    """
    assert x.ndim == 5 and x.shape[1] >= 5 and x.shape[-2:] == (2, 44)
    parts = []
    for q in (x[..., 19:28], x[..., 28:41]):
        norms = q.norm(dim=-1)
        u = F.normalize(q, dim=-1, eps=1e-6)
        ring = geo.inner_neighbors(u[:, 4:].flatten(-2)).unflatten(-1, q.shape[-2:])
        mean = u.unfold(1, 5, 1).mean(-1)
        current = u[:, 4:]
        parts.extend([
            norms[:, 4:],
            (current * ring).sum(-1),
            ring.norm(dim=-1),
            (current[..., 0, :] * current[..., 1, :]).sum(-1, keepdim=True),
            mean.norm(dim=-1),
            (current * mean).sum(-1),
        ])
    return torch.cat(parts, dim=-1)


class GrowthMeter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(22))
        self.register_buffer("scale", torch.ones(22))
        self.local = nn.Sequential(nn.Linear(22, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU())
        self.counts = nn.Sequential(nn.Linear(72, 48), nn.SiLU(), nn.Linear(48, 7))

    def forward(self, x):
        h = self.local(((x - self.center) / self.scale).clamp(-8, 8))
        moments = torch.cat((h.mean(-2), h.amax(-2), h.square().mean(-2)), -1)
        y = self.counts(moments)
        _, tiny, small, large = (N * y[..., :4].softmax(-1)).unbind(-1)
        total = small + large
        biggest, surviving, shared = y[..., 4:].sigmoid().unbind(-1)
        biggest, surviving = total * biggest, total * surviving
        shared = torch.minimum(biggest, surviving) * shared
        return torch.stack((total, tiny, small, large, biggest, surviving, shared), -1)


def score(y, target):
    return F.smooth_l1_loss(y.log1p(), target.log1p(), beta=0.4, reduction="none").mean(-1)
