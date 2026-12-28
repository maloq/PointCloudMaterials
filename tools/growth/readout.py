"""Source-only structural readout for small clusters, growth and five-frame survival."""

import torch
from torch import nn
from torch.nn import functional as F

from tools.growth.reference import N


def descriptors(x, geo, *, return_q6=False):
    """Rotation invariants of the two l=4,6 fields, with a causal five-frame window.

    x includes four context fields. There is no temperature, phase label, elapsed
    time, velocity, system identifier or measured cluster input.
    """
    if x.size(-1) >= 44:
        off = x.size(-1) - 44
        x = x[..., 19 + off:41 + off]
    assert x.ndim == 5 and x.shape[1] >= 5 and x.shape[-2:] == (2, 22)
    angular = x.split((9, 13), -1)
    norms = [q.norm(dim=-1) for q in angular]
    unit = [q / n.clamp_min(1e-6).unsqueeze(-1) for q, n in zip(angular, norms)]
    current_pair = torch.cat([u[:, 4:] for u in unit], -1)
    rings = geo.inner_neighbors(current_pair.flatten(-2)).unflatten(-1, (2, 22))
    parts = []
    for n, u, ring in zip(norms, unit, rings.split((9, 13), -1)):
        mean = u.unfold(1, 5, 1).mean(-1)
        current = u[:, 4:]
        parts.extend([
            n[:, 4:],
            (current * ring).sum(-1),
            ring.norm(dim=-1),
            (current[..., 0, :] * current[..., 1, :]).sum(-1, keepdim=True),
            mean.norm(dim=-1),
            (current * mean).sum(-1),
        ])
    features = torch.cat(parts, dim=-1)
    return (features, unit[1][:, 4:, :, 0].contiguous()) if return_q6 else features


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
