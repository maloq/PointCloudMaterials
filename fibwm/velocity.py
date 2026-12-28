"""Instantaneous monatomic velocity moments, in the same real basis as the bond fields."""
import math

import torch
from torch import nn

FORMAT = "fibwm.velocity.rms.1"
WIDTH = 9
MODES = ("none", "vector", "variance", "tensor", "full", "shift")
COLLECTIVE_WIDTH = 6
COLLECTIVE_NAMES = ("v_coh", "v_pair", "v_long", "v_temp", "v_aniso", "v_kurt")


def _products(u):
    x, y, z = u.unbind(-1)
    return torch.stack((x, y, z, x*x, y*y, z*z, x*y, y*z, x*z), -1)


def collective_products(v, i, j, d):
    """Linear observables for both kernels. Bond indices span flattened frames."""
    if v.dtype in (torch.float16, torch.bfloat16):
        v = v.float()
    d = d.to(v.dtype)
    centered = v - v.mean(-2, keepdim=True)
    rms = (centered.square().sum(-1).mean(-1, keepdim=True) + 1e-12).sqrt()
    u = (centered / rms[..., None]).reshape(-1, 3)
    u2 = u.square().sum(-1, keepdim=True)
    direction = u / (u2 + 1e-12).sqrt()
    d2 = d.square().sum(-1)
    valid = d2 > 1e-16
    axis = d / d2.clamp_min(1e-16).sqrt()[:, None]
    a, b = direction[i], direction[j]
    longitudinal = (a * axis).sum(-1) * (b * axis).sum(-1)
    edges = torch.stack(((a * b).sum(-1), longitudinal, torch.ones_like(d2)), -1)
    edges = edges * valid[:, None]
    sums = u.new_zeros(len(u), 3)
    sums.index_add_(0, i, edges)
    sums.index_add_(0, j, edges)
    pair = sums[:, :2] / sums[:, 2:].clamp_min(1)
    return torch.cat((direction, pair, _products(u), u2, u2.square()), -1)


def collective_moments(averages):
    """Form O(3) scalars after averaging the sixteen linear observables."""
    if averages.dtype in (torch.float16, torch.bfloat16):
        averages = averages.float()
    direction, pair, mean, diag, cross, u2, u4 = averages.split((3, 2, 3, 3, 3, 1, 1), -1)
    diag = diag - mean.square()
    x, y, z = mean.unbind(-1)
    cross = cross - torch.stack((x*y, y*z, x*z), -1)
    temp = diag.sum(-1, keepdim=True).clamp_min(0)
    dev2 = ((diag - temp/3).square() + 2 * cross.square()).sum(-1, keepdim=True)
    aniso = ((dev2 + 1e-12).sqrt() - 1e-6).clamp_min(0)
    kurt = (u4 / u2.square().clamp_min(1e-6)).log1p()
    return torch.cat((direction.norm(dim=-1, keepdim=True), pair, temp, aniso, kurt), -1)


def products(v):
    """Framewise COM subtraction and RMS normalization before the two spatial averages."""
    v = v - v.mean(1, keepdim=True)
    power = v.square().sum(-1).mean(1)
    if not torch.isfinite(power).all() or (power <= 0).any():
        raise ValueError("Invalid instantaneous kinetic energy")
    return _products(v / power.sqrt()[:, None, None])


def moments(averages):
    """Return l=1 mean, trace of the local covariance, and traceless l=2 covariance."""
    x, y, z, xx, yy, zz, xy, yz, xz = averages.unbind(-1)
    xx, yy, zz = xx-x*x, yy-y*y, zz-z*z
    xy, yz, xz = xy-x*y, yz-y*z, xz-x*z
    trace = xx+yy+zz
    a = math.sqrt(3.)
    # sqrt(4*pi/5) * real Y_2m(v) * |v|^2, averaged around the local mean.
    return torch.stack((-y, z, -x, trace.clamp_min(0),
                        a*xy, -a*yz, .5*(3*zz-trace), -a*xz, .5*a*(xx-yy)), -1)


class VelocityLift(nn.Module):
    """Zero-initialized, equivariant input residual. No new recurrent state or decoder input."""
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES[1:]:
            raise ValueError("Unknown velocity experiment")
        active = ("vector", "variance", "tensor") if mode in ("full", "shift") else (mode,)
        self.mix = nn.ParameterDict({
            k: nn.Parameter(torch.zeros({"vector": 4, "variance": 8, "tensor": 2}[k], 2))
            for k in active
        })

    def forward(self, history, velocity):
        if velocity is None or velocity.shape != (*history.shape[:-1], WIDTH):
            raise ValueError("Need one pair of velocity fields per observed frame and site")
        s, a, b, q, d = history.split((4, 3, 5, 29, 3), -1)
        if "variance" in self.mix:
            ds = self.mix["variance"] @ velocity[..., 3:4]
            s = s + ds.unflatten(-2, (2, 4)).squeeze(-1)
        if "vector" in self.mix:
            da, dd = (self.mix["vector"] @ velocity[..., :3]).chunk(2, -2)
            a, d = a + da, d + dd
        if "tensor" in self.mix:
            b = b + self.mix["tensor"] @ velocity[..., 4:]
        return torch.cat((s, a, b, q, d), -1)
