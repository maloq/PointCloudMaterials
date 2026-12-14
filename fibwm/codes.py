"""Invariant controls and a common Gaussian code for all information channels."""

import math
from typing import NamedTuple
import torch
from torch import nn

# Five real bond multipoles, then the displacement in the real l=1 basis.
DEGREES = (1, 2, 3, 4, 6, 1)
DIMS = tuple(2 * l + 1 for l in DEGREES)
GROUPS = len(DIMS)
ANGULAR = sum(DIMS)


class Rate(NamedTuple):
    scalar: torch.Tensor
    angular: torch.Tensor
    memory: torch.Tensor

    @property
    def total(self):
        return self.scalar + self.angular + self.memory


class MotionRate(NamedTuple):
    scalar: torch.Tensor
    angular: torch.Tensor
    memory: torch.Tensor
    motion: torch.Tensor

    @property
    def total(self):
        return self.scalar + self.angular + self.memory + self.motion


def network(inputs, width, outputs):
    return nn.Sequential(
        nn.Linear(inputs, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, outputs),
    )


class Irreps(nn.Module):
    """Only scalars and blockwise inner products may control a multipole."""

    def __init__(self):
        super().__init__()
        groups = torch.eye(GROUPS).repeat_interleave(torch.tensor(DIMS), dim=0)
        self.register_buffer("blocks", groups, persistent=False)
        self.register_buffer("mean", groups / torch.tensor(DIMS), persistent=False)

    def power(self, e):
        return e.square() @ self.mean

    def invariants(self, terms):
        return torch.cat([(a * b) @ self.mean for i, a in enumerate(terms) for b in terms[i:]], -1)

    def expand(self, w):
        return w @ self.blocks.T

    def combine(self, coeff, terms):
        w = self.expand(coeff.unflatten(-1, (len(terms), GROUPS)))
        return sum(a * b for a, b in zip(w.unbind(-2), terms))


def gaussian(mu, log_std, sample, *, n_scalar=None, color=None, prior=None, motion_size=0):
    """KL in bits in white coordinates, summed over components.

    For a colored code both q and its reference p are pushed through the
    same invertible transform F. The Jacobians cancel. 'sample=False' is a
    diagnostic, not a rate-constrained simulation.
    """
    std = log_std.exp()
    center, log_scale = (0.0, 0.0) if prior is None else prior
    white = mu - center
    if color is not None:
        white = color.whiten(white)
    if prior is not None:
        white = white * torch.exp(-log_scale)
    log_ratio = log_std - log_scale
    kl = (white.square() + torch.expm1(2 * log_ratio) - 2 * log_ratio) * (0.5 / math.log(2.0))
    if sample:
        noise = std * torch.randn_like(mu)
        draw = mu + (noise if color is None else color.color_noise(noise))
    else:
        draw = mu
    if n_scalar is None:
        return draw, kl.sum(-1)
    s = kl[..., :n_scalar].sum(-1)
    a = kl[..., n_scalar : n_scalar + ANGULAR].sum(-1)
    if motion_size:
        m = kl[..., n_scalar + ANGULAR : -motion_size].sum(-1)
        return draw, MotionRate(s, a, m, kl[..., -motion_size:].sum(-1))
    m = kl[..., n_scalar + ANGULAR :].sum(-1)
    return draw, Rate(s, a, m)
