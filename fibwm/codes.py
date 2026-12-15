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


_PAIRS = {}


def gram_indices(n, device):
    """Reuse the same indices in training, inference and captured graphs."""
    key = (n, device)
    if key not in _PAIRS:
        # A first inference call must not cache inference tensors for backward.
        with torch.inference_mode(False):
            _PAIRS[key] = torch.triu_indices(n, n, device=device).unbind(0)
    return _PAIRS[key]


class Rate(NamedTuple):
    scalar: torch.Tensor
    angular: torch.Tensor

    @property
    def total(self):
        return self.scalar + self.angular


class _Projection(nn.Sequential):
    """Keep the MLP under autocast and return its controls in working precision."""

    def forward(self, x):
        out = super().forward(x)
        return out.float() if out.dtype in (torch.float16, torch.bfloat16) else out


def network(inputs, width, outputs):
    return _Projection(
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
        with torch.amp.autocast(e.device.type, enabled=False):
            return e.square() @ self.mean

    def invariants(self, terms):
        return self._gram(torch.stack(terms, -2))

    def _gram(self, terms):
        """Upper triangle of the per-degree Gram matrices, pair then degree."""
        n = terms.size(-2)
        i, j = gram_indices(n, terms.device)
        with torch.amp.autocast(terms.device.type, enabled=False):
            # Contract all pairs with the six degree masks in a single GEMM.
            terms = terms.to(self.mean.dtype)
            products = terms.index_select(-2, i) * terms.index_select(-2, j)
            return (products @ self.mean).flatten(-2)

    def expand(self, w):
        with torch.amp.autocast(w.device.type, enabled=False):
            return w.to(self.blocks.dtype) @ self.blocks.T


def gaussian(mu, log_std, sample, *, n_scalar=None, color=None, prior=None):
    """KL in bits in white coordinates, summed over components.

    For a colored code both q and its reference p are pushed through the
    same invertible transform F. The Jacobians cancel. 'sample=False' is a
    diagnostic, not a rate-constrained simulation.
    """
    mu, log_std = mu.float(), log_std.float()
    std = log_std.exp()
    center, log_scale = (0.0, 0.0) if prior is None else prior
    if prior is not None:
        center, log_scale = center.float(), log_scale.float()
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
    return draw, Rate(kl[..., :n_scalar].sum(-1), kl[..., n_scalar:].sum(-1))
