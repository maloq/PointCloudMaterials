"""Equivariant channels, radial filters and basis constants for LagWM."""
import math

import numpy as np
import torch
from torch import nn

from . import HORIZON
from .neighbors import CUTOFF

SCALAR, VECTOR = 40, 8


def mix(layer, vectors):
    """The same channel mixing on each Cartesian component. Never a Cartesian bias."""
    return layer(vectors.transpose(-1, -2)).transpose(-1, -2).float()


def gram(vectors):
    return (vectors @ vectors.transpose(-1, -2)).float().flatten(-2)


def split(h):
    return h[..., :SCALAR], h[..., SCALAR:].unflatten(-1, (VECTOR, 3))


def pack(scalars, vectors):
    return torch.cat((scalars, vectors.flatten(-2)), -1)


def norm2(x):
    return x.square().sum(-1, keepdim=True)


def mlp(n, width, out):
    return nn.Sequential(nn.Linear(n, width), nn.SiLU(), nn.Linear(width, out))


class RadialFiltersN(nn.Module):
    def __init__(self, in_features, bands=12, width=32):
        super().__init__()
        self.centers = nn.Parameter(torch.linspace(0, CUTOFF, bands))
        self.precision = nn.Parameter(torch.full((bands,), math.log((bands - 1) / CUTOFF)))
        self.read = mlp(bands + in_features, width, 8)

    def forward(self, features):
        delta = (features[..., :1] - self.centers) * self.precision.exp()
        return self.read(torch.cat((features, (-delta.square()).exp()), -1))


def scales(steps):
    """Nested equal-sized intervals with no discarded, padded or oversampled tail."""
    if steps < 1:
        raise ValueError("Positive horizon required")
    result = [1]
    factor = 2
    while steps > 1:
        if steps % factor:
            factor += 1
        else:
            result.append(result[-1] * factor)
            steps //= factor
    return tuple(result)


SCALES = tuple(sorted(set(scales(HORIZON)) | {2**i for i in range(HORIZON.bit_length())}))


def _monomials(degree):
    for a in range(degree + 1):
        for b in range(degree - a + 1):
            c = degree - a - b
            yield a, b, c, math.sqrt(math.comb(degree, a) * math.comb(degree - a, b))


def _weights(w):
    wn = w.squeeze(-1)
    return wn / (wn.sum(-1, keepdim=True) + 1e-6)


def _norm(y):
    return (norm2(y) + 1e-8).sqrt()


def _double_fact(n):
    return math.prod(range(n, 0, -2))


def _isotropic(a, b, c, coeff):
    if a % 2 or b % 2 or c % 2:
        return 0.0
    return coeff * math.prod(_double_fact(k - 1) for k in (a, b, c)) / _double_fact(a + b + c + 1)


def harmonic_norms():
    norms = np.zeros((7, 7))
    for ell in range(7):
        for m in range(ell + 1):
            norms[ell, m] = math.sqrt(
                (2 * ell + 1) * math.factorial(ell - m) / (4 * math.pi * math.factorial(ell + m))
            )
    return norms


SH_NORMS = harmonic_norms()
