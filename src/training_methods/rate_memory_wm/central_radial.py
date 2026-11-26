"""Unknown radial interaction represented by piecewise-linear central coefficients."""

import numpy as np
import torch


def displacements(p, ix, box):
    b, n, k = ix.shape
    neighbors = p.gather(1, ix.long().reshape(b, -1, 1).expand(-1, -1, 3)).view(
        b, n, k, 3
    )
    dx = neighbors - p[:, :, None]
    return dx - box * torch.round(dx / box)


def hats(q, cutoff, nodes):
    x = (q * ((nodes - 1) / cutoff**2)).clamp(0, nodes - 1)
    left = x.long().clamp_max(nodes - 2)
    return left, x - left


def learned_kernel(coefficients, energy):
    """Force and exact integral of the fitted linear spline, with native atom clipping."""

    def kernel(p, ix, box, cutoff):
        dx = displacements(p, ix, box)
        q = dx.square().sum(-1)
        i, a = hats(q, cutoff, len(coefficients))
        inside = q < cutoff**2
        f0 = coefficients[i]
        change = coefficients[i + 1] - f0
        f = (f0 + a * change) * inside
        width = cutoff**2 / (len(coefficients) - 1)
        u = (energy[i] + 0.5 * width * a * (f0 + 0.5 * a * change)) * inside
        return (f[..., None] * dx).sum(2).clamp(-150, 150), 0.5 * u.sum(2)

    return kernel


def design(dx, cutoff, nodes):
    q = dx.square().sum(-1)
    i, a = hats(q, cutoff, nodes)
    dx = dx * (q < cutoff**2)[..., None]
    b, n, _, _ = dx.shape
    mat = dx.new_zeros((b, n, 3, nodes))
    ix = i[:, :, None].expand(-1, -1, 3, -1)
    for col, w in ((ix, 1 - a), (ix + 1, a)):
        mat.scatter_add_(-1, col, (dx * w[..., None]).transpose(-2, -1))
    return mat.view(-1, nodes)


def potential_energy(coef, width):
    # Integral from cutoff towards the origin, with U(cutoff) = 0.
    increments = 0.25 * width * (coef[:-1] + coef[1:])
    return np.r_[-np.cumsum(increments[::-1])[::-1], 0.0]
