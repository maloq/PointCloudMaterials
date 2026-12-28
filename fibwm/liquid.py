"""Rotation-invariant history features and physical moment constraints."""

import torch
from torch.nn import functional as F

from .codes import ANGULAR, DIMS
from .fields import SIGMA

LAGS = (1, 4, 8, 15)


def history_features(x, *, cage):
    """All scalar and irrep blocks at both scales, using observed endpoints only."""
    if x.size(1) < 2:
        raise ValueError("History descriptors require at least two fields")
    x = x[:, -16:]
    features = []
    obs_scalars = x.size(-1) - ANGULAR
    for block in x.split((1,) * obs_scalars + DIMS, -1):
        if cage:
            grid = block[:, -1].unflatten(1, (round(x.size(2) ** (1 / 3)),) * 3)
            near = sum(grid.roll(d, axis) for axis in (1, 2, 3) for d in (-1, 1)) / 6
            features.extend(((grid * near).mean((1, 2, 3, 5)),
                             (grid - near).square().mean((1, 2, 3, 5)).log1p(),
                             block.var(1, unbiased=False).mean((1, 3)).log1p()))
        else:
            for k in LAGS:
                if k >= x.size(1):
                    features.append(x.new_zeros(len(x), 2 * x.size(-2)))
                    continue
                a, b = block[:, :-k], block[:, k:]
                features.extend(((a * b).mean((1, 2, 4)),
                                 (a - b).square().mean((1, 2, 4)).log1p()))
    return torch.cat(features, -1)


def density_kernel(geo):
    """Fixed across the full rollout and all decoder recomputations."""
    p = geo.pitch.float()
    # Approximate the broader observation on the grid. The compact radial
    # (1-r^2)^2 kernel contributes pitch^2/9 variance per Cartesian axis.
    g = geo.side
    a = torch.arange(g, device=p.device)
    a = torch.minimum(a, g - a).float().square()
    d2 = a[:, None, None] + a[None, :, None] + a[None, None, :]
    var = (SIGMA**2 / p.square() - 1 / 9).clamp_min(1e-4)
    w = torch.exp(-.5 * d2 / var[:, None, None, None])
    w = w / w.sum((1, 2, 3), keepdim=True)
    return torch.fft.rfftn(w, dim=(1, 2, 3)).real[..., None]


def density_pair(rho, geo, atoms=None):
    """Match both density integrals to N, or to the predicted compact integral."""
    if atoms is None:
        atoms = geo.atoms
    compact = rho[..., 0, :].float()
    target = compact.sum(-2, keepdim=True)
    if atoms is not None:
        volume = geo.pitch.float().view(-1, *([1] * (rho.ndim - 2))).pow(3)
        if torch.is_tensor(atoms):
            atoms = atoms.reshape_as(volume)
        count = atoms / volume
        # A zero count marks an unknown total, also in mixed batches.
        known = count > 0
        target = torch.where(known, count, target)
        positive = compact + 1e-7
        compact = torch.where(known, positive * (target / positive.sum(-2, keepdim=True)), compact)
    kernel = geo.density_kernel if geo.density_kernel is not None else density_kernel(geo)
    wide = geo.apply(compact, kernel).clamp_min(0)
    wide = wide * (target / wide.sum(-2, keepdim=True).clamp_min(1e-30))
    return torch.stack((compact, wide), -2)


def physical_moments(x, geo=None, atoms=None):
    """Constrain the first four moments, leaving chemistry and angular fields intact."""
    coord, rho, msd, var = x[..., :4].split(1, -1)
    first2 = x[..., -3:].square().sum(-1, keepdim=True) / 9
    floor = first2.log1p()
    log_msd = floor + F.softplus(msd - floor, beta=2000)
    rho = F.softplus(rho, beta=20)
    if geo is not None:
        rho = density_pair(rho, geo, atoms)
    return torch.cat((F.softplus(coord + 3, beta=20) - 3, rho,
                      log_msd, F.softplus(var, beta=200), x[..., 4:]), -1)
