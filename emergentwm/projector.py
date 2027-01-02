"""Instantaneous collective variables from constrained reduced-rank regression."""
import math

import torch
from torch import nn


def nuisance_coordinates(d, thermal):
    """Five nuisance channels. The final four axes are always X,Y,Z,C."""
    face = sum(d.roll(i, axis) for axis in (-4, -3, -2) for i in (-1, 1)) / 6
    return torch.cat((d, d.square(), face, thermal, thermal.square()), -1)


def _moments(s, rho, thermal, lags):
    # Block over parents so lagged products never cross a trajectory boundary.
    block = max(1, 262144 // s[0, ..., 0].numel())
    batches = range(0, len(s), block)
    count = s[..., 0].numel()
    mean = sum(s[i:i+block].flatten(0, -2).sum(0, dtype=torch.double) for i in batches) / count
    gram, within, total = mean.new_zeros(28, 28), mean.new_zeros(23, 23), mean.new_zeros(28)
    lagged = mean.new_zeros(len(lags), 23, 23)
    for i in batches:
        rows = slice(i, i + block)
        x = s[rows].double() - mean
        z = nuisance_coordinates(rho[rows].double(), thermal[rows].double())
        design = torch.cat((x, z), -1).reshape(-1, 28)
        total += design.sum(0)
        gram += design.T @ design
        centered = (x - x.mean((2, 3, 4), keepdim=True)).reshape(-1, 23)
        within += centered.T @ centered
        for j, k in enumerate(lags):
            lagged[j] += x[:, :-k].reshape(-1, 23).T @ x[:, k:].reshape(-1, 23)
    gram = (gram - total.outer(total) / count) / (count - 1)
    scale = gram.diag()[:23].clamp_min(1e-24).sqrt()
    gram[:23] /= scale[:, None]
    gram[:, :23] /= scale
    # Zero-extended shifts contract in the same empirical norm as whitening.
    norm = scale.outer(scale) * (count - 1)
    return mean, scale, total[[23, 26]] / count, gram, within / norm, lagged / norm


def _free_basis(gram, within):
    cross = gram[:23, 23:]
    cross = cross / cross.norm(dim=0).clamp_min(1e-14)
    _, singular, vh = torch.linalg.svd(cross.T, full_matrices=True)
    basis = vh[int((singular > 1e-10).sum()):].T
    values, vectors = torch.linalg.eigh(basis.T @ gram[:23, :23] @ basis)
    keep = values > 1e-8
    white = basis @ (vectors[:, keep] / values[keep].sqrt())
    # Exclude combinations that encode only frame or trajectory identity.
    spatial, rot = torch.linalg.eigh(white.T @ within @ white)
    return white @ rot[:, spatial > 1e-3]


class CollectiveProjector(nn.Module):
    """Single-frame encoder and affine decoder fitted on [B,T,G,G,G,C]."""
    def __init__(self, rank=1):
        super().__init__()
        if rank not in (1, 2, 3):
            raise ValueError("Expected rank 1, 2 or 3")
        self.rank = rank
        self.register_buffer("mu_s", torch.zeros(23))
        self.register_buffer("sigma_s", torch.ones(23))
        self.register_buffer("A", torch.eye(23, rank))
        self.register_buffer("D", torch.zeros(rank + 3, 23))
        self.register_buffer("eigenvalues", torch.zeros(rank))
        self.register_buffer("tau_ps", torch.zeros(rank))

    @torch.no_grad()
    def fit(self, s, rho, thermal, dt_ps=0.8):
        if (s.ndim != 6 or not s.numel() or s.size(-1) != 23 or rho.shape != s[..., :1].shape
                or thermal.shape != rho.shape or dt_ps <= 0):
            raise ValueError("Expected aligned structural, density and thermal trajectories")
        lags = [round(t / dt_ps) for t in (0.8, 1.6, 3.2, 6.4)
                if math.isclose(round(t / dt_ps) * dt_ps, t) and 0 < round(t / dt_ps) < s.size(1)]
        if not lags:
            raise ValueError("No complete physical lag in training data")
        mean, scale, zmean, gram, within, lagged = _moments(s, rho, thermal, lags)
        white = _free_basis(gram, within)
        corr = lagged.mean(0)
        corr = (corr + corr.T) / 2
        lam, rotation = torch.linalg.eigh(white.T @ corr @ white)
        free = white @ rotation[:, lam > 0]
        if free.size(1) < self.rank:
            raise ValueError("Insufficient independent, spatially varying positive-lag modes")

        # For white coordinates the explained variance of a linear regression
        # is the squared cross-covariance. Jointly reward present and future fit.
        recon = free.T @ gram[:23, :23]
        pred = free.T @ lagged
        explained = recon @ recon.T + (pred @ pred.mT).mean(0)
        score = lam[lam > 0].diag() + explained / (2 * 23)
        chosen = free @ torch.linalg.eigh(score).eigenvectors[:, -self.rank:]
        eig, axes = torch.linalg.eigh(chosen.T @ corr @ chosen)
        if (eig.diff() <= max(1e-12, torch.finfo(s.dtype).eps)).any():
            raise ValueError("Degenerate autocorrelations do not identify a unique ordering")
        a = chosen @ axes
        bond_dir = a[17:].sum(0, keepdim=True)
        fallback = a.gather(0, a.abs().argmax(0, keepdim=True))
        a *= torch.where(bond_dir.abs() > 1e-12, bond_dir, fallback).sign()

        # Regress raw observations on [c, d, thermal, 1] with an intercept.
        design = gram.new_zeros(28, self.rank + 2)
        design[:23, :self.rank] = a
        design[23, -2] = design[26, -1] = 1
        cov = design.T @ gram
        coef = torch.linalg.pinv(cov @ design, hermitian=True) @ cov[:, :23] * scale
        bias = mean - zmean @ coef[-2:]
        self.mu_s, self.sigma_s, self.A = mean.to(s), scale.to(s), a.to(s)
        self.D = torch.cat((coef, bias[None])).to(s)
        self.eigenvalues = eig.to(s)
        self.tau_ps = (-lags[0] * dt_ps / eig.log()).to(s)
        return self

    def forward(self, s):
        return ((s - self.mu_s) / self.sigma_s) @ self.A

    def decode(self, c, rho, thermal):
        return torch.cat((c, rho, thermal), -1) @ self.D[:-1] + self.D[-1]

    def observables(self, c, rho, thermal):
        return torch.cat((self.decode(c, rho, thermal), rho, thermal), -1)
