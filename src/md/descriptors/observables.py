"""Differentiable physical observables: SmoothDensity, Velocity, Smooth (91) & Regional (87)."""
import time

import numpy as np
import torch
from torch import nn

from .structure import patch_descriptors


def cutoff(r):
    u = ((r - 0.8) / 0.2).clamp(0.0, 1.0)
    return 1.0 - u.pow(3) * (10.0 - u * (15.0 - 6.0 * u))


class SmoothDensity(nn.Module):
    """Smooth radial-spherical density moments and rotationally invariant power spectrum."""

    def __init__(self, radial_channels=4, max_ell=6, radial_width=0.12, density_scale=12.0):
        super().__init__()
        torch.serialization.add_safe_globals([slice])
        from e3nn import o3
        self.radial_channels = int(radial_channels)
        self.max_ell = int(max_ell)
        self.radial_width = float(radial_width)
        self.density_scale = float(density_scale)
        self.register_buffer('radial_centers', torch.linspace(0.15, 0.95, self.radial_channels))
        self.harmonics = o3.SphericalHarmonics(list(range(self.max_ell + 1)), normalize=True, normalization='component')
        a, b = torch.triu_indices(self.radial_channels, self.radial_channels)
        self.register_buffer('pair_a', a)
        self.register_buffer('pair_b', b)
        self.power_dim = self.radial_channels + (self.max_ell + 1) * len(a)

    def forward(self, offsets):
        r = offsets.norm(dim=-1)
        radial = torch.exp(-0.5 * ((r[..., None] - self.radial_centers) / self.radial_width).square())
        radial = radial * cutoff(r)[..., None] / self.density_scale
        return radial.transpose(-1, -2) @ self.harmonics(offsets)

    def power(self, moments):
        result = [moments[..., 0]]
        for ell in range(self.max_ell + 1):
            block = moments[..., ell * ell:(ell + 1) ** 2]
            gram = block @ block.transpose(-1, -2) / (2 * ell + 1)
            result.append(gram[..., self.pair_a, self.pair_b])
        return torch.cat(result, dim=-1)


class VelocityMeasurements(nn.Module):
    """Shell kinematic moments, smooth bond-order-power rates (via JVP), and affine flow."""

    def __init__(self, cutoff_A=5.5, shell_centers_A=(2.5, 3.5, 4.5), shell_width_A=0.45, affine_ridge_A2=1e-4):
        super().__init__()
        self.cutoff_A = float(cutoff_A)
        self.shell_width_A = float(shell_width_A)
        self.affine_ridge_A2 = float(affine_ridge_A2)
        self.register_buffer('shell_centers', torch.tensor(shell_centers_A, dtype=torch.float32))
        self.register_buffer('identity', torch.eye(3))

    @property
    def columns(self):
        return (
            [f'shell{k}/{name}' for k in range(len(self.shell_centers))
             for name in ('radial_mean', 'radial_second', 'tangential_second')]
            + [f'bond_power_rate/l{ell}' for ell in (2, 4, 6, 8)]
            + ['flow/dilation', 'flow/shear_squared', 'flow/rotation_squared', 'flow/residual_second']
        )

    def weights(self, q):
        radius = q.norm(dim=-1)
        taper = cutoff(radius / self.cutoff_A)
        shells = torch.exp(-0.5 * ((radius[..., None] - self.shell_centers) / self.shell_width_A).square()) * taper[..., None]
        return radius, taper, shells

    def bond_power(self, q):
        weight = self.weights(q)[2][..., 0]
        direction = q / q.norm(dim=-1, keepdim=True)
        cosine = direction @ direction.transpose(-1, -2)
        weight = weight / (weight.sum(1, keepdim=True) + 1e-12)
        pairs = weight[:, :, None] * weight[:, None, :]
        prev, curr = torch.ones_like(cosine), cosine
        powers = []
        for ell in range(2, 9):
            prev, curr = curr, ((2 * ell - 1) * cosine * curr - (ell - 1) * prev) / ell
            if ell % 2 == 0:
                powers.append((pairs * curr).sum((-2, -1)))
        return torch.stack(powers, -1)

    def kinematic(self, q, v):
        radius, taper, shells = self.weights(q)
        radial = (q * v).sum(-1) / radius
        tangential = v - radial[..., None] * q / radius[..., None]
        moments = torch.stack((radial, radial.square(), tangential.square().sum(-1)), -1)
        shell_moments = (shells.transpose(-1, -2) @ moments) / (shells.sum(1)[..., None] + 1e-12)

        w = taper / (taper.sum(1, keepdim=True) + 1e-12)
        wq = q * w[..., None]
        cov = q.transpose(-1, -2) @ wq
        cross = wq.transpose(-1, -2) @ v
        t_a, _ = torch.linalg.solve_ex(cov + self.affine_ridge_A2 * self.identity, cross)
        a_mat = t_a.transpose(-1, -2)
        dil = a_mat.diagonal(dim1=-2, dim2=-1).sum(-1)
        sym = 0.5 * (a_mat + t_a) - dil[:, None, None] * self.identity / 3.0
        asym = 0.5 * (a_mat - t_a)
        res = v - q @ t_a
        flow = torch.stack((
            dil, sym.square().sum((-2, -1)), asym.square().sum((-2, -1)),
            (w * res.square().sum(-1)).sum(-1),
        ), -1)
        return shell_moments.flatten(1), flow

    def forward(self, state):
        q = state[:, 1:, :3] - state[:, :1, :3]
        v = state[:, 1:, 3:] - state[:, :1, 3:]
        _, rates = torch.func.jvp(self.bond_power, (q,), (v,))
        shells, flow = self.kinematic(q, v)
        return torch.cat((shells, rates, flow), -1)


class SmoothMeasurements(nn.Module):
    """Differentiable 74-dim density power spectrum + 17-dim velocity observables (91 total)."""

    def __init__(self, cutoff_A=5.5, radial_channels=4, max_ell=6, radial_width=0.12, density_scale=12.0):
        super().__init__()
        self.cutoff_A = float(cutoff_A)
        self.radial_channels = int(radial_channels)
        self.max_ell = int(max_ell)
        self.radial_width = float(radial_width)
        self.density_scale = float(density_scale)
        self.velocity = VelocityMeasurements(cutoff_A=cutoff_A)
        self.register_buffer('centers', torch.linspace(0.15, 0.95, self.radial_channels))
        a, b = torch.triu_indices(self.radial_channels, self.radial_channels)
        self.register_buffer('pair_a', a)
        self.register_buffer('pair_b', b)

    @property
    def columns(self):
        return (
            [f'density/radial{a}' for a in range(self.radial_channels)]
            + [f'density/l{ell}_{a}_{b}' for ell in range(self.max_ell + 1)
               for a in range(self.radial_channels) for b in range(a, self.radial_channels)]
            + ['velocity/' + n for n in self.velocity.columns]
        )

    def density(self, state):
        q = state[:, 1:, :3] - state[:, :1, :3]
        r = q.norm(dim=-1)
        unit = q / r[..., None]
        cosine = unit @ unit.transpose(-1, -2)
        radial = torch.exp(-0.5 * ((r[..., None] / self.cutoff_A - self.centers) / self.radial_width).square())
        radial = radial * cutoff(r / self.cutoff_A)[..., None] / self.density_scale
        prev, curr = torch.ones_like(cosine), cosine
        polys = [prev, curr]
        for ell in range(2, self.max_ell + 1):
            prev, curr = curr, ((2 * ell - 1) * cosine * curr - (ell - 1) * prev) / ell
            polys.append(curr)
        powers = [radial.sum(1)]
        for poly in polys:
            gram = radial.transpose(-1, -2) @ (poly @ radial)
            powers.append(gram[:, self.pair_a, self.pair_b])
        return torch.cat(powers, -1)

    def forward(self, state):
        return torch.cat((self.density(state), self.velocity(state)), -1)


class RegionalMeasurements(nn.Module):
    """Complete-ball rotationally invariant density + kinematic velocity features (87-dim default)."""

    def __init__(self, radius_A, *, radial_channels=4, max_ell=6,
                 shell_fractions=(0.35, 0.6, 0.85), shell_width_fraction=0.1):
        super().__init__()
        self.radius_A = float(radius_A)
        self.radial_channels = int(radial_channels)
        self.max_ell = int(max_ell)
        self.density = SmoothDensity(radial_channels=self.radial_channels, max_ell=self.max_ell)
        self.velocity = VelocityMeasurements(
            cutoff_A=self.radius_A,
            shell_centers_A=tuple(self.radius_A * f for f in shell_fractions),
            shell_width_A=self.radius_A * shell_width_fraction,
        )
        self.register_buffer('padding_position', torch.tensor([2.0 * self.radius_A, 0.0, 0.0]))

    @property
    def columns(self):
        return (
            [f'density/radial{a}' for a in range(self.radial_channels)]
            + [f'density/l{ell}_{a}_{b}' for ell in range(self.max_ell + 1)
               for a in range(self.radial_channels) for b in range(a, self.radial_channels)]
            + ['velocity/' + name for name in self.velocity.columns[:9]]
            + ['velocity/' + name for name in self.velocity.columns[-4:]]
        )

    def forward(self, q, v, valid):
        q = torch.where(valid[..., None], q, self.padding_position.to(q))
        v = torch.where(valid[..., None], v, torch.zeros_like(v))
        density = self.density.power(self.density(q / self.radius_A))
        shells, flow = self.velocity.kinematic(q, v)
        return torch.cat((density, shells, flow), -1)


def structural_measurements(q, selected_columns, length_factor=1.0, *, alpha_backend='auto', threads=1):
    """Compute BO40 + TDA structural measurements on scaled center-relative clouds."""
    x = np.asarray(q, np.float64) * float(length_factor)
    x = x - x[:, :1]
    values, _ = patch_descriptors(x, selected_columns=selected_columns, alpha_backend=alpha_backend, threads=threads)
    return values


def _pack_ball(positions, velocities, radius, device):
    masks = [np.linalg.norm(q, axis=1) < radius for q in positions]
    counts = np.array([int(m.sum()) for m in masks], dtype=np.int32)
    max_n = max(int(counts.max()), 1)
    q = np.zeros((len(positions), max_n, 3), dtype=np.float32)
    v = np.zeros_like(q)
    valid = np.zeros(q.shape[:2], dtype=bool)
    for i, (p, s, m, n) in enumerate(zip(positions, velocities, masks, counts)):
        if n:
            q[i, :n] = p[m]
            v[i, :n] = s[m]
            valid[i, :n] = True
    return tuple(torch.from_numpy(x).to(device) for x in (q, v, valid)), counts


@torch.inference_mode()
def measure_frame(frame, centers, modules, batch_size=64, *, by_id=True):
    """Evaluate a list of RegionalMeasurements modules on one Frame."""
    device = next(modules[0].buffers()).device
    max_r = max(m.radius_A for m in modules)
    t0 = time.perf_counter()
    pos, vel, _ = frame.ball(centers, max_r, by_id=by_id, exclude_center=True)
    t1 = time.perf_counter()
    feat_dim = len(modules[0].columns)
    output = torch.empty((len(centers), len(modules), feat_dim), dtype=torch.float32)
    counts = np.empty((len(centers), len(modules)), dtype=np.int32)
    for first in range(0, len(centers), batch_size):
        last = min(first + batch_size, len(centers))
        for r, mod in enumerate(modules):
            inputs, n = _pack_ball(pos[first:last], vel[first:last], mod.radius_A, device)
            output[first:last, r] = mod(*inputs).cpu()
            counts[first:last, r] = n
    t2 = time.perf_counter()
    return output, counts, dict(read_s=0.0, index_s=t1 - t0, features_s=t2 - t1)
