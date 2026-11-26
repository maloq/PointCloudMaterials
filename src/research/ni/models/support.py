"""Necessary scalar and joint coordinate supports for Ni measurements."""
import torch
from torch import nn
from torch.nn import functional as F

from ..data.normalization import inverse, transform


def bounds(columns, *, version='v2'):
    """Per-column necessary scalar bounds; no empirical extrema are used."""
    lower = torch.full((len(columns),), -torch.inf)
    upper = torch.full((len(columns),), torch.inf)
    for index, name in enumerate(columns):
        if name.startswith('bond_order/'):
            suffix = name.split('/', 1)[1].split('_', 1)[1]
            if suffix in ('q', 'qbar', 'neighbor_q_mean', 'coherence_std'):
                lower[index], upper[index] = 0.0, 1.0
            elif suffix == 'neighbor_q_std':
                lower[index], upper[index] = 0.0, (1.0 if version == 'v1' else 0.5)
            elif suffix in ('coherence_mean', 'coherence_q10', 'coherence_q50', 'coherence_q90'):
                lower[index], upper[index] = -1.0, 1.0
        elif name.startswith('tda/'):
            if version != 'v1':
                lower[index] = 0.0
        elif name.startswith('density/radial'):
            lower[index] = 0.0
        elif name.startswith('density/l'):
            ell, left, right = name.split('_')
            if left == right or (version != 'v1' and ell == 'density/l0'):
                lower[index] = 0.0
        elif name.startswith('velocity/') and name.endswith(('second', 'squared')):
            lower[index] = 0.0
    return lower, upper


class MeasurementSupport(nn.Module):
    """Bijective map between standardized measurements and unconstrained support coordinates."""

    def __init__(self, bank, *, epsilon=1e-6, tolerance=1e-5, scale_floor=1e-4, bounds_version='v2'):
        super().__init__()
        self.columns = list(bank['columns'])
        self.epsilon = float(epsilon)
        self.tolerance = float(tolerance)
        self.scale_floor = float(scale_floor)
        lower, upper = bounds(self.columns, version=bounds_version)
        self.register_buffer('lower', lower)
        self.register_buffer('upper', upper)
        self.register_buffer('bounded', torch.where(torch.isfinite(upper))[0])
        self.register_buffer('positive', torch.where(torch.isfinite(lower) & ~torch.isfinite(upper))[0])
        for key in ('raw_mean', 'raw_scale', 'mean', 'scale'):
            self.register_buffer('old_' + key, bank[key].detach().float().clone())
        self.register_buffer('coordinate_mean', torch.zeros(len(self.columns)))
        self.register_buffer('coordinate_scale', torch.ones(len(self.columns)))
        self.register_buffer('fitted', torch.tensor(False))

    def _bank(self):
        return {key: getattr(self, 'old_' + key) for key in ('raw_mean', 'raw_scale', 'mean', 'scale')}

    def _raw(self, x):
        return inverse(x.double(), self._bank())

    def _coordinates(self, raw):
        values = raw / self.old_raw_scale.to(raw)
        b = self.bounded
        fraction = (raw[..., b] - self.lower[b]) / (self.upper[b] - self.lower[b])
        fraction = fraction.clamp(self.epsilon, 1.0 - self.epsilon)
        values[..., b] = fraction.log() - torch.log1p(-fraction)
        pos = values[..., self.positive].clamp_min(self.epsilon)
        values[..., self.positive] = pos + torch.log(-torch.expm1(-pos))
        return values

    def _coordinates_to_raw(self, values):
        raw = values * self.old_raw_scale.to(values)
        b = self.bounded
        raw[..., b] = self.lower[b] + (self.upper[b] - self.lower[b]) * torch.sigmoid(values[..., b])
        raw[..., self.positive] = F.softplus(values[..., self.positive]) * self.old_raw_scale[self.positive]
        return raw

    @torch.no_grad()
    def fit(self, train_x, *, chunk_size=8192):
        values = train_x.reshape(-1, len(self.columns))
        device = self.coordinate_mean.device
        total = torch.zeros(len(self.columns), dtype=torch.float64, device=device)
        square = torch.zeros_like(total)
        for chunk in values.split(chunk_size):
            coord = self._coordinates(self._raw(chunk.to(device)))
            total += coord.sum(0)
            square += coord.square().sum(0)
        mean = total / len(values)
        var = (square / len(values) - mean.square()).clamp_min(0.0)
        self.coordinate_mean.copy_(mean)
        self.coordinate_scale.copy_(var.sqrt().clamp_min(self.scale_floor))
        self.fitted.fill_(True)
        return self

    def encode(self, x):
        coords = self._coordinates(self._raw(x))
        return ((coords - self.coordinate_mean) / self.coordinate_scale).to(x.dtype)

    def to_raw(self, coordinates):
        values = coordinates.double() * self.coordinate_scale + self.coordinate_mean
        return self._coordinates_to_raw(values)

    def decode(self, coordinates):
        return transform(self.to_raw(coordinates), self._bank()).to(coordinates.dtype)


@torch.no_grad()
def validity_metrics(
    raw,
    columns,
    raw_scale,
    *,
    tolerance=1e-5,
    bounds_version='v2',
    radial_channels=4,
    max_ell=6,
    shells=3,
    eigval_chunk_size=1024,
):
    """Scalar and joint producer identities, preserving every supplied state."""
    raw = raw.double()
    lower, upper = (v.to(raw) for v in bounds(columns, version=bounds_version))
    unit = raw_scale.to(raw).clamp_min(1.0)
    finite = torch.isfinite(raw)
    excess = torch.maximum((lower - raw).clamp_min(0.0), (raw - upper).clamp_min(0.0)) / unit
    excess = torch.where(finite, excess, torch.full_like(excess, torch.inf))
    result = dict(scalar_violation=(~finite) | (excess > tolerance), scalar_excess=excess)

    lookup = {name: i for i, name in enumerate(columns)}
    n_ell = max_ell + 1
    indices = torch.tensor(
        [[lookup[f'density/l{ell}_{a}_{b}'] for a in range(radial_channels) for b in range(a, radial_channels)]
         for ell in range(n_ell)],
        device=raw.device,
    )
    powers = raw[..., indices]
    gram = torch.zeros((*raw.shape[:-1], n_ell, radial_channels, radial_channels),
                       dtype=raw.dtype, device=raw.device)
    a, b = torch.triu_indices(radial_channels, radial_channels, device=raw.device)
    gram[..., a, b] = powers
    gram[..., b, a] = powers
    gram_finite = torch.isfinite(gram).all((-2, -1))
    comp_gram = torch.where(gram_finite[..., None, None], gram, 0.0)
    matrices = comp_gram.reshape(-1, radial_channels, radial_channels)
    minimum = torch.cat([
        torch.linalg.eigvalsh(chunk)[:, 0] for chunk in matrices.split(eigval_chunk_size)
    ]).reshape(gram_finite.shape)
    gram_unit = comp_gram.abs().amax((-2, -1)).clamp_min(1.0)
    psd_excess = (-minimum / gram_unit).clamp_min(0.0)
    psd_excess = torch.where(gram_finite, psd_excess, torch.full_like(psd_excess, torch.inf))
    result.update(
        density_min_eigenvalue=torch.where(gram_finite, minimum, torch.full_like(minimum, torch.nan)),
        density_psd_violation=(~gram_finite) | (psd_excess > tolerance),
        density_psd_excess=psd_excess,
    )

    radial = raw[..., [lookup[f'density/radial{i}'] for i in range(radial_channels)]]
    outer = radial[..., :, None] * radial[..., None, :]
    l0_finite = torch.isfinite(outer).all((-2, -1)) & gram_finite[..., 0]
    l0_error = (gram[..., 0, :, :] - outer).abs().amax((-2, -1)) / outer.abs().amax((-2, -1)).clamp_min(1.0)
    l0_error = torch.where(l0_finite, l0_error, torch.full_like(l0_error, torch.inf))
    result.update(
        density_l0_identity_error=l0_error,
        density_l0_identity_violation=(~l0_finite) | (l0_error > tolerance),
    )

    mean = raw[..., [lookup[f'velocity/shell{i}/radial_mean'] for i in range(shells)]]
    second = raw[..., [lookup[f'velocity/shell{i}/radial_second'] for i in range(shells)]]
    moment_finite = torch.isfinite(mean) & torch.isfinite(second)
    margin = second - mean.square()
    moment_unit = torch.maximum(second.abs(), mean.square()).clamp_min(1.0)
    moment_excess = (-margin / moment_unit).clamp_min(0.0)
    moment_excess = torch.where(moment_finite, moment_excess, torch.full_like(moment_excess, torch.inf))
    result.update(
        velocity_moment_margin=margin,
        velocity_moment_violation=(~moment_finite) | (moment_excess > tolerance),
        velocity_moment_excess=moment_excess,
    )
    return result
