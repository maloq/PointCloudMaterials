"""Single affine/asinh/affine measurement normalization and family weighting."""
import torch


def fit_asinh(raw, train_mask, *, raw_scale_floor=1e-4, transformed_scale_floor=1e-4,
              active_std_floor=1e-8):
    """Fit train-only affine/asinh/affine transform in float64; export float32 buffers."""
    values = raw[train_mask].flatten(0, 1).double()
    raw_mean = values.mean(0)
    raw_std = values.std(0)
    raw_scale = raw_std.clamp_min(raw_scale_floor)
    u = torch.asinh((values - raw_mean) / raw_scale)
    mean = u.mean(0)
    scale = u.std(0).clamp_min(transformed_scale_floor)
    return dict(
        raw_mean=raw_mean.float(),
        raw_scale=raw_scale.float(),
        mean=mean.float(),
        scale=scale.float(),
        active=raw_std > active_std_floor,
    )


def transform(raw, norm):
    mean, scale, raw_mean, raw_scale = [
        norm[k].to(raw) for k in ('mean', 'scale', 'raw_mean', 'raw_scale')
    ]
    return (torch.asinh((raw - raw_mean) / raw_scale) - mean) / scale


def inverse(x, norm):
    mean, scale, raw_mean, raw_scale = [
        norm[k].to(x) for k in ('mean', 'scale', 'raw_mean', 'raw_scale')
    ]
    return torch.sinh(x * scale + mean) * raw_scale + raw_mean


def group_weights(active, group_slices):
    total = sum(stop - start for _, start, stop in group_slices)
    weights = torch.zeros(total)
    n_groups = len(group_slices)
    for _, start, stop in group_slices:
        a = active[start:stop].float()
        weights[start:stop] = a / a.sum().clamp_min(1.0) / n_groups
    return weights
