"""Pure scientific scoring primitives: proper path scores, ordering, dwell, phase probe, validity."""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

from ..data.normalization import inverse
from ..models.support import bounds, validity_metrics


def phase_probability(z, probe):
    return expit(((np.asarray(z) - probe['mean']) / probe['scale']) @ probe['coefficient'] + probe['intercept'])


def fit_phase_probe(features, labels, *, C=1.0, max_iter=1000, threads=2, scale_floor=1e-6, threshold=0.5, sample_indices=None):
    mean = features.mean(0)
    scale = features.std(0).clip(scale_floor)
    with threadpool_limits(limits=int(threads)):
        clf = LogisticRegression(C=float(C), max_iter=int(max_iter), solver='lbfgs').fit((features - mean) / scale, labels)
    return dict(
        mean=mean,
        scale=scale,
        coefficient=clf.coef_[0],
        intercept=float(clf.intercept_[0]),
        threshold=float(threshold),
        regularization_C=float(C),
        sample_indices=sample_indices,
        iterations=int(clf.n_iter_[0]),
    )


def first_entry(states, *, width=3):
    """Completion frame (1-based) of first run of `width` frames; censor at T+1."""
    states = np.asarray(states, dtype=bool)
    found = np.zeros(states.shape[:-1], bool)
    first = np.full(states.shape[:-1], states.shape[-1] + 1, dtype=np.int16)
    for index in range(width - 1, states.shape[-1]):
        enters = states[..., index - width + 1:index + 1].all(-1) & ~found
        first[enters] = index + 1
        found |= enters
    return first


def longest_run(states, *, dt_ps=0.1):
    states = np.asarray(states, dtype=bool)
    current = np.zeros(states.shape[:-1], np.int16)
    maximum = current.copy()
    for index in range(states.shape[-1]):
        current = np.where(states[..., index], current + 1, 0)
        maximum = np.maximum(current, maximum)
    return maximum * float(dt_ps)


def energy(samples, target, weights):
    """Joint-path energy score with unbiased ensemble pair term (valid for P >= 1)."""
    distance = (((samples - target[:, None]).square() * weights).sum(-1).mean(-1)).sqrt()
    score = distance.mean(1)
    if samples.shape[1] > 1:
        flat = (samples * weights.sqrt()).flatten(2) / (samples.shape[2] ** 0.5)
        pairs = torch.cdist(flat, flat, compute_mode='donot_use_mm_for_euclid_dist')
        i, j = torch.tril_indices(samples.shape[1], samples.shape[1], offset=-1, device=samples.device)
        score = score - 0.5 * pairs[:, i, j].mean(1)
    return score


def path_scores(samples, target, initial, weights, increment_scale, *, increment_lags=(1, 5), coverage_quantiles=(0.05, 0.95)):
    true_delta = torch.diff(torch.cat((initial[:, None], target), 1), dim=1) / increment_scale
    anchor = initial[:, None, None].expand(-1, samples.shape[1], -1, -1)
    delta = torch.diff(torch.cat((anchor, samples), 2), dim=2) / increment_scale
    true_corr, pred_corr = [], []
    for lag in increment_lags:
        true_corr.append((true_delta[:, lag:] * true_delta[:, :-lag]).mean(1))
        pred_corr.append((delta[:, :, lag:] * delta[:, :, :-lag]).mean(2))
    q_lo, q_hi = coverage_quantiles
    return dict(
        path_energy=energy(samples, target, weights),
        increment_energy=energy(delta, true_delta, weights),
        increment_correlation_energy=energy(torch.stack(pred_corr, 2), torch.stack(true_corr, 1), weights),
        endpoint_mse=((samples.mean(1)[:, -1] - target[:, -1]).square() * weights).sum(-1),
        temporal_power=(samples.var(2, unbiased=False).mean(1) * weights).sum(-1),
        truth_temporal_power=(target.var(1, unbiased=False) * weights).sum(-1),
        ensemble_power=(samples.var(1, unbiased=False) * weights).sum(-1).mean(-1),
        coverage90=(
            ((target >= samples.quantile(q_lo, dim=1)) & (target <= samples.quantile(q_hi, dim=1))).float() * weights
        ).sum(-1).mean(-1),
    )


def marginal_scores(samples, target, weights, *, coverage_quantiles=(0.05, 0.95)):
    b, p, t, d = samples.shape
    marginal = samples.transpose(1, 2).reshape(b * t, p, 1, d)
    actual = target.reshape(b * t, 1, d)
    q_lo, q_hi = coverage_quantiles
    return dict(
        marginal_state_energy=energy(marginal, actual, weights).reshape(b, t),
        marginal_state_coverage90=(
            ((target >= samples.quantile(q_lo, dim=1)) & (target <= samples.quantile(q_hi, dim=1))).float() * weights
        ).sum(-1),
    )


def ordered_flags(values, crystal, threshold):
    """Joint high-order noncrystalline liquid flag."""
    return (values[..., 0] > threshold[0]) & (values[..., 1] > threshold[1]) & ~crystal


def complete_runs(flags, origin):
    """Histogram of complete (uncensored) ordered-episode lengths averaged over samples."""
    n, p, t = flags.shape
    rows = flags.reshape(n * p, t)
    valid = np.repeat(~origin, p)
    current = np.zeros(n * p, np.int64)
    counts = np.zeros((n * p, t + 1))
    for frame in range(t):
        on = rows[:, frame]
        ended = ~on & (current > 0) & valid
        np.add.at(counts, (np.flatnonzero(ended), current[ended]), 1.0)
        valid = np.where(on, valid, True)
        current = np.where(on, current + 1, 0)
    return counts.reshape(n, p, t + 1).mean(1)


def flag_statistics(flags, origin, horizons, lags):
    stats = dict(anchored=flags.mean(1), dwell=complete_runs(flags, origin))
    for h in horizons:
        stats['occupancy', h] = flags[:, :, :h].mean((1, 2))
    for lag in lags:
        stats['pair', lag] = (flags[:, :, lag:] & flags[:, :, :-lag]).sum(2).mean(1)
        stats['base', lag] = flags[:, :, :-lag].sum(2).mean(1)
    return stats


def value_statistics(values, location, scale, lags):
    z = (values - location) / scale
    stats = dict(mean=values.mean(1), square=np.square(values).mean(1))
    for lag in lags:
        stats['product', lag] = (z[:, :, lag:] * z[:, :, :-lag]).mean((1, 2))
    return stats


def wasserstein(left, right):
    a, b = left / left.sum(), right / right.sum()
    return float(np.abs(np.cumsum(a) - np.cumsum(b)).sum())


@torch.no_grad()
def validity_batch_metrics(
    z,
    samples,
    bank,
    train_min,
    train_max,
    *,
    horizons=(10, 30, 60),
    tolerance=1e-5,
    bounds_version='v2',
    include_joint=False,
    radial_channels=4,
    max_ell=6,
    shells=3,
    eigval_chunk_size=1024,
):
    """Pure batch validity metrics replacing the stateful _Validity model wrapper."""
    raw = inverse(samples, bank)
    lower, upper = (v.to(raw) for v in bounds(bank['columns'], version=bounds_version))
    finite = torch.isfinite(samples)
    raw_finite = torch.isfinite(raw)
    joint = None
    if include_joint:
        joint = validity_metrics(
            raw, bank['columns'], bank['raw_scale'],
            tolerance=tolerance, bounds_version=bounds_version,
            radial_channels=radial_channels, max_ell=max_ell,
            shells=shells, eigval_chunk_size=eigval_chunk_size,
        )
        violation = joint['scalar_violation']
    else:
        violation = (raw < lower - tolerance) | (raw > upper + tolerance)

    outside = (samples < train_min.to(samples)) | (samples > train_max.to(samples))
    metrics = {}
    for steps in horizons:
        nf = finite[:, :, :steps]
        rf = raw_finite[:, :, :steps]
        bad = violation[:, :, :steps]
        exc = outside[:, :, :steps]
        zf = torch.isfinite(z[:, :, :steps])
        values = dict(
            latent_nonfinite_path_fraction=(~zf.all(-1).all(-1)).float().mean(1),
            normalized_nonfinite_path_fraction=(~nf.all(-1).all(-1)).float().mean(1),
            raw_nonfinite_path_fraction=(~rf.all(-1).all(-1)).float().mean(1),
            raw_nonfinite_coordinate_fraction=(~rf).float().mean((1, 2, 3)),
            constraint_violation_path_fraction=bad.any(-1).any(-1).float().mean(1),
            constraint_violation_state_fraction=bad.any(-1).float().mean((1, 2)),
            raw_invalid_or_constraint_path_fraction=((~rf).any(-1) | bad.any(-1)).any(-1).float().mean(1),
            outside_train_range_coordinate_fraction=exc.float().mean((1, 2, 3)),
            outside_train_range_path_fraction=exc.any(-1).any(-1).float().mean(1),
        )
        if joint is not None:
            combined = bad.any(-1)
            for kind in ('density_psd', 'density_l0_identity', 'velocity_moment'):
                failed = joint[f'{kind}_violation'][:, :, :steps]
                if failed.ndim == 4:
                    failed = failed.any(-1)
                combined = combined | failed
                values[f'{kind}_state_fraction'] = failed.float().mean((1, 2))
                values[f'{kind}_path_fraction'] = failed.any(-1).float().mean(1)
            values['any_necessary_constraint_state_fraction'] = combined.float().mean((1, 2))
            values['any_necessary_constraint_path_fraction'] = combined.any(-1).float().mean(1)
        metrics.update({(steps, k): v.detach().cpu().numpy() for k, v in values.items()})

    channels = None
    if joint is not None:
        channels = dict(
            states=int(np.prod(raw.shape[:-1])),
            violations=joint['scalar_violation'].sum((0, 1, 2)).cpu().numpy(),
            maximum_scaled_excess=joint['scalar_excess'].amax((0, 1, 2)).cpu().numpy(),
        )
    return metrics, channels
