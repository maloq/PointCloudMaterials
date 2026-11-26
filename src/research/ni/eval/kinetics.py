"""Method-native kinetics diagnostics: LinearVAMP VAMP-E, ridge Gaussian probes, SelfTICA, FMRC."""
from collections import defaultdict
import fcntl
import time

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from ..config import atomic_save, digest, measurement_spec, root, window_spec, write_json, write_table
from ..data.bank import labels_path
from ..data.normalization import inverse
from ..models.representations import LinearVAMP
from ..models.support import bounds
from ..train.engine import encode_batched
from .metrics import energy
from .statistics import estimate, selected_rows, source_values


def _packet(path, callback, deadline, margin):
    if path.exists():
        return torch.load(path, map_location='cpu', weights_only=False)
    if time.time() >= deadline - margin:
        return None
    result = callback()
    atomic_save(path, result)
    return result


def _ancestors(bank, ids):
    return np.asarray([bank['rows'][i]['ancestor'] for i in ids])


def _order_thresholds(bank, mspec, wspec):
    cols = [bank['columns'].index(k) for k in mspec.order_columns[:2]]
    values = bank['x'][bank['train_rows'], wspec.origin:][:, :, cols].flatten(0, 1)
    return cols, values.median(0).values


def _permutation(bank, ids, seed, mspec, wspec, *, matched=False, frame=None):
    frame = wspec.origin if frame is None else frame
    cols, thresholds = _order_thresholds(bank, mspec, wspec)
    bins = (bank['x'][ids, frame][:, cols] > thresholds).numpy()
    groups = defaultdict(list)
    for j, i in enumerate(ids):
        row = bank['rows'][i]
        key = (row['ancestor'], row['regime'])
        if matched:
            key += tuple(bins[j])
        groups[key].append(j)
    rng = np.random.default_rng(seed)
    result = np.arange(len(ids))
    singletons = 0
    for key in sorted(groups):
        members = np.asarray(groups[key])
        if len(members) == 1:
            singletons += 1
            continue
        members = rng.permutation(members)
        result[members] = np.roll(members, rng.integers(1, len(members)))
    return result, singletons


def _scopes(ids, labels, wspec, liq_max):
    yield 'all', np.ones(len(ids), bool)
    yield 'present_liquid', (~labels['crystal'][ids, wspec.origin] & (labels['fraction'][ids, wspec.origin] <= liq_max)).numpy()


def _aggregate(values, bank, ids, labels, kcfg, ecfg, wspec, seed, metadata):
    rows, sources = [], []
    ancestors = _ancestors(bank, ids)
    ci_q = tuple(ecfg['ci_quantiles'])
    liq_max = float(ecfg['liquid_fraction_max'])
    for scope, mask in _scopes(ids, labels, wspec, liq_max):
        if not mask.any():
            continue
        for metric, value in values.items():
            chosen = np.asarray(value)[mask]
            info = dict(metadata, scope=scope, metric=metric)
            rows.append(dict(info, rows=int(mask.sum()), **estimate(chosen, ancestors[mask], seed, int(kcfg['bootstrap']), ci_quantiles=ci_q)))
            keys, means = source_values(chosen, ancestors[mask])
            sources.extend(dict(info, ancestor=str(k), value=float(m)) for k, m in zip(keys, means))
    return dict(rows=rows, sources=sources)


def _train_pairs(values, train, lag, wspec):
    return (
        values[train, wspec.origin:-lag].flatten(0, 1).numpy(),
        values[train, wspec.origin + lag:].flatten(0, 1).numpy(),
    )


def _vamp_e(moment, singular):
    ff, gg, fg = moment
    return 2.0 * np.dot(singular, np.diag(fg)) - np.sum(singular[:, None] * singular[None, :] * ff * gg.T)


def _operator(values, bank, labels, c, seed, name, lag):
    wspec, mspec = window_spec(c), measurement_spec(c)
    kcfg, ecfg = c['kinetics'], c['evaluation']
    train, ids = bank['train_rows'], bank['test_rows']
    with threadpool_limits(limits=int(ecfg['probe_threads'])):
        est = LinearVAMP(kcfg['ridge'], kcfg['covariance_cutoff'], int(c['representation']['covariance_batch_size']))
        est.fit(*_train_pairs(values, train, lag, wspec))
        rank = min(max(kcfg['ranks']), est.rank)
        f = est.left_singular_functions(values[ids, wspec.origin].numpy(), rank)
        g = est.right_singular_functions(values[ids, wspec.origin + lag].numpy(), rank)

    perm, singletons = _permutation(bank, ids, seed + lag, mspec, wspec)
    matched, matched_sing = _permutation(bank, ids, seed + lag, mspec, wspec, matched=True)
    ancestors = _ancestors(bank, ids)
    ci_q = tuple(ecfg['ci_quantiles'])
    liq_max = float(ecfg['liquid_fraction_max'])
    rows, source_rows, moments = [], [], {}

    for scope, mask in _scopes(ids, labels, wspec, liq_max):
        if not mask.any():
            continue
        keys = np.unique(ancestors[mask])
        packets = {}
        for pairing, right in (('paired', g), ('shuffled', g[perm]), ('order_matched_shuffled', g[matched])):
            packets[pairing] = np.stack([
                np.stack((f[m].T @ f[m], right[m].T @ right[m], f[m].T @ right[m])) / m.sum()
                for key in keys if (m := mask & (ancestors == key)).any()
            ])
        moments[scope] = dict(ancestors=keys, **packets)
        draws = np.random.default_rng(seed).integers(len(keys), size=(int(kcfg['bootstrap']), len(keys)))
        for k in kcfg['ranks']:
            for pairing in ('paired', 'shuffled', 'order_matched_shuffled', 'paired_minus_shuffled', 'paired_minus_order_matched_shuffled'):
                info = dict(
                    model=name, horizon_ps=wspec.frames_to_ps(lag), rank=k, scope=scope,
                    pairing=pairing, metric='centered_vamp_e', rows=int(mask.sum()),
                    ancestors=len(keys), available_rank=est.rank, shuffle_singletons=singletons,
                    matched_shuffle_self_donor_fraction=matched_sing / len(ids),
                )
                if k > est.rank:
                    rows.append(dict(info, value=None, lo=None, hi=None))
                    continue
                s = est.singular_values_[:k]
                pair = {key: val[:, :, :k, :k] for key, val in packets.items()}

                def _score(mean_d):
                    if pairing.startswith('paired_minus_'):
                        return _vamp_e(mean_d['paired'], s) - _vamp_e(mean_d[pairing[13:]], s)
                    return _vamp_e(mean_d[pairing], s)

                val = _score({key: item.mean(0) for key, item in pair.items()})
                boot = np.array([_score({key: item[d].mean(0) for key, item in pair.items()}) for d in draws])
                lo, hi = np.quantile(boot, ci_q)
                rows.append(dict(info, value=float(val), lo=float(lo), hi=float(hi)))
                source_rows.extend(dict(
                    info, ancestor=str(key), value=float(_score({lbl: item[j] for lbl, item in pair.items()})),
                ) for j, key in enumerate(keys))
    return dict(rows=rows, sources=source_rows, estimator=est, moments=moments)


def _feature_batches(features, targets, lag, history, batch, wspec):
    origins = targets.shape[1] - wspec.origin - lag
    offsets = torch.arange(-(history - 1), 1, device=features.device)
    for start in range(0, len(targets) * origins, batch):
        idx = torch.arange(start, min(start + batch, len(targets) * origins), device=features.device)
        row, frame = idx // origins, idx % origins + wspec.origin
        x = features[row[:, None], frame[:, None] + offsets].flatten(1) if history > 1 else features[row, frame]
        yield x, targets[row, frame + lag]


@torch.no_grad()
def _ridge_fit(features, targets, lag, history, c, device):
    wspec = window_spec(c)
    kcfg, ncfg = c['kinetics'], c['normalization']
    features, targets = features.to(device), targets.to(device)
    d = features.shape[-1] * history
    n = len(features) * (features.shape[1] - wspec.origin - lag)
    bs = int(kcfg['fit_batch_size'])
    sx = torch.zeros(d, dtype=torch.float64, device=device)
    sx2 = torch.zeros_like(sx)
    sy = torch.zeros(targets.shape[-1], dtype=torch.float64, device=device)
    for x, y in _feature_batches(features, targets, lag, history, bs, wspec):
        sx += x.double().sum(0)
        sx2 += x.double().square().sum(0)
        sy += y.double().sum(0)
    mean = sx / n
    scale = (sx2 / n - mean.square()).clamp_min(0.0).sqrt()
    scale = torch.where(scale > float(ncfg['probe_scale_floor']), scale, 1.0)
    target_mean = sy / n
    xx = torch.zeros((d, d), dtype=torch.float64, device=device)
    xy = torch.zeros((d, targets.shape[-1]), dtype=torch.float64, device=device)
    for x, y in _feature_batches(features, targets, lag, history, bs, wspec):
        a, b = ((x - mean) / scale).float(), (y - target_mean).float()
        xx += (a.T @ a).double()
        xy += (a.T @ b).double()
    coef = torch.linalg.solve(xx / n + float(kcfg['ridge']) * torch.eye(d, dtype=torch.float64, device=device), xy / n)
    res = torch.zeros_like(target_mean)
    for x, y in _feature_batches(features, targets, lag, history, bs, wspec):
        err = y.double() - target_mean - ((x.double() - mean) / scale) @ coef
        res += err.square().sum(0)
    var = (res / n).clamp_min(float(kcfg['variance_floor']))
    return dict(mean=mean.cpu(), scale=scale.cpu(), target_mean=target_mean.cpu(),
                coefficient=coef.cpu(), variance=var.cpu(), train_pairs=n, history=history)


def _measurement_weights(bank, mspec):
    yield 'all244', bank['weights'].double()
    for name, a, b in mspec.group_slices:
        w = torch.zeros_like(bank['weights'], dtype=torch.float64)
        w[a:b] = bank['weights'][a:b]
        yield name, w / w.sum()
    for name in mspec.order_columns:
        w = torch.zeros_like(bank['weights'], dtype=torch.float64)
        w[bank['columns'].index(name)] = 1.0
        yield name, w


def _gaussian_values(prediction, variance, actual, bank, mspec):
    err = (prediction.double() - actual.double()).square()
    nll = 0.5 * (np.log(2 * np.pi) + variance.log() + err / variance)
    res = {}
    for name, w in _measurement_weights(bank, mspec):
        res[f'{name}/mse'] = (err * w).sum(-1).numpy()
        res[f'{name}/gaussian_nll'] = (nll * w).sum(-1).numpy()
        res[f'{name}/coverage90'] = ((err.sqrt() <= 1.6448536269514722 * variance.sqrt()) * w).sum(-1).numpy()
    return res


def _probe(features, bank, labels, c, seed, name, lag, history, device):
    wspec, mspec = window_spec(c), measurement_spec(c)
    fit = _ridge_fit(features[bank['train_rows']], bank['x'][bank['train_rows']], lag, history, c, device)
    ids = bank['test_rows']
    x = features[ids, wspec.origin - history + 1:wspec.origin + 1].flatten(1) if history > 1 else features[ids, wspec.origin]
    pred = ((x.double() - fit['mean']) / fit['scale']) @ fit['coefficient'] + fit['target_mean']
    vals = _gaussian_values(pred, fit['variance'], bank['x'][ids, wspec.origin + lag], bank, mspec)
    res = _aggregate(vals, bank, ids, labels, c['kinetics'], c['evaluation'], wspec, seed,
                     dict(model=name, horizon_ps=wspec.frames_to_ps(lag), history_frames=history))
    return dict(res, fit=fit, values=vals)


def _simple_probes(bank, labels, c, seed, lag):
    wspec, mspec = window_spec(c), measurement_spec(c)
    kcfg = c['kinetics']
    train, ids = bank['train_rows'], bank['test_rows']
    before, after = _train_pairs(bank['x'], train, lag, wspec)
    mean = torch.from_numpy(after.mean(0, dtype=np.float64))
    var = torch.from_numpy(after.var(0, dtype=np.float64)).clamp_min(float(kcfg['variance_floor']))
    res_var = torch.from_numpy(np.square(after.astype(np.float64) - before).mean(0)).clamp_min(float(kcfg['variance_floor']))
    models = [('train_prior', mean.expand(len(ids), -1), var), ('persistence', bank['x'][ids, wspec.origin], res_var)]
    return {
        name: _aggregate(_gaussian_values(p, v, bank['x'][ids, wspec.origin + lag], bank, mspec),
                         bank, ids, labels, kcfg, c['evaluation'], wspec, seed,
                         dict(model=name, horizon_ps=wspec.frames_to_ps(lag), history_frames=1))
        for name, p, v in models
    }


def _selftica(model, latent, bank, labels, c, seed, name, lag):
    wspec, mspec = window_spec(c), measurement_spec(c)
    kcfg, ecfg = c['kinetics'], c['evaluation']
    ids = bank['test_rows']
    dev = next(model.parameters()).device
    head = model.representation.representation_heads['predictor'][f'lag{lag}']
    with torch.no_grad():
        a = head(latent[ids, wspec.origin].to(dev)).double().cpu().numpy()
    b = latent[ids, wspec.origin + lag].double().numpy()
    perm, sing = _permutation(bank, ids, seed + lag, mspec, wspec)
    matched, m_sing = _permutation(bank, ids, seed + lag, mspec, wspec, matched=True)
    ancestors = _ancestors(bank, ids)
    ci_q = tuple(ecfg['ci_quantiles'])
    rows, sources = [], []
    for scope, mask in _scopes(ids, labels, wspec, float(ecfg['liquid_fraction_max'])):
        if not mask.any():
            continue
        keys = np.unique(ancestors[mask])
        pkts = defaultdict(list)
        for key in keys:
            m = mask & (ancestors == key)
            left, n = a[m], int(m.sum())
            for pairing, right in (('paired', b[m]), ('shuffled', b[perm][m]), ('order_matched_shuffled', b[matched][m])):
                diag = np.einsum('nd,nd->n', left, right)
                neg = ((np.sum((left.T @ left) * (right.T @ right)) - np.square(diag).sum()) / (n * (n - 1))) if n > 1 else np.nan
                pkts[pairing].append(neg - 2.0 * diag.mean())
        pkts['shuffled_minus_paired'] = np.asarray(pkts['shuffled']) - pkts['paired']
        pkts['order_matched_shuffled_minus_paired'] = np.asarray(pkts['order_matched_shuffled']) - pkts['paired']
        for pairing, vals in pkts.items():
            info = dict(
                model=name, horizon_ps=wspec.frames_to_ps(lag), scope=scope, pairing=pairing,
                metric='source_local_selftica_eq4', shuffle_singletons=sing,
                matched_shuffle_self_donor_fraction=m_sing / len(ids),
            )
            rows.append(dict(info, rows=int(mask.sum()), **estimate(vals, keys, seed, int(kcfg['bootstrap']), ci_quantiles=ci_q)))
            sources.extend(dict(info, ancestor=str(k), value=float(v)) for k, v in zip(keys, vals))
    return dict(rows=rows, sources=sources)


@torch.no_grad()
def _field(model, latent, bank, labels, c, seed, name, lag):
    wspec, mspec = window_spec(c), measurement_spec(c)
    kcfg = c['kinetics']
    rep = model.representation
    ids = bank['test_rows']
    dev = next(model.parameters()).device
    perm, sing = _permutation(bank, ids, seed + lag, mspec, wspec)
    matched, m_sing = _permutation(bank, ids, seed + lag, mspec, wspec, matched=True)
    rev_matched, rev_sing = _permutation(bank, ids, seed + lag, mspec, wspec, matched=True, frame=wspec.origin + lag)
    gen = torch.Generator(device=dev).manual_seed(seed + lag)
    values = defaultdict(list)
    directions = ('future', 'past') if rep.kind == 'fmrc_bidirectional' else ('future',)
    bs = int(kcfg['batch_size'])
    sigma = float(kcfg['flow_path_sigma'])
    for start in range(0, len(ids), bs):
        stop = start + bs
        chosen = ids[start:stop]
        for direction in directions:
            frame, t_frame = (wspec.origin, wspec.origin + lag) if direction == 'future' else (wspec.origin + lag, wspec.origin)
            target = bank['x'][chosen, t_frame].to(dev)
            cond = latent[chosen, frame].to(dev)
            shuf = latent[ids[perm[start:stop]], frame].to(dev)
            m_idx = matched if direction == 'future' else rev_matched
            om = latent[ids[m_idx[start:stop]], frame].to(dev)
            head = rep.representation_heads[direction][f'lag{lag}']
            accum = defaultdict(list)
            for _ in range(int(kcfg['field_draws'])):
                noise = rep.flow_prior_mean + rep.flow_prior_scale * torch.randn(target.shape, generator=gen, device=dev)
                s = torch.rand((len(target), 1), generator=gen, device=dev)
                path = (1.0 - s) * noise + s * target + sigma * torch.randn(target.shape, generator=gen, device=dev)
                vel = target - noise
                for pairing, z in (('paired', cond), ('shuffled', shuf), ('order_matched_shuffled', om)):
                    accum[pairing].append((head(path, s, z) - vel).square().sum(-1))
                accum['zero'].append(vel.square().sum(-1))
            for key, draws in accum.items():
                values[f'{direction}/{key}/squared_error'].append(torch.stack(draws).mean(0).cpu().numpy())
    values = {k: np.concatenate(v) for k, v in values.items()}
    for direction in directions:
        values[f'{direction}/conditioning_gain'] = values[f'{direction}/shuffled/squared_error'] - values[f'{direction}/paired/squared_error']
        values[f'{direction}/order_matched_conditioning_gain'] = values[f'{direction}/order_matched_shuffled/squared_error'] - values[f'{direction}/paired/squared_error']
    return _aggregate(
        values, bank, ids, labels, kcfg, c['evaluation'], wspec, seed,
        dict(model=name, horizon_ps=wspec.frames_to_ps(lag), shuffle_singletons=sing,
             matched_shuffle_self_donor_fraction=m_sing / len(ids),
             reverse_matched_shuffle_self_donor_fraction=rev_sing / len(ids)),
    )


@torch.no_grad()
def _flow_sample(model, condition, lag, kcfg, seed):
    rep = model.representation
    b, p = len(condition), int(kcfg['particles'])
    cond = condition[:, None].expand(-1, p, -1).flatten(0, 1)
    gen = torch.Generator(device=cond.device).manual_seed(int(seed))
    sigma = float(kcfg['flow_path_sigma'])
    state = rep.flow_prior_mean + (rep.flow_prior_scale.square() + sigma**2).sqrt() * torch.randn(
        (b * p, rep.target_dimension), generator=gen, device=cond.device,
    )
    head = rep.representation_heads['future'][f'lag{lag}']
    n_steps = int(kcfg['flow_steps'])
    dt = 1.0 / n_steps
    for step in range(n_steps):
        s = state.new_full((len(state), 1), step * dt)
        first = head(state, s, cond)
        second = head(state + dt * first, s + dt, cond)
        state = state + 0.5 * dt * (first + second)
    return state.reshape(b, p, rep.target_dimension)


def _sample_scores(samples, actual, bank, c):
    mspec = measurement_spec(c)
    ecfg = c['evaluation']
    q_lo, q_hi = ecfg['coverage_quantiles']
    tol = float(ecfg['bounds_tolerance'])
    raw = inverse(samples, bank)
    lower, upper = bounds(bank['columns'], version=c['measurements']['bounds_version'])
    violates = (raw < lower.to(raw) - tol) | (raw > upper.to(raw) + tol)
    values = dict(
        normalized_nonfinite_sample_fraction=(~torch.isfinite(samples).all(-1)).float().mean(1),
        raw_nonfinite_sample_fraction=(~torch.isfinite(raw).all(-1)).float().mean(1),
        constraint_violation_sample_fraction=violates.any(-1).float().mean(1),
        raw_invalid_or_constraint_sample_fraction=(~torch.isfinite(raw).all(-1) | violates.any(-1)).float().mean(1),
    )
    valid = torch.isfinite(samples).all(-1).all(-1)
    for group, w in _measurement_weights(bank, mspec):
        w = w.to(samples)
        metrics = dict(
            energy=energy(samples[:, :, None], actual[:, None], w),
            mean_mse=((samples.mean(1) - actual).square() * w).sum(-1),
            ensemble_variance=(samples.var(1, unbiased=False) * w).sum(-1),
            coverage90=(((actual >= samples.quantile(q_lo, dim=1)) & (actual <= samples.quantile(q_hi, dim=1))).float() * w).sum(-1),
        )
        values.update({f'{group}/{k}': torch.where(valid, v, torch.nan) for k, v in metrics.items()})
    return {k: v.cpu().numpy() for k, v in values.items()}


def _samples(model, latent, bank, labels, c, seed, name, lag, folder, deadline):
    wspec, mspec = window_spec(c), measurement_spec(c)
    kcfg = c['kinetics']
    margin = float(kcfg['checkpoint_margin_seconds'])
    stride = int(kcfg['lag_seed_stride'])
    ids = selected_rows(bank, int(kcfg['per_source_regime']), seed)
    all_ids = bank['test_rows']
    locs = {int(i): j for j, i in enumerate(all_ids)}
    pos = np.array([locs[int(i)] for i in ids])
    perm, _ = _permutation(bank, all_ids, seed + lag, mspec, wspec)
    matched, _ = _permutation(bank, all_ids, seed + lag, mspec, wspec, matched=True)
    donors, m_donors = all_ids[perm[pos]], all_ids[matched[pos]]
    sing, m_sing = int((donors == ids).sum()), int((m_donors == ids).sum())
    dev = next(model.parameters()).device
    train_future = bank['x'][bank['train_rows'], wspec.origin + lag:].flatten(0, 1)
    chunks = []
    bs = int(kcfg['batch_size'])
    for start in range(0, len(ids), bs):
        path = folder / f'samples-lag{lag}-batch{start}.pt'

        def _gen(s=start):
            sel = ids[s:s + bs]
            actual = bank['x'][sel, wspec.origin + lag].to(dev)
            preds = {}
            for pairing, chosen in (('paired', sel), ('shuffled', donors[s:s + len(sel)]), ('order_matched_shuffled', m_donors[s:s + len(sel)])):
                preds[pairing] = _flow_sample(model, latent[chosen, wspec.origin].to(dev), lag, kcfg, seed + stride * lag + s)
            gen = torch.Generator().manual_seed(seed + stride * lag + s)
            choice = torch.randint(len(train_future), (len(sel), int(kcfg['particles'])), generator=gen)
            preds['train_empirical'] = train_future[choice].to(dev)
            preds['persistence'] = bank['x'][sel, wspec.origin:wspec.origin + 1].to(dev)
            return dict(
                indices=sel,
                scores={m: _sample_scores(v, actual, bank, c) for m, v in preds.items()},
                samples={m: v.cpu() for m, v in preds.items()},
            )

        pkt = _packet(path, _gen, deadline, margin)
        if pkt is None:
            return None
        chunks.append(pkt)
    rows, sources = [], []
    for method in ('paired', 'shuffled', 'order_matched_shuffled', 'train_empirical', 'persistence'):
        vals = {k: np.concatenate([ch['scores'][method][k] for ch in chunks]) for k in chunks[0]['scores'][method]}
        res = _aggregate(
            vals, bank, ids, labels, kcfg, c['evaluation'], wspec, seed,
            dict(model=name, horizon_ps=wspec.frames_to_ps(lag), method=method,
                 shuffle_singletons=sing, matched_shuffle_self_donor_fraction=m_sing / len(ids)),
        )
        rows.extend(res['rows'])
        sources.extend(res['sources'])
    return dict(rows=rows, sources=sources, indices=ids)


def _publish(packets, out, family, prefix, cohort):
    for cat, parts in packets.items():
        for key, suffix in (('rows', ''), ('sources', '_sources')):
            rows = [dict(r, **cohort) for part in parts for r in part[key]]
            if rows:
                write_table(rows, out, f'{prefix}_{cat}{suffix}')


def _controls(c, bank, labels, seed, identity, device, deadline, family, prefix, cohort, *, support='central'):
    kcfg = c['kinetics']
    margin = float(kcfg['checkpoint_margin_seconds'])
    suffix = '' if support == 'central' else '-r20'
    out = root(c) / 'analyses' / f'{prefix}-controls-{cohort["cohort_key"]}{suffix}'
    folder = out / 'technical' / prefix
    folder.mkdir(parents=True, exist_ok=True)
    marker = out / 'technical' / f'{prefix}-complete.json'
    if marker.exists():
        return True
    with (folder / 'fit.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        write_json(folder / 'inputs.json', dict(identity=identity, settings=kcfg, **cohort))
        packets = defaultdict(list)
        for lag in (kcfg['operator_lags'] if support == 'central' else ()):
            pkt = _packet(folder / f'operator-{lag}.pt',
                          lambda lg=lag: _operator(bank['x'], bank, labels, c, seed, 'current244', lg), deadline, margin)
            if pkt is None:
                return False
            packets['operator'].append(pkt)
        h_controls = tuple(kcfg['history_controls'])
        for lag in kcfg['lags']:
            controls = (
                ((h_controls[0], 'current244'), (h_controls[1], 'history976'))
                if support == 'central' else
                ((h_controls[0], 'current331_r20'), (h_controls[1], 'history1324_r20'))
            )
            feat = bank['x'] if support == 'central' else bank['input']
            for h, cname in controls:
                pkt = _packet(folder / f'probe-{lag}-{h}.pt',
                              lambda lg=lag, hh=h, nm=cname: _probe(feat, bank, labels, c, seed, nm, lg, hh, device), deadline, margin)
                if pkt is None:
                    return False
                packets['probe'].append(pkt)
            if support == 'central':
                simple = _packet(folder / f'simple-{lag}.pt',
                                 lambda lg=lag: _simple_probes(bank, labels, c, seed, lg), deadline, margin)
                if simple is None:
                    return False
                packets['probe'].extend(simple.values())
        _publish(packets, out, family, prefix, cohort)
        write_json(marker, dict(identity=identity, state='complete', **cohort))
    return True


def evaluate_kinetics(c, arm, deadline, *, load_fn, fitted_fn, family, output_suffix='kinetics', device=None):
    """Evaluate a frozen checkpoint's operator, probe, SelfTICA, and FMRC kinetics diagnostics."""
    wspec = window_spec(c)
    kcfg = c['kinetics']
    margin = float(kcfg['checkpoint_margin_seconds'])
    out = root(c) / 'analyses' / arm['name']
    folder = out / 'technical' / output_suffix
    folder.mkdir(parents=True, exist_ok=True)
    marker = out / 'technical' / f'{output_suffix}-complete.json'
    if marker.exists():
        return True

    plan, bank = load_fn(c, arm)
    model, saved = fitted_fn(c, arm)
    seed = int(c['seed'])
    split = dict(train_rows=np.asarray(bank['train_rows']).tolist(), test_rows=np.asarray(bank['test_rows']).tolist())
    cohort = dict(
        cohort_key=digest([plan['data_identity'], split['train_rows']])[:12],
        training_row_count=len(bank['train_rows']),
        training_ancestor_count=len(set(_ancestors(bank, bank['train_rows']))),
        test_row_count=len(bank['test_rows']),
    )
    identity = digest([plan['data_identity'], saved['identity'], kcfg, seed, split])
    write_json(folder / 'inputs.json', dict(identity=identity, settings=kcfg, **cohort))

    lbl_file = plan['files']['labels']['path'] if 'files' in plan and 'labels' in plan['files'] else labels_path(c)
    labels = torch.load(lbl_file, map_location='cpu', weights_only=False)
    dev = next(model.parameters()).device
    latent = encode_batched(model, bank['input'], batch_size=int(kcfg['encode_batch_size']))
    packets = defaultdict(list)

    for lag in kcfg['operator_lags']:
        pkt = _packet(folder / f'operator-{lag}.pt',
                      lambda lg=lag: _operator(latent, bank, labels, c, seed, arm['name'], lg), deadline, margin)
        if pkt is None:
            return False
        packets['operator'].append(pkt)

    h_controls = tuple(kcfg['history_controls'])
    for lag in kcfg['lags']:
        probes = []
        for h in h_controls:
            pkt = _packet(folder / f'probe-{lag}-{h}.pt',
                          lambda lg=lag, hh=h: _probe(latent, bank, labels, c, seed, arm['name'], lg, hh, dev), deadline, margin)
            if pkt is None:
                return False
            packets['probe'].append(pkt)
            probes.append(pkt)
        gain = {k: probes[0]['values'][k] - probes[1]['values'][k] for k in probes[0]['values'] if not k.endswith('coverage90')}
        packets['history_gain'].append(_aggregate(
            gain, bank, bank['test_rows'], labels, kcfg, c['evaluation'], wspec, seed,
            dict(model=arm['name'], horizon_ps=wspec.frames_to_ps(lag), comparison='current_minus_history'),
        ))

    kind = arm.get('representation', arm.get('kind', ''))
    for lag in kcfg['native_lags']:
        if kind == 'selftica':
            pkt = _packet(folder / f'selftica-{lag}.pt',
                          lambda lg=lag: _selftica(model, latent, bank, labels, c, seed, arm['name'], lg), deadline, margin)
            if pkt is None:
                return False
            packets['selftica'].append(pkt)
        elif kind.startswith('fmrc'):
            pkt = _packet(folder / f'field-{lag}.pt',
                          lambda lg=lag: _field(model, latent, bank, labels, c, seed, arm['name'], lg), deadline, margin)
            if pkt is None:
                return False
            packets['field'].append(pkt)
            spath = folder / f'samples-{lag}.pt'
            pkt = (torch.load(spath, map_location='cpu', weights_only=False) if spath.exists()
                   else _samples(model, latent, bank, labels, c, seed, arm['name'], lag, folder, deadline))
            if pkt is None:
                return False
            if not spath.exists():
                atomic_save(spath, pkt)
            packets['samples'].append(pkt)

    _publish(packets, out, family, output_suffix, cohort)
    ctrl_id = digest([plan['data_identity'], kcfg, seed, split])
    if not _controls(c, bank, labels, seed, ctrl_id, dev, deadline, family, output_suffix, cohort):
        return False
    if arm.get('scale') == 'r20' and not _controls(c, bank, labels, seed, digest([ctrl_id, 'r20']),
                                                   dev, deadline, family, output_suffix, cohort, support='r20'):
        return False
    write_json(marker, dict(identity=identity, state='complete', **cohort, checkpoint_identity=saved['identity']))
    return True
