"""Native trajectory, all-path validity, ordering/rare-entry, response, and convergence diagnostics."""
from collections import defaultdict
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..config import (
    atomic_save, digest, measurement_spec, read, resolve_path, root,
    window_spec, write_json, write_table,
)
from ..data.bank import labels_path, load_teacher_bank
from ..data.normalization import inverse
from ..models.forecast import build_model
from ..train.engine import load_fitted
from .metrics import (
    first_entry, fit_phase_probe, longest_run, marginal_scores,
    path_scores, phase_probability, validity_batch_metrics,
)
from .report import plot_latent_and_paths, plot_ordering_examples
from .statistics import estimate, selected_rows, source_values


def _device(device=None):
    return torch.device(device) if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _deterministic_method(arm):
    return 'conditional_mean' if arm.get('predictor', 'mdn') == 'mdn' else 'zero_noise'


def _encode_decode(model, x, *, batch_size=2048):
    device = next(model.parameters()).device
    zs, decs = [], []
    with torch.no_grad():
        for part in x.split(batch_size):
            z = model.encode(part.to(device))
            zs.append(z.cpu())
            decs.append(model.decode(z).cpu())
    return torch.cat(zs), torch.cat(decs)


def _prepare_diagnostics(c, model, bank, labels, folder, *, input_key='input'):
    path = folder / 'frozen-diagnostics.pt'
    if path.exists():
        return torch.load(path, map_location='cpu', weights_only=False)
    wspec, mspec = window_spec(c), measurement_spec(c)
    ecfg, ncfg = c['evaluation'], c['normalization']
    rng = np.random.default_rng(int(c['seed']))
    measured_phase = ecfg['phase_probe_space'] == 'measurements'
    train = np.asarray(bank['reference_train_rows'] if measured_phase else bank['train_rows'])

    by_source = defaultdict(list)
    for row in train:
        by_source[bank['rows'][row]['ancestor']].append(int(row))
    flat_indices = []
    cap = int(ecfg['probe_samples']) // max(1, len(by_source))
    for source in sorted(by_source):
        avail = (np.array(by_source[source])[:, None] * wspec.total + np.arange(wspec.total)).reshape(-1)
        flat_indices.extend(rng.choice(avail, min(len(avail), cap), replace=False))
    flat_indices = np.asarray(flat_indices, dtype=np.int64)

    enc_in = bank[input_key]
    train_x = enc_in.reshape(-1, enc_in.shape[-1])[flat_indices]
    train_z, _ = _encode_decode(model, train_x, batch_size=int(ecfg['encode_batch_size']))
    z = train_z.numpy()
    mean = z.mean(0)
    phase_feat = bank['x'].reshape(-1, mspec.target_dim)[flat_indices].numpy() if measured_phase else z
    y = np.asarray(labels['crystal']).reshape(-1)[flat_indices]
    probe = fit_phase_probe(
        phase_feat, y,
        C=ecfg['probe_C'], max_iter=ecfg['probe_max_iter'], threads=ecfg['probe_threads'],
        scale_floor=ncfg['probe_scale_floor'], threshold=ecfg['phase_threshold'],
        sample_indices=flat_indices,
    )

    crystal = np.asarray(labels['crystal'])[train]
    fraction = np.asarray(labels['fraction'])[train]
    liquid = (~crystal) & (fraction <= float(ecfg['liquid_fraction_max']))
    order_columns = [bank['columns'].index(name) for name in mspec.order_columns]
    raw_train = inverse(bank['x'][train], bank).numpy()
    threshold = np.quantile(raw_train[..., order_columns[:2]][liquid], float(ecfg['high_order_quantile']), axis=0)

    cov = np.cov(z, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    pos = eigvals.clip(0.0)
    props = pos / max(float(pos.sum()), float(ecfg['rank_floor']))
    rank = float(np.exp(-(props[props > 0] * np.log(props[props > 0])).sum()))
    delta = torch.diff(bank['x'][train], dim=1)
    inc_scale = delta.square().mean((0, 1)).sqrt().clamp_min(float(ncfg['increment_scale_floor']))

    result = dict(
        probe=probe, order_columns=order_columns, high_order_threshold=threshold,
        train_projection_mean=mean, train_projection=eigvecs[:, -2:],
        latent_variance=eigvals, effective_rank=rank, increment_scale=inc_scale,
        train_probe_rows=len(flat_indices), train_liquid_states=int(liquid.sum()),
        phase_probe_space='measurements' if measured_phase else 'latent',
    )
    atomic_save(path, result)
    return result


def _retention(c, arm, model, bank, labels, diagnostic, out, *, input_key, family):
    wspec, mspec = window_spec(c), measurement_spec(c)
    ecfg = c['evaluation']
    folder = out / 'technical'
    path = folder / 'retention.pt'
    if path.exists():
        return torch.load(path, map_location='cpu', weights_only=False)

    ids = np.asarray(bank['test_rows'])
    x = bank['x'][ids, wspec.origin]
    z, decoded = _encode_decode(model, bank[input_key][ids, wspec.origin], batch_size=int(ecfg['encode_batch_size']))
    raw = inverse(x, bank).numpy()
    predicted = inverse(decoded, bank).numpy()
    invalid_raw = ~np.isfinite(predicted).all(1)

    ancestors = np.array([bank['rows'][i]['ancestor'] for i in ids])
    regimes = np.array([bank['rows'][i]['regime'] for i in ids])
    crystal = np.asarray(labels['crystal'])[ids, wspec.origin]
    fraction = np.asarray(labels['fraction'])[ids, wspec.origin]
    liquid = ~crystal & (fraction <= float(ecfg['liquid_fraction_max']))
    measured_phase = ecfg['phase_probe_space'] == 'measurements'
    phase = phase_probability((decoded if measured_phase else z).numpy(), diagnostic['probe'])

    seed, boots = int(c['seed']), int(ecfg['bootstrap'])
    ci_q = tuple(ecfg['ci_quantiles'])
    nll_clip = float(ecfg['phase_nll_clip'])
    r2_floor = float(ecfg['r2_variance_floor'])
    thresh = float(ecfg['phase_threshold'])
    records, source_rows = [], []

    def add(values, mask, metric, feature='', subset='all', regime='all'):
        if not mask.any():
            return
        aa, vv = ancestors[mask], np.asarray(values)[mask]
        summary = estimate(vv, aa, seed, boots, ci_quantiles=ci_q)
        records.append(dict(
            model=arm['name'], method='decoder', regime=regime, subset=subset,
            metric=metric, feature=feature, rows=int(mask.sum()), **summary,
        ))
        keys, means = source_values(vv, aa)
        source_rows.extend(dict(
            model=arm['name'], method='decoder', regime=regime, subset=subset,
            metric=metric, feature=feature, ancestor=str(a), value=float(v) if np.isfinite(v) else None,
        ) for a, v in zip(keys, means))

    std_err = (decoded - x).square().numpy()
    for regime in ('all', *mspec.regimes):
        gmask = np.ones(len(ids), bool) if regime == 'all' else regimes == regime
        add(invalid_raw.astype(float), gmask, 'invalid_raw_row_fraction', regime=regime)
        for subset, risk in (('all', np.ones(len(ids), bool)), ('present_liquid', liquid)):
            mask = gmask & risk
            for gname, lo, hi in mspec.group_slices:
                active = np.asarray(bank['active'])[lo:hi]
                add(std_err[:, lo:hi][:, active].mean(1), mask, 'normalized_mse', gname, subset, regime)
            for name, col in zip(mspec.order_columns, diagnostic['order_columns']):
                add((raw[:, col] - predicted[:, col]) ** 2, mask, 'raw_mse', name, subset, regime)
                keys = np.unique(ancestors[mask])
                r2, rank = [], []
                for anc in keys:
                    sel = mask & (ancestors == anc)
                    tgt, val = raw[sel, col], predicted[sel, col]
                    var = np.var(tgt)
                    fin = np.isfinite(val).all()
                    r2.append(1.0 - np.mean((tgt - val) ** 2) / var if var > r2_floor and fin else np.nan)
                    rank.append(
                        float(spearmanr(tgt, val).statistic)
                        if fin and len(tgt) > 1 and np.ptp(tgt) > 0 and np.ptp(val) > 0 else np.nan
                    )
                for mname, vals in (('within_source_r2', r2), ('within_source_spearman', rank)):
                    if not len(keys):
                        continue
                    records.append(dict(
                        model=arm['name'], method='decoder', regime=regime, subset=subset,
                        metric=mname, feature=name, rows=int(mask.sum()),
                        **estimate(np.array(vals), keys, seed, boots, ci_quantiles=ci_q,
                                   allow_undefined=not invalid_raw[mask].any()),
                    ))
                    source_rows.extend(dict(
                        model=arm['name'], method='decoder', regime=regime, subset=subset,
                        metric=mname, feature=name, ancestor=str(a), value=float(v) if np.isfinite(v) else None,
                    ) for a, v in zip(keys, vals))
        add((phase - crystal) ** 2, gmask, 'phase_probe_brier', regime=regime)
        clipped = phase.clip(nll_clip, 1.0 - nll_clip)
        add(-(crystal * np.log(clipped) + ~crystal * np.log1p(-clipped)), gmask, 'phase_probe_nll', regime=regime)
        add(((phase >= thresh) == crystal).astype(float), gmask, 'phase_probe_accuracy', regime=regime)

    write_table(records, out, 'retention')
    write_table(source_rows, out, 'retention_sources')
    result = dict(
        ids=ids, latent=z.numpy(), decoded=decoded, raw_order=raw[:, diagnostic['order_columns']],
        crystal=crystal, fraction=fraction, phase_probability=phase, ancestors=ancestors,
        regimes=regimes, records=records,
    )
    atomic_save(path, result)
    return result


def _publish_validity(c, arm, bank, ids, validity_records, methods, out, *, family):
    wspec, mspec = window_spec(c), measurement_spec(c)
    ecfg = c['evaluation']
    ancestors = np.asarray([bank['rows'][i]['ancestor'] for i in ids])
    regimes = np.asarray([bank['rows'][i]['regime'] for i in ids])
    seed, boots = int(c['seed']), int(ecfg['bootstrap'])
    ci_q = tuple(ecfg['ci_quantiles'])
    batch_size = int(ecfg['batch_size'])
    records, sources = [], []

    for method in methods:
        pieces = [validity_records[method, off] for off in range(0, len(ids), batch_size)]
        particles = pieces[0]['particles']
        for key in pieces[0]['metrics']:
            steps, metric = key
            values = np.concatenate([part['metrics'][key] for part in pieces])
            for regime in ('all', *mspec.regimes):
                mask = np.ones(len(ids), bool) if regime == 'all' else regimes == regime
                if not mask.any():
                    continue
                scope = dict(
                    model=arm['name'], method=method, regime=regime,
                    horizon_ps=wspec.frames_to_ps(steps), metric=metric,
                )
                records.append(dict(
                    scope, rows=int(mask.sum()), paths=int(mask.sum()) * particles,
                    **estimate(values[mask], ancestors[mask], seed, boots, ci_quantiles=ci_q),
                ))
                keys, means = source_values(values[mask], ancestors[mask])
                sources.extend(dict(scope, ancestor=str(k), value=float(v)) for k, v in zip(keys, means))

    write_table(records, out, 'validity')
    write_table(sources, out, 'validity_sources')

    if any(v.get('channels') is not None for v in validity_records.values()):
        channels = []
        full_ps = wspec.frames_to_ps(wspec.horizon)
        for method in methods:
            pieces = [v['channels'] for (m, _), v in validity_records.items() if m == method and v.get('channels')]
            if not pieces:
                continue
            states = sum(p['states'] for p in pieces)
            count = np.sum([p['violations'] for p in pieces], axis=0)
            excess = np.max([p['maximum_scaled_excess'] for p in pieces], axis=0)
            channels.extend(dict(
                model=arm['name'], method=method, column=col, horizon_ps=full_ps,
                states=states, violation_count=int(count[i]),
                violation_fraction=float(count[i] / states), maximum_scaled_excess=float(excess[i]),
            ) for i, col in enumerate(bank['columns']))
        write_table(channels, out, 'validity_channels')
    return records


def evaluate_native(
    c,
    arm,
    deadline,
    *,
    load_fn,
    family,
    input_key='input',
    include_validity=False,
    include_joint_validity=False,
    device=None,
):
    """Unified native trajectory, retention, and optional all-path validity evaluator."""
    dev = _device(device)
    wspec, mspec = window_spec(c), measurement_spec(c)
    ecfg, ncfg, ctx, scfg = c['evaluation'], c['normalization'], c['context'], c['support']
    out = root(c) / 'analyses' / arm['name']
    folder = out / 'technical'
    marker_name = 'flow-evaluation-complete.json' if include_validity else 'evaluation-complete.json'
    if (folder / marker_name).exists():
        return True

    plan, bank = load_fn(c, arm)
    lbl_file = labels_path(c)
    labels = torch.load(lbl_file, map_location='cpu', weights_only=False)
    model, saved = load_fitted(c, arm, load_fn=load_fn, device=dev)

    det_method = _deterministic_method(arm)
    inputs_meta = dict(data_identity=plan['data_identity'])
    write_json(folder / 'evaluation-inputs.json', inputs_meta)

    diagnostic = _prepare_diagnostics(c, model, bank, labels, folder, input_key=input_key)
    write_table(
        [dict(model=arm['name'], metric='effective_rank', component=None,
              value=diagnostic['effective_rank'], train_rows=diagnostic['train_probe_rows'])]
        + [dict(model=arm['name'], metric='latent_variance', component=i, value=float(v),
                train_rows=diagnostic['train_probe_rows'])
           for i, v in enumerate(diagnostic['latent_variance'])],
        out, 'latent_spectrum',
    )
    retention = _retention(c, arm, model, bank, labels, diagnostic, out, input_key=input_key, family=family)

    ids = selected_rows(bank, int(ecfg['per_source_regime']), int(c['seed']))
    rows = [bank['rows'][i] for i in ids]
    ancestors = np.array([r['ancestor'] for r in rows])
    regimes = np.array([r['regime'] for r in rows])
    write_json(folder / 'evaluation-panel.json', dict(indices=ids.tolist(), seed=int(c['seed'])))

    weights = bank['weights'].to(dev)
    inc_scale = diagnostic['increment_scale'].to(dev)
    train_x = bank['x'][bank['train_rows']]
    train_min, train_max = train_x.amin((0, 1)), train_x.amax((0, 1))

    batch = int(ecfg['batch_size'])
    particles = int(ecfg['particles'])
    horizons = tuple(ecfg['horizons_frames'])
    inc_lags = tuple(ecfg['increment_lags'])
    order_lags = tuple(ecfg['order_lags'])
    cov_q = tuple(ecfg['coverage_quantiles'])
    ci_q = tuple(ecfg['ci_quantiles'])
    phase_thresh = float(ecfg['phase_threshold'])
    entry_w = int(ecfg['entry_width'])
    measured_phase = ecfg['phase_probe_space'] == 'measurements'
    margin = float(ecfg['checkpoint_margin_seconds'])
    bounds_ver = c['measurements']['bounds_version']
    tol = float(ecfg['bounds_tolerance'])
    raw_order_floor = float(ncfg['raw_order_scale_floor'])

    values = defaultdict(list)
    examples, sample_entries, truth_entries = [], [], []
    validity_records = {}
    generation_failed = False
    start = 0
    partial = folder / 'forecast-partial.pt'
    if partial.exists():
        prev = torch.load(partial, map_location='cpu', weights_only=False)
        start = int(prev['next'])
        values.update(prev['values'])
        examples = prev['examples']
        sample_entries = prev['sample_entries']
        truth_entries = prev['truth_entries']
        validity_records = prev.get('validity_records', {})
        generation_failed = bool(prev.get('generation_failed', False))

    example_ids = {
        idx for regime in mspec.regimes
        if (idx := next((int(i) for i in ids if bank['rows'][i]['regime'] == regime), None)) is not None
    }
    order_cols = diagnostic['order_columns']
    order_thresh = diagnostic['high_order_threshold']

    def save_partial(next_idx):
        atomic_save(partial, dict(
            identity=saved['identity'], ids=ids, next=next_idx, values=dict(values),
            examples=examples, sample_entries=sample_entries, truth_entries=truth_entries,
            validity_records=validity_records, generation_failed=generation_failed,
        ))

    def record_validity(z_t, x_t, method, offset, chunk):
        m, ch = validity_batch_metrics(
            z_t, x_t, bank, train_min, train_max,
            horizons=horizons, tolerance=tol, bounds_version=bounds_ver,
            include_joint=include_joint_validity,
            radial_channels=int(ctx['radial_channels']), max_ell=int(ctx['max_ell']),
            shells=len(ctx['shell_fractions']), eigval_chunk_size=int(scfg['eigval_chunk_size']),
        )
        validity_records[method, offset] = dict(indices=chunk, particles=x_t.shape[1], metrics=m, channels=ch)

    with torch.no_grad():
        for offset in range(start, len(ids), batch):
            if time.time() > deadline - margin:
                save_partial(offset)
                return False
            chunk = ids[offset:offset + batch]
            observed = bank['x'][chunk].to(dev)
            enc_in = bank[input_key][chunk].to(dev)
            seed_batch = int(c['seed']) + offset
            latent, prediction = model.rollout(enc_in[:, :wspec.history], wspec.horizon, particles, seed_batch)
            det_z, det_pred = model.rollout(enc_in[:, :wspec.history], wspec.horizon, 1, seed_batch, deterministic=True)
            encoded_md = model.encode(enc_in[:, wspec.history:])
            recon_md = model.decode(encoded_md)[:, None]

            if include_validity:
                record_validity(latent, prediction, 'model', offset, chunk)
                record_validity(det_z, det_pred, det_method, offset, chunk)
                actual_future = observed[:, wspec.history:][:, None]
                record_validity(actual_future, actual_future, 'saved_MD', offset, chunk)
                if include_joint_validity:
                    record_validity(encoded_md[:, None], recon_md, 'encoded_MD', offset, chunk)

            if generation_failed or not all(torch.isfinite(t).all() for t in (latent, prediction, det_z, det_pred)):
                if not generation_failed:
                    generation_failed = True
                    write_json(folder / 'generation-failure.json', dict(
                        state='generation_failed', model=arm['name'], panel_offset=offset, ids=chunk.tolist(),
                    ))
                if not include_validity:
                    write_json(folder / 'evaluation-complete.json', dict(state='generation_failed', **inputs_meta))
                    return True
                save_partial(offset + len(chunk))
                continue

            persistence = observed[:, None, wspec.origin:wspec.origin + 1].expand(-1, 1, wspec.horizon, -1)
            for method, samples in (
                ('model', prediction), (det_method, det_pred),
                ('persistence', persistence), ('encoded_MD', recon_md),
            ):
                for steps in horizons:
                    res = path_scores(
                        samples[:, :, :steps], observed[:, wspec.history:wspec.history + steps],
                        observed[:, wspec.origin], weights, inc_scale,
                        increment_lags=inc_lags, coverage_quantiles=cov_q,
                    )
                    for k, v in res.items():
                        values[method, steps, k, ''].append(v.cpu().numpy())

            actual_raw = inverse(bank['x'][chunk], bank).numpy()
            gen_raw = inverse(prediction.cpu(), bank).numpy()
            recon_raw = inverse(recon_md.cpu(), bank).numpy()
            true_crystal = np.asarray(labels['crystal'])[chunk, wspec.history:]
            prob = phase_probability((prediction if measured_phase else latent).cpu().numpy(), diagnostic['probe'])
            pred_crystal = prob >= phase_thresh
            true_entry = first_entry(true_crystal, width=entry_w)
            sample_entry = first_entry(pred_crystal, width=entry_w)
            truth_entries.append(true_entry)
            sample_entries.append(sample_entry)
            true_high = (
                (actual_raw[:, wspec.history:, order_cols[0]] > order_thresh[0])
                & (actual_raw[:, wspec.history:, order_cols[1]] > order_thresh[1])
                & ~true_crystal
            )

            init_z = model.encode(enc_in[:, wspec.origin]).cpu().numpy()
            pers_z = np.broadcast_to(init_z[:, None, None], (len(chunk), 1, wspec.horizon, init_z.shape[-1]))
            phase_inputs = (
                [('model', prediction.cpu().numpy()), (det_method, det_pred.cpu().numpy()),
                 ('persistence', persistence.cpu().numpy()), ('encoded_MD', recon_md.cpu().numpy())]
                if measured_phase else
                [('model', latent.cpu().numpy()), (det_method, det_z.cpu().numpy()),
                 ('persistence', pers_z), ('encoded_MD', encoded_md.cpu().numpy()[:, None])]
            )
            for method, fut in phase_inputs:
                p_prob = phase_probability(fut, diagnostic['probe'])
                ent = first_entry(p_prob >= phase_thresh, width=entry_w)
                for steps in horizons:
                    ev = true_entry <= steps
                    pev = (ent <= steps).mean(1)
                    for mname, val in dict(
                        local_entry_brier=(pev - ev) ** 2,
                        local_entry_observed=ev.astype(float),
                        local_entry_predicted=pev,
                        phase_probability_brier=((p_prob[:, :, :steps].mean(1) - true_crystal[:, :steps]) ** 2).mean(1),
                    ).items():
                        values[method, steps, mname, ''].append(val)

            recon_p_in = recon_md[:, 0] if measured_phase else encoded_md
            recon_phase = phase_probability(recon_p_in.cpu().numpy(), diagnostic['probe'])[:, None] >= phase_thresh
            for method, measured, ph in (('model', gen_raw, pred_crystal), ('encoded_MD', recon_raw, recon_phase)):
                valid = np.isfinite(measured).all(axis=-1)
                inv_path = ~valid.all((1, 2))
                values[method, wspec.horizon, 'invalid_raw_coordinate_fraction', ''].append((~np.isfinite(measured)).mean((1, 2, 3)))
                values[method, wspec.horizon, 'invalid_raw_path_fraction', ''].append((~valid.all(2)).mean(1))
                high = (measured[..., order_cols[0]] > order_thresh[0]) & (measured[..., order_cols[1]] > order_thresh[1]) & ~ph
                for steps in horizons:
                    occ = high[:, :, :steps].mean((1, 2))
                    obs_occ = true_high[:, :steps].mean(1)
                    for mname, val in dict(
                        high_order_occupancy_error=(occ - obs_occ) ** 2,
                        high_order_occupancy=occ,
                        high_order_observed_occupancy=obs_occ,
                        high_order_longest_dwell_error=(
                            longest_run(high[:, :, :steps], dt_ps=wspec.dt_ps).mean(1)
                            - longest_run(true_high[:, :steps], dt_ps=wspec.dt_ps)
                        ) ** 2,
                    ).items():
                        val = np.array(val, dtype=float)
                        val[~valid[:, :, :steps].all((1, 2))] = np.nan
                        values[method, steps, mname, ''].append(val)
                for col, cname in zip(order_cols, mspec.order_columns):
                    tr_c = actual_raw[:, wspec.history:, col]
                    gn_c = measured[..., col]
                    mu, sd = float(bank['raw_mean'][col]), max(float(bank['raw_scale'][col]), raw_order_floor)
                    tr_o, pr_o = (tr_c - mu) / sd, (gn_c - mu) / sd
                    for lag in order_lags:
                        tp = (tr_o[:, lag:] * tr_o[:, :-lag]).mean(1)
                        with np.errstate(over='ignore', invalid='ignore'):
                            pp = (pr_o[:, :, lag:] * pr_o[:, :, :-lag]).mean((1, 2))
                        pp[inv_path] = np.nan
                        values[method, lag, 'order_lag_product_error', cname].append((pp - tp) ** 2)
                        values[method, lag, 'order_lag_product', cname].append(pp)
                        values[method, lag, 'order_observed_lag_product', cname].append(tp)

            for k, idx in enumerate(chunk):
                if int(idx) in example_ids:
                    examples.append(dict(
                        id=bank['rows'][idx]['id'], regime=bank['rows'][idx]['regime'],
                        center=bank['rows'][idx]['center'], truth=actual_raw[k][:, order_cols],
                        samples=gen_raw[k][..., order_cols],
                        invalid_raw_paths=int((~np.isfinite(gen_raw[k]).all((1, 2))).sum()),
                    ))
            save_partial(offset + len(chunk))
            write_json(folder / 'evaluation-progress.json', dict(rows=offset + len(chunk), total=len(ids)))

    if not generation_failed:
        arrays = {k: np.concatenate(v) for k, v in values.items()}
        risk = ~np.asarray(labels['crystal'])[ids, wspec.origin]
        liq_risk = risk & (np.asarray(labels['fraction'])[ids, wspec.origin] <= float(ecfg['liquid_fraction_max']))
        records, src_records = [], []
        seed, boots = int(c['seed']), int(ecfg['bootstrap'])
        for (method, steps, metric, feature), val in arrays.items():
            for regime in ('all', *mspec.regimes):
                sel = np.ones(len(ids), bool) if regime == 'all' else regimes == regime
                subsets = (
                    (('initial_noncrystal', risk), ('present_liquid', liq_risk))
                    if metric.startswith('local_entry') else
                    (('all', np.ones(len(ids), bool)), ('present_liquid', liq_risk))
                )
                for subset, mask in subsets:
                    chosen = sel & mask
                    if not chosen.any():
                        continue
                    lagged = metric.startswith('order_')
                    ps = wspec.frames_to_ps(steps)
                    base = dict(
                        model=arm['name'], method=method, regime=regime, subset=subset,
                        metric=metric, feature=feature,
                        horizon_ps=None if lagged else ps, lag_ps=ps if lagged else None,
                    )
                    records.append(dict(base, rows=int(chosen.sum()), **estimate(val[chosen], ancestors[chosen], seed, boots, ci_quantiles=ci_q)))
                    keys, means = source_values(val[chosen], ancestors[chosen])
                    src_records.extend(dict(base, ancestor=str(a), value=float(v) if np.isfinite(v) else None) for a, v in zip(keys, means))
        write_table(records, out, 'trajectory')
        write_table(src_records, out, 'trajectory_sources')
        forecast = dict(
            ids=ids, values=arrays, ancestors=ancestors, regimes=regimes, risk=risk,
            sample_entry=np.concatenate(sample_entries), truth_entry=np.concatenate(truth_entries),
        )
        atomic_save(folder / 'trajectory-arrays.pt', forecast)
        atomic_save(folder / 'examples.pt', examples)
        plot_latent_and_paths(
            out, diagnostic, retention, examples, forecast,
            dt_ps=wspec.dt_ps, history=wspec.history, horizon=wspec.horizon,
            regimes=mspec.regimes, plotting_cfg=c['plotting'], seed=int(c['seed']),
        )
        write_json(folder / 'evaluation-complete.json', dict(
            state='complete', rows=len(ids), sampled_paths=particles, **inputs_meta,
        ))
    else:
        write_json(folder / 'evaluation-complete.json', dict(state='generation_failed', **inputs_meta))

    if include_validity:
        methods = ('model', det_method, 'saved_MD') + (('encoded_MD',) if include_joint_validity else ())
        _publish_validity(c, arm, bank, ids, validity_records, methods, out, family=family)
        write_json(folder / 'flow-evaluation-complete.json', dict(
            state='complete', native_status=read(folder / 'evaluation-complete.json')['state'],
            rows=len(ids), sampled_paths=len(ids) * particles, **inputs_meta,
        ))
    return True


def load_frozen_diagnostics(c):
    return torch.load(resolve_path(c['diagnostic_path']), map_location='cpu', weights_only=False)


def evaluate_ordering(c, arm, deadline, *, load_fn, family, rare=False, device=None):
    """Ordering workflow trajectory and rare-entry evaluation."""
    dev = _device(device)
    wspec = window_spec(c)
    ecfg = c['evaluation']
    out = root(c) / 'analyses' / arm['name']
    tech = out / 'technical'
    stage_name = 'rare' if rare else 'evaluation'
    marker = tech / f'{stage_name}-complete.json'
    if marker.exists():
        return True

    p, bank = load_fn(c, arm)
    model, saved = load_fitted(c, arm, load_fn=load_fn, device=dev)
    diag = load_frozen_diagnostics(c)
    labels = torch.load(p['labels_path'], map_location='cpu', weights_only=False)

    per_sr = int(ecfg['rare_per_source_regime']) if rare else 100000
    ids = selected_rows(bank, per_sr, int(c['seed']))
    particles = int(ecfg['rare_particles'] if rare else ecfg['particles'])
    batch = int(ecfg['rare_batch_size'] if rare else ecfg['batch_size'])
    horizons = tuple(ecfg['horizons_frames'])
    inc_lags = tuple(ecfg['increment_lags'])
    cov_q = tuple(ecfg['coverage_quantiles'])
    ci_q = tuple(ecfg['ci_quantiles'])
    phase_thresh = float(ecfg['phase_threshold'])
    entry_w = int(ecfg['entry_width'])
    margin = float(ecfg['checkpoint_margin_seconds'])
    amp = bool(c['training']['mixed_precision']) and dev.type == 'cuda'
    max_examples = int(c['plotting']['examples'])

    values = defaultdict(list)
    examples, start = [], 0
    partial = tech / f'{stage_name}-partial.pt'
    if partial.exists():
        pkt = torch.load(partial, map_location='cpu', weights_only=False)
        values.update(pkt['values'])
        start = int(pkt['next'])
        examples = pkt['examples']

    weights = bank['weights'].to(dev)
    increments = diag['increment_scale'].to(dev)
    cols = diag['order_columns'][:2]
    threshold = diag['high_order_threshold']

    with torch.no_grad():
        for offset in range(start, len(ids), batch):
            if time.time() > deadline - margin:
                atomic_save(partial, dict(identity=saved['identity'], ids=ids, values=dict(values), next=offset, examples=examples))
                return False
            ix = ids[offset:offset + batch]
            truth = bank['x'][ix, wspec.history:].to(dev)
            initial = bank['x'][ix, wspec.origin].to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                _, generated = model.rollout(bank['history'][ix].to(dev), wspec.horizon, particles, int(c['seed']) + offset)
            generated = generated.float()

            actual_phase = np.asarray(labels['crystal'])[ix, wspec.history:]
            truth_entry = first_entry(actual_phase, width=entry_w)
            pred_phase = phase_probability(generated.cpu().numpy(), diag['probe']) >= phase_thresh
            oracle_phase = phase_probability(truth.cpu().numpy(), diag['probe']) >= phase_thresh
            entries = first_entry(pred_phase, width=entry_w)
            oracle_entry = first_entry(oracle_phase, width=entry_w)

            for steps in horizons:
                ev = truth_entry <= steps
                k_hits = (entries <= steps).sum(1)
                prob = k_hits / particles
                entry_scores = dict(
                    local_entry_brier=(prob - ev) ** 2,
                    local_entry_brier_mc_corrected=k_hits * (k_hits - 1) / (particles * (particles - 1)) - 2 * ev * prob + ev,
                    local_entry_observed=ev.astype(float),
                    local_entry_predicted=prob,
                    local_entry_oracle_brier=((oracle_entry <= steps) - ev.astype(float)) ** 2,
                    local_entry_negative_brier=ev.astype(float),
                )
                for key, v in entry_scores.items():
                    values['model', steps, key].append(v)
                if not rare:
                    pers = initial[:, None, None].expand(-1, 1, steps, -1)
                    for method, samps in (('model', generated[:, :, :steps]), ('persistence', pers)):
                        res = path_scores(
                            samps, truth[:, :steps], initial, weights, increments,
                            increment_lags=inc_lags, coverage_quantiles=cov_q,
                        )
                        for key, v in res.items():
                            values[method, steps, key].append(v.cpu().numpy())

            if not rare:
                raw = inverse(generated.cpu(), bank).numpy()
                actual = inverse(truth.cpu(), bank).numpy()
                valid = np.isfinite(raw).all((1, 2, 3))
                high = (raw[..., cols[0]] > threshold[0]) & (raw[..., cols[1]] > threshold[1]) & ~pred_phase
                act_high = (actual[..., cols[0]] > threshold[0]) & (actual[..., cols[1]] > threshold[1]) & ~actual_phase
                for steps in horizons:
                    occ = high[:, :, :steps].mean((1, 2))
                    obs = act_high[:, :steps].mean(1)
                    for key, v in dict(
                        high_order_occupancy=occ,
                        high_order_observed_occupancy=obs,
                        high_order_occupancy_error=(occ - obs) ** 2,
                        high_order_longest_dwell_error=(
                            longest_run(high[:, :, :steps], dt_ps=wspec.dt_ps).mean(1)
                            - longest_run(act_high[:, :steps], dt_ps=wspec.dt_ps)
                        ) ** 2,
                    ).items():
                        v = np.array(v, dtype=float)
                        v[~valid] = np.nan
                        values['model', steps, key].append(v)
                if len(examples) < max_examples:
                    examples.append(dict(
                        row=bank['rows'][int(ix[0])], truth=actual[0][:, cols],
                        samples=raw[0][..., cols], history=bank['history'][ix[0], :, :model.target_dim],
                    ))
            atomic_save(partial, dict(identity=saved['identity'], ids=ids, values=dict(values), next=offset + len(ix), examples=examples))
            write_json(tech / f'{stage_name}-progress.json', dict(rows=offset + len(ix), total=len(ids), particles=particles))

    arrays = {k: np.concatenate(v) for k, v in values.items()}
    anc = np.array([bank['rows'][i]['ancestor'] for i in ids])
    liquid = (~np.asarray(labels['crystal'])[ids, wspec.origin]) & (np.asarray(labels['fraction'])[ids, wspec.origin] <= float(ecfg['liquid_fraction_max']))
    reports, sources = [], []
    seed, boots = int(c['seed']), int(ecfg['bootstrap'])
    for (method, steps, metric), v in arrays.items():
        for subset, mask in (('all', np.ones(len(ids), bool)), ('present_liquid', liquid)):
            scope = dict(model=arm['name'], method=method, horizon_ps=wspec.frames_to_ps(steps), metric=metric, subset=subset, regime='all')
            reports.append(dict(scope, rows=int(mask.sum()), **estimate(v[mask], anc[mask], seed, boots, ci_quantiles=ci_q)))
            keys, means = source_values(v[mask], anc[mask])
            sources.extend(dict(scope, ancestor=str(k), value=float(x) if np.isfinite(x) else None) for k, x in zip(keys, means))

    table = 'rare_entry' if rare else 'trajectory'
    write_table(reports, out, table)
    write_table(sources, out, f'{table}_sources')
    if not rare:
        atomic_save(tech / 'examples.pt', examples)
        plot_ordering_examples(out, examples, dt_ps=wspec.dt_ps, horizon=wspec.horizon, plotting_cfg=c['plotting'])
    write_json(marker, dict(state='complete', rows=len(ids), sources=len(set(anc)), particles=particles))
    return True


def evaluate_response(c, arm, deadline, *, load_fn, family, device=None):
    """Evaluate dense physical-teacher value and directional JVP derivative errors."""
    dev = _device(device)
    ecfg, tcfg = c['evaluation'], c['training']
    out = root(c) / 'analyses' / arm['name']
    tech = out / 'technical'
    marker = tech / 'response-complete.json'
    if marker.exists():
        return True
    _, bank = load_fn(c, arm)
    t = load_teacher_bank(c, bank)
    model, _ = load_fitted(c, arm, load_fn=load_fn, device=dev)

    take = ~t['train']
    current = t['value'][take, 0].to(dev)
    truth = t['response'][take, 1:].to(dev)
    power = t['power'].to(dev)
    sm = slice(model.structural_dim, model.target_dim)
    bs = int(ecfg['response_batch_size'])
    frames = tuple(ecfg['response_frames'])
    n_dir = int(tcfg['teacher_directions'])
    dt_fs = int(tcfg['teacher_dt_fs'])

    results = []
    for start in range(0, len(current), bs):
        q = current[start:start + bs]
        v = model.dense(q)
        for direction in range(n_dir):
            tangent = torch.zeros_like(q)
            tangent[:, sm] = t['response'][take, 0, :, direction][start:start + bs].to(dev)
            with sdpa_kernel(SDPBackend.MATH):
                _, jvp = torch.autograd.functional.jvp(model.dense, q, tangent)
            for frame in frames:
                target = truth[start:start + bs, frame, :, direction]
                results.append(dict(
                    frame_fs=(frame + 1) * dt_fs, direction=direction, rows=len(q),
                    response_error=float(((jvp[:, frame] - target).square() / power).mean()),
                    zero_response_error=float((target.square() / power).mean()),
                    value_error=float((v[:, frame] - t['value'][take, frame + 1, sm][start:start + bs].to(dev)).square().mean()),
                ))

    grouped = []
    for frame in frames:
        fs = (frame + 1) * dt_fs
        for direction in range(n_dir):
            sub = [r for r in results if r['frame_fs'] == fs and r['direction'] == direction]
            w = [r['rows'] for r in sub]
            grouped.append(dict(
                frame_fs=fs, direction=direction, rows=sum(w),
                **{k: float(np.average([r[k] for r in sub], weights=w))
                   for k in ('response_error', 'zero_response_error', 'value_error')},
            ))
    write_table(grouped, out, 'response')
    write_json(marker, dict(state='complete', teacher_states=int(take.sum())))
    return True


def _diag_panel(bank, settings, seed):
    ids, splits = [], []
    for split in ('train', 'test'):
        chosen = selected_rows(dict(bank, test_rows=bank[f'{split}_rows']), int(settings['per_source_regime']), seed)
        ids.extend(chosen.tolist())
        splits.extend([split] * len(chosen))
    return np.asarray(ids, dtype=np.int64), np.asarray(splits)


def _diag_donors(bank, ids, splits, seed):
    pools = defaultdict(list)
    for split in ('train', 'test'):
        for i in bank[f'{split}_rows']:
            row = bank['rows'][i]
            pools[split, row['ancestor'], row['regime']].append(int(i))
    donors = []
    for i, split in zip(ids, splits):
        row = bank['rows'][i]
        choices = [j for j in pools[split, row['ancestor'], row['regime']] if j != i]
        donors.append(min(choices, key=lambda j: digest([seed, 'history-donor', row['id'], bank['rows'][j]['id']])))
    return np.asarray(donors, dtype=np.int64)


def _diag_reference(bank, ids, particles, seed):
    pools = defaultdict(list)
    for i in bank['train_rows']:
        pools[bank['rows'][i]['ancestor']].append(int(i))
    ancestors = sorted(pools)
    donors = []
    for i in ids:
        rng = np.random.default_rng(int(digest([seed, 'training-reference', bank['rows'][i]['id']])[:16], 16))
        src = rng.integers(len(ancestors), size=particles)
        donors.append([int(rng.choice(pools[ancestors[s]])) for s in src])
    return np.asarray(donors, dtype=np.int64)


def _diag_increment_scale(bank, *, chunk_size=128, scale_floor=0.05):
    rows = np.asarray(bank['reference_train_rows']).tolist()
    total = torch.zeros(bank['x'].shape[-1], dtype=torch.float64)
    count = 0
    for chunk in np.array_split(rows, max(1, (len(rows) + chunk_size - 1) // chunk_size)):
        delta = bank['x'][chunk].double().diff(dim=1)
        total += delta.square().sum((0, 1))
        count += delta.shape[0] * delta.shape[1]
    return (total / count).sqrt().clamp_min(scale_floor).float(), rows


@torch.no_grad()
def _teacher_forced(model, observed, particles, seed, wspec):
    z = model.encode(observed)
    frames = torch.arange(wspec.origin, wspec.origin + wspec.horizon, device=z.device)
    offsets = torch.arange(-(wspec.history - 1), 1, device=z.device)
    history = z[:, frames[:, None] + offsets]
    history = history[:, None].expand(-1, particles, -1, -1, -1)
    rng = torch.Generator(device=z.device).manual_seed(int(seed))
    return model.decode(model.predictor.sample(history, rng))


@torch.no_grad()
def evaluate_diagnostics(c, arm, deadline, *, load_fn, family, device=None):
    """Fixed-panel convergence, gridpoint, and control diagnostics without mutating model state."""
    dev = _device(device)
    wspec = window_spec(c)
    dcfg, ecfg, ncfg = c['diagnostics'], c['evaluation'], c['normalization']
    out = root(c) / 'analyses' / arm['name']
    tech = out / 'technical'
    folder = tech / 'diagnostics'
    folder.mkdir(parents=True, exist_ok=True)
    marker = tech / 'diagnostics-complete.json'
    if marker.exists():
        return True

    seed = int(dcfg.get('seed', c['seed']))
    plan, bank = load_fn(c, arm)
    ids, splits = _diag_panel(bank, dcfg, seed)
    donors = _diag_donors(bank, ids, splits, seed)
    reference = _diag_reference(bank, ids, int(dcfg['particles']), seed)
    inc_scale, ref_rows = _diag_increment_scale(
        bank, chunk_size=int(dcfg['increment_chunk_size']), scale_floor=float(ncfg['increment_scale_floor']),
    )
    identity = digest([plan['identity'], arm, dcfg, ids.tolist(), splits.tolist()])
    write_json(folder / 'panel.json', dict(
        identity=identity, indices=ids.tolist(), splits=splits.tolist(),
        shuffled_history_indices=donors.tolist(), training_reference_indices=reference.tolist(),
        increment_reference_indices=ref_rows,
    ))

    is_block = arm.get('predictor', 'mdn') == 'block'
    default_grid = int(dcfg['default_gridpoints']) if is_block else None
    combos = [dict(checkpoint=f'update-{n}', gridpoints=default_grid, control='model') for n in dcfg['snapshot_updates']]
    combos += [dict(checkpoint='final', gridpoints=n, control='model') for n in (dcfg['gridpoints'] if is_block else [None])]
    combos += [dict(checkpoint='final', gridpoints=default_grid, control=ctrl)
               for ctrl in ('shuffled_history', 'training_trajectory_reference', 'persistence')]
    if not is_block:
        combos.append(dict(checkpoint='final', gridpoints=None, control='teacher_forced'))

    weights = bank['weights'].to(dev)
    inc_scale = inc_scale.to(dev)
    horizons = tuple(ecfg['horizons_frames'])
    inc_lags = tuple(ecfg['increment_lags'])
    cov_q = tuple(ecfg['coverage_quantiles'])
    ci_q = tuple(ecfg['ci_quantiles'])
    margin = float(dcfg['checkpoint_margin_seconds'])
    seed_offset = int(dcfg['seed_offset'])

    packets, model, prev_ckpt = [], None, None
    for combo in combos:
        cname = '-'.join(str(combo[k]) for k in ('checkpoint', 'gridpoints', 'control'))
        path = folder / f'{cname}.pt'
        if time.time() > deadline - margin:
            return False
        if prev_ckpt != combo['checkpoint']:
            ckpt_path = tech / ('final.pt' if combo['checkpoint'] == 'final' else f"{combo['checkpoint']}.pt")
            state = torch.load(ckpt_path, map_location=dev, weights_only=False)
            model = build_model(c, arm, bank=bank).to(dev)
            model.load_state_dict(state['model'])
            if is_block and state.get('predictor_ema') is not None:
                model.predictor.load_state_dict(state['predictor_ema'])
            model.eval()
            update = state.get('stage_update', state.get('update', 0))
            prev_ckpt = combo['checkpoint']

        pkt_id = digest([identity, combo, update])
        pkt = torch.load(path, map_location='cpu', weights_only=False) if path.exists() else dict(
            identity=pkt_id, combination=combo, dynamics_update=update, offset=0, values={},
        )
        bs = int(dcfg['batch_size'])
        particles = int(dcfg['particles'])
        for offset in range(pkt['offset'], len(ids), bs):
            if time.time() > deadline - margin:
                return False
            part = slice(offset, offset + bs)
            chunk = ids[part]
            observed = bank['x'][chunk].to(dev)
            inputs = bank['input'][chunk].to(dev)
            sample_seed = seed + seed_offset + offset
            ctrl = combo['control']
            failed = False
            try:
                if ctrl == 'training_trajectory_reference':
                    samples = bank['x'][reference[part], wspec.history:].to(dev)
                elif ctrl == 'persistence':
                    samples = observed[:, None, wspec.origin:wspec.origin + 1].expand(-1, 1, wspec.horizon, -1)
                elif ctrl == 'teacher_forced':
                    samples = _teacher_forced(model, inputs, particles, sample_seed, wspec)
                else:
                    hist = bank['input'][donors[part], :wspec.history].to(dev) if ctrl == 'shuffled_history' else inputs[:, :wspec.history]
                    _, samples = model.rollout(hist, wspec.horizon, particles, sample_seed, flow_steps=combo['gridpoints'])
            except RuntimeError as err:
                if 'probability tensor contains either' not in str(err):
                    raise
                failed = True
                samples = torch.full((len(chunk), particles, wspec.horizon, observed.shape[-1]), float('nan'), device=dev)

            scored = {}
            for steps in horizons:
                pred, tgt = samples[:, :, :steps].float(), observed[:, wspec.history:wspec.history + steps]
                fin = torch.isfinite(pred).all((1, 2, 3))
                safe = torch.where(torch.isfinite(pred), pred, 0.0)
                vals = {k: v.mean(1) for k, v in marginal_scores(safe, tgt, weights, coverage_quantiles=cov_q).items()}
                if ctrl != 'teacher_forced':
                    vals.update(path_scores(
                        safe, tgt, observed[:, wspec.origin], weights, inc_scale,
                        increment_lags=inc_lags, coverage_quantiles=cov_q,
                    ))
                for mname, val in vals.items():
                    scored[steps, mname] = val.masked_fill(~fin, float('nan')).cpu().numpy()
                scored[steps, 'nonfinite_path_fraction'] = (
                    np.full(len(chunk), np.nan) if failed else (~torch.isfinite(pred).all((2, 3))).float().mean(1).cpu().numpy()
                )
                scored[steps, 'generation_failure_fraction'] = np.full(len(chunk), float(failed))

            for k, v in scored.items():
                pkt['values'][k] = np.concatenate((pkt['values'][k], v)) if k in pkt['values'] else v
            pkt['offset'] = offset + len(chunk)
            atomic_save(path, pkt)
        packets.append(pkt)

    ancestors = np.asarray([bank['rows'][i]['ancestor'] for i in ids])
    cohorts = np.asarray([bank['rows'][i].get('source_cohort', 'all') for i in ids])
    regimes = np.asarray([bank['rows'][i]['regime'] for i in ids])
    records, sources = [], []
    boots = int(dcfg['bootstrap'])
    for pkt in packets:
        for (steps, metric), val in pkt['values'].items():
            for split in ('train', 'test'):
                for cohort in ('all', *sorted(set(cohorts))):
                    for regime in ('all', *sorted(set(regimes))):
                        chosen = (
                            (splits == split)
                            & (True if cohort == 'all' else cohorts == cohort)
                            & (True if regime == 'all' else regimes == regime)
                        )
                        if not chosen.any():
                            continue
                        base = dict(
                            model=arm['name'], **pkt['combination'],
                            dynamics_update=pkt['dynamics_update'], split=split,
                            source_cohort=cohort, regime=regime,
                            horizon_ps=wspec.frames_to_ps(steps), metric=metric,
                        )
                        records.append(dict(base, rows=int(chosen.sum()), **estimate(val[chosen], ancestors[chosen], seed, boots, ci_quantiles=ci_q)))
                        keys, means = source_values(val[chosen], ancestors[chosen])
                        sources.extend(dict(base, ancestor=str(k), value=float(m) if np.isfinite(m) else None) for k, m in zip(keys, means))
    write_table(records, out, 'diagnostics')
    write_table(sources, out, 'diagnostics_sources')
    write_json(marker, dict(identity=identity, state='complete', combinations=len(packets), panel_rows=len(ids)))
    return True
