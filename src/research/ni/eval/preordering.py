"""Conditional pre-ordered-liquid fidelity evaluation of frozen Ni generators (no births)."""
from collections import defaultdict
import time

import numpy as np
from sklearn.linear_model import Ridge
import torch

from ..config import atomic_save, cache, digest, read, resolve, resolve_path, root, window_spec, write_json, write_table
from ..data.bank import load_flow, load_ordering
from ..train.engine import load_fitted
from .metrics import flag_statistics, ordered_flags, phase_probability, value_statistics, wasserstein
from .report import plot_preordering_memory, write_preordering_readme
from .statistics import Ancestors, selected_rows
from .trajectory import load_frozen_diagnostics


def _pcfg(c):
    """Merge top-level legacy preordering keys over c['preordering'] defaults."""
    base = dict(c['preordering'])
    for k in ('particles', 'batch_size', 'bootstrap', 'quantiles', 'primary_quantile',
              'horizons_frames', 'lags_frames', 'panel', 'decision'):
        if k in c:
            base[k] = c[k]
    return base


def _raw_columns(x, normalizer, columns):
    idx = torch.as_tensor(columns)
    mean, scale, raw_mean, raw_scale = (normalizer[k][idx].to(x) for k in ('mean', 'scale', 'raw_mean', 'raw_scale'))
    return torch.sinh(x[..., idx] * scale + mean) * raw_scale + raw_mean


def _measure(x, ref):
    return _raw_columns(x, ref['normalizer'], ref['columns']).numpy(), phase_probability(x.numpy(), ref['probe'])


def _crystal(mask, probability, ptm=None, *, threshold=0.5):
    if mask == 'unmasked':
        return np.zeros(probability.shape, bool)
    return ptm if mask == 'historical' and ptm is not None else probability >= threshold


def preordering_entries(c):
    for source in c['sources']:
        sc = resolve(read(resolve_path(source['config'])))
        for arm in sc['arms']:
            if arm['treatment'] in source['treatments']:
                yield dict(
                    tag=f"{source['tag']}-{arm['name']}",
                    family=source['family'],
                    treatment=f"{source['tag']}/{arm['treatment']}",
                    seed=arm['seed'],
                    config=sc,
                    arm=arm,
                )


def _donors(rows, ids, pool, seed):
    rng = np.random.default_rng(seed)
    ancestors = np.array([rows[i]['ancestor'] for i in pool])
    return np.array([int(rng.choice(pool[ancestors != rows[i]['ancestor']])) for i in ids])


def prepare_preordering_reference(c):
    wspec = window_spec(c)
    pcfg = _pcfg(c)
    path = cache(c) / 'reference.pt'
    if path.exists():
        return torch.load(path, map_location='cpu', weights_only=False)

    oc = resolve(read(resolve_path(c['reference_config'])))
    p, bank = load_ordering(oc)
    labels = torch.load(p['labels_path'], map_location='cpu', weights_only=False)
    crystal, fraction = np.asarray(labels['crystal']), np.asarray(labels['fraction'])
    diag = load_frozen_diagnostics(oc)

    ref = dict(
        columns=list(diag['order_columns'][:2]),
        probe=diag['probe'],
        normalizer={k: bank[k] for k in ('mean', 'scale', 'raw_mean', 'raw_scale')},
    )
    ref_rows = np.asarray(bank['reference_train_rows'])
    raw = _raw_columns(bank['x'][ref_rows], ref['normalizer'], ref['columns']).numpy()
    liq_max = float(pcfg['panel']['liquid_fraction_max'])
    liquid = raw[~crystal[ref_rows] & (fraction[ref_rows] <= liq_max)]
    ref['thresholds'] = {q: np.quantile(liquid, q, axis=0) for q in pcfg['quantiles']}
    ref['location'], ref['scale'] = liquid.mean(0), liquid.std(0)

    present = ~crystal[:, wspec.origin] & (fraction[:, wspec.origin] <= liq_max)
    test = np.asarray(bank['test_rows'])
    pool = test[present[test]]
    ids = selected_rows(dict(rows=bank['rows'], test_rows=pool), int(pcfg['panel']['per_ancestor_regime']), int(c['seed']))
    train = np.asarray(bank['train_rows'])
    train = train[present[train]]

    for name, rows in (('panel', ids), ('train', train)):
        values, probability = _measure(bank['x'][rows], ref)
        ref[name] = dict(
            rows=rows, values=values, probability=probability, ptm=crystal[rows],
            ancestors=np.array([bank['rows'][i]['ancestor'] for i in rows]),
            regimes=np.array([bank['rows'][i]['regime'] for i in rows]),
        )
    ref['donors'] = _donors(bank['rows'], ids, pool, int(c['seed']))
    ref['rows'] = [r['id'] for r in bank['rows']]
    ref['identity'] = digest([
        p['data_identity'], ids.tolist(), ref['donors'].tolist(),
        {str(q): t.tolist() for q, t in ref['thresholds'].items()},
    ])
    atomic_save(path, ref)
    write_json(root(c) / 'technical/panel.json', dict(
        identity=ref['identity'], windows=len(ids),
        ancestors=len(set(ref['panel']['ancestors'])),
        present_liquid_test_pool=len(pool), train_windows=len(train),
        train_ancestors=len(set(ref['train']['ancestors'])),
        thresholds={str(q): t.tolist() for q, t in ref['thresholds'].items()},
    ))
    return ref


def _entry_tech(c, entry):
    return root(c) / 'analyses' / entry['tag'] / 'technical'


def _generator(entry, device=None):
    dev = torch.device(device) if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sc, arm = entry['config'], entry['arm']
    wspec = window_spec(sc)
    amp = bool(sc['training']['mixed_precision']) and dev.type == 'cuda'
    if entry['family'] == 'ordering':
        _, bank = load_ordering(sc, arm)
        history = bank['history']
        model, _ = load_fitted(sc, arm, load_fn=load_ordering, device=dev)
    else:
        _, bank = load_flow(sc, arm)
        history = bank['input'][:, :wspec.history]
        model, _ = load_fitted(sc, arm, load_fn=load_flow, device=dev)

    def _sample(h, particles, seed):
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp and entry['family'] == 'ordering'):
            return model.rollout(h.to(dev), wspec.horizon, particles, seed)[1].float()

    ckpt = read(root(sc) / 'analyses' / arm['name'] / 'technical/complete.json')['checkpoint_sha256']
    return dict(history=history, sample=_sample, checkpoint=ckpt)


def generate_preordering(c, entry, deadline, *, device=None):
    wspec = window_spec(c)
    pcfg = _pcfg(c)
    folder = cache(c) / 'arms' / entry['tag']
    done = folder / 'generated.pt'
    marker = _entry_tech(c, entry) / 'generate-complete.json'
    if marker.exists():
        return True

    ref = prepare_preordering_reference(c)
    gen = _generator(entry, device=device)
    n = len(ref['panel']['rows'])
    particles = int(pcfg['particles'])
    batch = int(pcfg['batch_size'])
    methods = tuple(pcfg['methods'])
    margin = float(pcfg['checkpoint_margin_seconds'])
    ckpt_every = int(pcfg['checkpoint_every_batches'])
    identity = digest([ref['identity'], entry['tag'], gen['checkpoint'], particles, c['seed']])

    partial = folder / 'partial.pt'
    if partial.exists():
        state = torch.load(partial, map_location='cpu', weights_only=False)
    else:
        state = dict(identity=identity, next=0, checkpoint=gen['checkpoint'])
        for m in methods:
            state[m] = dict(
                values=np.full((n, particles, wspec.horizon, 2), np.nan, np.float32),
                probability=np.full((n, particles, wspec.horizon), np.nan, np.float32),
            )

    begin = time.monotonic()
    with torch.no_grad():
        for offset in range(state['next'], n, batch):
            if time.time() > deadline - margin:
                atomic_save(partial, state)
                return False
            for method, rows in (('model', ref['panel']['rows']), ('shuffled', ref['donors'])):
                x = gen['sample'](gen['history'][rows[offset:offset + batch]], particles, int(c['seed']) + offset).cpu()
                values, prob = _measure(x, ref)
                state[method]['values'][offset:offset + len(x)] = values
                state[method]['probability'][offset:offset + len(x)] = prob
            state['next'] = offset + batch
            if (offset // batch) % ckpt_every == 0:
                atomic_save(partial, state)
                write_json(folder / 'progress.json', dict(rows=min(state['next'], n), total=n, seconds=time.monotonic() - begin))

    state['nonfinite_windows'] = {m: int((~np.isfinite(state[m]['values'])).any((1, 2, 3)).sum()) for m in methods}
    atomic_save(done, state)
    partial.unlink(missing_ok=True)
    write_json(marker, dict(
        state='complete', identity=identity,
        windows=n, particles=particles, nonfinite_windows=state['nonfinite_windows'],
    ))
    return True


def _flag_set(c, ref, values, probability, ptm=None):
    pcfg = _pcfg(c)
    thresh = float(c['evaluation']['phase_threshold'])
    return {
        (mask, q): ordered_flags(values, _crystal(mask, probability, ptm, threshold=thresh), ref['thresholds'][q])
        for mask in pcfg['masks'] for q in pcfg['quantiles']
    }


def _origin_flags(c, ref, part):
    wspec = window_spec(c)
    d = ref[part]
    return {
        key: flags[:, 0, wspec.origin]
        for key, flags in _flag_set(c, ref, d['values'][:, None], d['probability'][:, None], d['ptm'][:, None]).items()
    }


def _compute_statistics(c, ref, values, probability, ptm=None):
    pcfg = _pcfg(c)
    origin = _origin_flags(c, ref, 'panel')
    invalid = ~np.isfinite(values).all((1, 2, 3))
    stats = {}
    for key, flags in _flag_set(c, ref, values, probability, ptm).items():
        stats[key] = flag_statistics(flags, origin[key], pcfg['horizons_frames'], pcfg['lags_frames'])
    stats['values'] = value_statistics(values, ref['location'], ref['scale'], pcfg['lags_frames'])
    for group in stats.values():
        for k, v in group.items():
            group[k] = np.where(invalid.reshape((-1,) + (1,) * (v.ndim - 1)), np.nan, v)
    return stats


def score_preordering(c, entry, deadline):
    pcfg = _pcfg(c)
    folder = cache(c) / 'arms' / entry['tag']
    done = folder / 'statistics.pt'
    marker = _entry_tech(c, entry) / 'score-complete.json'
    if marker.exists():
        return True
    ref = prepare_preordering_reference(c)
    gen = torch.load(folder / 'generated.pt', map_location='cpu', weights_only=False)
    result = {m: _compute_statistics(c, ref, gen[m]['values'], gen[m]['probability']) for m in pcfg['methods']}
    result.update(identity=gen['identity'], nonfinite_windows=gen['nonfinite_windows'])
    atomic_save(done, result)
    write_json(marker, dict(state='complete', identity=gen['identity']))
    return True


def _truth_statistics(c, ref):
    wspec = window_spec(c)
    fut = slice(wspec.history, wspec.total)
    p = ref['panel']
    return _compute_statistics(c, ref, p['values'][:, None, fut], p['probability'][:, None, fut], p['ptm'][:, None, fut])


def _baselines(c, ref):
    wspec = window_spec(c)
    pcfg = _pcfg(c)
    alpha = float(pcfg['ridge_alpha'])
    scale_floor = float(c['normalization']['probe_scale_floor'])
    obs = slice(0, wspec.history)
    sets = {}
    for part in ('train', 'panel'):
        d = ref[part]
        sets[part] = (_flag_set(c, ref, d['values'][:, None], d['probability'][:, None], d['ptm'][:, None]), d)
    result = {}
    for key in sets['train'][0]:
        def _inputs(part, k=key):
            flags, d = sets[part]
            z = (d['values'][:, obs] - ref['location']) / ref['scale']
            return np.column_stack((z.reshape(len(z), -1), d['probability'][:, obs], flags[k][:, 0, obs]))

        tr_f, pa_f = sets['train'][0][key][:, 0], sets['panel'][0][key][:, 0]
        x_tr, x_pa = _inputs('train'), _inputs('panel')
        mu, sd = x_tr.mean(0), x_tr.std(0).clip(scale_floor)
        v_tr, v_pa = [(ref[part]['values'][:, wspec.origin] - ref['location']) / ref['scale'] for part in ('train', 'panel')]
        for h in pcfg['horizons_frames']:
            y = tr_f[:, wspec.history:wspec.history + h].mean(1)
            orig = tr_f[:, wspec.origin]
            p_orig = pa_f[:, wspec.origin]
            cond = np.array([y[orig == f].mean() for f in (False, True)])
            ridge = Ridge(alpha=alpha).fit((x_tr - mu) / sd, y)
            val_reg = Ridge(alpha=alpha).fit(v_tr, y)
            result[key, h] = dict(
                climatology=np.full(len(p_orig), y.mean()),
                persistence=p_orig.astype(float),
                conditional_flag=cond[p_orig.astype(int)],
                origin_values=val_reg.predict(v_pa),
                history_regression=ridge.predict((x_pa - mu) / sd),
            )
    return result


def _pooled(stats_list, methods):
    def _merge(parts):
        return {k: np.mean([p[k] for p in parts], 0) for k in parts[0]}
    return {m: {key: _merge([s[m][key] for s in stats_list]) for key in stats_list[0][m]} for m in methods}


def analyse_preordering(c, ref, md, base, generated, label):
    wspec = window_spec(c)
    pcfg = _pcfg(c)
    ci_q = tuple(c['evaluation']['ci_quantiles'])
    boots, seed = int(pcfg['bootstrap']), int(c['seed'])
    methods = tuple(pcfg['methods'])
    baselines = tuple(pcfg['baselines'])
    a = Ancestors(ref['panel']['ancestors'], boots, seed, ci_quantiles=ci_q)
    origin = _origin_flags(c, ref, 'panel')
    rows = []

    def add(table, **fields):
        rows.append(dict(table=table, **label, **fields))

    for (mask, q), truth_stats in ((k, v) for k, v in md.items() if k != 'values'):
        o = origin[mask, q]
        for h in pcfg['horizons_frames']:
            y = truth_stats['occupancy', h]
            preds = {m: generated[m][mask, q]['occupancy', h] for m in methods}
            preds.update(base[(mask, q), h])
            errors = {m: (v - y) ** 2 for m, v in preds.items()}
            common = dict(mask=mask, quantile=q, horizon_ps=wspec.frames_to_ps(h))
            add('occupancy', method='md', metric='mean_occupancy', **common, **a.mean(y))
            for m, v in preds.items():
                add('occupancy', method=m, metric='mean_occupancy', **common, **a.mean(v))
                add('occupancy', method=m, metric='mse', **common, **a.mean(errors[m]))
                for stratum, take in (('all', np.ones_like(o)), ('origin_ordered', o), ('origin_unordered', ~o)):
                    if m in methods + ('origin_values', 'history_regression') and take.any():
                        sub_a = Ancestors(ref['panel']['ancestors'][take], boots, seed, ci_quantiles=ci_q)
                        add('occupancy', method=m, metric='correlation', stratum=stratum, **common, **sub_a.correlation(v[take], y[take]))
            for m in methods:
                for ref_m in baselines + (('shuffled',) if m == 'model' else ()):
                    add('occupancy', method=m, metric='skill', baseline=ref_m, **common, **a.skill(errors[m], errors[ref_m]))

        primary = (mask, q) == (pcfg['decision']['mask'], pcfg['primary_quantile'])
        taus = range(1, wspec.horizon + 1) if primary else pcfg['lags_frames']
        dwell_lens = range(1, wspec.horizon + 1) if primary else pcfg['secondary_dwell_lengths']
        frame_ps = np.arange(wspec.horizon + 1) * wspec.dt_ps

        for m, src in [('md', truth_stats)] + [(m, generated[m][mask, q]) for m in methods]:
            for stratum, take in (('origin_ordered', o), ('origin_unordered', ~o)):
                for tau in taus:
                    add('memory', method=m, metric='anchored_ordered_probability', stratum=stratum,
                        mask=mask, quantile=q, lag_ps=wspec.frames_to_ps(tau), **a.ratio(src['anchored'][:, tau - 1] * take, take))
            for lag in pcfg['lags_frames']:
                add('memory', method=m, metric='transition_ordered_probability', stratum='future',
                    mask=mask, quantile=q, lag_ps=wspec.frames_to_ps(lag), **a.ratio(src['pair', lag], src['base', lag]))
            add('dwell', method=m, metric='mean_complete_episode_ps', mask=mask, quantile=q,
                **a.ratio(src['dwell'] @ frame_ps, src['dwell'].sum(1)))
            add('dwell', method=m, metric='complete_episodes_per_window', mask=mask, quantile=q,
                **a.mean(src['dwell'].sum(1)))
            for length in dwell_lens:
                add('dwell', method=m, metric='episode_survival', length_ps=wspec.frames_to_ps(length),
                    mask=mask, quantile=q, **a.ratio(src['dwell'][:, length:].sum(1), src['dwell'].sum(1)))

        for m in methods:
            src = generated[m][mask, q]
            gap = (src['anchored'] - truth_stats['anchored']).mean(1)
            for stratum, take in (('origin_ordered', o), ('origin_unordered', ~o)):
                add('memory', method=m, metric='anchored_gap_mean', stratum=stratum, mask=mask, quantile=q, **a.ratio(gap * take, take))
            if np.isfinite(src['dwell']).all() and np.isfinite(truth_stats['dwell']).all():
                h_md, h_m = truth_stats['dwell'].sum(0), src['dwell'].sum(0)
                w1 = wasserstein(h_md, h_m) if h_md.sum() > 0 and h_m.sum() > 0 else None
            else:
                w1 = None
            add('dwell', method=m, metric='wasserstein_frames_vs_md', mask=mask, quantile=q, value=w1)

    values = ref['panel']['values']
    for k, qname in enumerate(('qbar6', 'coherence')):
        x0 = values[:, wspec.origin, k]
        for m, src in [('md', md['values'])] + [(m, generated[m]['values']) for m in methods]:
            for tau in range(1, wspec.horizon + 1):
                add('values', method=m, metric='anchored_correlation', quantity=qname, lag_ps=wspec.frames_to_ps(tau),
                    **a.correlation(x0, src['mean'][:, tau - 1, k], src['square'][:, tau - 1, k]))
            for lag in pcfg['lags_frames']:
                add('values', method=m, metric='standardized_autocovariance', quantity=qname, lag_ps=wspec.frames_to_ps(lag),
                    **a.mean(src['product', lag][:, k]))
    return rows


def preordering_verdicts(c, rows):
    wspec = window_spec(c)
    pcfg = _pcfg(c)
    baselines = tuple(pcfg['baselines'])
    decision_mask = pcfg['decision']['mask']
    margin = float(pcfg['decision']['memory_margin'])
    index = {}
    for r in rows:
        if r.get('mask') == decision_mask:
            index[r['quantile'], r['level'], r['name'], r['table'], r['method'], r['metric'],
                  r.get('baseline'), r.get('stratum'), r.get('horizon_ps')] = r
    result = []
    for q, level, name in sorted({k[:3] for k in index}):
        gap = index[q, level, name, 'memory', 'model', 'anchored_gap_mean', None, 'origin_ordered', None]
        if gap['lo'] is None:
            memory = None
        elif -margin <= gap['lo'] and gap['hi'] <= margin:
            memory = 'faithful'
        elif (gap['lo'] > 0 or gap['hi'] < 0) and abs(gap['value']) > margin:
            memory = 'distorted'
        else:
            memory = 'inconclusive'
        for h in pcfg['horizons_frames']:
            hp = wspec.frames_to_ps(h)
            skill = {b: index[q, level, name, 'occupancy', 'model', 'skill', b, None, hp] for b in baselines + ('shuffled',)}
            lower = {b: s['lo'] for b, s in skill.items()}
            if None in (lower['climatology'], lower['shuffled'], memory):
                state = 'undefined'
            elif lower['climatology'] > 0 and lower['shuffled'] > 0:
                state = 'conditional' if memory == 'faithful' else f'conditional_memory_{memory}'
            else:
                state = 'marginal_only'
            result.append(dict(
                level=level, name=name, quantile=q, primary=q == pcfg['primary_quantile'],
                horizon_ps=hp, verdict=state, memory=memory,
                beyond_simple_history=None if lower['history_regression'] is None else bool(lower['history_regression'] > 0),
                memory_gap=gap['value'], memory_gap_lo=gap['lo'], memory_gap_hi=gap['hi'],
                **{f'skill_vs_{b}': s['value'] for b, s in skill.items()},
                **{f'skill_vs_{b}_lo': s['lo'] for b, s in skill.items()},
            ))
    return result


def compare_preordering(c, *, family='ni_preordering'):
    pcfg = _pcfg(c)
    methods = tuple(pcfg['methods'])
    ref = prepare_preordering_reference(c)
    md = _truth_statistics(c, ref)
    base = _baselines(c, ref)
    out = root(c) / 'analyses/comparison'
    stats, groups, missing = {}, defaultdict(list), []
    for entry in preordering_entries(c):
        if (_entry_tech(c, entry) / 'score-complete.json').exists():
            stats[entry['tag']] = torch.load(cache(c) / 'arms' / entry['tag'] / 'statistics.pt', map_location='cpu', weights_only=False)
            groups[entry['treatment']].append(entry['tag'])
        else:
            missing.append(entry['tag'])

    rows = []
    for treatment, tags in sorted(groups.items()):
        for tag in tags:
            rows += analyse_preordering(c, ref, md, base, _pooled([stats[tag]], methods), dict(level='seed', name=tag))
        rows += analyse_preordering(c, ref, md, base, _pooled([stats[t] for t in tags], methods), dict(level='treatment', name=treatment, seeds=len(tags)))

    def _write(items, name):
        if not items:
            return
        cols = tuple(dict.fromkeys(k for r in items for k in r if k != 'table'))
        write_table([{k: v for k, v in r.items() if k != 'table'} for r in items], out, name, columns=cols)

    for table in ('occupancy', 'memory', 'dwell', 'values'):
        _write([r for r in rows if r['table'] == table], table)
    verdict = preordering_verdicts(c, rows)
    _write(verdict, 'verdict')
    plot_preordering_memory(c, rows, out)
    write_preordering_readme(c, verdict, missing, out)
    write_json(out / 'results.json', dict(
        protocol=c['protocol'],
        panel=read(root(c) / 'technical/panel.json'),
        verdicts=verdict,
        missing=missing,
        nonfinite_windows={t: s['nonfinite_windows'] for t, s in stats.items()},
    ))
    write_json(out / 'technical/complete.json', dict(state='complete'))
    return True
