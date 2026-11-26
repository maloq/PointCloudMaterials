"""Unified data preparation, collection, assembly, and loading for all Ni workflows."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np
import torch

from src.md.descriptors.observables import SmoothMeasurements, structural_measurements as structural
from ..config import (
    atomic_save, cache, derived_seed, digest, measurement_spec,
    read, resolve_path, root, window_spec, write_json,
)
from .annotations import annotate_expanded_source
from .normalization import fit_asinh, group_weights, transform
from .sources import Source, measure_frame, regional_modules


# ---------------------------------------------------------------------------
# 1. Native base bank (kinetic)
# ---------------------------------------------------------------------------

def prepare_native(c):
    wspec, mspec = window_spec(c), measurement_spec(c)
    norm_cfg = c['normalization']
    source = read(resolve_path(c['source_run']) / 'technical/plan.json')
    path = cache(source['config']) / 'data.pt'
    receipt = read(path.with_suffix('.json'))
    by_key = {s['key']: s for s in source['sources']}
    rows = [
        dict(r, original_role=r['role'],
             source_original_role=by_key[r['source']]['original_role'],
             role='train' if r['role'] == 'train' else 'test')
        for r in source['rows']
    ]
    ancestors = {role: sorted({r['ancestor'] for r in rows if r['role'] == role})
                 for role in ('train', 'test')}
    timelines = [
        dict(source=item['source']['id'], input_identity=item['source']['input_identity'],
             frames=len(item['source']['times_ps']), spacing_ps=wspec.dt_ps)
        for item in source['sources']
    ]
    p = dict(
        config=c, source_identity=source['identity'], source_data_path=str(path),
        source_data_sha256=receipt['sha256'], rows=rows, columns=source['columns'],
        sources=source['sources'], jobs=source['jobs'], timelines=timelines,
        roles=dict(Counter(r['role'] for r in rows)), ancestors=ancestors,
        offsets_ps=[wspec.frames_to_ps(k) for k in range(-wspec.origin, wspec.horizon + 1)],
    )
    p['data_identity'] = digest([p['source_data_sha256'], norm_cfg, ancestors])
    p['identity'] = digest(p)
    write_json(root(c) / 'technical/plan.json', p)

    marker = cache(c) / 'data.json'
    if marker.exists():
        return p
    raw = torch.load(path, map_location='cpu', weights_only=False)['x']
    train = np.flatnonzero([r['role'] == 'train' for r in rows])
    test = np.flatnonzero([r['role'] == 'test' for r in rows])
    norm = fit_asinh(
        raw, train,
        raw_scale_floor=norm_cfg['raw_scale_floor'],
        transformed_scale_floor=norm_cfg['transformed_scale_floor'],
        active_std_floor=norm_cfg['active_std_floor'],
    )
    weights = group_weights(norm['active'], mspec.group_slices)
    bank = dict(
        **norm, weights=weights, rows=rows, columns=p['columns'],
        train_rows=train, test_rows=test, reference_train_rows=train,
    )
    bank['x'] = transform(raw, bank)
    atomic_save(cache(c) / 'data.pt', bank)
    write_json(marker, dict(identity=p['data_identity'],
                            shape=list(bank['x'].shape), train_rows=len(train), test_rows=len(test)))
    return p


def load_native(c, arm=None, device='cpu'):
    p = read(root(c) / 'technical/plan.json')
    bank = torch.load(cache(c) / 'data.pt', map_location=device, weights_only=False)
    bank.setdefault('reference_train_rows', bank['train_rows'])
    bank['input'] = bank['x']
    return p, bank


# ---------------------------------------------------------------------------
# 2. Spatial regional context bank (multi-radius complete-ball measurements)
# ---------------------------------------------------------------------------

def _window_requests(rows, row_indices, start_offset, end_offset):
    requests = defaultdict(lambda: defaultdict(list))
    for local_row, row_index in enumerate(row_indices):
        row = rows[row_index]
        for t, frame in enumerate(range(row['frame'] + start_offset, row['frame'] + end_offset + 1)):
            requests[frame][row['center']].append((local_row, t))
    return requests


def prepare_spatial(c):
    wspec = window_spec(c)
    ctx = c['context']
    base = read(resolve_path(c['base_run']) / 'technical/plan.json')
    sources = {item['key']: item for item in base['sources']}
    sample_mod = regional_modules(c, [ctx['radii_A'][0]], 'cpu')[0]
    by_source = defaultdict(list)
    for index, row in enumerate(base['rows']):
        by_source[row['source']].append(index)
    jobs = []
    for key in sorted(by_source):
        req = _window_requests(base['rows'], by_source[key], -wspec.origin, wspec.horizon)
        frames = sorted(req)
        jobs.append(dict(key=key, native_rows=by_source[key], frames=frames,
                         unique_observations=sum(len(req[f]) for f in frames)))
    p = dict(
        config=c, base_run=c['base_run'], base_config=base['config'],
        base_data_identity=base['data_identity'], rows=base['rows'], columns=base['columns'],
        sources=base['sources'], ancestors=base['ancestors'],
        context=dict(radii_A=ctx['radii_A'], columns=sample_mod.columns),
        context_columns=sample_mod.columns,
        context_sources=[sources[k] for k in sorted(by_source)],
        context_jobs=jobs,
        context_counts=dict(
            native_rows=len(base['rows']), native_frames=wspec.total,
            sources=len(jobs), source_frames=sum(len(j['frames']) for j in jobs),
            unique_observations=sum(j['unique_observations'] for j in jobs),
        ),
    )
    p['data_identity'] = digest([base['data_identity'], p['context'], jobs])
    p['identity'] = digest(p)
    write_json(root(c) / 'technical/plan.json', p)
    return p


def collect_spatial_source(c, source_key, device='cuda', deadline=float('inf')):
    wspec = window_spec(c)
    ctx = c['context']
    p = read(root(c) / 'technical/plan.json')
    job = next(j for j in p['context_jobs'] if j['key'] == source_key)
    item = next(s for s in p['context_sources'] if s['key'] == source_key)
    folder = cache(c) / 'context-sources' / source_key
    marker = folder / 'complete.json'
    if marker.exists():
        return True
    radii = ctx['radii_A']
    modules = regional_modules(c, radii, device)
    feat_dim = len(modules[0].columns)
    n_radii = len(radii)
    identity = digest([p['data_identity'], job])
    partial = folder / 'partial.pt'
    if partial.exists():
        payload = torch.load(partial, map_location='cpu', weights_only=False)
    else:
        payload = dict(
            identity=identity, frame=-1, radii_A=list(radii),
            native=torch.full((len(job['native_rows']), wspec.total, n_radii, feat_dim), float('nan')),
            native_rows=job['native_rows'], completed_frames=0, measured_centers=0,
            counts_sum=[0] * n_radii, timing=dict(read_s=0.0, index_s=0.0, features_s=0.0),
        )
    req = _window_requests(p['rows'], job['native_rows'], -wspec.origin, wspec.horizon)
    reader = Source(item['source'], nearest=ctx['nearest'])
    margin = c['training']['checkpoint_margin_seconds']
    every = ctx['checkpoint_every_frames']

    for frame in job['frames']:
        if frame <= payload['frame']:
            continue
        if time.time() > deadline - margin:
            atomic_save(partial, payload)
            return False
        centers = sorted(req[frame])
        values, counts, timing = measure_frame(reader, frame, centers, modules, ctx['batch_size'])
        for i, center in enumerate(centers):
            for row, t in req[frame][center]:
                payload['native'][row, t] = values[i]
        payload['frame'] = frame
        payload['completed_frames'] += 1
        payload['measured_centers'] += len(centers)
        payload['counts_sum'] = (np.asarray(payload['counts_sum']) + counts.sum(0)).tolist()
        for k in timing:
            payload['timing'][k] += timing[k]
        if payload['completed_frames'] % every == 0:
            atomic_save(partial, payload)

    atomic_save(folder / 'data.pt', payload)
    write_json(marker, dict(identity=identity,
                            source=source_key, completed_frames=payload['completed_frames']))
    partial.unlink(missing_ok=True)
    return True


def assemble_spatial(c):
    wspec = window_spec(c)
    norm_cfg = c['normalization']
    p = read(root(c) / 'technical/plan.json')
    destination = cache(c) / 'context.pt'
    marker = cache(c) / 'context.json'
    if marker.exists():
        receipt = read(marker)
        write_json(root(c) / 'technical/context-complete.json', receipt)
        return receipt
    radii = p['context']['radii_A']
    feat_dim = len(p['context_columns'])
    native = torch.empty((len(p['rows']), wspec.total, len(radii), feat_dim), dtype=torch.float32)
    for job in p['context_jobs']:
        piece = torch.load(cache(c) / 'context-sources' / job['key'] / 'data.pt',
                           map_location='cpu', weights_only=False)
        native[job['native_rows']] = piece['native']
    train = np.flatnonzero([r['role'] == 'train' for r in p['rows']])
    normal = fit_asinh(
        native, train,
        raw_scale_floor=norm_cfg['raw_scale_floor'],
        transformed_scale_floor=norm_cfg['transformed_scale_floor'],
        active_std_floor=norm_cfg['active_std_floor'],
    )
    payload = dict(native=transform(native, normal), normalization=normal,
                   radii_A=radii, columns=p['context_columns'])
    atomic_save(destination, payload)
    receipt = dict(identity=p['data_identity'],
                   native_shape=list(native.shape), train_rows=len(train))
    write_json(marker, receipt)
    write_json(root(c) / 'technical/context-complete.json', receipt)
    return receipt


def load_spatial(c, arm, device='cpu'):
    mspec = measurement_spec(c)
    p = read(root(c) / 'technical/plan.json')
    _, bank = load_native(p['base_config'], device=device)
    if arm['scale'] == 'local':
        regional = torch.zeros((*bank['x'].shape[:-1], mspec.regional_dim),
                               dtype=bank['x'].dtype, device=device)
        normalization = dict(radii_A=p['context']['radii_A'], selected_scale='local', fitted=False)
    else:
        ctx = torch.load(cache(c) / 'context.pt', map_location=device, weights_only=False)
        idx = {f'r{r:g}': i for i, r in enumerate(ctx['radii_A'])}[arm['scale']]
        regional = ctx['native'][..., idx, :]
        normalization = dict(ctx['normalization'], radii_A=ctx['radii_A'], selected_scale=arm['scale'])
    bank['input'] = torch.cat((bank['x'], regional), -1)
    bank['context_normalization'] = normalization
    bank['context_scale'] = arm['scale']
    return p, bank


# ---------------------------------------------------------------------------
# 3. Flow & expanded cohort bank (latent_flow + validation)
# ---------------------------------------------------------------------------

def expansion_dir(c):
    return resolve_path(c['expansion']['cache'])


def prepare_expansion(c):
    wspec = window_spec(c)
    spec = c['expansion']
    parent = read(resolve_path(c['base_run']) / 'technical/plan.json')
    inventory = read(resolve_path(spec['source_plan']))
    old_keys = {s['key'] for s in parent['sources']}
    sources = [s for s in inventory['sources'] if s['key'] not in old_keys]
    rows, jobs, timelines = [], [], []
    start_ps = float(c['window']['expansion_start_ps'])
    for item in sources:
        s = item['source']
        reader = Source(s, nearest=c['context']['nearest'])
        times = np.asarray(s['times_ps'])
        idx_arr = np.arange(len(times))
        eligible = np.flatnonzero((times >= start_ps) & (idx_arr >= wspec.origin)
                                  & (idx_arr + wspec.horizon < len(times)))
        rng = np.random.default_rng(derived_seed(spec['seed'], s['id'], 'frames'))
        frames = [int(rng.choice(g)) for g in np.array_split(eligible, spec['anchors_per_source'])]
        role = 'train' if item['original_role'] == 'train' else 'test'
        for frame in frames:
            centers = rng.choice(reader.ids, spec['centers_per_anchor'], replace=False)
            selected = []
            for center in centers:
                selected.append(len(rows))
                rows.append(dict(
                    id=digest([s['id'], frame, int(center)]), source=s['id'],
                    ancestor=s['ancestry_group'], role=role, original_role=item['original_role'],
                    source_original_role=item['original_role'], frame=frame, center=int(center),
                    regime='original', cohort='additional30', source_cohort='additional30',
                ))
            jobs.append(dict(key=digest([s['id'], frame])[:20], source=s['id'], frame=frame, rows=selected))
        timelines.append(dict(source=s['id'], frames=len(times), cadence_ps=wspec.dt_ps,
                              selected_frames=frames, input_identity=s['input_identity']))
    old_meas = read(resolve_path(parent['config']['source_run']) / 'technical/plan.json')
    plan = dict(
        config=dict(old_meas['config'], cache=str(expansion_dir(c))),
        expansion=spec, sources=sources, rows=rows, jobs=jobs,
        columns=parent['columns'], base_config=parent['config'],
        base_identity=parent['identity'], timelines=timelines,
        roles=dict(Counter(r['role'] for r in rows)),
    )
    plan['identity'] = digest(plan)
    write_json(root(c) / 'technical/expansion-plan.json', plan)
    return plan


def _collect_geometry_job(p, job, folder, wspec, mspec, nearest):
    out = folder / 'native' / job['key'] / 'geometry.pt'
    if out.exists():
        return
    item = next(s for s in p['sources'] if s['key'] == job['source'])
    reader = Source(item['source'], nearest=nearest)
    rows = [p['rows'][i] for i in job['rows']]
    centers = [r['center'] for r in rows]
    f0 = job['frame'] - wspec.origin
    states = np.empty((len(rows), wspec.total, nearest, 6), dtype=np.float32)
    geom = np.empty((len(rows), wspec.total, mspec.structural_dim), dtype=np.float32)
    cols = p['columns'][:mspec.structural_dim]
    lf = p['config']['length_factor']
    for t in range(wspec.total):
        patches, _ = reader.patches(f0 + t, centers)
        states[:, t] = patches
        geom[:, t] = structural(patches[..., :3], cols, lf)
    atomic_save(out, dict(rows=job['rows'], state=torch.from_numpy(states), structural=torch.from_numpy(geom)))


def collect_expansion(c, device='cuda'):
    wspec, mspec = window_spec(c), measurement_spec(c)
    ctx = c['context']
    p = prepare_expansion(c)
    folder = expansion_dir(c)
    marker = root(c) / 'technical/expansion-complete.json'
    if marker.exists():
        return read(marker)
    workers = int(ctx['workers'])
    begin = time.monotonic()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futs = [pool.submit(_collect_geometry_job, p, j, folder, wspec, mspec, int(ctx['nearest'])) for j in p['jobs']]
        for f in as_completed(futs):
            f.result()
    smooth_fn = SmoothMeasurements().to(device).eval()
    raw = torch.empty(len(p['rows']), wspec.total, mspec.target_dim)
    for job in p['jobs']:
        pkt = torch.load(folder / 'native' / job['key'] / 'geometry.pt',
                         map_location='cpu', weights_only=False)
        with torch.no_grad():
            sm = torch.cat([smooth_fn(v.to(device)).cpu()
                            for v in pkt['state'].flatten(0, 1).split(ctx['smooth_batch_size'])])
        raw[pkt['rows']] = torch.cat((pkt['structural'], sm.reshape(-1, wspec.total, mspec.smooth_dim)), -1)
    atomic_save(folder / 'raw.pt', dict(x=raw, rows=p['rows'], columns=p['columns'], identity=p['identity']))
    _, bank = load_native(p['base_config'])
    x = transform(raw, bank)
    atomic_save(folder / 'data.pt', dict(x=x, rows=p['rows'], columns=p['columns'], identity=p['identity']))
    del raw, x, bank, smooth_fn
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futs = [pool.submit(annotate_expanded_source, c, p, item, folder) for item in p['sources']]
        for f in as_completed(futs):
            f.result()
    base_labels = torch.load(cache(p['base_config']) / 'labels.pt', map_location='cpu', weights_only=False)
    extra = {k: torch.empty((len(p['rows']), wspec.total), dtype=v.dtype) for k, v in base_labels.items()}
    for item in p['sources']:
        pkt = torch.load(folder / 'annotations' / item['key'] / 'labels.pt',
                         map_location='cpu', weights_only=False)
        for k in extra:
            extra[k][pkt['indices']] = pkt[k]
    atomic_save(folder / 'labels.pt', {k: torch.cat((base_labels[k], extra[k])) for k in extra})
    result = dict(identity=p['identity'], state='complete', rows=len(p['rows']), roles=p['roles'],
                  seconds=time.monotonic() - begin)
    write_json(marker, result)
    return result


def prepare_flow(c):
    base = read(resolve_path(c['base_run']) / 'technical/plan.json')
    spatial = read(resolve_path(c['spatial_run']) / 'technical/plan.json')
    files = {
        'native': dict(path=str(cache(base['config']) / 'data.pt')),
        'labels': dict(path=str(cache(base['config']) / 'labels.pt')),
        'context': dict(path=str(cache(spatial['config']) / 'context.pt')),
    }
    checkpoints = {}
    for arm in c['arms']:
        if arm.get('source_arm') is None:
            continue
        parent = spatial if arm.get('scale') == 'r20' else base
        folder = root(parent['config']) / 'analyses' / arm['source_arm'] / 'technical'
        receipt = read(folder / 'complete.json')
        checkpoints[arm['name']] = dict(
            path=str(folder / 'final.pt'), sha256=receipt['checkpoint_sha256'],
            identity=receipt['identity'], source_arm=arm['source_arm'],
            source_config=parent['config'],
        )
    p = dict(
        config=c, base_config=base['config'], spatial_config=spatial['config'],
        files=files, checkpoints=checkpoints, base_identity=base['identity'],
        spatial_identity=spatial['identity'], rows=base['rows'], columns=base['columns'],
        sources=base['sources'], ancestors=base['ancestors'],
        data_identity=digest([base['data_identity'], spatial['data_identity'], files]),
    )
    if 'expansion' in c:
        exp_plan = read(root(c) / 'technical/expansion-plan.json')
        p['rows'] = [dict(r, source_cohort='old60') for r in base['rows']] + exp_plan['rows']
        p['sources'] = base['sources'] + exp_plan['sources']
        p['roles'] = dict(Counter(r['role'] for r in p['rows']))
        p['ancestors'] = {role: sorted({r['ancestor'] for r in p['rows'] if r['role'] == role})
                          for role in ('train', 'test')}
        p['files']['labels'] = dict(path=str(expansion_dir(c) / 'labels.pt'))
        p['data_identity'] = digest([p['data_identity'], exp_plan['identity']])
    p['identity'] = digest(p)
    write_json(root(c) / 'technical/plan.json', p)
    return p


def load_flow(c, arm=None, device='cpu'):
    mspec = measurement_spec(c)
    p = read(root(c) / 'technical/plan.json')
    if 'expansion' in c:
        _, bank = load_native(p['base_config'], device=device)
        old_count = len(bank['rows'])
        added = torch.load(expansion_dir(c) / 'data.pt', map_location=device, weights_only=False)
        bank['x'] = torch.cat((bank['x'], added['x']))
        bank['input'] = bank['x']
        bank['rows'] = [dict(r, cohort='old60', source_cohort='old60') for r in bank['rows']] + added['rows']
        cohort = arm.get('training_cohort', 'old_mixed16') if arm else 'old_mixed16'
        allowed = [
            i for i, r in enumerate(bank['rows'])
            if r['role'] == 'train' and (
                (cohort == 'old_mixed16' and i < old_count)
                or (cohort == 'original16' and i < old_count and r['regime'] == 'original')
                or (cohort == 'original28' and r['regime'] == 'original')
            )
        ]
        if cohort == 'original28':
            cap = int(c['window']['expansion_cap_per_ancestor'])
            groups = defaultdict(list)
            for idx in allowed:
                groups[bank['rows'][idx]['ancestor']].append(idx)
            allowed = [
                idx for src in sorted(groups)
                for idx in sorted(groups[src], key=lambda i: digest([c['expansion']['seed'], bank['rows'][i]['id'], f'training{cap}']))[:cap]
            ]
        bank['train_rows'] = np.asarray(allowed, dtype=np.int64)
        bank['test_rows'] = np.asarray([i for i, r in enumerate(bank['rows']) if r['role'] == 'test'], dtype=np.int64)
        bank['reference_train_rows'] = np.asarray(
            [i for i, r in enumerate(bank['rows']) if r['role'] == 'train' and r['source_cohort'] == 'old60'],
            dtype=np.int64,
        )
    elif arm is not None and arm.get('scale') == 'r20':
        _, bank = load_spatial(p['spatial_config'], arm, device=device)
    else:
        _, bank = load_native(p['base_config'], device=device)
        bank['input'] = bank['x']

    if arm is not None and arm.get('input_dimension') == mspec.combined_dim and bank['input'].shape[-1] == mspec.target_dim:
        bank['input'] = torch.cat((bank['x'], torch.zeros((*bank['x'].shape[:-1], mspec.regional_dim), device=device)), -1)
    return p, bank


def labels_path(c):
    if 'expansion' in c:
        return expansion_dir(c) / 'labels.pt'
    p = read(root(c) / 'technical/plan.json')
    if 'files' in p and 'labels' in p['files']:
        return Path(p['files']['labels']['path'])
    if 'labels_path' in p:
        return Path(p['labels_path'])
    return cache(c) / 'labels.pt'


# ---------------------------------------------------------------------------
# 4. Ordering extended-history & teacher bank
# ---------------------------------------------------------------------------

def prepare_ordering(c):
    wspec = window_spec(c)
    target = root(c) / 'technical/plan.json'
    if target.exists():
        return read(target)
    parent = read(resolve_path(c['parent_run']) / 'technical/plan.json')
    _, bank = load_flow(parent['config'])
    bank['train_rows'] = np.flatnonzero([r['role'] == 'train' for r in bank['rows']])
    bank['test_rows'] = np.flatnonzero([r['role'] == 'test' for r in bank['rows']])
    spatial = read(resolve_path(parent['config']['spatial_run']) / 'technical/plan.json')
    sources = {s['key']: s for s in spatial['context_sources']}
    sources.update({s['key']: s for s in parent['sources']})
    rows = bank['rows']
    jobs = [dict(key=k, native_indices=ni)
            for k in sorted(sources)
            if (ni := [i for i, r in enumerate(rows) if r['source'] == k])]
    atomic_save(cache(c) / 'base.pt', bank)
    for job in jobs:
        indices = job['native_indices']
        atomic_save(cache(c) / 'source-input' / f"{job['key']}.pt", dict(
            x=bank['x'][indices], rows=[rows[i] for i in indices],
            indices=indices,
            normalizer={k: bank[k] for k in ('mean', 'scale', 'raw_mean', 'raw_scale')},
            columns=bank['columns'],
        ))
    lbl = labels_path(parent['config'])
    ext = wspec.extended_history
    p = dict(
        config=c, rows=rows, jobs=jobs, sources=sources,
        parent_identity=parent['identity'], spatial_config=spatial['config'],
        spatial_jobs=spatial['context_jobs'], labels_path=str(lbl), columns=bank['columns'],
        ancestors={role: sorted({r['ancestor'] for r in rows if r['role'] == role}) for role in ('train', 'test')},
        counts=dict(native=len(rows), train=len(bank['train_rows']), test=len(bank['test_rows'])),
        observation_offsets_ps=[wspec.frames_to_ps(k) for k in range(-(ext - 1), 1)],
        future_offsets_ps=[wspec.frames_to_ps(k) for k in range(1, wspec.horizon + 1)],
    )
    p['data_identity'] = digest([parent['data_identity'], jobs, p['observation_offsets_ps']])
    p['identity'] = digest(p)
    write_json(target, p)
    return p


def collect_ordering_source(c, key, deadline=float('inf')):
    wspec, mspec = window_spec(c), measurement_spec(c)
    ctx = c['context']
    p = read(root(c) / 'technical/plan.json')
    job = next(j for j in p['jobs'] if j['key'] == key)
    folder = cache(c) / 'sources' / key
    marker = root(c) / 'analyses' / f'collect-{key}' / 'technical/complete.json'
    if marker.exists():
        return True
    original = torch.load(cache(c) / 'source-input' / f'{key}.pt', map_location='cpu', weights_only=False)
    local = {}
    for row, values in zip(original['rows'], original['x']):
        for t, frame in enumerate(range(row['frame'] - wspec.origin, row['frame'] + wspec.horizon + 1)):
            local[frame, row['center']] = values[t]
    regional = {}
    prev_job = next((j for j in p['spatial_jobs'] if j['key'] == key), None)
    if prev_job is not None:
        old = torch.load(cache(p['spatial_config']) / 'context-sources' / key / 'data.pt',
                         map_location='cpu', weights_only=False)
        radii = old.get('radii_A', p['spatial_config']['context']['radii_A'])
        r_idx = radii.index(ctx['ordering_radius_A'])
        old_rows = old.get('native_rows', prev_job['native_rows'])
        for global_idx, values in zip(old_rows, old['native']):
            row = p['rows'][global_idx]
            for t, frame in enumerate(range(row['frame'] - wspec.origin, row['frame'] + wspec.horizon + 1)):
                regional[frame, row['center']] = values[t, r_idx]

    ext = wspec.extended_history
    requests = _window_requests(p['rows'], job['native_indices'], -(ext - 1), 0)
    partial = folder / 'partial.pt'
    identity = digest([p['data_identity'], job])
    payload = (torch.load(partial, map_location='cpu', weights_only=False) if partial.exists()
               else dict(identity=identity, next=0,
                         native=torch.full((len(job['native_indices']), ext, mspec.combined_dim), float('nan'))))
    reader = Source(p['sources'][key]['source'], nearest=ctx['nearest'])
    smooth = SmoothMeasurements().cuda().eval()
    reg_mod = regional_modules(c, [ctx['ordering_radius_A']], 'cuda')[0]
    frames = sorted(requests)
    begin = time.monotonic()
    margin = c['training']['checkpoint_margin_seconds']
    every = ctx['checkpoint_every_frames']

    for number in range(payload['next'], len(frames)):
        if time.time() > deadline - margin:
            atomic_save(partial, payload)
            return False
        frame = frames[number]
        centers = list(requests[frame])
        miss_loc = [ct for ct in centers if (frame, ct) not in local]
        if miss_loc:
            state, _ = reader.patches(frame, miss_loc)
            state = state.astype(np.float32)
            geom = structural(state[..., :3], original['columns'][:mspec.structural_dim], c['length_factor'])
            with torch.no_grad():
                val = torch.cat((torch.from_numpy(geom), smooth(torch.from_numpy(state).cuda()).cpu()), -1)
            val = transform(val, original['normalizer'])
            for ct, v in zip(miss_loc, val):
                local[frame, ct] = v
        miss_reg = [ct for ct in centers if (frame, ct) not in regional]
        if miss_reg:
            vals, _, _ = measure_frame(reader, frame, miss_reg, [reg_mod], ctx['batch_size'])
            for ct, v in zip(miss_reg, vals[:, 0]):
                regional[frame, ct] = v
        for ct in centers:
            val = torch.cat((local[frame, ct], regional[frame, ct]))
            for rr, t in requests[frame][ct]:
                payload['native'][rr, t] = val
        payload['next'] = number + 1
        if number % every == 0:
            atomic_save(partial, payload)
            write_json(marker.parent / 'progress.json',
                       dict(done=payload['next'], total=len(frames), seconds=time.monotonic() - begin))

    atomic_save(folder / 'data.pt', payload)
    write_json(marker, dict(state='complete', identity=identity, seconds=time.monotonic() - begin))
    partial.unlink(missing_ok=True)
    return True


def assemble_ordering(c):
    wspec, mspec = window_spec(c), measurement_spec(c)
    norm_cfg = c['normalization']
    p = read(root(c) / 'technical/plan.json')
    marker = root(c) / 'analyses/assemble/technical/complete.json'
    if marker.exists():
        return True
    native = torch.empty(len(p['rows']), wspec.extended_history, mspec.combined_dim)
    for job in p['jobs']:
        pkt = torch.load(cache(c) / 'sources' / job['key'] / 'data.pt', map_location='cpu', weights_only=False)
        native[job['native_indices']] = pkt['native']
    train = np.flatnonzero([r['role'] == 'train' for r in p['rows']])
    norm = fit_asinh(
        native[..., mspec.target_dim:], train,
        raw_scale_floor=norm_cfg['raw_scale_floor'],
        transformed_scale_floor=norm_cfg['transformed_scale_floor'],
        active_std_floor=norm_cfg['active_std_floor'],
    )
    native[..., mspec.target_dim:] = transform(native[..., mspec.target_dim:], norm)
    atomic_save(cache(c) / 'histories.pt', dict(native=native, context_normalizer=norm, identity=p['data_identity']))
    write_json(marker, dict(state='complete'))
    return True


def load_ordering(c, arm=None, device='cpu'):
    wspec, mspec = window_spec(c), measurement_spec(c)
    p = read(root(c) / 'technical/plan.json')
    bank = torch.load(cache(c) / 'base.pt', map_location=device, weights_only=False)
    h_frames = arm['history_frames'] if arm is not None else wspec.history
    use_regional = arm['regional'] if arm is not None else False
    if h_frames <= wspec.history and not use_regional:
        zeros = torch.zeros(len(bank['x']), h_frames, mspec.regional_dim, device=device)
        bank['history'] = torch.cat((bank['x'][:, wspec.history - h_frames:wspec.history], zeros), -1)
    else:
        h = torch.load(cache(c) / 'histories.pt', map_location=device, weights_only=False)['native']
        bank['history'] = h[:, -h_frames:].clone()
        if not use_regional:
            bank['history'][..., mspec.target_dim:] = 0
    return p, bank


def load_teacher_bank(c, bank):
    mspec = measurement_spec(c)
    sm = mspec.smooth_slice
    tc = read(resolve_path(c['teacher_config']))
    pkt = torch.load(cache(tc) / 'teachers.pt', map_location='cpu', weights_only=False)
    raw = pkt['value'].float()
    x = transform(raw, bank)
    scale = bank['raw_scale'][sm]
    offset = (raw[..., sm] - bank['raw_mean'][sm]) / scale
    jac = 1.0 / (scale * torch.sqrt(1.0 + offset.square()) * bank['scale'][sm])
    response = pkt['response'].float() * jac[..., None]
    train = torch.tensor([r == 'train' for r in pkt['roles']])
    power = response[train, 1:].square().mean((0, 1, 3)).clamp_min(c['normalization']['response_power_floor'])
    return dict(value=x, response=response, power=power, train=train, keys=pkt['keys'])
