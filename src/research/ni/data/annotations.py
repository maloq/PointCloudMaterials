"""Unified PTM and local-crystal-fraction annotation backed directly by src.md."""
from collections import defaultdict
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from src.md.descriptors.structure import structure_components
from src.md.trajectory import Trajectory
from ..config import atomic_save, cache, digest, read, resolve_path, root, window_spec, write_json


def _annotate_source_frames(source_item, rows, indices, *, wspec, ann_cfg, length_factor, folder,
                            deadline=float('inf')):
    marker = folder / 'complete.json'
    if marker.exists():
        return read(marker)
    traj = Trajectory(source_item['source'])
    ids = traj.atom_ids
    requests = defaultdict(list)
    for local_row, i in enumerate(indices):
        row = rows[i]
        for t, frame in enumerate(range(row['frame'] - wspec.origin, row['frame'] + wspec.horizon + 1)):
            requests[frame].append((local_row, t, row['center']))
    n_rows, n_frames = len(indices), wspec.total
    central = np.empty((n_rows, n_frames), dtype=np.uint8)
    fraction = np.empty((n_rows, n_frames), dtype=np.float32)
    component = np.empty((n_rows, n_frames), dtype=np.int32)
    partial = folder / 'partial.pt'
    start = -1
    if partial.exists():
        prev = torch.load(partial, map_location='cpu', weights_only=False)
        central, fraction, component, start = prev['ptm'], prev['fraction'], prev['component_size'], prev['frame']

    crystal_types = ann_cfg['ptm_crystal_types']
    ptm_cutoff = float(ann_cfg['ptm_rmsd_cutoff'])
    nearest = int(ann_cfg['nearest'])
    radius_A = float(ann_cfg['normalized_radius_A'])
    every = int(ann_cfg['checkpoint_every_frames'])
    margin = float(ann_cfg['checkpoint_margin_seconds'])
    begin = time.monotonic()

    for n, frame_idx in enumerate(sorted(requests)):
        if frame_idx <= start:
            continue
        if time.time() > deadline - margin:
            atomic_save(partial, dict(frame=start, ptm=central, fraction=fraction, component_size=component))
            return None
        req = requests[frame_idx]
        rr, tt, centers = np.asarray(req, dtype=np.int64).T
        selected = np.searchsorted(ids, centers)
        fr = traj[frame_idx]
        comps, ptm = structure_components(fr.positions, fr.box, ptm_cutoff=ptm_cutoff)
        clusters = comps[0]
        counts = np.bincount(clusters)
        counts[0] = 0
        dist, near = cKDTree(fr.positions, boxsize=fr.box).query(fr.positions[selected], k=nearest, workers=1)
        support = dist * length_factor < radius_A
        central[rr, tt] = ptm[selected]
        fraction[rr, tt] = (np.isin(ptm[near], crystal_types) * support).sum(1) / support.sum(1)
        component[rr, tt] = counts[clusters[selected]]
        start = frame_idx
        if n % every == 0:
            atomic_save(partial, dict(frame=frame_idx, ptm=central, fraction=fraction, component_size=component))

    packet = dict(
        indices=indices,
        ptm=torch.from_numpy(central),
        crystal=torch.from_numpy(np.isin(central, crystal_types)),
        fraction=torch.from_numpy(fraction),
        component_size=torch.from_numpy(component),
    )
    atomic_save(folder / 'labels.pt', packet)
    receipt = dict(rows=len(indices), seconds=time.monotonic() - begin)
    write_json(marker, receipt)
    partial.unlink(missing_ok=True)
    return receipt


def annotate_native(c, deadline=float('inf')):
    wspec = window_spec(c)
    p = read(root(c) / 'technical/plan.json')
    source = read(resolve_path(c['source_run']) / 'technical/plan.json')
    ann = c['annotation']
    length_factor = source['config']['length_factor']
    marker = cache(c) / 'labels.json'
    if marker.exists():
        write_json(root(c) / 'technical/labels-complete.json', dict(state='complete'))
        return True
    grouped = defaultdict(list)
    for i, row in enumerate(p['rows']):
        grouped[row['source']].append(i)
    begin = time.monotonic()
    for item in p['sources']:
        key = item['key']
        res = _annotate_source_frames(
            item, p['rows'], grouped[key], wspec=wspec, ann_cfg=ann,
            length_factor=length_factor, folder=cache(c) / 'annotations' / key, deadline=deadline,
        )
        if res is None:
            return False
    result = dict(
        ptm=torch.empty(len(p['rows']), wspec.total, dtype=torch.uint8),
        crystal=torch.empty(len(p['rows']), wspec.total, dtype=torch.bool),
        fraction=torch.empty(len(p['rows']), wspec.total),
        component_size=torch.empty(len(p['rows']), wspec.total, dtype=torch.int32),
    )
    for key in grouped:
        pkt = torch.load(cache(c) / 'annotations' / key / 'labels.pt', map_location='cpu', weights_only=False)
        for field in result:
            result[field][pkt['indices']] = pkt[field]
    atomic_save(cache(c) / 'labels.pt', result)
    write_json(marker, dict(identity=digest([p['data_identity'], ann]), shape=[len(p['rows']), wspec.total], seconds=time.monotonic() - begin))
    write_json(root(c) / 'technical/labels-complete.json', dict(state='complete'))
    return True


def annotate_expanded_source(c, p, item, directory):
    wspec = window_spec(c)
    indices = [i for i, r in enumerate(p['rows']) if r['source'] == item['key']]
    return _annotate_source_frames(
        item, p['rows'], indices, wspec=wspec, ann_cfg=c['annotation'],
        length_factor=p['config']['length_factor'], folder=directory / 'annotations' / item['key'],
    )
