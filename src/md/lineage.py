"""Config-driven crystal cluster and embryo lineage tracking across trajectory frames."""
from collections import Counter, defaultdict

import numpy as np
from numba import njit
from scipy.spatial import cKDTree


@njit
def overlap_counts(labels, indices, counts, touched):
    """Count nonzero successor component overlaps using reusable workspace."""
    size = 0
    for atom in indices:
        comp = labels[atom]
        if comp == 0:
            continue
        if counts[comp] == 0:
            touched[size] = comp
            size += 1
        counts[comp] += 1
    identifiers = np.sort(touched[:size])
    shared = np.empty(size, np.int64)
    for i in range(size):
        comp = identifiers[i]
        shared[i] = counts[comp]
        counts[comp] = 0
    return identifiers, shared


def _cluster_members(labels):
    nz = np.flatnonzero(labels)
    if not len(nz):
        return {}
    order = np.argsort(labels[nz], kind='stable')
    nz = nz[order]
    cids = labels[nz]
    cuts = np.flatnonzero(np.diff(cids)) + 1
    groups = np.split(nz, cuts)
    return {int(cids[s]): g for s, g in zip(np.r_[0, cuts], groups)}


def _periodic_centroid(points, box, indices):
    angles = 2.0 * np.pi * points[indices] / box
    cos_m, sin_m = np.cos(angles).mean(0), np.sin(angles).mean(0)
    center = np.mod(np.arctan2(sin_m, cos_m) * box / (2.0 * np.pi), box)
    return center, bool(np.any(np.hypot(cos_m, sin_m) < 0.1))


LINEAGE_DEFAULTS = dict(
    embryo_atoms=8,
    establishment_atoms=32,
    growth_atoms=64,
    minimum_shared_atoms=2,
    continuation_fraction=0.25,
    minor_parent_fraction=0.25,
    reset_ps=0.5,
    prehistory_ps=2.0,
    interface_distance_A=6.0,
    persistence_ps=0.5,
    thresholds=[8, 32, 64],
    durations_ps=[0.5],
)


def track_lineage(component_labels, times_ps, *, cfg=None, trajectory=None, atom_ids=None):
    """Track crystal cluster families, births, merges, splits, and fates across frames."""
    c = dict(LINEAGE_DEFAULTS, **(cfg or {}))
    times_ps = np.asarray(times_ps, dtype=np.float64)
    dt = float(np.median(np.diff(times_ps))) if len(times_ps) > 1 else 0.1
    t0 = float(times_ps[0])
    if atom_ids is None:
        atom_ids = trajectory.atom_ids if trajectory is not None else np.arange(1, len(component_labels[0]) + 1, dtype=np.int64)

    families, nodes, events, event_by_family, interactions, stats = {}, {}, [], {}, [], []
    next_family = next_node = 1

    def new_family(t, kind='root', founders=(), uncertain=False):
        nonlocal next_family
        fid = next_family
        next_family += 1
        families[fid] = dict(
            id=fid, kind=kind, founders=list(founders), record=None,
            first_seen=t, last_seen=t, last_n=0, starts={}, previous=None,
            established=False, uncertain_crystal=uncertain, ambiguous_loss=False,
            ended=False, interactions=0, fragments=0, inherited_established=False,
        )
        return fid

    def finish(fid, status, t, receiver=None):
        f = families[fid]
        if f['ended']:
            return
        f['ended'] = True
        e = f['record']
        if e is not None:
            e.update(
                terminal_status=status, terminal_time_ps=t, receiver_family=receiver,
                interaction_count=f['interactions'], fragmentation_count=f['fragments'],
            )
            est = e['establishment_confirmation_ps'] is not None
            e['fate'] = (
                'grew_then_dissolved' if status == 'dissolved' and e['growth_confirmation_ps'] is not None
                else 'dissolved' if status == 'dissolved'
                else 'absorbed_after_establishment' if status == 'absorbed' and est
                else 'absorbed_before_establishment' if status == 'absorbed'
                else 'coalesced_after_establishment' if status == 'coalesced' and est
                else 'coalesced_before_establishment' if status == 'coalesced'
                else 'documented_growth' if status == 'present_at_end' and e['growth_confirmation_ps'] is not None
                else status
            )

    for fi, (labels, t) in enumerate(zip(component_labels, times_ps)):
        t = float(t)
        groups = _cluster_members(labels)
        for fid, f in list(families.items()):
            if not f['ended'] and t - f['last_seen'] > dt + c['reset_ps'] + 1e-8:
                finish(fid, 'identity_unresolved' if f['ambiguous_loss'] else 'dissolved', f['last_seen'] + dt + c['reset_ps'])
        nodes = {nid: n for nid, n in nodes.items() if not families[n['family']]['ended'] and t - n['time'] <= dt + c['reset_ps'] + 1e-8}

        adjacent, gaps, weak_crystal, weak_counts = defaultdict(list), defaultdict(list), set(), Counter()
        ov_size = max(groups, default=0) + 1
        ws, touched = np.zeros(ov_size, np.int64), np.empty(ov_size, np.int32)
        for nid, n in nodes.items():
            ids, cnts = overlap_counts(labels, n['indices'], ws, touched)
            for cid, shared in zip(ids, cnts):
                if not cid:
                    continue
                cid, shared = int(cid), int(shared)
                rp, rc = shared / len(n['indices']), shared / len(groups[cid])
                if shared >= c['minimum_shared_atoms'] and max(rp, rc) >= c['continuation_fraction']:
                    edge = (nid, n['family'], shared, rp, rc)
                    (adjacent if abs(t - n['time'] - dt) < 1e-8 else gaps)[cid].append(edge)
                else:
                    weak_counts[cid] += 1
                    if families[n['family']]['established']:
                        weak_crystal.add(cid)

        parents = {cid: adjacent[cid] if adjacent[cid] else gaps[cid] for cid in groups}
        edges = sorted(((0 if adjacent[cid] else 1, -e[2], -min(e[3], e[4]), e[0], cid)
                        for cid, es in parents.items() for e in es))
        selected, used = {}, set()
        for _, _, _, nid, cid in edges:
            if nid not in used and cid not in selected:
                selected[cid] = nid
                used.add(nid)

        comp_family, merge_specs, prior_sizes = {}, {}, defaultdict(int)
        for n in nodes.values():
            if abs(t - n['time'] - dt) < 1e-8:
                prior_sizes[n['family']] += len(n['indices'])
        for cid in groups:
            es = parents[cid]
            if not es:
                comp_family[cid] = new_family(t, uncertain=cid in weak_crystal)
                continue
            chosen = selected.get(cid) or max(es, key=lambda e: (e[2], min(e[3], e[4]), -e[0]))[0]
            comp_family[cid] = nodes[chosen]['family']
            if not adjacent[cid]:
                continue
            weights = Counter()
            for _, fam, shared, _, _ in adjacent[cid]:
                weights[fam] += shared
            if len(weights) > 1:
                dominant = max(weights, key=lambda f: (weights[f], prior_sizes[f], -f))
                comp_family[cid] = dominant
                major = [
                    f for f in weights
                    if f == dominant
                    or (weights[f] >= c['embryo_atoms'] and weights[f] >= c['minor_parent_fraction'] * weights[dominant])
                    or families[f]['established']
                ]
                merge_specs[cid] = (dominant, major, weights)

        survivors = defaultdict(set)
        for cid, fid in comp_family.items():
            survivors[fid].add(cid)
        consumed, composite_for = set(), {}
        for cid, (dominant, major, weights) in merge_specs.items():
            distinct = [f for f in major if f not in consumed]
            est_in = [f for f in weights if families[f]['established']]
            if len(distinct) > 1:
                key = tuple(sorted(distinct))
                if key not in composite_for:
                    founders = sorted({a for f in distinct for a in (families[f]['founders'] or [f])})
                    composite_for[key] = new_family(t, 'composite', founders)
                receiver = composite_for[key]
                comp_family[cid] = receiver
                families[receiver]['established'] = bool(est_in)
                families[receiver]['inherited_established'] = bool(est_in)
            else:
                receiver = dominant
            for donor in weights:
                if donor == receiver:
                    continue
                has_other = bool(survivors[donor] - {cid})
                kind = 'fragment_transfer' if has_other else ('coalesced' if donor in distinct and len(distinct) > 1 else 'absorbed')
                if est_in and not families[donor]['established'] and not has_other:
                    kind = 'absorbed'
                if donor not in consumed:
                    families[donor]['interactions'] += 1
                    interactions.append(dict(
                        time_ps=t, frame=fi, component=cid, donor=donor, receiver=receiver, kind=kind,
                        shared_atoms=int(weights[donor]),
                    ))
                    if not has_other:
                        finish(donor, kind, t, receiver)
                        consumed.add(donor)
            families[receiver]['interactions'] += 1

        current = defaultdict(list)
        for cid, fid in comp_family.items():
            current[fid].append(cid)

        need_geom = trajectory is not None and any(
            families[fid]['record'] is None and max(len(groups[cid]) for cid in cids) >= c['embryo_atoms']
            for fid, cids in current.items()
        )
        old_crystal = x = box = None
        if need_geom:
            fr = trajectory[fi]
            x, box = fr.positions, fr.box
            est_idx = [groups[cid] for cid, fid in comp_family.items() if families[fid]['established']]
            old_crystal = cKDTree(x[np.concatenate(est_idx)], boxsize=box) if est_idx else None

        for fid, cids in current.items():
            f = families[fid]
            cid = max(cids, key=lambda q: len(groups[q]))
            indices = groups[cid]
            n = len(indices)
            if len(cids) > 1:
                f['fragments'] += 1
            if f['record'] is None and n >= c['embryo_atoms']:
                dist = float(old_crystal.query(x[indices], workers=1)[0].min()) if old_crystal is not None else None
                origin = (
                    'composite' if f['kind'] == 'composite'
                    else 'parent_present' if fi == 0
                    else 'unresolved_history' if t - t0 < c['prehistory_ps'] - 1e-8
                    else 'unresolved_crystal_connection' if f['uncertain_crystal']
                    else 'near_interface_emergence' if dist is not None and dist <= c['interface_distance_A']
                    else 'emergence_from_liquid'
                )
                center, ambig = _periodic_centroid(x, box, indices) if x is not None else (None, False)
                e = dict(
                    track=fid, record_kind=f['kind'], origin=origin,
                    is_birth_record=f['kind'] == 'root' and origin in ('emergence_from_liquid', 'near_interface_emergence'),
                    founder_families=f['founders'], first_time_ps=t, first_frame=fi,
                    first_members=atom_ids[indices].tolist(),
                    centroid_A=None if center is None else center.tolist(),
                    periodic_extent_ambiguous=ambig, nearest_established_crystal_A=dist,
                    peak_atoms=n, peak_time_ps=t, peak_frame=fi,
                    establishment_confirmation_ps=None, embryo_confirmation_ps=None,
                    growth_confirmation_ps=None, milestones={},
                    terminal_status=None, terminal_time_ps=None, fate=None, receiver_family=None,
                )
                f['record'] = e
                events.append(e)
                event_by_family[fid] = e

            e = f['record']
            if e is not None:
                if n > e['peak_atoms']:
                    e.update(peak_atoms=n, peak_time_ps=t, peak_frame=fi)
                for thresh in c['thresholds']:
                    if n < thresh:
                        f['starts'].pop(thresh, None)
                        continue
                    if f['previous'] is None or abs(t - f['previous'] - dt) > 1e-8:
                        f['starts'][thresh] = t
                    start = f['starts'].setdefault(thresh, t)
                    for dur in c['durations_ps']:
                        key = f'{thresh}@{dur:g}ps'
                        if key not in e['milestones'] and t - start >= dur - 1e-8:
                            e['milestones'][key] = dict(start_ps=start, confirmation_ps=t)
                            if dur == c['persistence_ps']:
                                if thresh == c['embryo_atoms']:
                                    e['embryo_confirmation_ps'] = t
                                if thresh == c['establishment_atoms']:
                                    e['establishment_confirmation_ps'] = t
                                    f['established'] = True
                                if thresh == c['growth_atoms']:
                                    e['growth_confirmation_ps'] = t
            if fi == 0 and n >= c['establishment_atoms']:
                f['established'] = True
            f.update(last_seen=t, last_n=n, previous=t)

        updated, touched_ids = {}, set()
        sel_nodes = set(selected.values())
        for cid, fid in comp_family.items():
            nid = selected.get(cid)
            if nid is None or nid in touched_ids:
                nid = next_node
                next_node += 1
            touched_ids.add(nid)
            updated[nid] = dict(family=fid, indices=groups[cid], time=t)
            for old_nid, *_ in adjacent[cid]:
                if old_nid not in sel_nodes:
                    nodes.pop(old_nid, None)
        nodes.update(updated)
        ended = {fid for fid, f in families.items() if f['ended']}
        nodes = {nid: n for nid, n in nodes.items() if n['family'] not in ended}
        for fid in ended:
            del families[fid]
        stats.append(dict(
            frame=fi, time_ps=t, tracked_atoms=int(np.count_nonzero(labels)),
            largest_cluster=max(map(len, groups.values()), default=0),
            active_families=len(families), events=len(events),
        ))

    last = float(times_ps[-1])
    for fid, f in list(families.items()):
        reset = f['last_seen'] + dt + c['reset_ps']
        status = 'dissolved' if reset <= last + 1e-8 else ('present_at_end' if abs(last - f['last_seen']) < 1e-8 else 'right_censored')
        finish(fid, status, reset if status == 'dissolved' else last)

    return dict(events=events, interactions=interactions, trajectory=stats)
