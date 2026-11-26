"""Local and full-cell structural descriptors: bond order, CNA, persistence packets, clustering."""
from functools import lru_cache
import hashlib
import math
from math import factorial
import os
from pathlib import Path

from numba import njit
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import sph_harm_y
import torch
from torch.utils.cpp_extension import load

from .alpha3d import alpha_persistence
from .ptm import ptm_labels

_GPU_CAP = 64


@lru_cache(None)
def _harmonic_norm():
    out = np.zeros((9, 9))
    for ell in range(9):
        for m in range(ell + 1):
            out[ell, m] = np.sqrt((2 * ell + 1) / (4 * np.pi) * factorial(ell - m) / factorial(ell + m))
    return out


@lru_cache(None)
def _wigner(ell):
    from sympy.physics.wigner import wigner_3j
    triples = [(a, b, -a - b) for a in range(-ell, ell + 1) for b in range(-ell, ell + 1) if abs(a + b) <= ell]
    return np.asarray(triples) + ell, np.array([float(wigner_3j(ell, ell, ell, *t)) for t in triples])


@njit(cache=True, nogil=True)
def harmonics(vectors, normalization):
    """Average Y_lm for l = 2, 4, 6, 8 across neighbor vectors."""
    q = np.zeros((4, len(vectors), 17), np.complex128)
    for i in range(len(vectors)):
        for j in range(vectors.shape[1]):
            x, y, z = vectors[i, j]
            radius = np.sqrt(x * x + y * y + z * z)
            cosine = min(1.0, max(-1.0, z / radius))
            sine = np.sqrt(max(0.0, 1.0 - cosine * cosine))
            phi = np.arctan2(y, x)
            phase = complex(np.cos(phi), np.sin(phi))
            phase_m = complex(1.0, 0.0)
            pmm = 1.0
            for m in range(9):
                if m:
                    pmm *= -(2 * m - 1) * sine
                    phase_m *= phase
                prev, curr = 0.0, pmm
                for ell in range(m, 9):
                    if ell > m:
                        nxt = ((2 * ell - 1) * cosine * curr - (ell + m - 1) * prev) / (ell - m)
                        prev, curr = curr, nxt
                    if ell >= 2 and ell % 2 == 0:
                        k = ell // 2 - 1
                        val = normalization[ell, m] * curr * phase_m
                        q[k, i, ell + m] += val
                        if m:
                            q[k, i, ell - m] += (-1 if m % 2 else 1) * val.conjugate()
    return q / vectors.shape[1]


@njit(cache=True, nogil=True)
def order_invariants(q, ix4, weight4, ix6, weight6):
    out = np.empty(40)
    offset = 0
    for k in range(4):
        ell = 2 * (k + 1)
        field = q[k, :, :2 * ell + 1]
        norm = np.sqrt((field.real**2 + field.imag**2).sum(axis=1))
        mean = np.zeros(2 * ell + 1, np.complex128)
        for i in range(len(field)):
            mean += field[i] / len(field)
        mean_norm = np.sqrt((mean.real**2 + mean.imag**2).sum())
        factor = np.sqrt(4 * np.pi / (2 * ell + 1))
        out[offset:offset + 4] = np.array([factor * norm[0], factor * mean_norm, factor * norm.mean(), factor * norm.std()])
        offset += 4
        if ell in (4, 6):
            indices, weights = (ix4, weight4) if ell == 4 else (ix6, weight6)
            for which in range(2):
                values = field[0] if which == 0 else mean
                mag = norm[0] if which == 0 else mean_norm
                total = complex(0.0, 0.0)
                for j in range(len(weights)):
                    a, b, c = indices[j]
                    total += values[a] * values[b] * values[c] * weights[j]
                out[offset] = total.real / max(mag**3, 1e-14)
                offset += 1
        coherence = np.zeros(len(field) - 1)
        for i in range(1, len(field)):
            for m in range(2 * ell + 1):
                coherence[i - 1] += (field[0, m].conjugate() * field[i, m]).real
            coherence[i - 1] /= max(norm[0], 1e-14) * max(norm[i], 1e-14)
        out[offset], out[offset + 1] = coherence.mean(), coherence.std()
        ordered = np.sort(coherence)
        for j, prob in enumerate((0.1, 0.5, 0.9)):
            at = (len(ordered) - 1) * prob
            lo, hi = int(np.floor(at)), int(np.ceil(at))
            out[offset + 2 + j] = ordered[lo] + (ordered[hi] - ordered[lo]) * (at - lo)
        offset += 5
    return out


@njit(cache=True, nogil=True)
def persistence_packet(pairs, dim, norm):
    out = np.zeros(27 if dim == 0 else 51)
    finite = pairs[np.isfinite(pairs[:, 1])]
    radii = np.sqrt(np.maximum(finite, 0.0))
    life = radii[:, 1] - radii[:, 0]
    total_life = max(life.sum(), 1e-14)
    spec_size = 12 if dim == 0 else 36
    for i in range(len(radii)):
        birth, death = radii[i]
        lt = life[i]
        ll = np.log1p(lt)
        out[1] += ll / norm
        out[2] += ll * ll / norm
        out[3] = max(out[3], ll)
        p = lt / total_life
        if p > 0:
            out[4] -= p * np.log(p)
        out[5] += np.log1p(birth) / norm
        out[6] += np.log1p(death) / norm
        if dim == 0:
            for j in range(12):
                out[7 + j] += np.exp(-0.5 * ((death - (0.6 + 2.4 * j / 11)) / 0.15) ** 2) / norm
        else:
            bk = np.empty(6)
            lk = np.empty(6)
            for j in range(6):
                bk[j] = np.exp(-0.5 * ((birth - (0.6 + 3.4 * j / 5)) / 0.25) ** 2)
                lk[j] = np.exp(-0.5 * ((lt - 1.5 * j / 5) / 0.15) ** 2)
            w = np.tanh(lt) / norm
            for j in range(6):
                for k in range(6):
                    out[7 + 6 * j + k] += bk[j] * lk[k] * w
        for j in range(8):
            alpha = 0.75 + 0.5 * j
            out[7 + spec_size + j] += 0.25 * (1 + np.tanh((alpha - birth) / 0.1)) * (1 + np.tanh((death - alpha) / 0.1)) / norm
    out[0] = len(radii) / norm
    return out


@njit(cache=True)
def _longest_chain(graph):
    n = len(graph)
    best = 0
    nodes = np.zeros(n + 1, np.int64)
    nxt_nbr = np.zeros(n + 1, np.int64)
    for start in range(n):
        depth = 0
        nodes[0] = start
        nxt_nbr[0] = 0
        visited = 1 << start
        while depth >= 0:
            cur = nodes[depth]
            nxt = nxt_nbr[depth]
            if nxt == n:
                visited &= ~(1 << cur)
                depth -= 1
                continue
            nxt_nbr[depth] += 1
            if not graph[cur, nxt]:
                continue
            if nxt == start and depth >= 2:
                best = max(best, depth + 1)
            elif not (visited & (1 << nxt)):
                depth += 1
                nodes[depth] = nxt
                nxt_nbr[depth] = 0
                visited |= 1 << nxt
                best = max(best, depth)
    return best


@njit(cache=True)
def cna_packet(distance, cutoff):
    bonded = (distance < cutoff) & (distance > 1e-8)
    sigs = np.array([[4, 2, 1], [4, 2, 2], [4, 4, 4], [6, 6, 6], [5, 5, 5], [5, 4, 4], [4, 3, 3]])
    counts = np.zeros(8)
    summaries = np.zeros(6)
    coord = 0
    for j in range(1, len(distance)):
        if not bonded[0, j]:
            continue
        coord += 1
        common = np.where(bonded[0] & bonded[j])[0]
        n = len(common)
        graph = np.zeros((n, n), np.bool_)
        for a in range(n):
            for b in range(n):
                graph[a, b] = bonded[common[a], common[b]]
        edges = graph.sum() // 2
        longest = _longest_chain(graph)
        idx = 7
        for k in range(7):
            if n == sigs[k, 0] and edges == sigs[k, 1] and longest == sigs[k, 2]:
                idx = k
        counts[idx] += 1
        summaries += np.array([n, edges, longest, n * n, edges * edges, longest * longest])
    if coord:
        counts /= coord
        summaries /= coord
    return np.concatenate((np.array([coord]), counts, summaries))


@lru_cache(None)
def order_column_names():
    names = []
    for ell in (2, 4, 6, 8):
        names.extend(f'bond_order/l{ell}_{s}' for s in ('q', 'qbar', 'neighbor_q_mean', 'neighbor_q_std'))
        if ell in (4, 6):
            names.extend(f'bond_order/l{ell}_{s}' for s in ('w', 'wbar'))
        names.extend(f'bond_order/l{ell}_coherence_{s}' for s in ('mean', 'std', 'q10', 'q50', 'q90'))
    return tuple(names)


@lru_cache(None)
def topology_column_names():
    names = []
    for n in (32, 80):
        for dim in (0, 1, 2):
            prefix = f'tda/n{n}_h{dim}'
            names.extend(f'{prefix}_{s}' for s in ('count', 'loglife_sum', 'loglife_sq', 'loglife_max', 'entropy', 'logbirth_sum', 'logdeath_sum'))
            names.extend(f'{prefix}_death{i}' for i in range(12)) if dim == 0 else names.extend(f'{prefix}_image{i}' for i in range(36))
            names.extend(f'{prefix}_betti{a:.2f}' for a in np.linspace(0.75, 4.25, 8))
    return tuple(names)


def _bond_order_patch(x):
    dist = cdist(x, x)
    centers = np.arange(min(13, len(x)))
    near = np.argsort(dist[centers], axis=1)[:, 1:13]
    vecs = x[near] - x[centers, None]
    q = harmonics(vecs, _harmonic_norm())
    sens = np.any(np.sum(q.real**2 + q.imag**2, axis=2) < 1e-16, axis=1)
    if sens.any():
        r = np.linalg.norm(vecs, axis=-1)
        theta = np.arccos(np.clip(vecs[..., 2] / r, -1.0, 1.0))
        phi = np.arctan2(vecs[..., 1], vecs[..., 0])
        for k in np.flatnonzero(sens):
            ell = 2 * (k + 1)
            q[k, :, :2 * ell + 1] = sph_harm_y(ell, np.arange(-ell, ell + 1)[:, None, None], theta, phi).mean(-1).T
    return order_invariants(q, *_wigner(4), *_wigner(6))


def patch_descriptors(clouds, *, selected_columns=None, alpha_backend='auto', threads=1):
    """Compute bond-order (40) + alpha-persistence TDA descriptors for a batch of local patches."""
    pts = np.asarray(clouds, dtype=np.float64)
    bo_names = order_column_names()
    tda_names = topology_column_names()
    bo = np.stack([_bond_order_patch(p) for p in pts])

    if selected_columns is None:
        tda = alpha_persistence(pts, threads=threads, backend=alpha_backend)
        return np.concatenate((bo, tda), axis=-1), list(bo_names + tda_names)

    bo_lookup = {n: i for i, n in enumerate(bo_names)}
    tda_lookup = {n: i for i, n in enumerate(tda_names)}
    bo_idx = [bo_lookup[n] for n in selected_columns if n in bo_lookup]
    tda_idx = [tda_lookup[n] for n in selected_columns if n in tda_lookup]
    tda = alpha_persistence(pts, indices=tda_idx, threads=threads, backend=alpha_backend) if tda_idx else np.empty((len(pts), 0))
    return np.concatenate((bo[:, bo_idx], tda), axis=-1), list(selected_columns)


@njit
def components(solid, edges, minimum):
    """Union-find connected components ordered by first atom, filtering size < minimum."""
    parent = np.arange(len(solid), dtype=np.int32)
    sizes = np.ones(len(solid), np.int32)
    for edge in range(len(edges)):
        a, b = edges[edge]
        if not solid[a] or not solid[b]:
            continue
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        if a == b:
            continue
        if sizes[a] < sizes[b]:
            a, b = b, a
        parent[b] = a
        sizes[a] += sizes[b]
    names = np.zeros(len(solid), np.int32)
    labels = np.zeros(len(solid), np.int32)
    count = 0
    for atom in range(len(solid)):
        if not solid[atom]:
            continue
        root = atom
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = parent[root]
        if sizes[root] < minimum:
            continue
        if names[root] == 0:
            count += 1
            names[root] = count
        labels[atom] = names[root]
    return labels


@njit(error_model='numpy')
def bond_correlations(harmonics_arr, ql, pairs):
    result = np.empty(len(pairs), np.float32)
    factor = np.float32(4 * np.pi / harmonics_arr.shape[1])
    for edge in range(len(pairs)):
        i, j = pairs[edge]
        val = np.float32(0)
        for m in range(harmonics_arr.shape[1]):
            a, b = harmonics_arr[i, m], harmonics_arr[j, m]
            val += a.real * b.real + a.imag * b.imag
        result[edge] = val * (factor / (ql[i] * ql[j]))
    return result


@lru_cache(maxsize=1)
def _cuda_structure_ext():
    path = Path(__file__).parent / 'gpu/kernels.cu'
    name = 'pcm_structure_' + hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return load(name, [str(path)], extra_cuda_cflags=['-O3', '--fmad=false'], verbose=False)


def structure_components(
    points,
    box,
    *,
    neighbor_cutoff=3.5,
    ptm_cutoff=0.1,
    min_atoms=4,
    bond_thresholds=(),
    backend='auto',
    device='cuda',
):
    """Full-cell PTM + optional coherent-bond connected components (CPU or CUDA)."""
    use_cuda = (backend == 'cuda') or (backend == 'auto' and torch.cuda.is_available())
    if use_cuda and bond_thresholds:
        native = _cuda_structure_ext()
        ptm, (qx, qb, neighbors, degree) = ptm_labels(
            points, box, ptm_cutoff, backend='cuda', neighbor_radius=2.0 * neighbor_cutoff,
            device=device, device_output=True, joint_cutoff=neighbor_cutoff,
        )
        n = len(points)
        h = torch.empty((n, 13, 2), device=device, dtype=torch.float32)
        q = torch.empty(n, device=device, dtype=torch.float32)
        native.harmonics(qx, qb, neighbors, degree, h, q)
        corr = torch.empty(neighbors.shape, device=device, dtype=torch.float32)
        native.correlations(neighbors, h, q, corr)
        crystal = (ptm >= 1) & (ptm <= 3)
        comps = [native.components(neighbors, crystal, None, 0.0, int(min_atoms)).cpu().numpy()]
        for thresh, req in bond_thresholds:
            mask = torch.empty_like(crystal)
            native.solid(neighbors, corr, float(thresh), int(req), mask)
            comps.append(native.components(neighbors, mask, corr, float(thresh), int(min_atoms)).cpu().numpy())
        return np.stack(comps), ptm.cpu().numpy()

    import freud
    freud.parallel.set_num_threads(int(os.environ.get('OVITO_THREAD_COUNT', '1')))
    ptm = ptm_labels(points, box, ptm_cutoff, backend='cuda' if use_cuda else 'ovito',
                     neighbor_radius=2.0 * neighbor_cutoff, device=device)
    system = (freud.box.Box(*box), np.asarray(points - np.asarray(box) / 2.0, np.float32))
    query = freud.locality.AABBQuery(*system)
    nlist = query.query(system[1], dict(r_max=float(neighbor_cutoff), exclude_ii=True)).toNeighborList()
    pairs = np.column_stack((nlist.query_point_indices, nlist.point_indices))
    crystal = np.isin(ptm, [1, 2, 3])
    comps = [components(crystal, pairs, int(min_atoms))]
    if bond_thresholds:
        order = freud.order.Steinhardt(l=6).compute(query, neighbors=nlist)
        corr = bond_correlations(order.particle_harmonics, order.ql, pairs)
        for thresh, req in bond_thresholds:
            acc = corr > float(thresh)
            solid = np.bincount(pairs[acc, 0], minlength=len(points)) >= int(req)
            comps.append(components(solid, pairs[acc], int(min_atoms)))
    return np.stack(comps), ptm
