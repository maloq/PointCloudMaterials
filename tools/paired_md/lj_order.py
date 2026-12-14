"""Reproduce the earlier soft core-mass observable from time-averaged LJ coordinates."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit
from numba import njit
from fibwm.fields import SH_NORMS


@njit(cache=True)
def q6_vectors(x, box, neighbors, dist, weights):
    # Racah normalization gives unit length for an individual bond.
    q = np.zeros((len(x), 13))
    factor = np.sqrt(4 * np.pi / 13)
    for i in range(len(x)):
        for k in range(neighbors.shape[1]):
            j = neighbors[i, k]
            delta = x[j] - x[i]
            dx, dy, z = (delta - box * np.rint(delta / box)) / dist[i, k]
            p = 1.0
            c, s = 1.0, 0.0
            for m in range(7):
                if m:
                    c, s = c * dx - s * dy, c * dy + s * dx
                    p *= 2 * m - 1
                last, y = 0.0, p
                for ell in range(m + 1, 7):
                    last, y = y, ((2 * ell - 1) * z * y - (ell + m - 1) * last) / (ell - m)
                v = weights[i, k] * y * factor * SH_NORMS[6, m]
                if not m:
                    q[i, 0] += v
                else:
                    q[i, 2 * m - 1] += np.sqrt(2.0) * c * v
                    q[i, 2 * m] += np.sqrt(2.0) * s * v
    return q


def masses(pos, box):
    box = np.asarray(box, dtype=np.float64)
    x = pos.astype(float) % box
    distances, idx = cKDTree(x, boxsize=box).query(x, k=19)
    d, idx = distances[:, 1:], idx[:, 1:]
    w = expit((1.40 - d) / 0.04)
    total = w.sum(1, keepdims=True)
    q = q6_vectors(x, box, idx, d, w) / total
    norm = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1.0e-8)
    cos = np.einsum("ni,nki->nk", norm, norm[idx])
    xi = (w * expit((cos - 0.50) / 0.05)).sum(1)
    local = (q + np.einsum("nk,nki->ni", w, q[idx])) / (1.0 + total)
    score = np.linalg.norm(local, axis=1)
    core = expit((xi - 6.5) / 0.5) * expit((score - 0.40) / 0.02)
    pre = (1 - core) * expit((score - 0.27) / 0.02)
    active = core + pre > 0.5
    if not active.any():
        return core.sum(), pre.sum()
    i, k = np.nonzero(active[:, None] & active[idx] & (d < 1.40))
    adj = coo_matrix((np.ones(len(i)), (i, idx[i, k])), shape=(len(x), len(x)))
    _, labels = connected_components(adj, directed=False)
    sums = np.stack([np.bincount(labels, weights=v * active) for v in (core, pre)])
    return tuple(sums[:, sums.sum(0).argmax()])
