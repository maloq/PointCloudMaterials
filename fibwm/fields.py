"""Two overlapping radial measurements on a periodic orthorhombic box."""

import math

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree


def estimate_r0(pos, box):
    """Median of the four nearest distances around up to 512 atoms, in angstroms."""
    x = np.mod(pos.astype(float), box)
    distances, _ = cKDTree(x, boxsize=box).query(
        x[np.linspace(0, len(x) - 1, min(len(x), 512), dtype=int)], k=5
    )
    return float(np.median(distances[:, 1:]))


def harmonic_norms():
    norms = np.zeros((7, 7))
    for ell in range(7):
        for m in range(ell + 1):
            norms[ell, m] = math.sqrt(
                (2 * ell + 1) * math.factorial(ell - m) / (4 * math.pi * math.factorial(ell + m))
            )
    return norms


SH_NORMS = harmonic_norms()


def canonicalize_field_38(q):
    x = np.concatenate((q[..., :25], q[..., 36:49]), -1)
    x[..., 0] -= 3
    x[..., 1:] *= 3
    return x


@njit(cache=True)
def pair_harmonics(x, box, pairs, norms):
    sh = np.zeros((len(x), 49))
    degree = np.zeros(len(x), np.int64)
    for i, j in pairs:
        dx = x[j, 0] - x[i, 0]
        dy = x[j, 1] - x[i, 1]
        dz = x[j, 2] - x[i, 2]
        dx -= box[0] * np.rint(dx / box[0])
        dy -= box[1] * np.rint(dy / box[1])
        dz -= box[2] * np.rint(dz / box[2])
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length <= 1e-8:
            continue
        degree[i] += 1
        degree[j] += 1
        ct = min(1.0, max(-1.0, dz / length))
        st = math.sqrt(max(0.0, 1.0 - ct * ct))
        phi = math.atan2(dy, dx)
        re, im = 1.0, 0.0
        cr, si = math.cos(phi), math.sin(phi)
        pmm = 1.0
        for m in range(7):
            if m:
                pmm *= -(2 * m - 1) * st
                re, im = re * cr - im * si, im * cr + re * si
            prev, curr = 0.0, pmm
            for ell in range(m, 7):
                if ell > m:
                    prev, curr = (
                        curr,
                        ((2 * ell - 1) * ct * curr - (ell + m - 1) * prev) / (ell - m),
                    )
                if ell == 0 or ell == 5:
                    continue
                center = ell * ell + ell
                val = norms[ell, m] * curr
                parity = 1 if ell % 2 == 0 else -1
                if m == 0:
                    sh[i, center] += val
                    sh[j, center] += parity * val
                else:
                    a = math.sqrt(2.0) * val * re
                    b = math.sqrt(2.0) * val * im
                    sh[i, center + m] += a
                    sh[j, center + m] += parity * a
                    sh[i, center - m] += b
                    sh[j, center - m] += parity * b
    for i in range(len(x)):
        if degree[i]:
            sh[i, 1:] /= degree[i]
            sh[i, 0] = degree[i] * norms[0, 0]
    return sh


# Channels 0:4 are scalars. The displacement uses the real l=1 convention (-y,z,-x).
WIDTH = 44
SCALES = 2
PITCH = 1.52
SUPPORT = 1.0
SIGMA = 1.25


def grid(box, r0, pitch=PITCH):
    """Choose centers once, from the last frame of the initial history."""
    box = np.asarray(box, dtype=float)
    if box.shape != (3,) or not np.isfinite(box).all() or not np.allclose(box, box[0]):
        raise ValueError("Expected a finite cubic box")
    if min(box[0], r0, pitch) <= 0 or not np.isfinite([r0, pitch]).all():
        raise ValueError("Invalid spatial scale")
    side = round(float(box[0] / (r0 * pitch)))
    if side < 5:
        raise ValueError("Box too small for periodic neighborhoods")
    return side, float(box[0] / (side * r0))


def centers(g):
    return (np.indices((g, g, g)).reshape(3, -1).T + 0.5) / g


def compact(d_over_radius):
    return np.maximum(1.0 - d_over_radius**2, 0.0) ** 2


def weights(pos, box, g, *, sigma=None, support=SUPPORT, shift=(0.0, 0.0, 0.0)):
    """Sparse center x atom weights. Distances use the minimum periodic image."""
    box = np.asarray(box, dtype=float)
    if box.shape != (3,) or not np.isfinite(box).all() or box.min() <= 0:
        raise ValueError("Invalid periodic box")
    if g < 3 or not np.sqrt(0.75) < support < g / 2:
        raise ValueError("Compact radius must cover cell corners without duplicate images")
    sites = (centers(g) + np.asarray(shift) / g) % 1.0
    x = np.mod(np.asarray(pos, dtype=float), box)
    x = np.where(x == box, 0.0, x)
    if sigma is None:
        # Compact support spans one voxel per axis, even in an elongated box.
        x = x / box
        box = np.ones(3)
        radius = support / g
    else:
        radius = min(2.75 * sigma, 0.49 * box.min())
    tree = cKDTree(x, boxsize=box)
    pairs = cKDTree(sites * box, boxsize=box).sparse_distance_matrix(
        tree, radius, output_type="coo_matrix"
    )
    d = pairs.data
    kernel = compact(d / radius) if sigma is None else np.exp(-0.5 * (d / sigma) ** 2)
    return coo_matrix((kernel, (pairs.row, pairs.col)), shape=(g**3, len(x))).tocsr()


def partition(w):
    """Column sums equal one, so each atom contributes its mass exactly once."""
    sums = np.asarray(w.sum(axis=0)).ravel()
    if not (np.isfinite(sums) & (sums > 0)).all():
        raise ValueError("Uncovered atom")
    return w.multiply(1.0 / sums).tocsr()


def project(pos, prev, box, r0, g):
    """prev is expressed in the current box. Both scales share one set of bonds."""
    box = np.asarray(box, dtype=float)
    x = np.mod(np.asarray(pos, dtype=float), box)
    dx = x - np.mod(prev, box)
    dx -= box * np.rint(dx / box)
    dx = (dx - dx.mean(0)) / r0
    pairs = cKDTree(x, boxsize=box).query_pairs(1.32 * r0, output_type="ndarray")
    sh = pair_harmonics(x, box, pairs, SH_NORMS)
    obs = np.column_stack(
        (sh, np.einsum("ij,ij->i", dx, dx), sh[:, 0] ** 2, -dx[:, 1], dx[:, 2], -dx[:, 0])
    )
    values = []
    for sigma in (None, SIGMA * r0):
        w = weights(x, box, g, sigma=sigma)
        den = np.asarray(w.sum(axis=1)).ravel()
        avg = (w @ obs) / np.where(den > 0, den, 1.0)[:, None]
        raw = canonicalize_field_38(avg[:, :49])
        # Number density in r0 units uses mass-conserving weights. Angular
        # and kinematic averages are intensive, normalized within each sphere.
        counts = np.asarray(partition(w).sum(axis=1)).ravel()
        rho = counts * ((g * r0) ** 3 / box.prod())
        var = np.maximum(avg[:, 50] - avg[:, 0] ** 2, 0)
        values.append(
            np.column_stack(
                (raw[:, 0], rho, np.log1p(avg[:, 49]), var, raw[:, 1:], 3 * avg[:, 51:54])
            )
        )
    return np.stack(values, axis=1).astype(np.float32)
