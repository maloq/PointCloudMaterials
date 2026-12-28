"""Tensor-only periodic field projection. Distances and reductions use FP64.

Frame indices are folded into cell, atom and site indices. Chunking bounds
temporary storage independently of trajectory length. No dense atom graph.
"""
import math
from functools import lru_cache

import torch

from .fields import PITCH, SH_NORMS, SIGMA, WIDTH
from . import velocity


def _double(x, device=None):
    return torch.as_tensor(x, device=device, dtype=torch.float64)


def boxes_for(boxes, x):
    b = _double(boxes, x.device)
    if b.ndim == 3:
        diagonal = b.diagonal(dim1=-2, dim2=-1)
        if not torch.equal(b, torch.diag_embed(diagonal)):
            raise ValueError("Triclinic boxes are unsupported")
        b = diagonal
    if b.shape == (3,):
        b = b.expand(len(x), 3)
    if (b.shape != (len(x), 3) or x.ndim != 3 or x.size(-1) != 3
            or not torch.isfinite(b).all() or (b <= 0).any() or not torch.isfinite(x).all()):
        raise ValueError("Invalid positions or periodic box")
    return b


def minimum_image(d, box):
    return d - box * (d / box).round()


def estimate_r0(positions, box, *, device=None):
    """Same 512 probes, four neighbors and even-sample median as fields.estimate_r0."""
    x = _double(positions, device)
    b = boxes_for(_double(box, x.device)[None], x[None])[0]
    x = x % b
    n = len(x)
    if n < 2:
        raise ValueError("At least two atoms required")
    if n > 512:
        # Stable least-significant-key first matches fields' (x, y, z) lexsort.
        for axis in (2, 1, 0):
            x = x[x[:, axis].argsort(stable=True)]
    k = min(n, 512)
    # Match the float64 linspace followed by integer truncation in NumPy.
    ids = (torch.arange(k, device=x.device, dtype=x.dtype) * ((n - 1) / (k - 1))).long()
    ids[-1] = n - 1
    probes = x[ids]
    best = x.new_full((k, 5), torch.inf)
    for tile in x.split(1024):
        d2 = minimum_image(tile[None] - probes[:, None], b).square().sum(-1)
        best = torch.cat((best, d2), 1).topk(5, largest=False).values
    mid = best[:, 1:].flatten().sort().values[2*k-1:2*k+1]
    return mid.sqrt().mean().item()


@lru_cache(maxsize=32)
def _stencil(radius, side, device):
    # At small sides the positive and negative endpoints can be the same image.
    a = torch.arange(-radius, min(radius + 1, side - radius), device=device)
    return torch.cartesian_prod(a, a, a)


def cell_id(ijk, side):
    i, j, k = ijk.unbind(-1)
    return (i * side + j) * side + k


def pairs(x, boxes, cutoff):
    """Unique unordered bonds for wrapped [frames,N,3] positions.

    Each frame can have a different box and cutoff. Use a common cell
    count with all cell edges >= cutoff, and ragged, sorted occupancy lists.
    """
    frames, n, _ = x.shape
    cut = _double(cutoff, x.device).expand(frames)
    g = max(1, min(int((boxes.amin(1) / cut).amin()), math.ceil(n ** (1/3))))
    ijk = ((x / boxes[:, None] * g).floor().long() % g).flatten(0, 1)
    base = torch.arange(frames, device=x.device).repeat_interleave(n) * g**3
    keys = cell_id(ijk, g) + base
    order = keys.argsort(stable=True)
    counts = torch.zeros(frames*g**3, dtype=torch.long, device=x.device)
    counts.scatter_add_(0, keys, torch.ones_like(keys))
    end = counts.cumsum(0)
    offset = _stencil(1, g, x.device)
    cells = cell_id((ijk[:, None] + offset) % g, g) + base[:, None]
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order), device=x.device)
    start = torch.maximum((end - counts)[cells], rank[:, None] + 1)
    sizes = (end[cells] - start).clamp_min_(0).flatten()
    rows = torch.repeat_interleave(sizes)
    i = rows // len(offset)
    ix = torch.arange(len(rows), device=x.device) + (start.flatten() - sizes.cumsum(0) + sizes)[rows]
    j = order[ix]
    flat = x.flatten(0, 1)
    frame = i // n
    d = minimum_image(flat[j] - flat[i], boxes[frame])
    d2 = d.square().sum(-1)
    keep = (d2 <= cut.square()[frame]).nonzero().flatten()
    i, j, d = i[keep], j[keep], d[keep]
    return torch.minimum(i, j), torch.maximum(i, j), torch.where((i < j)[:, None], d, -d)


def harmonics(d, degrees=(1, 2, 3, 4, 6)):
    """Real m=-ell..ell. Absorb sin(theta)^m exp(i*m*phi) into (x+i*y)^m."""
    x, y, z = (d / d.norm(dim=-1, keepdim=True)).unbind(-1)
    re, im = torch.ones_like(x), torch.zeros_like(y)
    channels = {}
    for m in range(7):
        if m:
            re, im = re*x - im*y, im*x + re*y
        prev, cur = 0., (-1)**m * math.prod(range(1, 2*m, 2))
        for ell in range(m, 7):
            if ell > m:
                prev, cur = cur, ((2*ell-1)*z*cur - (ell+m-1)*prev) / (ell-m)
            if ell in degrees:
                v = float(SH_NORMS[ell, m]) * cur
                if m:
                    v = math.sqrt(2.) * v
                    channels[ell, -m] = v * im
                    channels[ell, m] = v * re
                else:
                    channels[ell, 0] = v
    return torch.stack([channels[l, m] for l in degrees for m in range(-l, l+1)], -1)


def bond_order(size, i, j, d, degrees=(1, 2, 3, 4, 6)):
    # Coincident pairs are present in query_pairs but have no direction or degree.
    valid = d.square().sum(-1) > 1e-16
    y = harmonics(torch.where(valid[:, None], d, 1.), degrees) * valid[:, None]
    parity = y.new_tensor([(-1)**l for l in degrees for _ in range(2*l+1)])
    q = y.new_zeros(size, y.size(1))
    q.index_add_(0, i, y)
    q.index_add_(0, j, y * parity)
    degree = y.new_zeros(size, 1)
    ids = torch.cat((i, j))
    degree.index_add_(0, ids, valid.to(y.dtype).repeat(2)[:, None])
    return q / degree.clamp_min(1), degree


def _chemistry(types, x, i, j, d, cutoff):
    frames, n = x.shape[:2]
    chem = x.new_zeros(frames * n, 2)
    if types is None:
        return chem
    types = torch.as_tensor(types, device=x.device)
    if types.shape != (n,):
        raise ValueError("Expected one type per atom")
    low, high = torch.aminmax(types)
    if low == high:
        return chem
    chem[:, 0] = (2 * (types.float() / high.long().clamp_min(1)) - 1).repeat(frames)
    d2 = d.square().sum(-1)
    valid = (d2 > 1e-16) & (d2 < cutoff**2)
    unlike = valid & (types[i % n] != types[j % n])
    counts = x.new_zeros(frames * n, 2)
    edges = torch.stack((valid, unlike), 1).to(x.dtype)
    counts.index_add_(0, i, edges)
    counts.index_add_(0, j, edges)
    chem[:, 1] = counts[:, 1] / counts[:, 0].clamp_min(1)
    return chem


def _aggregate(x, b, obs, g, r0, sigma, chem_fields=False, vel_fields: bool = False):
    frames, n, _ = x.shape
    length = b.amin(1)
    radius = length/g if sigma is None else (.49 * length).clamp_max(2.75*sigma)
    reach = 1 if sigma is None else math.floor(.5 + float((radius*g/length).amax()))
    offset = _stencil(reach, g, x.device)
    # Limit the dense candidate stencil, including for large explicit sides.
    block = max(1, 1_000_000 // len(offset))
    sums = x.new_zeros(frames*g**3, obs.size(1)+2)
    flat = x.flatten(0, 1)
    for lo in range(0, len(flat), block):
        pos = flat[lo:lo+block]
        frame = torch.arange(lo, lo+len(pos), device=x.device) // n
        box = b[frame]
        cell = (pos / box * g).floor().long()
        sites = (cell[:, None] + offset) % g
        diff = minimum_image((sites.to(x.dtype) + .5) / g * box[:, None] - pos[:, None], box[:, None])
        if sigma is None:
            # The compact support is one voxel along each axis. This also
            # covers voxel corners in elongated orthorhombic boxes.
            diff = diff * (length[frame, None] / box)[:, None]
        d2 = diff.square().sum(-1)
        atom, ix = (d2 <= radius[frame, None].square()).nonzero(as_tuple=True)
        dst = cell_id(sites[atom, ix], g) + frame[atom]*g**3
        dist = d2[atom, ix].sqrt()
        if sigma is None:
            w = (1 - (dist / radius[frame[atom]]).square()).clamp_min_(0).square()
        else:
            w = (-.5 * (dist/sigma).square()).exp()
        norm = x.new_zeros(len(pos)).index_add_(0, atom, w)
        if (norm <= 0).any():
            raise ValueError("Uncovered atom")
        sums[:, 0].index_add_(0, dst, w / norm[atom])
        sums[:, 1].index_add_(0, dst, w)
        for a, s, weight in zip(atom.split(131072), dst.split(131072), w.split(131072)):
            sums[:, 2:].index_add_(0, s, weight[:, None] * obs[lo+a])
    den = sums[:, 1:2]
    avg = sums[:, 2:] / torch.where(den > 0, den, 1.)
    rho = sums[:, 0].view(frames, -1) * ((g*r0)**3 / b.prod(1))[:, None]
    coord, msd, second, other = avg[:, :43].split((1, 1, 1, 40), -1)
    end = 45 if chem_fields else 43
    extras = [avg[:, 43:end]] if chem_fields else []
    if vel_fields:
        extras.append(velocity.collective_moments(avg[:, end:]))
    obs = torch.cat((coord-3, rho.reshape(-1, 1), msd.log1p(),
                     (second-coord.square()).clamp_min_(0), *extras, 3*other), -1)
    if not vel_fields and avg.size(-1) > end:
        obs = torch.cat((obs, velocity.moments(avg[:, end:])), -1)
    return obs


def _project(x, prev, b, r0, g, velocities=None, *, types=None, chem_fields: bool = False,
             vel_fields: bool = False):
    if g < 3 or not math.isfinite(r0) or r0 <= 0:
        raise ValueError("Invalid grid or bond scale")
    if vel_fields and (velocities is None or velocities.shape != x.shape
                       or not torch.isfinite(velocities).all()):
        raise ValueError("Expected finite aligned velocities")
    x = x % b[:, None]
    dx = minimum_image(x - prev % b[:, None], b[:, None])
    dx = ((dx - dx.mean(1, keepdim=True))/r0).flatten(0, 1)
    bonds = pairs(x, b, 1.32*r0)
    q, degree = bond_order(len(dx), *bonds)
    chemistry = (_chemistry(types, x, *bonds, 1.32*r0),) if chem_fields else ()
    coord = degree * float(SH_NORMS[0, 0])
    obs = torch.cat((coord, dx.square().sum(1, keepdim=True), coord.square(), q,
                     -dx[:, 1:2], dx[:, 2:], -dx[:, :1], *chemistry), 1)
    if velocities is not None:
        products = (velocity.collective_products(velocities, *bonds) if vel_fields
                    else velocity.products(velocities).flatten(0, 1))
        obs = torch.cat((obs, products), 1)
    del bonds
    values = [_aggregate(x, b, obs, g, r0, s, chem_fields, vel_fields) for s in (None, SIGMA*r0)]
    return torch.stack(values, 1).view(len(x), g**3, 2, -1).float()


def project(pos, prev, box, r0, g, *, device=None, types=None, chem_fields: bool = False,
            vel=None, vel_fields: bool = False):
    """One field. prev is already expressed in the current box."""
    x = _double(pos, device)[None]
    b = boxes_for(_double(box, x.device)[None], x)
    v = _double(vel, x.device)[None] if vel_fields and vel is not None else None
    return _project(x, _double(prev, x.device)[None], b, r0, g, v,
                    types=types, chem_fields=chem_fields, vel_fields=vel_fields)[0]


def frame_batch(x, batch_frames, atom_budget):
    if atom_budget is None:
        gib = torch.cuda.get_device_properties(x.device).total_memory / 2**30 if x.is_cuda else 0
        atom_budget = 262144 if gib >= 24 else 131072 if gib >= 16 else 8192
    return min(batch_frames, max(1, atom_budget // x.size(1)))


def project_trajectory(positions, boxes, *, r0=None, side=None, pitch=PITCH,
                       batch_frames=64, device="cuda", frames=None, velocities=None, atom_budget=None,
                       types=None, chem_fields: bool = False, vel_fields: bool = False):
    """Return fields on device. Default reference is frame zero.

    Optionally select raw frame IDs, each paired with its actual predecessor.
    data.prepare supplies the last observed history frame's scale and grid.
    Velocities supply six dynamic scalars or, by default, nine input-only features.
    """
    x = _double(positions, device)
    b = boxes_for(boxes, x)
    if len(x) < 2 or batch_frames < 1:
        raise ValueError("Need consecutive frames and a positive batch size")
    if r0 is None:
        r0 = estimate_r0(x[0], b[0])
    if side is None:
        side = round(float(b[0].prod() ** (1/3)) / (r0*pitch))
    ids = (torch.arange(1, len(x), device=x.device) if frames is None
           else torch.as_tensor(frames, device=x.device, dtype=torch.long))
    if not len(ids) or ids.min() < 1 or ids.max() >= len(x):
        raise ValueError("Invalid raw frame selection")
    size = frame_batch(x, batch_frames, atom_budget)
    if velocities is not None:
        velocities = _double(velocities, device)
        if velocities.shape != x.shape:
            raise ValueError("Velocities must match raw positions")
    width = WIDTH + 2 * chem_fields
    if velocities is not None:
        width += velocity.COLLECTIVE_WIDTH if vel_fields else velocity.WIDTH
    out = x.new_empty((len(ids), side**3, 2, width), dtype=torch.float32)
    for k, idx in enumerate(ids.split(size)):
        prev = x[idx-1] / b[idx-1, None] * b[idx, None]
        v = None if velocities is None else velocities[idx]
        out[k*size:k*size+len(idx)] = _project(x[idx], prev, b[idx], r0, side, v,
                                                types=types, chem_fields=chem_fields, vel_fields=vel_fields)
    return out
