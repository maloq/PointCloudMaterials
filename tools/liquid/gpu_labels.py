"""Causal Steinhardt crystal proxies for the local workflow.

These are bond-order labels, independent of the historical OVITO/PTM labels.
All graph indices are frame-local after flattening and unflattening batches.
"""
import math
import torch
from torch.nn.functional import normalize

from ._gpu_fields import bond_order, boxes_for, cell_id, frame_batch, pairs
from tools.liquid.edges import OFFSETS, device_neighbors, roots

COLUMNS = ("total", "tiny", "small", "large", "largest", "persistent", "core5")


def crystal_components(x, box, material):
    """Return component IDs, sizes and approximate phase (0 liquid, 1 FCC, 2 HCP, 3 BCC).

    Use the volume per atom of this frame only. FCC/HCP: first 12 neighbors
    (next shell at sqrt(2) r_nn). BCC: first 8+6 (second at 1.155 r_nn).
    q4 is weak in BCC, so q6 carries most of the coherence threshold.
    """
    if not material or not material.strip():
        raise ValueError("Expected a material name")
    bcc = material in ("Fe", "AlNi", "Ta", "W", "V", "Cr", "Mo", "Nb")
    frames, n, _ = x.shape
    size = frames*n
    spacing = (box.prod(1) / n).pow(1/3)
    nn = spacing * (math.sqrt(3) / 2**(2/3) if bcc else 2**(1/6))
    i, j, d = pairs(x, box, nn * (1.32 if bcc else 1.28))
    q, degree = bond_order(size, i, j, d, (4, 6))
    q4, q6 = q.split((9, 13), -1)

    def similarity(q):
        u = normalize(q, dim=1)
        return (u[i] * u[j]).sum(1)

    s6, s4 = similarity(q6), similarity(q4)
    coherent = (s6 > .65) & ((.9*s6 + .1*s4) > .62) & (d.square().sum(1) > 1e-16)
    bonds = torch.zeros(size, device=x.device, dtype=torch.long)
    bonds.index_add_(0, i, coherent.long())
    bonds.index_add_(0, j, coherent.long())
    solid = (bonds >= (8 if bcc else 7)) & (2*bonds >= degree[:, 0])
    linked = solid[i] & solid[j] & coherent
    root = roots(size, i[linked], j[linked])
    counts = torch.zeros_like(root).scatter_add_(0, root, solid.long())
    ids = torch.where(solid & (counts[root] >= 4), root % n + 1, 0)
    # Ideal rotational norms Q4: FCC .191, HCP .097, BCC .036.
    q4_norm = q4.norm(dim=1) * math.sqrt(4*math.pi/9)
    phase = torch.where(q4_norm < .066, 3, torch.where(q4_norm > .144, 1, 2))
    return tuple(v.view(frames, n) for v in (ids, counts, solid.long()*phase))


def _survival(history):
    """Exact five-ID tuples, compressed pairwise to avoid overflowing int64."""
    alive = (history > 0).all(-1)
    n = history.size(1)
    group = history[..., 0]
    for v in history.unbind(-1)[1:]:
        key, order = (group*(n+1) + v).sort(1)
        rank = torch.nn.functional.pad((key[:, 1:] != key[:, :-1]).long().cumsum(1), (1, 0))
        group = torch.empty_like(order).scatter_(1, order, rank)
    core = torch.zeros_like(group).scatter_add_(1, group, alive.long()).amax(1)
    return alive, core


def _local(x, box, side, ids, alive):
    frames, n = ids.shape
    sites = side**3
    cell = cell_id((x * side / box[:, None]).floor().long() % side, side)
    template = ids.new_zeros(frames, sites)
    count = template.scatter_add(1, cell, (ids > 0).long())
    common = template.scatter_add(1, cell, alive.long())
    # Choose the most frequent positive component in each voxel, then smallest ID.
    key = (cell + torch.arange(frames, device=x.device)[:, None]*sites)*(n+1) + ids
    key, freq = torch.unique(key[ids > 0], return_counts=True)
    priority = freq*(n+1) - key % (n+1)
    best = template.flatten().scatter_reduce(0, key // (n+1), priority, reduce="amax")
    comp = (-best % (n+1)).view(frames, sites)
    nbr = device_neighbors(side, x.device)
    links = (comp[..., None] > 0) & (comp[..., None] == comp[:, nbr])
    mask = (links.long() << torch.arange(len(OFFSETS), device=x.device)).sum(-1)
    return torch.stack((count, common, mask), -1)


def _targets(sizes, alive, core):
    tiny = (sizes * ((sizes >= 2) & (sizes < 4))).sum(1)
    small = (sizes * ((sizes >= 4) & (sizes < 30))).sum(1)
    large = (sizes * (sizes >= 30)).sum(1)
    largest = sizes.masked_fill(sizes < 4, 0).amax(1)
    return torch.stack((small+large, tiny, small, large, largest, alive.sum(1), core), 1)


@torch.no_grad()
def label_trajectories(positions_batch, boxes_batch, material, side, *, batch_frames=256,
                       atom_budget=1048576, device=None):
    """Return [replica, time, len(COLUMNS)] labels without voxel maps."""
    xyz = torch.as_tensor(positions_batch, device=device)
    boxes = torch.as_tensor(boxes_batch, device=xyz.device)
    if xyz.ndim != 4 or min(xyz.shape) < 1 or side < 3 or batch_frames < 1:
        raise ValueError("Invalid label geometry or batch size")
    replicas, steps, n, _ = xyz.shape
    if boxes.shape[:2] != (replicas, steps):
        raise ValueError("Expected one box per replica and frame")
    block = frame_batch(xyz[0], batch_frames, atom_budget)
    groups = []
    for paths, cells in zip(xyz.split(block), boxes.split(block), strict=True):
        count = len(paths)
        span = block // count
        past = torch.zeros(count, 4, n, dtype=torch.long, device=xyz.device)
        targets = []
        for x, box in zip(paths.split(span, 1), cells.split(span, 1), strict=True):
            x = x.flatten(0, 1).double()
            box = boxes_for(box.flatten(0, 1), x)
            ids, sizes, _ = crystal_components(x % box[:, None], box, material)
            # Unfold time before merging frame axes. Each window stays in its own replica.
            history = torch.cat((past, ids.view(count, -1, n)), 1)
            alive, core = _survival(history.unfold(1, 5, 1).flatten(0, 1))
            past = history[:, -4:]
            targets.append(_targets(sizes, alive, core).view(count, -1, len(COLUMNS)))
        groups.append(torch.cat(targets, 1))
    return torch.cat(groups)


@torch.no_grad()
def label_trajectory(positions, boxes, material, side, *, batch_frames=64, device=None,
                     return_phase=False, atom_budget=None, return_local=True):
    """Return COLUMNS rows, optional local maps (None if skipped), and phases if requested."""
    xyz = torch.as_tensor(positions, device=device, dtype=torch.float64)
    b = boxes_for(boxes, xyz)
    if side < 3 or batch_frames < 1 or not len(xyz):
        raise ValueError("Invalid label geometry or batch size")
    block = frame_batch(xyz, batch_frames, atom_budget)
    past = torch.zeros(4, xyz.size(1), dtype=torch.long, device=xyz.device)
    targets, local, phases = [], [], []
    for x, box in zip(xyz.split(block), b.split(block)):
        x = x % box[:, None]
        ids, sizes, phase = crystal_components(x, box, material)
        history = torch.cat((past, ids))
        alive, core = _survival(history.unfold(0, 5, 1))
        past = history[-4:]
        targets.append(_targets(sizes, alive, core))
        if return_local:
            local.append(_local(x, box, side, ids, alive))
        if return_phase:
            phases.append(phase)
    result = torch.cat(targets), torch.cat(local) if return_local else None
    return (*result, torch.cat(phases)) if return_phase else result
