"""Periodic graphs. Public radius_graph uses spacing units, builders use fractions."""
import math
import torch
from . import _triton_graph as triton_graph

CUTOFF = 1.32  # units of nearest-neighbor spacing at the current number density


def spacing(n):
    return (2.0**0.5 / n) ** (1 / 3)


def image(x):
    return x - x.round()


@torch.no_grad()
def reference(q, radius, capacity):
    b, n, _ = q.shape
    ids = torch.arange(n, device=q.device)
    parts, over = [], []
    for start in range(0, n, 256):
        center = ids[start : start + 256]
        d = image(q[:, None] - q[:, start : start + 256, None])
        good = (d.square().sum(-1) < radius**2) & (ids != center[:, None])
        # Match the accelerator's increasing atom-index order. Pad each row with its center.
        values = torch.where(good, ids, n).topk(min(capacity, n), largest=False).values
        if n < capacity:
            values = torch.nn.functional.pad(values, (0, capacity - n), value=n)
        parts.append(torch.where(values == n, center[:, None], values))
        over.append(good.sum(-1).amax())
    return torch.cat(parts, dim=1), torch.stack(over).max() > capacity


def gather(x, idx):
    b, n, c = x.shape
    flat = (idx + torch.arange(b, device=x.device, dtype=idx.dtype)[:, None, None] * n).flatten()
    return x.reshape(-1, c).index_select(0, flat).view(b, n, -1, c)


@torch.no_grad()
def cell_list_radius_graph(q, radius, capacity=64):
    """Scan adjacent occupied ranges, preserving reference index order even on overflow.

    Fixed density and bounded local occupancy give linear work after integer sorting.
    Bound temporary storage by processing query rows in tiles.
    """
    b, n, _ = q.shape
    if radius <= 0 or capacity < 1 or not n:
        raise ValueError("Invalid graph geometry")
    g = max(1, math.floor(1 / radius))
    dev = q.device
    xyz = (q.remainder(1) * g).long().clamp_max(g - 1)
    def key(c):
        return (c[..., 0] * g + c[..., 1]) * g + c[..., 2]

    cell, perm = key(xyz).sort(dim=1)
    # At fixed reduced radius G^3 is proportional to N. Prefix sums give two
    # constant-time range lookups per neighboring cell after the integer sort.
    offsets = None
    if g**3 <= 8*n:
        counts = torch.zeros(b, g**3, device=dev, dtype=torch.long)
        counts.scatter_add_(1, cell, torch.ones_like(cell))
        offsets = torch.nn.functional.pad(counts.cumsum(1), (1, 0))
    axis = torch.arange(min(g, 3), device=dev) - 1
    shifts = torch.cartesian_prod(axis, axis, axis)
    ids = torch.arange(n, device=dev)
    parts, errors = [], []
    tile = max(1, (65536 if q.is_cuda else 4096) // b)
    for start in range(0, n, tile):
        rows = ids[start:start + tile]
        keys = key((xyz[:, rows, None] + shifts) % g)
        if offsets is None:
            # Sparse fallback for arbitrary tiny absolute cutoffs.
            lo = torch.searchsorted(cell, keys.flatten(1)).view_as(keys)
            hi = torch.searchsorted(cell, keys.flatten(1), right=True).view_as(keys)
        else:
            lo = offsets.gather(1, keys.flatten(1)).view_as(keys)
            hi = offsets.gather(1, keys.flatten(1)+1).view_as(keys)
        ends = (hi - lo).cumsum(-1)
        # Each candidate belongs to exactly one cell, including g = 1 or 2.
        width = int(ends[..., -1].max())
        slots = torch.arange(width, device=dev).expand(b, len(rows), -1).contiguous()
        which = torch.searchsorted(ends, slots, right=True)
        valid = which < len(shifts)
        pos = slots + (hi - ends).gather(-1, which.clamp_max(len(shifts) - 1))
        nbr = perm.gather(1, pos.masked_fill(~valid, 0).flatten(1)).view_as(pos)
        batch = torch.arange(b, device=dev)[:, None, None]
        d = image(q[batch, nbr] - q[:, rows, None])
        good = valid & (nbr != rows[:, None]) & (d.square().sum(-1) < radius**2)
        errors.append((good.sum(-1) > capacity).any())
        found = nbr.masked_fill(~good, n).topk(min(width, capacity), largest=False).values
        if width < capacity:
            found = torch.nn.functional.pad(found, (0, capacity - width), value=n)
        parts.append(torch.where(found == n, rows[:, None], found).int())
    return torch.cat(parts, 1), torch.stack(errors).any()


def radius_graph(q, fast=True, capacity=64, radius=CUTOFF):
    cutoff = (radius + 1e-4) * spacing(q.size(1))
    if q.is_cuda and fast:
        if q.size(1) > 16384:
            return cell_list_radius_graph(q, cutoff, capacity)
        if triton_graph.HAS_TRITON:
            return triton_graph.build(q.contiguous(), cutoff, capacity)
    return reference(q, cutoff, capacity)


def checked_graph(q, fast=True, capacity=64, radius=CUTOFF):
    idx, over = radius_graph(q, fast, capacity, radius)
    if q.is_cuda:
        torch._assert_async(~over, "Neighbor list overflow")
    elif over:
        raise FloatingPointError("Neighbor list overflow")
    return idx
