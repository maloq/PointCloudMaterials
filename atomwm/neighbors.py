"""Periodic radius graph in fractional coordinates. Topology is discrete, edges are differentiable."""

import os

import torch

CUTOFF = 1.32  # units of nearest-neighbor spacing at the current number density
MAX_NEIGHBORS = int(os.environ.get("ATOM_GRAPH_CAPACITY", "32"))
if MAX_NEIGHBORS not in (32, 64):
    raise ValueError("ATOM_GRAPH_CAPACITY must be 32 or 64")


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


def radius_graph(q, fast=True, capacity=MAX_NEIGHBORS):
    # A thin skin keeps floating-point differences at the boundary outside the smooth cutoff.
    radius = (CUTOFF + 1e-4) * spacing(q.size(1))
    if radius >= 0.5:
        raise ValueError("Periodic cell too small for a unique nearest image")
    if fast and q.is_cuda:
        from .triton_graph import HAS_TRITON, build

        if HAS_TRITON:
            return build(q.contiguous(), radius, capacity)
    return reference(q, radius, capacity)


def gather(x, idx):
    b, n, c = x.shape
    flat = (idx + torch.arange(b, device=x.device, dtype=idx.dtype)[:, None, None] * n).flatten()
    return x.reshape(-1, c).index_select(0, flat).view(b, n, -1, c)
