"""Fused periodic distance, mask and compact neighbor list. No N x N temporary."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    HAS_TRITON = False
else:
    HAS_TRITON = True


if HAS_TRITON:

    @triton.jit
    def _radius(
        Q, Indices, Overflow, R2: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        center = row % N
        base = row - center
        j = tl.arange(0, BLOCK)
        d2 = tl.full((BLOCK,), 0.0, tl.float32)
        for c in tl.static_range(3):
            v = tl.load(Q + 3 * (base + j) + c, j < N, other=0.0) - tl.load(Q + 3 * row + c)
            u = v - tl.floor(v + 0.5)
            d2 += u * u
        valid = (j < N) & (j != center) & (d2 < R2)
        dest = tl.cumsum(valid.to(tl.int32), 0) - 1
        count = tl.sum(valid.to(tl.int32), 0)
        tl.store(Indices + row * K + dest, j, valid & (dest < K))
        pad = tl.arange(0, K)
        tl.store(Indices + row * K + pad, center, pad >= count)
        tl.store(Overflow + row, count > K)

    @triton.jit
    def _radius_tiled(
        Q, Indices, Overflow, R2: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BLOCK_J: tl.constexpr
    ):
        row = tl.program_id(0)
        center = row % N
        base = row - center
        count = 0
        for start in range(0, N, BLOCK_J):
            j = start + tl.arange(0, BLOCK_J)
            d2 = tl.full((BLOCK_J,), 0.0, tl.float32)
            for c in tl.static_range(3):
                v = tl.load(Q + 3 * (base + j) + c, j < N, other=0.0) - tl.load(Q + 3 * row + c)
                u = v - tl.floor(v + 0.5)
                d2 += u * u
            valid = ((j < N) & (j != center) & (d2 < R2)).to(tl.int32)
            dest = count + tl.cumsum(valid, 0) - 1
            tl.store(Indices + row * K + dest, j, (valid != 0) & (dest < K))
            count += tl.sum(valid, 0)
        pad = tl.arange(0, K)
        tl.store(Indices + row * K + pad, center, pad >= count)
        tl.store(Overflow + row, count > K)


def build(q, radius, capacity):
    b, n, _ = q.shape
    if capacity & (capacity - 1) or q.dtype != torch.float32:
        raise ValueError("The fast graph requires power-of-two capacity and fp32 geometry")
    idx = torch.empty((b, n, capacity), dtype=torch.int32, device=q.device)
    overflow = torch.empty((b, n), dtype=torch.bool, device=q.device)
    if n > 4096:
        _radius_tiled[(b * n,)](q, idx, overflow, radius**2, n, capacity, 512, num_warps=4)
    else:
        _radius[(b * n,)](
            q, idx, overflow, radius**2, n, capacity, triton.next_power_of_2(n), num_warps=4
        )
    return idx, overflow.any()
