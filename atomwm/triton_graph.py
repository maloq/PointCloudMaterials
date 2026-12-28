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


    @triton.jit
    def _difference(X, center, neighbor, axis: tl.constexpr):
        a = tl.load(X + 3 * neighbor + axis)
        b = tl.load(X + 3 * center + axis)
        return a - b[:, None]


    @triton.jit
    def _minimum(d, step: tl.constexpr):
        return (d - tl.floor(d + 0.5)) / step


    @triton.jit
    def _contacts(
        Q,
        Idx,
        Grad,
        Out,
        N: tl.constexpr,
        K: tl.constexpr,
        STEP: tl.constexpr,
        BLOCK: tl.constexpr,
        BACK: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        j = tl.load(Idx + row[:, None] * K + tl.arange(0, K)[None, :]) + (row - row % N)[:, None]
        dx = _minimum(_difference(Q, row, j, 0), STEP)
        dy = _minimum(_difference(Q, row, j, 1), STEP)
        dz = _minimum(_difference(Q, row, j, 2), STEP)
        r = tl.sqrt(dx * dx + dy * dy + dz * dz + 1.0e-6)
        den = tl.maximum(r, 0.15)
        weight = tl.maximum(0.80 - r, 0.0) / den
        if BACK:
            # Reciprocal edges have the same symmetric Jacobian. Combine both
            # incoming contributions here, eliminating atomic gradient scatters.
            gx = _difference(Grad, row, j, 0)
            gy = _difference(Grad, row, j, 1)
            gz = _difference(Grad, row, j, 2)
            slope = tl.where(r < 0.8, tl.where(r >= 0.15, -0.80 / (r * r), -1.0 / 0.15), 0.0)
            dot = (gx * dx + gy * dy + gz * dz) * slope / r
            x = (gx * weight + dx * dot) / STEP
            y = (gy * weight + dy * dot) / STEP
            z = (gz * weight + dz * dot) / STEP
        else:
            x = dx * weight
            y = dy * weight
            z = dz * weight
        tl.store(Out + 3 * row, tl.sum(x, 1))
        tl.store(Out + 3 * row + 1, tl.sum(y, 1))
        tl.store(Out + 3 * row + 2, tl.sum(z, 1))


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


class Contact(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, idx, scale):
        ctx.save_for_backward(q, idx)
        ctx.scale = scale
        b, n, k = idx.shape
        out = torch.empty_like(q)
        _contacts[(b * n // 8,)](q, idx, q, out, n, k, scale, 8, False, num_warps=4)
        return out

    @staticmethod
    def backward(ctx, grad):
        q, idx = ctx.saved_tensors
        b, n, k = idx.shape
        out = torch.empty_like(q)
        _contacts[(b * n // 8,)](
            q, idx, grad.contiguous(), out, n, k, ctx.scale, 8, True, num_warps=4
        )
        return out, None, None
