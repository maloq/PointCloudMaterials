"""FP32 periodic geometry, weighted gathers and Atom 2.1 messages.

Dispatch before entering the custom autograd functions so the reference path
keeps ordinary PyTorch autograd (including higher derivatives).
"""

import torch
from torch.nn import functional as F

from .neighbors import CUTOFF, gather, image, spacing

try:
    import triton
    import triton.language as tl
except ImportError:
    HAS_TRITON = False
else:
    HAS_TRITON = True


if HAS_TRITON:

    @triton.jit
    def _weighted(X, Idx, Weight, Out, G, DX, DW, N: tl.constexpr, K: tl.constexpr,
                  C: tl.constexpr, BLOCK: tl.constexpr, BACK: tl.constexpr):
        row = tl.program_id(0)
        e = row * K + tl.arange(0, K)
        j = row - row % N + tl.load(Idx + e)
        c = tl.arange(0, BLOCK)
        addr = j[:, None] * C + c[None, :]
        x = tl.load(X + addr, c[None, :] < C, other=0.0)
        w = tl.load(Weight + e)
        if BACK:
            g = tl.load(G + row * C + c, c < C, other=0.0)
            tl.store(DW + e, tl.sum(x * g[None, :], 1))
            tl.atomic_add(DX + addr, w[:, None] * g[None, :],
                          (c[None, :] < C) & (w[:, None] != 0), sem="relaxed")
        else:
            tl.store(Out + row * C + c, tl.sum(x * w[:, None], 0), c < C)

    @triton.jit
    def _component(Q, row, j, axis: tl.constexpr, STEP: tl.constexpr):
        d = tl.load(Q + 3 * j + axis) - tl.load(Q + 3 * row + axis)
        # Match torch.round even for exact half-box ties.
        lo = tl.floor(d)
        up = (d > lo + 0.5) | ((d == lo + 0.5) & ((lo.to(tl.int32) & 1) != 0))
        return (d - (lo + up.to(tl.float32))) / STEP

    @triton.jit
    def _geometry(Q, Idx, Dr, R, W, GD, GR, GW, DQ, N: tl.constexpr, K: tl.constexpr,
                  STEP: tl.constexpr, CUT: tl.constexpr, BACK: tl.constexpr):
        row = tl.program_id(0)
        e = row * K + tl.arange(0, K)
        j = row - row % N + tl.load(Idx + e)
        if BACK:
            r = tl.load(R + e)
        else:
            x = _component(Q, row, j, 0, STEP)
            y = _component(Q, row, j, 1, STEP)
            z = _component(Q, row, j, 2, STEP)
            tl.store(Dr + 3 * e, x)
            tl.store(Dr + 3 * e + 1, y)
            tl.store(Dr + 3 * e + 2, z)
            r = tl.sqrt_rn(x*x + y*y + z*z + 1.0e-12)
            tl.store(R + e, r)
        a = tl.minimum(1.0, tl.maximum(0.0, (CUT - r) * 4.0))
        if BACK:
            slope = tl.where(j != row, -24.0 * a * (1.0 - a), 0.0)
            radial = (tl.load(GR + e) + tl.load(GW + e) * slope) / r
            for c in tl.static_range(3):
                g = (tl.load(GD + 3 * e + c) + radial * tl.load(Dr + 3 * e + c)) / STEP
                tl.atomic_add(DQ + 3 * j + c, g, j != row, sem="relaxed")
                tl.atomic_add(DQ + 3 * row + c, -tl.sum(tl.where(j != row, g, 0.0), 0),
                              sem="relaxed")
        else:
            tl.store(W + e, tl.where(j != row, a * a * (3.0 - 2.0 * a), 0.0))

    @triton.jit
    def _column(x, col: tl.constexpr):
        return tl.sum(tl.where(tl.arange(0, 32)[None, :] == col, x, 0.0), 1)

    @triton.jit
    def _messages(Dr, R, W, Idx, Nodes, Edge, Steer, Scale, Gamma, Beta, Centers, Precision,
                  W1, B1, W2, B2, Out, G, DDr, DR, DW, DNodes, DEdge, DSteer, Partial,
                  N: tl.constexpr, K: tl.constexpr, BACK: tl.constexpr, SKIP: tl.constexpr,
                  SHARDS: tl.constexpr, STRIDE: tl.constexpr):
        # One site per program. Pool a 32x32 block (22 fields + dr + dv)
        # and a 32x16 block (three steering vectors), keeping padding local.
        row = tl.program_id(0)
        i = tl.arange(0, 32)
        h = tl.arange(0, 16)
        c = i[None, :]
        s = h[None, :]
        if not BACK:
            total = tl.full((16, 32), 0.0, tl.float32)
            tangent = tl.full((16, 16), 0.0, tl.float32)
        for start in range(0, K, 32):
            e = row * K + start + i
            w = tl.load(W + e)
            # Even a zero weight has a raw dL/dw. Only geometry can discard it.
            if (tl.max(tl.abs(w), 0) != 0.0) | (BACK and not SKIP):
                j = row - row % N + tl.load(Idx + e)
                r = tl.load(R + e)
                # Broadcast the three radial vector components along feature columns.
                drx = tl.load(Dr + 3 * e)
                dry = tl.load(Dr + 3 * e + 1)
                drz = tl.load(Dr + 3 * e + 2)
                vx = tl.load(Nodes + 25 * j) - tl.load(Nodes + 25 * row)
                vy = tl.load(Nodes + 25 * j + 1) - tl.load(Nodes + 25 * row + 1)
                vz = tl.load(Nodes + 25 * j + 2) - tl.load(Nodes + 25 * row + 2)
                rv = drx * vx + dry * vy + drz * vz
                vv = vx * vx + vy * vy + vz * vz

                # Columns 0:4 radial, 4:18 normalized invariants, 18:30 RBF.
                inv = (i >= 4) & (i < 18)
                addr = 14 * e[:, None] + c - 4
                a = tl.load(Edge + addr, inv[None, :], other=0.0)
                centered = tl.where(inv[None, :], a - tl.sum(a, 1)[:, None] / 14.0, 0.0)
                stdinv = tl.rsqrt(tl.sum(centered * centered, 1) / 14.0 + 1.0e-5)
                norm = centered * stdinv[:, None]
                gamma = tl.load(Gamma + i - 4, inv, other=0.0)
                beta = tl.load(Beta + i - 4, inv, other=0.0)
                bands = (i >= 18) & (i < 30)
                mu = tl.load(Centers + i - 18, bands, other=0.0)
                p = tl.exp(tl.load(Precision + i - 18, bands, other=0.0))
                delta = (r[:, None] - mu[None, :]) * p[None, :]
                gauss = tl.exp(-delta * delta)
                radial = tl.where(c == 0, r[:, None], tl.where(c == 1, (r*r)[:, None],
                                  tl.where(c == 2, rv[:, None], vv[:, None])))
                features = tl.where(c < 4, radial, norm * gamma[None, :] + beta[None, :])
                features = tl.where(bands[None, :], gauss, features)
                w1 = tl.load(W1 + i[:, None] * 30 + c, c < 30, other=0.0)
                w2 = tl.load(W2 + h[:, None] * 32 + c, h[:, None] < 8, other=0.0)
                z = tl.dot(features, tl.trans(w1), input_precision="ieee") + tl.load(B1 + i)[None, :]
                sigmoid = tl.sigmoid(z)
                hidden = z * sigmoid
                f = tl.dot(hidden, tl.trans(w2), input_precision="ieee")
                f += tl.load(B2 + h, h < 8, other=0.0)[None, :]
                filt = f * w[:, None]

                node_addr = 25 * j[:, None] + c + 3
                payload = tl.load(Nodes + node_addr, c < 22, other=0.0)
                payload = tl.where(c == 22, drx[:, None], payload)
                payload = tl.where(c == 23, dry[:, None], payload)
                payload = tl.where(c == 24, drz[:, None], payload)
                payload = tl.where(c == 25, vx[:, None], payload)
                payload = tl.where(c == 26, vy[:, None], payload)
                payload = tl.where(c == 27, vz[:, None], payload)
                steer_addr = 9 * e[:, None] + s
                raw = tl.load(Steer + steer_addr, s < 9, other=0.0)
                scale = tl.load(Scale + h // 3, h < 9, other=0.0)
                directions = raw * scale[None, :]
                if not BACK:
                    total += tl.dot(tl.trans(filt), payload, input_precision="ieee")
                    tangent += tl.dot(tl.trans(filt), directions, input_precision="ieee")
                else:
                    offset = (row * 8 + h[:, None]) * 37
                    g = tl.load(G + offset + c, (h[:, None] < 8) & (c < 28), other=0.0)
                    gs = tl.load(G + offset + 28 + s, (h[:, None] < 8) & (s < 9), other=0.0)
                    df = tl.dot(payload, tl.trans(g), input_precision="ieee")
                    df += tl.dot(directions, tl.trans(gs), input_precision="ieee")
                    tl.store(DW + e, tl.sum(df * f, 1))
                    df *= w[:, None]
                    dp = tl.dot(filt, g, input_precision="ieee")
                    ds = tl.dot(filt, gs, input_precision="ieee")
                    tl.store(DSteer + steer_addr, ds * scale[None, :], s < 9)
                    tl.atomic_add(DNodes + node_addr, dp, (c < 22) & (w[:, None] != 0),
                                  sem="relaxed")

                    # Stripe parameter atomics across sites, then reduce the bounded
                    # scratch once. Order matches (scale, gamma, beta, mu, log p, W1, b1, W2, b2).
                    part = Partial + (row % SHARDS) * STRIDE
                    dscale = tl.sum(ds * raw, 0)
                    for group in tl.static_range(3):
                        dg = tl.sum(tl.where(h // 3 == group, dscale, 0.0), 0)
                        tl.atomic_add(part + group, dg, sem="relaxed")
                    dw2 = tl.dot(tl.trans(df), hidden, input_precision="ieee")
                    tl.atomic_add(part + 1047 + h[:, None] * 32 + c, dw2,
                                  (h[:, None] < 8) & (c < 32), sem="relaxed")
                    tl.atomic_add(part + 1303 + h, tl.sum(df, 0), h < 8, sem="relaxed")
                    dz = tl.dot(df, w2, input_precision="ieee")
                    dz *= sigmoid * (1.0 + z * (1.0 - sigmoid))
                    dw1 = tl.dot(tl.trans(dz), features, input_precision="ieee")
                    tl.atomic_add(part + 55 + i[:, None] * 30 + c, dw1,
                                  (i[:, None] < 32) & (c < 30), sem="relaxed")
                    tl.atomic_add(part + 1015 + i, tl.sum(dz, 0), sem="relaxed")
                    dx = tl.dot(dz, w1, input_precision="ieee")

                    tl.atomic_add(part + 3 + i - 4, tl.sum(dx * norm, 0), inv, sem="relaxed")
                    tl.atomic_add(part + 17 + i - 4, tl.sum(dx, 0), inv, sem="relaxed")
                    dn = dx * gamma[None, :]
                    mean = tl.sum(dn, 1) / 14.0
                    proj = tl.sum(dn * norm, 1) / 14.0
                    de = (dn - mean[:, None] - norm * proj[:, None]) * stdinv[:, None]
                    tl.store(DEdge + addr, de, inv[None, :])

                    dd = tl.where(bands[None, :], -2.0 * dx * gauss * delta, 0.0)
                    drbf = dd * p[None, :]
                    tl.atomic_add(part + 31 + i - 18, -tl.sum(drbf, 0), bands, sem="relaxed")
                    tl.atomic_add(part + 43 + i - 18, tl.sum(dd * delta, 0), bands, sem="relaxed")
                    tl.store(DR + e, _column(dx, 0) + 2.0 * r * _column(dx, 1) + tl.sum(drbf, 1))
                    dot_grad = _column(dx, 2)
                    speed_grad = 2.0 * _column(dx, 3)
                    for axis in tl.static_range(3):
                        d = tl.load(Dr + 3 * e + axis)
                        dv = tl.load(Nodes + 25 * j + axis) - tl.load(Nodes + 25 * row + axis)
                        tl.store(DDr + 3 * e + axis, _column(dp, 22 + axis) + dot_grad * dv)
                        gv = _column(dp, 25 + axis) + dot_grad * d + speed_grad * dv
                        tl.atomic_add(DNodes + 25 * j + axis, gv, (j != row) & (w != 0),
                                      sem="relaxed")
                        tl.atomic_add(DNodes + 25 * row + axis,
                                      -tl.sum(tl.where(j != row, gv, 0.0), 0), sem="relaxed")
        if not BACK:
            offset_out = (row * 8 + h[:, None]) * 37
            tl.store(Out + offset_out + c, total, (h[:, None] < 8) & (c < 28))
            tl.store(Out + offset_out + 28 + s, tangent, (h[:, None] < 8) & (s < 9))


def _use_triton(x, idx):
    return HAS_TRITON and x.is_cuda and idx.size(-1) in (32, 64)


class FusedWeightedGather(torch.autograd.Function):
    @classmethod
    def apply(cls, x, idx, weight):
        if not (_use_triton(x, idx)
                and x.size(-1) in (1, 12) and x.dtype == weight.dtype == torch.float32):
            return (gather(x, idx) * weight).sum(-2)
        return super().apply(x.contiguous(), idx.contiguous(), weight.contiguous())

    @staticmethod
    def forward(ctx, x, idx, weight):
        b, n, k = idx.shape
        c = x.size(-1)
        ctx.save_for_backward(x, idx, weight)
        out = torch.empty_like(x)
        _weighted[(b * n,)](x, idx, weight, out, None, None, None, n, k, c,
                            1 if c == 1 else 16, False, num_warps=1 if c == 1 else 4)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, idx, weight = ctx.saved_tensors
        b, n, k = idx.shape
        c = x.size(-1)
        dx, dw = torch.zeros_like(x), torch.empty_like(weight)
        _weighted[(b * n,)](x, idx, weight, None, grad.contiguous(), dx, dw, n, k, c,
                            1 if c == 1 else 16, True, num_warps=1 if c == 1 else 4)
        return dx, None, dw


class FusedGeometry(torch.autograd.Function):
    @classmethod
    def apply(cls, q, idx):
        if not (_use_triton(q, idx) and q.dtype == torch.float32):
            dr = image(gather(q, idx) - q[:, :, None]) / spacing(q.size(1))
            r = (dr.square().sum(-1, keepdim=True) + 1e-12).sqrt()
            valid = idx != torch.arange(q.size(1), device=q.device, dtype=idx.dtype)[None, :, None]
            a = ((CUTOFF - r) * 4).clamp(0, 1)
            return dr, r, valid[..., None] * a.square() * (3 - 2 * a)
        return super().apply(q.contiguous(), idx.contiguous())

    @staticmethod
    def forward(ctx, q, idx):
        b, n, k = idx.shape
        dr = q.new_empty((*idx.shape, 3))
        r = q.new_empty((*idx.shape, 1))
        w = torch.empty_like(r)
        _geometry[(b * n,)](q, idx, dr, r, w, None, None, None, None, n, k, spacing(n),
                            CUTOFF, False, num_warps=1, enable_fp_fusion=False)
        ctx.save_for_backward(idx, dr, r)
        return dr, r, w

    @staticmethod
    def backward(ctx, gd, gr, gw):
        idx, dr, r = ctx.saved_tensors
        b, n, k = idx.shape
        dq = dr.new_zeros((b, n, 3))
        _geometry[(b * n,)](None, idx, dr, r, None, gd.contiguous(), gr.contiguous(),
                            gw.contiguous(), dq, n, k, spacing(n), CUTOFF, True, num_warps=1)
        return dq, None


def _messages_ref(dr, r, w, idx, nodes, edge, steers, scale, gamma, beta, centers,
                  precision, w1, b1, w2, b2):
    fields = gather(nodes, idx)
    dv = fields[..., :3] - nodes[:, :, None, :3]
    radial = (r, r.square(), (dr * dv).sum(-1, keepdim=True), dv.square().sum(-1, keepdim=True))
    inv = F.layer_norm(edge, (14,), gamma, beta)
    delta = (r - centers) * precision.exp()
    features = torch.cat((*radial, inv, (-delta.square()).exp()), -1)
    filt = F.linear(F.silu(F.linear(features, w1, b1)), w2, b2).float() * w
    directions = (steers.unflatten(-1, (3, 3)) * scale[:, None]).flatten(-2)
    payload = torch.cat((fields[..., 3:], dr, dv, directions), -1)
    return (filt.transpose(-1, -2) @ payload).float()


class FusedOrderMessages(torch.autograd.Function):
    """The compact node concatenation and global scale stay on the autograd tape."""

    @classmethod
    def apply(cls, dr, r, w, idx, v, sent, transport, edge, steers, scale, gamma, beta,
              centers, precision, w1, b1, w2, b2, skip_zero_w=False):
        nodes = torch.cat((v, sent, transport.flatten(-2)), -1)
        args = (dr, r, w, idx, nodes, edge, steers, scale, gamma, beta, centers,
                precision, w1, b1, w2, b2)
        if not _use_triton(dr, idx):
            return _messages_ref(*args)
        with torch.autocast(dr.device.type, enabled=False):
            args = tuple((x if x is idx else x.float()).contiguous() for x in args)
            return super().apply(*args, skip_zero_w)

    @staticmethod
    def forward(ctx, *args):
        *inputs, ctx.skip = args
        ctx.save_for_backward(*inputs)
        dr, _, _, idx = inputs[:4]
        b, n, k = idx.shape
        out = dr.new_empty((b, n, 8, 37))
        _messages[(b * n,)](*inputs, out, *([None] * 8), n, k, False, False, 1, 1, num_warps=4)
        return out

    @staticmethod
    def backward(ctx, grad):
        inputs = ctx.saved_tensors
        dr, r, w, idx, nodes, edge, steers, *params = inputs
        b, n, k = idx.shape
        # The skipped tile must contribute exactly zero to all edge derivatives.
        alloc = torch.zeros_like if ctx.skip else torch.empty_like
        ddr, dradius, dw, de, ds = (alloc(t) for t in (dr, r, w, edge, steers))
        dn = torch.zeros_like(nodes)
        sizes = [p.numel() for p in params]
        partial = dr.new_zeros((min(256, b * n), sum(sizes)))
        _messages[(b * n,)](*inputs, None, grad.contiguous(), ddr, dradius, dw, dn, de, ds,
                            partial, n, k, True, ctx.skip, *partial.shape, num_warps=4)
        grads = partial.sum(0).split(sizes)
        dp = [g.view_as(p) for g, p in zip(grads, params, strict=True)]
        return ddr, dradius, dw, None, dn, de, ds, *dp, None
