"""Atom 2.1 order descriptors. The two passes exchange only 44 floats per site.

The torch routines below are independent, differentiable forward references and
analytical VJPs for testing without a GPU. The CUDA path never expands a bond
into a global array of basis coefficients.
"""

import math
import os

os.environ.setdefault("TRITON_ALLOW_NON_CONSTEXPR_GLOBALS", "1")

import torch

from fibwm.fields import SH_NORMS

from .coupled import _monomials
from .neighbors import gather
from .tensor import _norm, _weights
from .universal import _isotropic

try:
    import triton
    import triton.language as tl
except ImportError:
    HAS_TRITON = False
else:
    HAS_TRITON = True


_SIGMA = 0.055
_DR = (1.28 - 0.55) / 23
_RHO = math.sqrt(2.0)
_DEN = math.sqrt(2 * math.pi) * _SIGMA
_TERMS = tuple((*t, _isotropic(*t)) for d in (2, 3, 4) for t in _monomials(d))
_LEGENDRE = tuple(
    ((-1.0) ** m * math.prod(range(1, 2 * m, 2)), float(SH_NORMS[6, m]))
    for m in range(7)
)
# degree, start in Y, components, local norm slot, coarse norm slot
_GROUPS = ((2, 0, 6, 0, 3), (3, 6, 10, 1, 4), (4, 16, 15, 2, 5), (6, 31, 13, 6, 7))


def _entropy_terms(r, w, grid):
    diff = (r - grid) / _SIGMA
    gauss = (-0.5 * diff.square()).exp() * (w > 0)
    g = gauss.sum(-2) / (4 * math.pi * _RHO * grid.square() * _DEN)
    return diff, gauss, g


def _pair_entropy_fwd_ref(r, w, grid):
    _, _, g = _entropy_terms(r, w, grid)
    h = (g * (g + 1e-4).log() - g + 1) * grid.square()
    return -2 * math.pi * _RHO * h.sum(-1, keepdim=True) * _DR


def _pair_entropy_bwd_ref(r, w, grid, grad_s2):
    diff, gauss, g = _entropy_terms(r, w, grid)
    slope = (g + 1e-4).log() + g / (g + 1e-4) - 1
    scale = grad_s2 * (0.5 * _DR / (_DEN * _SIGMA))
    return (gauss * diff * (slope * scale).unsqueeze(-2)).sum(-1, keepdim=True)


def _directions(dr, r):
    return dr / torch.where(r > 0, r, 1.0)


def _geometry_vjp(dr, r, w, du, dw_normalized):
    den = torch.where(r > 0, r, 1.0)
    ddr = du / den
    drr = torch.where(r > 0, -(ddr * (dr / den)).sum(-1, keepdim=True), 0.0)
    scale = w.sum(-2, keepdim=True) + 1e-6
    dw = dw_normalized.unsqueeze(-1)
    return ddr, drr, (dw - (dw * (w / scale)).sum(-2, keepdim=True)) / scale


def _harmonics6_ref(u, directed, grad=None):
    """Real solid-angle polynomials, with the second normalization in harmonics().

    Differentiate the Legendre recurrence in z and use d(x+iy)^m/dx =
    m(x+iy)^(m-1). No division by a Cartesian coordinate, including on the poles.
    """
    if directed.ndim == u.ndim - 1:
        directed = directed.unsqueeze(-1)
    safe = torch.where(directed, u, u.new_tensor((0.0, 0.0, 1.0)))
    length = safe.norm(dim=-1, keepdim=True)
    unit = safe / length
    x, y, z = unit.unbind(-1)
    re, im = torch.ones_like(x), torch.zeros_like(y)
    gx = gy = gz = 0.0
    values = [None] * 13
    for m, (seed, norm) in enumerate(_LEGENDRE):
        prev, cur, dp, dc = 0.0, seed, 0.0, 0.0
        for ell in range(m + 1, 7):
            a, b = 2 * ell - 1, ell + m - 1
            dp, dc = dc, (a * (cur + z * dc) - b * dp) / (ell - m)
            prev, cur = cur, (a * z * cur - b * prev) / (ell - m)
        v, dz = norm * cur, norm * dc
        if m:
            v, dz = v * math.sqrt(2), dz * math.sqrt(2)
            dre, dim = m * re, m * im
            re, im = re * x - im * y, im * x + re * y
            values[6 - m] = v * im
        values[6 + m] = v * re
        if grad is not None:
            gr = grad[..., 6 + m]
            gi = grad[..., 6 - m] if m else 0.0
            if m:
                gx = gx + v * (gr * dre + gi * dim)
                gy = gy + v * (gi * dre - gr * dim)
            gz = gz + dz * (gr * re + gi * im)
    if grad is None:
        return torch.stack(values, -1) * directed
    d = torch.stack((gx, gy, gz), -1)
    return directed * (d - unit * (unit * d).sum(-1, keepdim=True)) / length


def _basis_ref(u, start, size, tangent=None):
    """M, grad M and optionally Hessian(M) @ tangent for one group."""
    powers = []
    for coord in u.unbind(-1):
        p = [torch.ones_like(coord), coord]
        for _ in range(3):
            p.append(coord * p[-1])
        powers.append(p)

    def partial(exponents, coeff, *axes):
        exps = list(exponents)
        for axis in axes:
            coeff *= exps[axis]
            if not coeff:
                return torch.zeros_like(powers[0][0])
            exps[axis] -= 1
        a, b, c = exps
        return powers[0][a] * powers[1][b] * powers[2][c] * coeff

    values, grads, hv = [], [], []
    for a, b, c, k, _ in _TERMS[start : start + size]:
        exps = a, b, c
        values.append(partial(exps, k))
        grads.append(torch.stack([partial(exps, k, i) for i in range(3)], -1))
        if tangent is not None:
            hv.append(torch.stack([
                sum(partial(exps, k, i, j) * tangent[..., j] for j in range(3))
                for i in range(3)
            ], -1))
    return torch.stack(values, -1), torch.stack(grads, -2), torch.stack(hv, -2) if hv else None


def _node_tensors_fwd_ref(dr, r, w):
    u, wn = _directions(dr, r), _weights(w).unsqueeze(-1)
    m, _, _ = _basis_ref(u, 0, 31)
    iso = u.new_tensor([term[-1] for term in _TERMS])
    y = _harmonics6_ref(u, (w > 0) & (dr.square().sum(-1, keepdim=True) > 0))
    # Keep the original three reduction layouts, including FP32 summation order.
    mass = wn.sum(-2)
    nodes = [
        (wn * group.contiguous()).sum(-2) - mass * baseline
        for group, baseline in zip(m.split((6, 10, 15), -1), iso.split((6, 10, 15)), strict=True)
    ]
    return torch.cat((*nodes, (wn * y).sum(-2)), -1)


def _node_tensors_bwd_ref(dr, r, w, grad_y):
    u, wn = _directions(dr, r), _weights(w)
    directed = (w > 0) & (dr.square().sum(-1, keepdim=True) > 0)
    m, dm, _ = _basis_ref(u, 0, 31)
    iso = u.new_tensor([term[-1] for term in _TERMS])
    gm, gh = grad_y.unsqueeze(-2).split((31, 13), -1)
    dw = ((m - iso) * gm).sum(-1) + (_harmonics6_ref(u, directed) * gh).sum(-1)
    du = (dm * gm.unsqueeze(-1)).sum(-2) + _harmonics6_ref(u, directed, gh)
    return _geometry_vjp(dr, r, w, du * wn.unsqueeze(-1), dw)


def _edge_coupling_fwd_ref(dr, r, w, idx, y):
    u, wn = _directions(dr, r), _weights(w).unsqueeze(-1)
    dots, aligns, steers, cohs = [], [], [], []
    node = [None] * 8
    for degree, start, size, local, coarse in _GROUPS:
        a = y[..., start : start + size]
        b = gather(a, idx)
        node[local] = _norm(a)
        node[coarse] = _norm((wn * b).sum(-2))
        unit = a / node[local]
        cohs.append((unit.unsqueeze(-2) * gather(unit, idx)).sum(-1, keepdim=True) * (w > 0))
        if degree != 6:
            m, dm, _ = _basis_ref(u, start, size)
            align = (m * b).sum(-1, keepdim=True)
            dots.append((a.unsqueeze(-2) * b).sum(-1, keepdim=True))
            aligns.append(align)
            steers.append((dm * b.unsqueeze(-1)).sum(-2) - degree * align * u)
    coh = torch.cat(cohs, -1)
    coh2 = coh.square()
    edge = torch.cat((*dots, *aligns, coh, coh2), -1)
    node.extend(((wn * coh).sum(-2), (wn * coh2).sum(-2)))
    return edge, torch.cat(steers, -1), torch.cat(node, -1)


def _edge_coupling_bwd_ref(dr, r, w, idx, y, de, ds, dn):
    u, wn = _directions(dr, r), _weights(w).unsqueeze(-1)
    du, dw = torch.zeros_like(dr), torch.zeros_like(w)
    dy = []
    for i, (degree, start, size, local, coarse) in enumerate(_GROUPS):
        a = y[..., None, start : start + size]
        b = gather(a.squeeze(-2), idx)
        na, nb = _norm(a), _norm(b)
        ua, ub = a / na, b / nb
        mean = (wn * b).sum(-2, keepdim=True)
        dmean = dn[..., None, coarse : coarse + 1] * mean / _norm(mean)
        coh = (ua * ub).sum(-1, keepdim=True) * (w > 0)
        bar, bar2 = dn[..., None, 8 + i : 9 + i], dn[..., None, 12 + i : 13 + i]
        dw = dw + ((dmean * b).sum(-1, keepdim=True) + bar * coh + bar2 * coh.square())
        dc = de[..., 6 + i : 7 + i] + wn * bar
        dc = (dc + 2 * coh * (de[..., 10 + i : 11 + i] + wn * bar2)) * (w > 0)
        # Sum the unit-vector cotangents before projecting, matching PyTorch's
        # FP32 reduction order at high fan-in. The kernel distributes this same
        # linear projection over edges so it needs only one atomic accumulator.
        keys = idx.long().flatten(1).unsqueeze(-1).expand(-1, -1, size)

        def scatter(values):
            return torch.zeros_like(a.squeeze(-2)).scatter_add(1, keys, values.flatten(1, 2))

        dunit = scatter(dc * ua) + (dc * ub).sum(-2)
        length = na.squeeze(-2)
        dnorm = dn[..., local : local + 1] - (
            dunit * (ua.squeeze(-2) / length)
        ).sum(-1, keepdim=True)
        grad = dunit / length + (dnorm / (2 * length)) * (2 * a.squeeze(-2))
        db = wn * dmean
        if degree != 6:
            t = ds[..., 3 * i : 3 * i + 3]
            m, dm, hess_t = _basis_ref(u, start, size, t)
            dot = de[..., i : i + 1]
            dalign = de[..., 3 + i : 4 + i] - degree * (u * t).sum(-1, keepdim=True)
            grad = grad + (dot * b).sum(-2)
            db = db + (dot * a + dalign * m + (dm * t.unsqueeze(-2)).sum(-1))
            du = du + ((dalign.unsqueeze(-1) * dm + hess_t) * b.unsqueeze(-1)).sum(-2)
            du -= degree * (m * b).sum(-1, keepdim=True) * t
        dy.append(grad + scatter(db))
    return (*_geometry_vjp(dr, r, w, du, dw.squeeze(-1)), torch.cat(dy, -1))


if HAS_TRITON:
    # Fixed scalar tables are folded into instructions at JIT time.
    _MONO = _TERMS
    _SH = _LEGENDRE
    _GAUSS_DEN = _DEN
    _BIN = _DR
    _TWO_PI_RHO = 2 * math.pi * _RHO

    @triton.jit
    def _entropy(R, W, Grid, S, DS, DR, K: tl.constexpr, BACK: tl.constexpr):
        row = tl.program_id(0)
        edge = row * K + tl.arange(0, K)
        m = tl.arange(0, 32)
        grid = tl.load(Grid + m, m < 24, other=1.0)
        valid = tl.load(W + edge) > 0
        diff = (tl.load(R + edge)[:, None] - grid[None, :]) / 0.055
        gauss = tl.exp(-0.5 * (diff * diff)) * valid[:, None]
        sq = grid * grid
        g = tl.sum(gauss, 0) / (2 * _TWO_PI_RHO * sq * _GAUSS_DEN)
        log_g = tl.log(g + 1e-4)
        if BACK:
            slope = log_g + g / (g + 1e-4) - 1
            scale = tl.load(DS + row) * (0.5 * _BIN / (_GAUSS_DEN * 0.055))
            dg = tl.where(m < 24, slope * scale, 0.)
            tl.store(DR + edge, tl.sum(gauss * diff * dg[None, :], 1))
        else:
            h = tl.where(m < 24, (g * log_g - g + 1) * sq, 0.)
            tl.store(S + row, -_TWO_PI_RHO * tl.sum(h, 0) * _BIN)

    @triton.jit
    def _bond(D, R, W, edge):
        r = tl.load(R + edge)
        w = tl.load(W + edge)
        den = tl.where(r > 0, r, 1.)
        x = tl.div_rn(tl.load(D + 3 * edge), den)
        y = tl.div_rn(tl.load(D + 3 * edge + 1), den)
        z = tl.div_rn(tl.load(D + 3 * edge + 2), den)
        scale = tl.sum(w, 0) + 1e-6
        return x, y, z, r, w, w / scale, scale

    @triton.jit
    def _write_vjp(DD, DR, DW, edge, x, y, z, r, wn, scale, dx, dy, dz, dw, ADD: tl.constexpr):
        den = tl.where(r > 0, r, 1.)
        gx = dx / den
        gy = dy / den
        gz = dz / den
        gr = tl.where(r > 0, -(gx * x + gy * y + gz * z), 0.)
        gw = (dw - tl.sum(dw * wn, 0)) / scale
        if ADD:
            gx = gx + (tl.load(DD + 3 * edge))
            gy = gy + (tl.load(DD + 3 * edge + 1))
            gz = gz + (tl.load(DD + 3 * edge + 2))
            gr = gr + (tl.load(DR + edge))
            gw = gw + (tl.load(DW + edge))
        tl.store(DD + 3 * edge, gx)
        tl.store(DD + 3 * edge + 1, gy)
        tl.store(DD + 3 * edge + 2, gz)
        tl.store(DR + edge, gr)
        tl.store(DW + edge, gw)

    @triton.jit
    def _powers(x):
        return (1., x, x * x, x * x * x, x * x * x * x)

    @triton.jit
    def _partial(X, Y, Z, I: tl.constexpr, P: tl.constexpr, Q: tl.constexpr, T: tl.constexpr):
        # Falling factorials through second order. Zero exponents never require 1/x.
        A: tl.constexpr = _MONO[I][0]
        B: tl.constexpr = _MONO[I][1]
        C: tl.constexpr = _MONO[I][2]
        if A < P or B < Q or C < T:
            return 0.
        else:
            CX: tl.constexpr = 1 if P == 0 else (A if P == 1 else A * (A - 1))
            CY: tl.constexpr = 1 if Q == 0 else (B if Q == 1 else B * (B - 1))
            CZ: tl.constexpr = 1 if T == 0 else (C if T == 1 else C * (C - 1))
            return X[A-P] * Y[B-Q] * Z[C-T] * (_MONO[I][3] * CX * CY * CZ)

    @triton.jit
    def _gradient(X, Y, Z, I: tl.constexpr):
        return (_partial(X, Y, Z, I, 1, 0, 0), _partial(X, Y, Z, I, 0, 1, 0),
                _partial(X, Y, Z, I, 0, 0, 1))

    @triton.jit
    def _node_tensors(D, R, W, YAll, DY, DD, DR, DW, K: tl.constexpr, BACK: tl.constexpr):
        row = tl.program_id(0)
        edge = row * K + tl.arange(0, K)
        x, y, z, r, w, wn, scale = _bond(D, R, W, edge)
        X, Y, Z = _powers(x), _powers(y), _powers(z)
        mass = tl.sum(wn, 0)
        zero = tl.full((K,), 0., tl.float32)
        dx, dy, dz, dw = zero, zero, zero, zero
        for i in tl.static_range(31):
            m = _partial(X, Y, Z, i, 0, 0, 0)
            if BACK:
                g = tl.load(DY + 44 * row + i)
                mx, my, mz = _gradient(X, Y, Z, i)
                dx = dx + (g * mx)
                dy = dy + (g * my)
                dz = dz + (g * mz)
                dw = dw + (g * (m - _MONO[i][4]))
            else:
                tl.store(YAll + 44 * row + i, tl.sum(wn * m, 0) - mass * _MONO[i][4])

        # Re-normalize u just as in fibwm.gpu_fields.harmonics. Use the north
        # pole for padding and apply the discrete direction mask to both VJPs.
        sq = x*x + y*y + z*z
        directed = (w > 0) & (sq > 0)
        length = tl.sqrt_rn(tl.where(directed, sq, 1.))
        a = tl.where(directed, tl.div_rn(x, length), 0.)
        b = tl.where(directed, tl.div_rn(y, length), 0.)
        c = tl.where(directed, tl.div_rn(z, length), 1.)
        re, im = zero + 1., zero
        ga, gb, gc = zero, zero, zero
        for j in tl.static_range(7):
            prev, cur = zero, zero + _SH[j][0]
            dp, dc = zero, zero
            for ell in tl.static_range(j + 1, 7):
                if BACK:
                    dp, dc = dc, ((2*ell-1)*(cur + c*dc) - (ell+j-1)*dp) / (ell-j)
                prev, cur = cur, ((2*ell-1)*c*cur - (ell+j-1)*prev) / (ell-j)
            v = cur * _SH[j][1]
            dv = dc * _SH[j][1]
            dre, dim = j * re, j * im
            if j > 0:
                v *= 1.4142135623730951
                dv *= 1.4142135623730951
                re, im = re*a - im*b, im*a + re*b
            if BACK:
                gr = tl.load(DY + 44 * row + 37 + j)
                gi = tl.load(DY + 44 * row + (37 - j)) if j > 0 else 0.
                ga = ga + (v * (gr * dre + gi * dim))
                gb = gb + (v * (gi * dre - gr * dim))
                gc = gc + (dv * (gr * re + gi * im))
                dw = dw + (directed * v * (gr * re + gi * im))
            else:
                tl.store(YAll + 44 * row + 37 + j, tl.sum(wn * (v * re) * directed, 0))
                if j > 0:
                    tl.store(YAll + 44 * row + (37 - j), tl.sum(wn * (v * im) * directed, 0))
        if BACK:
            proj = ga*a + gb*b + gc*c
            dx = dx + (directed * (ga - a*proj) / length)
            dy = dy + (directed * (gb - b*proj) / length)
            dz = dz + (directed * (gc - c*proj) / length)
            _write_vjp(DD, DR, DW, edge, x, y, z, r, wn, scale, dx*wn, dy*wn, dz*wn, dw, True)

    @triton.jit
    def _edge_group(YAll, E, S, H, DE, DS, DH, DY, row, edge, nbr,
                    x, y, z, wn, valid, G: tl.constexpr, L: tl.constexpr,
                    START: tl.constexpr, SIZE: tl.constexpr, LOCAL: tl.constexpr,
                    COARSE: tl.constexpr, BACK: tl.constexpr, ONLY_NODE: tl.constexpr):
        # Work on one degree at a time to bound live registers.
        X, Y, Z = _powers(x), _powers(y), _powers(z)
        zero = tl.full(x.shape, 0., tl.float32)
        aa, bb, cc = 0., zero, 0.
        dot, align = zero, zero
        gx, gy, gz = zero, zero, zero
        for t in tl.static_range(SIZE):
            a = tl.load(YAll + row * 44 + START + t)
            b = tl.load(YAll + nbr * 44 + START + t)
            mean = tl.sum(wn * b, 0)
            aa = aa + (a * a)
            bb = bb + (b * b)
            cc = cc + (mean * mean)
            if L != 6 and not ONLY_NODE:
                m = _partial(X, Y, Z, START+t, 0, 0, 0)
                mx, my, mz = _gradient(X, Y, Z, START+t)
                dot = dot + (a * b)
                align = align + (m * b)
                gx = gx + (mx * b)
                gy = gy + (my * b)
                gz = gz + (mz * b)
        na = tl.sqrt(aa + 1e-8)
        nb = tl.sqrt(bb + 1e-8)
        nc = tl.sqrt(cc + 1e-8)
        coh = zero
        for t in tl.static_range(SIZE):
            a = tl.load(YAll + row * 44 + START + t)
            b = tl.load(YAll + nbr * 44 + START + t)
            coh = coh + ((a / na) * (b / nb))
        coh = coh * valid
        dx, dy, dz, dw = zero, zero, zero, zero
        if not BACK:
            tl.store(H + row * 16 + LOCAL, na)
            tl.store(H + row * 16 + COARSE, nc)
            tl.store(H + row * 16 + 8 + G, tl.sum(wn * coh, 0))
            tl.store(H + row * 16 + 12 + G, tl.sum(wn * (coh * coh), 0))
            if not ONLY_NODE:
                tl.store(E + edge * 14 + 6 + G, coh)
                tl.store(E + edge * 14 + 10 + G, coh * coh)
                if L != 6:
                    tl.store(E + edge * 14 + G, dot)
                    tl.store(E + edge * 14 + 3 + G, align)
                    tl.store(S + edge * 9 + G * 3, gx - L * align * x)
                    tl.store(S + edge * 9 + G * 3 + 1, gy - L * align * y)
                    tl.store(S + edge * 9 + G * 3 + 2, gz - L * align * z)
        else:
            local = tl.load(DH + row * 16 + LOCAL)
            coarse = tl.load(DH + row * 16 + COARSE)
            bar = tl.load(DH + row * 16 + 8 + G)
            bar2 = tl.load(DH + row * 16 + 12 + G)
            dw = bar * coh + bar2 * (coh * coh)
            dc = wn * bar
            dc2 = wn * bar2
            if not ONLY_NODE:
                dc = dc + (tl.load(DE + edge * 14 + 6 + G))
                dc2 = dc2 + (tl.load(DE + edge * 14 + 10 + G))
            dc = (dc + 2 * coh * dc2) * valid
            if L != 6 and not ONLY_NODE:
                tx = tl.load(DS + edge * 9 + G * 3)
                ty = tl.load(DS + edge * 9 + G * 3 + 1)
                tz = tl.load(DS + edge * 9 + G * 3 + 2)
                ddot = tl.load(DE + edge * 14 + G)
                dalign = tl.load(DE + edge * 14 + 3 + G) - L * (x*tx + y*ty + z*tz)
                dx = dalign * gx - L * align * tx
                dy = dalign * gy - L * align * ty
                dz = dalign * gz - L * align * tz
            for t in tl.static_range(SIZE):
                a = tl.load(YAll + row * 44 + START + t)
                b = tl.load(YAll + nbr * 44 + START + t)
                ua = a / na
                ub = b / nb
                dmean = coarse * tl.sum(wn * b, 0) / nc
                dw = dw + (dmean * b)
                da = dc * (ub - coh * ua) / na
                db = dc * (ua - coh * ub) / nb + wn * dmean
                if L != 6 and not ONLY_NODE:
                    m = _partial(X, Y, Z, START+t, 0, 0, 0)
                    mx, my, mz = _gradient(X, Y, Z, START+t)
                    da = da + (ddot * b)
                    db = db + (ddot * a + dalign * m + mx*tx + my*ty + mz*tz)
                    xx = _partial(X, Y, Z, START+t, 2, 0, 0)
                    xy = _partial(X, Y, Z, START+t, 1, 1, 0)
                    xz = _partial(X, Y, Z, START+t, 1, 0, 1)
                    yy = _partial(X, Y, Z, START+t, 0, 2, 0)
                    yz = _partial(X, Y, Z, START+t, 0, 1, 1)
                    zz = _partial(X, Y, Z, START+t, 0, 0, 2)
                    dx = dx + (b * (xx*tx + xy*ty + xz*tz))
                    dy = dy + (b * (xy*tx + yy*ty + yz*tz))
                    dz = dz + (b * (xz*tx + yz*ty + zz*tz))
                # Fold padding into the self reduction, even for an arbitrary
                # upstream derivative on an unmasked dot or steer.
                self_grad = local * ua + tl.sum(da + tl.where(nbr == row, db, 0.), 0)
                tl.atomic_add(DY + row * 44 + START + t, self_grad, sem="relaxed")
                tl.atomic_add(DY + nbr * 44 + START + t, db, nbr != row, sem="relaxed")
        return dx, dy, dz, dw

    @triton.jit
    def _edge_coupling(D, R, W, Idx, YAll, E, S, H, DE, DS, DH, DY, DD, DR, DW,
                       N: tl.constexpr, K: tl.constexpr, BACK: tl.constexpr, ONLY_NODE: tl.constexpr):
        row = tl.program_id(0)
        edge = row * K + tl.arange(0, K)
        nbr = row - row % N + tl.load(Idx + edge)
        x, y, z, r, w, wn, scale = _bond(D, R, W, edge)
        valid = w > 0
        dx, dy, dz, dw = _edge_group(
            YAll, E, S, H, DE, DS, DH, DY, row, edge, nbr,
            x, y, z, wn, valid, 0, 2, 0, 6, 0, 3, BACK, ONLY_NODE)
        g3 = _edge_group(
            YAll, E, S, H, DE, DS, DH, DY, row, edge, nbr,
            x, y, z, wn, valid, 1, 3, 6, 10, 1, 4, BACK, ONLY_NODE)
        g4 = _edge_group(
            YAll, E, S, H, DE, DS, DH, DY, row, edge, nbr,
            x, y, z, wn, valid, 2, 4, 16, 15, 2, 5, BACK, ONLY_NODE)
        g6 = _edge_group(
            YAll, E, S, H, DE, DS, DH, DY, row, edge, nbr,
            x, y, z, wn, valid, 3, 6, 31, 13, 6, 7, BACK, ONLY_NODE)
        if BACK:
            dx = dx + (g3[0] + g4[0] + g6[0])
            dy = dy + (g3[1] + g4[1] + g6[1])
            dz = dz + (g3[2] + g4[2] + g6[2])
            dw = dw + (g3[3] + g4[3] + g6[3])
            _write_vjp(DD, DR, DW, edge, x, y, z, r, wn, scale, dx, dy, dz, dw, False)


def _fp32(*values):
    return tuple(x.float().contiguous() for x in values)


class FusedPairEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, w, grid):
        with torch.autocast(r.device.type, enabled=False):
            if grid.shape != (24,) or r.shape != w.shape or r.shape[-1] != 1:
                raise ValueError("Expected a 24-bin grid and scalar bond distances and weights")
            r, w, grid = _fp32(r, w, grid)
            ctx.save_for_backward(r, w, grid)
            if not (HAS_TRITON and r.is_cuda):
                return _pair_entropy_fwd_ref(r, w, grid)
            b, n, k, _ = r.shape
            out = r.new_empty((b, n, 1))
            _entropy[(b * n,)](r, w, grid, out, None, None, k, False, num_warps=4)
            return out

    @staticmethod
    def backward(ctx, grad):
        r, w, grid = ctx.saved_tensors
        with torch.autocast(r.device.type, enabled=False):
            grad = grad.float().contiguous()
            if HAS_TRITON and r.is_cuda:
                b, n, k, _ = r.shape
                gr = torch.empty_like(r)
                _entropy[(b * n,)](r, w, grid, None, grad, gr, k, True, num_warps=4)
            else:
                gr = _pair_entropy_bwd_ref(r, w, grid, grad)
            # w enters only via a discrete mask. The grid is a fixed buffer.
            return gr, None, None


class FusedOrderFeatures(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dr, r, w, idx, only_node=False):
        with torch.autocast(dr.device.type, enabled=False):
            if dr.shape != (*idx.shape, 3) or r.shape != (*idx.shape, 1) or w.shape != r.shape:
                raise ValueError("Expected one displacement, distance and weight per index")
            dr, r, w = _fp32(dr, r, w)
            idx = idx.contiguous()
            ctx.only_node = only_node
            if HAS_TRITON and dr.is_cuda:
                b, n, k = idx.shape
                y = dr.new_empty((b, n, 44))
                h = dr.new_empty((b, n, 16))
                e = None if only_node else dr.new_empty((*idx.shape, 14))
                s = None if only_node else dr.new_empty((*idx.shape, 9))
                _node_tensors[(b * n,)](
                    dr, r, w, y, None, None, None, None, k, False,
                    num_warps=1, enable_fp_fusion=False,
                )
                _edge_coupling[(b * n,)](
                    dr, r, w, idx, y, e, s, h, None, None, None, None, None, None, None,
                    n, k, False, only_node, num_warps=1,
                )
            else:
                y = _node_tensors_fwd_ref(dr, r, w)
                e, s, h = _edge_coupling_fwd_ref(dr, r, w, idx, y)
                if only_node:
                    e = s = None
            ctx.save_for_backward(dr, r, w, idx, y)
            return e, s, h

    @staticmethod
    def backward(ctx, de, ds, dh):
        dr, r, w, idx, y = ctx.saved_tensors
        b, n, k = idx.shape
        with torch.autocast(dr.device.type, enabled=False):
            if HAS_TRITON and dr.is_cuda:
                dy = torch.zeros_like(y)
                grads = tuple(torch.empty_like(x) for x in (dr, r, w))
                if not ctx.only_node:
                    de, ds = _fp32(de, ds)
                _edge_coupling[(b * n,)](
                    dr, r, w, idx, y, None, None, None, de, ds, dh.contiguous(), dy, *grads,
                    n, k, True, ctx.only_node, num_warps=1,
                )
                _node_tensors[(b * n,)](
                    dr, r, w, y, dy, *grads, k, True, num_warps=1, enable_fp_fusion=False,
                )
            else:
                if ctx.only_node:
                    de, ds = dr.new_zeros((*idx.shape, 14)), dr.new_zeros((*idx.shape, 9))
                *direct, dy = _edge_coupling_bwd_ref(dr, r, w, idx, y, de, ds, dh)
                indirect = _node_tensors_bwd_ref(dr, r, w, dy)
                grads = tuple(a + b for a, b in zip(direct, indirect, strict=True))
            return (*grads, None, None)[:len(ctx.needs_input_grad)]
