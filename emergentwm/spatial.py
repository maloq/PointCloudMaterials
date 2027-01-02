"""Reduced distances on the unit torus and cell-centred, channels-last fields."""
from functools import lru_cache
import math
import warnings

import torch

try:
    import triton
    import triton.language as tl
    from triton.compiler.errors import CompilationError
except (ImportError, OSError):
    triton = None


def image(x):
    return x - x.round()


if triton is not None:
    @triton.jit
    def _scan(X, CELLS, ORDER, START, COUNT, OUT, cap, r2, L: tl.constexpr, K: tl.constexpr):
        i = tl.program_id(0)
        used = 0
        for start in range(0, L * cap, 256):
            t = start + tl.arange(0, 256)
            cell = tl.load(CELLS + i * L + t // cap, t < L * cap, 0)
            valid = (t < L * cap) & (t % cap < tl.load(COUNT + cell))
            j = tl.load(ORDER + tl.load(START + cell) + t % cap, valid, i)
            d2 = 0.
            for a in tl.static_range(3):
                dx = tl.load(X + 3*j + a) - tl.load(X + 3*i + a)
                dx -= tl.floor(dx + 0.5)
                d2 += dx * dx
            keep = ((j != i) & (d2 < r2)).to(tl.int32)
            rank = used + tl.cumsum(keep, 0)
            tl.store(OUT + i*K + rank - 1, j, (keep > 0) & (rank <= K))
            used += tl.sum(keep, 0)


@lru_cache(maxsize=32)
def _offsets(device):
    with torch.inference_mode(False):
        return torch.cartesian_prod(*[torch.arange(-1, 2, device=device)] * 3)


@torch.no_grad()
def radius_graph(q, cutoff=2.48, max_neighbors=128):
    """Fractional [B,N,3] -> frame-local [B,N,K] indices and mask. Self pads unused slots."""
    b, n, _ = q.shape
    if cutoff <= 0 or max_neighbors < 1:
        raise ValueError("Positive radius and neighbor count required")
    k, scale = min(max_neighbors, n-1), n**(1/3)
    r2 = (cutoff / scale)**2
    side = min(int(scale / cutoff), math.ceil(scale))
    x = q.reshape(-1, 3).contiguous()
    ids = torch.arange(b*n, device=q.device)
    if side <= 3:  # Every bucket neighbors every other bucket.
        cells, order, count, cap = ids[:, None] // n, ids, ids.new_full((b,), n), n
    else:
        xyz = ((x % 1) * side).long()
        ix, iy, iz = ((xyz[:, None] + _offsets(q.device)) % side).unbind(-1)
        cells = ((ids[:, None] // n * side + ix) * side + iy) * side + iz
        key = cells[:, 13]
        order = key.argsort()
        count = ids.new_zeros(b * side**3).scatter_add_(0, key, torch.ones_like(ids))
        cap = int(count.max())
    starts = count.cumsum(0) - count
    out = ids[:, None].expand(-1, k+1).clone()
    rows = ids
    if triton is not None and x.is_cuda:
        try:
            with torch.cuda.device(x.device):
                _scan[(b*n,)](x, cells, order, starts, count, out, cap, r2, cells.size(1), k+1)
            rows = ids[out[:, k] != ids]  # Resolve overflow by nearest distance, never atom order.
        except CompilationError as exc:
            warnings.warn(f"Using tiled torch neighbors after Triton compilation failed: {exc}")
    if rows.numel():
        slot = torch.arange(cap, device=q.device)
        width = cap * cells.size(1)
        for i in rows.split(max(1, 524288 // width)):
            keys = cells[i]
            ix = starts[keys][..., None] + slot
            j = order[ix.masked_fill(slot >= count[keys][..., None], 0)]
            j = torch.where(slot < count[keys][..., None], j, i[:, None, None]).flatten(1)
            d2 = image(x[j] - x[i, None]).square().sum(-1)
            dist, rank = d2.masked_fill(j == i[:, None], torch.inf).topk(min(k, width), largest=False)
            out[i, :rank.size(1)] = torch.where(dist < r2, j.gather(1, rank), i[:, None])
    idx = out[:, :k].view(b, n, k)
    return idx % n, idx != ids.view(b, n, 1)


def structural_descriptors(q, cutoff=2.48, max_neighbors=128):
    """Seventeen pair bands and six O(3)-invariant degree-4 bond-coherence channels."""
    b, n, _ = q.shape
    idx, valid = radius_graph(q, cutoff, max_neighbors)
    i, slot = valid.view(b*n, -1).nonzero(as_tuple=True)
    j = idx.view(b*n, -1)[i, slot] + i // n * n
    x = q.reshape(-1, 3)
    dx = image(x[j] - x[i]) * n**(1/3)
    r = dx.norm(dim=-1, keepdim=True)
    t = ((1 - r / cutoff) * 4).clamp(0, 1)
    switch = t**3 * (10 + t * (6*t - 15))

    def reduce_edges(u):
        return u.new_zeros(b*n, *u.shape[1:]).index_add_(0, i, u)

    centers = torch.linspace(.85, 2.35, 16, device=q.device, dtype=q.dtype)
    pair = torch.cat((torch.exp(-2*r.square()), torch.exp(-50*(r-centers).square())), -1)
    radial = reduce_edges(pair * switch)
    # Fifteen multinomial degree-4 Cartesian components minus isotropic S^2 average:
    # dot(phi(u), phi(v)) is strictly O(3)-invariant and non-vanishing in cubic lattices.
    nx, ny, nz = (dx / r.clamp_min(1e-10)).unbind(-1)
    nx2, ny2, nz2 = nx*nx, ny*ny, nz*nz
    s4, s6, s12 = 2., 6.**.5, 12.**.5
    phi = torch.stack((
        nx2*nx2 - .2, ny2*ny2 - .2, nz2*nz2 - .2,
        s4*nx2*nx*ny, s4*nx2*nx*nz, s4*ny2*ny*nx, s4*ny2*ny*nz, s4*nz2*nz*nx, s4*nz2*nz*ny,
        s6*(nx2*ny2 - 1/15), s6*(nx2*nz2 - 1/15), s6*(ny2*nz2 - 1/15),
        s12*nx2*ny*nz, s12*ny2*nx*nz, s12*nz2*nx*ny,
    ), -1) * 2.5
    w = switch * torch.exp(-.5 * ((r - q.new_tensor([1.08, 1.45, 1.82])) / .18)**2)
    denom = reduce_edges(w).clamp_min(1e-6)
    fabric = reduce_edges(w[..., None] * phi[:, None]) / denom[..., None]
    raw_align = reduce_edges((fabric[i] * fabric[j]).sum(-1) * w) / denom
    align = torch.nn.functional.softplus(10. * raw_align) * .1
    return torch.cat((radial, fabric.square().sum(-1), align), -1).view(b, n, 23)


def grid_cells(n_atoms, atoms_per_cell=4.0):
    return max(4, round((n_atoms / atoms_per_cell)**(1/3)))


def _stencil(q, g):
    center = (q*g).floor()
    delta = q*g - center - .5
    offsets = _offsets(q.device)
    distance = (delta[:, :, None] - offsets).abs()
    w = torch.where(distance <= .5, .75 - distance.square(), .5 * (1.5-distance).square())
    a, b, c = ((center.long()[:, :, None] + offsets) % g).unbind(-1)
    base = torch.arange(len(q), device=q.device)[:, None, None] * g**3
    return (base + (a*g+b)*g + c).flatten(), w.prod(-1)[..., None]


def deposit_raw(q, values, cells=None, atoms_per_cell=4.0):
    g = cells or grid_cells(q.size(1), atoms_per_cell)
    index, weights = _stencil(q, g)
    weighted = (weights * values[:, :, None]).flatten(0, 2)
    out = weighted.new_zeros(len(q)*g**3, values.size(-1))
    out.index_add_(0, index, weighted)
    return out.view(len(q), g, g, g, -1)


def gather_tsc(q, field):
    index, weights = _stencil(q, field.size(1))
    return (field.flatten(0, 3)[index].view(*weights.shape[:-1], -1) * weights).sum(2)


def deposit_tsc(q, values, cells=None, atoms_per_cell=4.0):
    raw = deposit_raw(q, torch.cat((values, torch.ones_like(values[..., :1])), -1), cells, atoms_per_cell)
    count = raw[..., -1:]
    density = count * (raw.size(1)**3 / q.size(1))
    return raw[..., :-1] / count.clamp_min(1e-12), density - density.mean((1, 2, 3), True)


def observe_frame(q_phys, v_phys, box_phys, atoms_per_cell=4.0, cutoff=2.48, max_neighbors=128):
    """Return log structure, density contrast, log local kinetic ratio and intensive spacing."""
    box = torch.as_tensor(box_phys, device=q_phys.device, dtype=q_phys.dtype).expand(len(q_phys), 3)
    block = max(1, 32768 // q_phys.size(1))
    if len(q_phys) > block:
        frames = zip(q_phys.split(block), v_phys.split(block), box.split(block))
        parts = (observe_frame(*frame, atoms_per_cell, cutoff, max_neighbors) for frame in frames)
        return tuple(torch.cat(group) for group in zip(*parts))
    q, v = q_phys / box[:, None], v_phys - v_phys.mean(1, True)
    s = structural_descriptors(q, cutoff, max_neighbors)
    speed2 = v.square().sum(-1, True)
    cells, rho = deposit_tsc(q, torch.cat((s, v, speed2), -1), atoms_per_cell=atoms_per_cell)
    local = cells[..., -1:] - cells[..., 23:26].square().sum(-1, True)
    thermal = local / speed2.mean(1).view(-1, 1, 1, 1, 1).clamp_min(1e-12)
    length = (box.prod(-1, True) / q.size(1))**(1/3)
    return (cells[..., :23] + .001).log(), rho, thermal.clamp_min(1e-4).log(), length


_AXES = (-4, -3, -2)


def metric_laplacian(u, h_int):
    return sum((u.roll(1, a) - u) + (u.roll(-1, a) - u) for a in _AXES) / h_int**2


def metric_grad_sq(u, h_int):
    return sum((u.roll(1, a) - u.roll(-1, a)).square() for a in _AXES) / (2*h_int)**2


@lru_cache(maxsize=32)
def _filters(g, n_atoms, device, dtype):
    with torch.inference_mode(False):
        k = torch.fft.fftfreq(g, d=1/g, device=device, dtype=dtype).square()
        k2 = (k[:, None, None] + k[None, :, None] + k[None, None, :g//2+1]) * (2*math.pi / n_atoms**(1/3))**2
        return torch.stack([(k2 > 0) * torch.exp(-k2 / (2*s*s)) for s in (.5, 1.2, 2.5)], -1)


def radial_spectral(u, n_atoms):
    g = u.size(-2)
    freq = torch.fft.rfftn(u, dim=_AXES)
    masks = _filters(g, n_atoms, u.device, u.dtype)
    filtered = (freq.unsqueeze(-1) * masks.unsqueeze(-2)).flatten(-2)
    return torch.fft.irfftn(filtered, (g,)*3, dim=_AXES).unflatten(-1, (-1, 3)).unbind(-1)
