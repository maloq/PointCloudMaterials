"""Periodic radius graph. Search is discrete, selected edge geometry is differentiable."""
from itertools import product
import torch


def image(x):
    return x-x.round()


def gather(x, idx):
    return x[torch.arange(len(x), device=x.device)[:, None, None], idx]


@torch.no_grad()
def cell_list(q, cutoff=1.60, max_neighbors=64, *, whole_shells=False):
    """Pack bins contiguously, tile the periodic stencil and pad absent edges with self."""
    b, n, _ = q.shape
    scale = n**(1/3)
    cells = max(1, int(scale/cutoff))
    # A captured reference search cannot read the maximum cell occupancy
    # back to the host. A single cell gives the same result in static tiles.
    if q.is_cuda and torch.cuda.is_current_stream_capturing():
        cells = 1
    k = min(n, max_neighbors)
    limit = min(n, k+int(whole_shells))
    ids = torch.arange(b*n, device=q.device)
    x = q.reshape(-1, 3)
    if cells > 3:
        xyz = (x.remainder(1)*cells).long() % cells
        stride = ids.new_tensor([cells**2, cells, 1])
        block = (ids//n)*cells**3
        key = (xyz*stride).sum(-1)+block
        order = key.argsort()
        count = torch.bincount(key, minlength=b*cells**3)
        start = count.cumsum(0)-count
        offsets = ids.new_tensor(list(product((-1, 0, 1), repeat=3)))
        bins = ((xyz[:, None]+offsets) % cells*stride).sum(-1)+block[:, None]
        ends = count[bins].cumsum(1)
        width = max(limit, int(ends[:, -1].max()))
    else:
        width = n
    slots = torch.arange(width, device=x.device)
    result = []
    for row in ids.split(max(1, 524288//width)):
        if cells > 3:
            end = ends[row]
            which = torch.searchsorted(end, slots.expand(len(row), -1).contiguous(), right=True)
            valid = which < end.size(1)
            offset = start[bins[row]]+count[bins[row]]-end
            j = order[(offset.gather(1, which.clamp_max(26))+slots).masked_fill(~valid, 0)]
        else:
            j = (row[:, None]//n)*n+slots
            valid = True
        d2 = image(x[j]-x[row, None]).square().sum(-1)
        d2.masked_fill_(~((j != row[:, None]) & valid), torch.inf)
        values, pick = d2.topk(limit, largest=False)
        keep = values[:, :k] < (cutoff/scale)**2
        if limit > k:
            # Drop partial shells so ties cannot introduce label dependence.
            keep &= ~torch.isclose(values[:, :k], values[:, k:], atol=0., rtol=8*torch.finfo(q.dtype).eps)
        result.append(torch.where(keep, j.gather(1, pick[:, :k]), row[:, None]))
    return torch.cat(result).view(b, n, k) % n


try:
    import triton
    import triton.language as tl
except ImportError:
    HAS_TRITON = False
else:
    HAS_TRITON = True

    @triton.jit
    def _radius_tiles(Q, Idx, Overflow, R2, N: tl.constexpr, K: tl.constexpr, TILE: tl.constexpr):
        row = tl.program_id(0)
        i = row % N
        count = 0
        for start in range(0, N, TILE):
            j = start + tl.arange(0, TILE)
            d2 = tl.full((TILE,), 0., tl.float32)
            for c in tl.static_range(3):
                delta = tl.load(Q + 3*(row-i+j) + c, j < N, other=0.) - tl.load(Q + 3*row + c)
                delta = delta - tl.floor(delta + .5)
                d2 += delta*delta
            hit = ((j < N) & (j != i) & (d2 < R2)).to(tl.int32)
            slot = count + tl.cumsum(hit, 0) - 1
            tl.store(Idx + row*K + slot, j, (hit != 0) & (slot < K))
            count += tl.sum(hit, 0)
        # K need not be a power of two. Use the same fixed tile for padding.
        for start in range(0, K, TILE):
            slot = start + tl.arange(0, TILE)
            tl.store(Idx + row*K + slot, i, (slot >= count) & (slot < K))
        if Overflow is not None:
            tl.store(Overflow + row, count > K)

    @triton.jit
    def _repair_ranks(Q, Idx, Overflow, R2, N: tl.constexpr, K: tl.constexpr,
                      MIN: tl.constexpr, WIDTH: tl.constexpr):
        """Only diagnostic rows with missing ranks or overflow rescan all N."""
        row = tl.program_id(0)
        i = row % N
        if tl.load(Overflow + row) | (tl.load(Idx + row*K + MIN-1) == i):
            j = tl.arange(0, WIDTH)
            d2 = tl.full((WIDTH,), 0., tl.float32)
            for c in tl.static_range(3):
                delta = tl.load(Q + 3*(row-i+j) + c, j < N, other=0.) - tl.load(Q + 3*row + c)
                delta = delta - tl.floor(delta + .5)
                d2 += delta*delta
            d2 = tl.where((j < N) & (j != i), d2, float("inf"))
            for rank in range(K):
                distance, best = tl.min(d2, axis=0, return_indices=True)
                keep = (rank < MIN) | (distance < R2)
                tl.store(Idx + row*K + rank, tl.where(keep, best, i))
                d2 = tl.where(j == best, float("inf"), d2)


@torch.no_grad()
def radius_graph(q, cutoff=2.05, max_neighbors=80, *, check_overflow=False, min_neighbors=0):
    """Sort discrete candidates by distance. Only rank diagnostics extend the radius."""
    b, n, _ = q.shape
    k = min(n, max_neighbors)
    if not 0 <= min_neighbors <= min(n-1, k):
        raise ValueError("Invalid minimum neighbor count")
    if HAS_TRITON and q.is_cuda and q.dtype == torch.float32 and n <= 8192 and (not min_neighbors or k < n):
        # A radius of 2.05 routinely includes more than 32 atoms. Overfetch
        # for rank diagnostics so the rare-row repair stays off the hot path.
        capacity = min(n, max(80, k)) if min_neighbors and not check_overflow else k
        r2 = (cutoff/n**(1/3))**2
        center = torch.arange(n, device=q.device)[None, :, None]
        idx = torch.empty(b, n, capacity, device=q.device, dtype=torch.long)
        overflow = (torch.empty(b*n, device=q.device, dtype=torch.bool)
                    if check_overflow or min_neighbors else None)
        # Recheck the narrow cutoff margin using the reference PyTorch metric.
        q = q.contiguous()
        with torch.cuda.device(q.device):
            _radius_tiles[(b*n,)](q, idx, overflow, r2*(1+2e-6), n, capacity, 512)
            if check_overflow and overflow.any():
                return _reference_graph(q, cutoff, k, min_neighbors)
            d2 = image(gather(q, idx)-q[:, :, None]).square().sum(-1)
            values, order = d2.masked_fill_(idx == center, torch.inf).sort(-1)
            result = torch.where(values[..., :k] < r2, idx.gather(2, order[..., :k]), center)
            if min_neighbors:
                _repair_ranks[(b*n,)](q, result, overflow, r2, n, k, min_neighbors,
                                      triton.next_power_of_2(n))
            return result
    return _reference_graph(q, cutoff, k, min_neighbors)


def _reference_graph(q, cutoff, k, min_neighbors):
    # Rank diagnostics consume distances only, including equal-distance ranks.
    if not min_neighbors:
        return cell_list(q, cutoff, k, whole_shells=True)
    n = q.size(1)
    if n == k:
        return cell_list(q, n**(1/3), k)
    idx = cell_list(q, cutoff, k)
    if (idx[..., min_neighbors-1] == torch.arange(n, device=q.device)).any():
        idx = cell_list(q, n**(1/3), k)
    return idx


def _distances(q, idx, cutoff):
    dr = image(gather(q, idx)-q[:, :, None])*q.size(1)**(1/3)
    # Padded self edges must also have finite second derivatives.
    d2 = dr.square().sum(-1, keepdim=True)
    zero = d2 == 0
    r = d2.masked_fill(zero, 1).sqrt().masked_fill(zero, 0)
    t = r/cutoff
    active = idx != torch.arange(q.size(1), device=q.device)[None, :, None]
    # Quintic switch in factored form, with zero first and second derivatives
    # on both sides of the physical cutoff, independent of box strain.
    w = active[..., None]*(1-t).clamp_min(0).pow(3)*(1+3*t+6*t.square())
    return dr, r, w


def geometry(q, cfg):
    idx = radius_graph(q, cfg.cutoff, cfg.max_neighbors)
    return idx, *_distances(q, idx, cfg.cutoff)


def geometry_from_idx(q, idx, cutoff, box_scale=None):
    """Recompute differentiable geometry without changing the Verlet list."""
    dr, r, w = _distances(q, idx, cutoff)
    r_eff = r if box_scale is None else r*box_scale[:, None]
    return dr, r, w, radial_basis(r_eff, cutoff)


def radial_basis(r, cutoff):
    grid = torch.linspace(.22, cutoff, 16, device=r.device, dtype=r.dtype)
    bands = torch.exp(-.5*((r-grid)*(15/(cutoff-.22))).square())
    core = (r.clamp_min(.22).reciprocal()-1/cutoff).clamp_min(0)
    return torch.cat((bands, core), -1)


def structural_channels(q, cfg):
    """Seventeen radial channels and three pairs of tensor norms and alignments."""
    idx, dr, r, w = geometry(q, cfg)
    radial = w*radial_basis(r, cfg.cutoff)
    scale = 1+w.sum(2)
    # Pool the smooth radial bins into inner, intermediate and outer bands.
    bands = torch.cat([x.sum(-1, True) for x in radial[..., :16].split((7, 3, 6), -1)], -1)
    unit = dr/r.clamp_min(1e-12)
    # Pack the traceless dyad. Off-diagonal entries occur twice in a Frobenius product.
    dyad = torch.cat((unit.square()-1/3, 2**.5*unit*unit.roll(1, -1)), -1)
    fabric = (bands.transpose(-1, -2) @ dyad)/scale[..., None]
    strength = fabric.square().sum(-1)
    alignment = (fabric[:, :, None]*gather(fabric, idx)).sum(-1)
    coherence = (bands*alignment).sum(2)/bands.sum(2).clamp_min(1e-12)
    pairs = torch.stack((strength, coherence.clamp_min(0)), -1).flatten(-2)
    return torch.cat((radial.sum(2)/scale, pairs), -1)
