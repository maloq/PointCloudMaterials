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
        tl.store(Overflow + row, count > K)


@torch.no_grad()
def radius_graph(q, cutoff=1.60, max_neighbors=64):
    """Compact candidates in tiles. Overflow defers shell ties to the reference."""
    b, n, _ = q.shape
    if HAS_TRITON and q.is_cuda and q.dtype == torch.float32 and n <= 8192:
        k = min(n, max_neighbors)
        r2 = (cutoff/n**(1/3))**2
        center = torch.arange(n, device=q.device)[None, :, None]
        idx = center.expand(b, n, k).clone(memory_format=torch.contiguous_format)
        overflow = torch.empty(b*n, device=q.device, dtype=torch.bool)
        # Recheck the narrow cutoff margin using the reference PyTorch metric.
        with torch.cuda.device(q.device):
            _radius_tiles[(b*n,)](q.contiguous(), idx, overflow, r2*(1+2e-6), n, k, 512)
        if not overflow.any():
            d2 = image(gather(q, idx)-q[:, :, None]).square().sum(-1)
            values, order = d2.masked_fill(idx == center, torch.inf).sort(-1)
            return torch.where(values < r2, idx.gather(2, order), center)
    return cell_list(q, cutoff, max_neighbors, whole_shells=True)


def geometry(q, cfg):
    idx = radius_graph(q, cfg.cutoff, cfg.max_neighbors)
    dr = image(gather(q, idx)-q[:, :, None])*q.size(1)**(1/3)
    r = dr.norm(dim=-1, keepdim=True)
    t = r/cfg.cutoff
    active = idx != torch.arange(q.size(1), device=q.device)[None, :, None]
    return idx, dr, r, active[..., None]*(1-t).clamp_min(0).square()*(1+2*t)


def radial_basis(r, cutoff):
    grid = torch.linspace(.22, cutoff, 16, device=r.device, dtype=r.dtype)
    bands = torch.exp(-.5*((r-grid)*(15/(cutoff-.22))).square())
    core = (r.clamp_min(.22).reciprocal()-1/cutoff).clamp_min(0)
    return torch.cat((bands, core), -1)
