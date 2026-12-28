"""Passive local mass, five-frame survival and periodic connectivity readout."""
import sys
import warnings

import numpy as np
from numba import njit
import torch
from torch import nn
from torch.nn import functional as F
from tools.growth.readout import descriptors
from tools.liquid.edges import neighbors, OFFSETS, device_neighbors, roots


def _side(n):
    side = round(n ** (1/3))
    if side**3 != n:
        raise ValueError("Expected a cubic grid")
    return side


class Meter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(22))
        self.register_buffer("scale",torch.ones(22))
        self.node=nn.Sequential(nn.Linear(22,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU())
        self.mass=nn.Linear(16,3)
        self.edge=nn.Sequential(nn.Linear(33,16),nn.SiLU(),nn.Linear(16,1))

    def _edges(self, a, b, cosine):
        pair = torch.cat((a + b, (a - b).abs(), cosine[..., None]), -1)
        return self.edge(pair).squeeze(-1)

    def forward(self, features, *, q6=None):
        h = self.node(((features[..., :22] - self.center) / self.scale).clamp(-8, 8))
        occupancy, count, survive = self.mass(h).unbind(-1)
        nbr = device_neighbors(_side(h.size(-2)), h.device)
        if self.training:
            edges = self._edges(h.unsqueeze(-2), h[..., nbr, :], features[..., 22:])
        else:
            active = (occupancy >= 0).reshape(-1, len(nbr))
            nodes = h.reshape(*active.shape, -1)
            source = (features if q6 is None else q6).reshape(*active.shape, -1)
            edges = h.new_empty(*active.shape, nbr.size(1))
            # Fixed-size dense slices avoid a host read of the active edge count.
            width = max(1, min(256, 131072 // len(nbr)))
            for start in range(0, len(active), width):
                sl = slice(start, start + width)
                valid = active[sl, :, None] & active[sl][:, nbr]
                u = source[sl]
                cosine = u[..., 22:] if q6 is None else (u[:, :, None] * u[:, nbr]).sum(-1)
                logits = self._edges(nodes[sl, :, None], nodes[sl][:, nbr], cosine)
                edges[sl] = torch.where(valid, logits, torch.finfo(h.dtype).min)
            edges = edges.view(*occupancy.shape, -1)
        return occupancy, 1+F.softplus(count), survive, edges

    def inputs(self,x,geo,*,features=None):
        if features is None:
            f, u = descriptors(x, geo, return_q6=True)
        else:
            f = features
            if x.size(-1) >= 44:
                off = x.size(-1) - 44
                x = x[..., 28 + off:41 + off]
            else:
                x = x[..., 9:]
            u = F.normalize(x[:, 4:, :, 0], dim=-1, eps=1e-6)
        nbr=device_neighbors(geo.side, x.device)
        pair=(u.unsqueeze(-2)*u[:,:,nbr]).sum(-1)
        return torch.cat((f,pair),-1)

    def observe(self,x,geo):
        if not self.training:
            return self.observe_features(*descriptors(x, geo, return_q6=True))
        return self.observe_features(self.inputs(x,geo))

    def observe_features(self, features, q6=None):
        active,size,shared,edges=self(features, q6=q6)
        mass=active.sigmoid()*size
        return mass,torch.cat((mass[...,None],(mass*shared.sigmoid())[...,None],
                               (active>=0)[...,None],edges>=0),-1)


def loss(model, features, labels):
    active,size,shared,edges=model(features)
    count,alive,links=labels.unbind(-1)
    occupied=(count>0).float()
    bits=torch.arange(len(OFFSETS),device=links.device)
    link=((links.long().unsqueeze(-1)>>bits)&1).float()
    valid=occupied.unsqueeze(-1)*occupied[...,device_neighbors(_side(count.size(-1)), count.device)]
    return (F.binary_cross_entropy_with_logits(active,occupied)
            + (F.smooth_l1_loss(size,count,reduction="none")*occupied).mean()
            + (F.binary_cross_entropy_with_logits(shared,alive/count.clamp_min(1),reduction="none")*occupied).mean()
            + (F.binary_cross_entropy_with_logits(edges,link,reduction="none")*valid).mean())


@njit(cache=True)
def components(local,nbr):
    """Union occupied cells connected by predicted links, including wrapped edges."""
    assert local.shape[1]==len(nbr) and local.shape[2]==3+nbr.shape[1]
    result=np.zeros((len(local),5),np.float32)
    for k in range(len(local)):
        x=local[k]
        p=np.arange(len(x))
        for i in range(len(x)):
            if x[i,2]<.5:continue
            for j in range(nbr.shape[1]):
                b=nbr[i,j]
                if x[i,3+j]<.5 or x[b,2]<.5:continue
                a=i
                while p[a]!=a:a=p[a]
                while p[b]!=b:b=p[b]
                if b!=a:p[max(a,b)]=min(a,b)
        m=np.zeros(len(x))
        c=np.zeros(len(x))
        peak=np.zeros(len(x))
        index=np.zeros(len(x))
        for i in range(len(x)):
            result[k,0]+=x[i,0]
            if x[i,2]<.5:continue
            a=i
            while p[a]!=a:a=p[a]
            m[a]+=x[i,0]
            c[a]+=x[i,1]
            if x[i,0]>peak[a]:
                peak[a]=x[i,0]
                index[a]=i
        result[k,1]=m.max()
        result[k,2]=c.max()
        result[k,3]=index[m.argmax()] if m.max()>0 else -1
        result[k,4]=index[c.argmax()] if c.max()>0 else -1
    return result


triton = None
if sys.platform == "linux" and torch.cuda.is_available():
    try:
        import triton
        import triton.language as tl
        from triton.errors import TritonError
    except (ImportError, OSError, RuntimeError):
        triton = None


if triton is not None:
    @triton.jit
    def _frame_components(X, Nbr, Parents, Sums, Out, N: tl.constexpr, BLOCK: tl.constexpr):
        # Each program owns a frame. Snapshot labels before parallel hooks so
        # no thread reads a parent that another warp is still updating.
        frame = tl.program_id(0)
        i = tl.arange(0, BLOCK)
        x = X + (frame * N + i) * 16
        out = Out + frame * 5
        mass = tl.load(x, i < N, 0.).to(tl.float32)
        active = tl.load(x + 2, i < N, 0.) >= .5
        tl.store(out, tl.sum(mass, 0))
        if tl.sum(active.to(tl.int32), 0) == 0:
            tl.store(out + 1, 0.)
            tl.store(out + 2, 0.)
            tl.store(out + 3, -1.)
            tl.store(out + 4, -1.)
            return

        snapshot = Parents + frame * 2 * N
        hooks = snapshot + N
        root = tl.where(active, i, N)
        changed = 1
        while changed != 0:
            tl.store(snapshot + i, root, i < N)
            tl.store(hooks + i, root, i < N)
            tl.debug_barrier()
            for e in range(13):
                link = active & (tl.load(x + 3 + e, active, 0.) >= .5)
                j = tl.load(Nbr + i * 13 + e, link, 0)
                other = tl.load(snapshot + j, link, N, volatile=True)
                valid = (other < N) & (other != root)
                tl.atomic_min(hooks + tl.maximum(root, other), tl.minimum(root, other),
                              mask=valid, sem="relaxed", scope="cta")
            tl.debug_barrier()
            parent = tl.load(hooks + i, active, N, volatile=True)
            new_root = tl.load(hooks + parent, active, N, volatile=True)
            changed = tl.sum((root != new_root).to(tl.int32), 0)
            root = new_root
            tl.debug_barrier()

        alive = tl.load(x + 1, active, 0.).to(tl.float32)
        sums = Sums + frame * 2 * N
        tl.atomic_add(sums + root, mass, mask=active, sem="relaxed", scope="cta")
        tl.atomic_add(sums + N + root, alive, mask=active, sem="relaxed", scope="cta")
        tl.debug_barrier()
        for k in tl.static_range(2):
            values = tl.load(sums + k * N + i, i < N, 0.)
            size = tl.max(values, 0)
            winner = tl.min(tl.where(values == size, i, N), 0)
            peak = tl.max(tl.where(root == winner, mass, 0.), 0)
            site = tl.min(tl.where((root == winner) & (mass == peak), i, N), 0)
            tl.store(out + 1 + k, size)
            tl.store(out + 3 + k, tl.where(size > 0, tl.where(peak > 0, site, 0), -1))


def _cuda_components(x, nbr):
    """Optional one-block-per-frame implementation for small CUDA grids."""
    global triton
    if triton is None or not x.is_cuda or x.size(1) > 20**3 or not x.is_contiguous():
        return None
    frames, n, _ = x.shape
    parents = x.new_empty((frames, 2, n), dtype=torch.int32)
    sums = x.new_zeros((frames, 2, n), dtype=torch.float32)
    result = sums.new_empty((frames, 5))
    try:
        with torch.cuda.device(x.device):
            _frame_components[(frames,)](x, nbr, parents, sums, result, n,
                                         triton.next_power_of_2(n), num_warps=8)
    except torch.cuda.OutOfMemoryError:
        raise
    except (TritonError, RuntimeError) as err:
        warnings.warn(f"Falling back to PyTorch connected components: {err}", RuntimeWarning)
        triton = None
        return None
    return result


def _component_stats(x, nbr):
    fast = _cuda_components(x, nbr)
    if fast is not None:
        return fast
    result = x.new_zeros((len(x), 5), dtype=torch.float32)
    result[:, 0] = x[..., 0].sum(dim=1, dtype=torch.float32)
    result[:, 3:] = -1
    active = x[..., 2] >= .5
    frames = active.any(1).nonzero().flatten()
    if not len(frames):
        return result
    if len(frames) != len(x):
        active, x = active[frames], x[frames]
    batch, n, _ = x.shape
    valid = active[..., None] & active[:, nbr] & (x[..., 3:] >= .5)
    k, i, edge = valid.nonzero(as_tuple=True)
    root = roots(batch*n, k*n+i, k*n+nbr[i, edge]).view(batch, n) % n
    mass, alive = (v.float().masked_fill(~active, 0) for v in x[..., :2].unbind(-1))
    peak = torch.zeros_like(mass).scatter_reduce_(1, root, mass, reduce="amax")
    ids = torch.arange(n, device=x.device).expand_as(root)
    first = torch.where((mass > 0) & (mass == peak.gather(1, root)), ids, n)
    index = torch.full_like(root, n).scatter_reduce_(1, root, first, reduce="amin") % n

    def largest(values):
        sums = torch.zeros_like(values).scatter_add_(1, root, values)
        size, winner = sums.max(1)
        site = index.gather(1, winner[:, None]).squeeze(1)
        return size, torch.where(size > 0, site, -1)

    m, im = largest(mass)
    c, ic = largest(alive)
    result[frames, 1:] = torch.stack((m, c, im, ic), -1)
    return result


@torch.no_grad()
def components_gpu(local_tensor, side=None):
    """[...,sites,16] -> [...,5] with FP32 sums and minimum-index tie breaks."""
    n = local_tensor.size(-2)
    if side is None:
        side = _side(n)
    if local_tensor.shape[-2:] != (side**3, 3+len(OFFSETS)):
        raise ValueError("Inconsistent local graph")
    x = local_tensor.reshape(-1, n, 3+len(OFFSETS))
    nbr = device_neighbors(side, x.device)
    stats = [_component_stats(part, nbr) for part in x.split(max(1, 2**21 // n))]
    return torch.cat(stats).reshape(*local_tensor.shape[:-2], 5)
