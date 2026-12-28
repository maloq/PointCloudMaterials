"""Label-free prefix cover, local importance weights and hierarchical sampling."""
import random
import torch
from . import HISTORY, STEP_PS
from .neighbors import spacing
from .state import lengths, type_batch, center
from .geometry import local_invariants
from .config import LagConfig


def spatial_weights_at(w0, t, alpha_min=.35, decay_steps=64.):
    t = torch.as_tensor(t, device=w0.device, dtype=w0.dtype)
    return alpha_min*w0 + (1-alpha_min)*(1+(w0-1)*torch.exp(-t/decay_steps))


@torch.no_grad()
def particle_twoview_descriptors(q_hist, v_hist, L_hist, types=None, fast=True):
    ids = [0, HISTORY-1, HISTORY]
    L = lengths(L_hist)[:, ids]
    q = q_hist[:, ids] / L
    v = center(v_hist[:, :HISTORY+1])
    rms = v.square().mean((1, 2, 3), keepdim=True).clamp_min(1e-12).sqrt()
    vel = (v[:, ids]/rms).flatten(0, 1)
    tags = type_batch(types, q)
    if tags is not None:
        tags = tags.repeat_interleave(3, 0)
    inv = local_invariants(q.flatten(0, 1), vel, vel, tags, fast)
    first, prev, last = torch.cat((inv[..., :4], inv[..., 6:]), -1).unflatten(0, (-1, 3)).unbind(1)
    d = torch.cat((last, (last-prev).abs(), (last-first).abs(), last-first), -1)
    mean = d.mean(1)
    n = q.size(2)
    length = L[:, -1, 0]
    global_view = torch.cat((mean, d.std(1, unbiased=False), torch.quantile(d, .95, 1)-mean,
        torch.quantile(d, .05, 1)-mean, (n/length.pow(3)).log(),
        (rms[:, 0, 0]*STEP_PS/(length*spacing(n))).log(), (length/L[:, 0, 0]).log()), -1)
    return d, global_view


def _assign(x, centers):
    return torch.cdist(x, centers, compute_mode="donot_use_mm_for_euclid_dist").argmin(-1)


def _centers(x, k, generator=None):
    """Gonzalez if generator is None, otherwise k-means++ followed by Lloyd iterations."""
    chosen = [x[0]]
    distance = x.new_full((len(x),), torch.inf)
    for _ in range(1, min(k, len(x))):
        distance = torch.minimum(distance, (x-chosen[-1]).square().sum(1))
        if distance.max() <= 1e-12:
            break
        i = distance.argmax() if generator is None else torch.multinomial(distance, 1, generator=generator)[0]
        chosen.append(x[i])
    centers = torch.stack(chosen)
    if generator is not None:
        for _ in range(12):
            idx = _assign(x, centers)
            sums = torch.zeros_like(centers).index_add_(0, idx, x)
            count = idx.bincount(minlength=len(centers))[:, None]
            centers = torch.where(count > 0, sums / count.clamp_min(1), centers)
    return centers


class ParticlePrefixPartition:
    def __init__(self, cfg=LagConfig(), seed=0):
        self.cfg, self.seed = cfg, seed

    @torch.no_grad()
    def fit(self, local, global_view):
        """Fit on [windows,N,D] sites or an already sampled [sites,D] reservoir."""
        x = global_view.detach().cpu().double()
        keys, inverse = torch.unique((x*1000).round(), dim=0, return_inverse=True)
        first = torch.full((len(keys),), len(x)).scatter_reduce_(
            0, inverse, torch.arange(len(x)), reduce="amin")
        x = x[first].float()
        self.mean = x.mean(0)
        self.std = x.std(0, unbiased=False).clamp_min(1.e-3)
        self.global_centers = _centers((x-self.mean)/self.std, self.cfg.eps_net_cells)
        rng = torch.Generator().manual_seed(self.seed)
        sites = local.detach().cpu().float()
        if sites.ndim == 3:
            sites = sites[first].flatten(0, 1)
        if len(sites) > 65536:
            sites = sites[torch.randperm(len(sites), generator=rng)[:65536]]
        self.local_mean = sites.mean(0)
        self.local_std = sites.std(0, unbiased=False).clamp_min(1e-3)
        z = (sites-self.local_mean) / self.local_std
        self.pca = torch.linalg.eigh(z.T @ z)[1][:, -12:]
        self.local_centers = _centers(z @ self.pca, self.cfg.local_codebook_cells, rng)
        return self

    def cells(self, x):
        return _assign((x-self.mean.to(x))/self.std.to(x), self.global_centers.to(x))

    def spatial_weights(self, local):
        z = ((local-self.local_mean.to(local))/self.local_std.to(local)) @ self.pca.to(local)
        idx = _assign(z, self.local_centers.to(local))
        count = local.new_zeros(len(local), len(self.local_centers))
        count.scatter_add_(1, idx, torch.ones_like(idx, dtype=local.dtype))
        w = local.size(1) / ((count>0).sum(1, keepdim=True)*count.gather(1, idx))
        # Redistribute clipped mass over uncapped sites, respecting both constraints.
        cap = self.cfg.spatial_weight_cap
        for _ in range(len(self.local_centers)):
            fixed = w >= cap
            free = w.masked_fill(fixed, 0)
            scale = (local.size(1) - cap*fixed.sum(1, keepdim=True)) / free.sum(1, keepdim=True).clamp_min(1e-8)
            w = torch.where(fixed, cap, free*scale)
        return w.clamp_max(cap)

    def state_dict(self):
        return {k: v for k, v in vars(self).items() if torch.is_tensor(v)}

    def load_state_dict(self, data):
        vars(self).update(data)


class HierarchicalLawSampler:
    """Rows are (N, cell, parent, offset, available_steps)."""
    def __init__(self, rows, horizon, seed=0):
        self.rng = random.Random(seed)
        self.buckets = {}
        for n, cell, parent, t, available in rows:
            if 0 <= t <= available-horizon:
                entry = self.buckets.setdefault(n, {}).setdefault(cell, {}).setdefault(parent, set())
                entry.add(t)
        if not self.buckets:
            raise ValueError("No complete windows at this horizon")
        for cells in self.buckets.values():
            for parents in cells.values():
                for p in parents:
                    parents[p] = sorted(parents[p])

    def sample(self, batch=1, n=None):
        choose = self.rng.choice
        cells = self.buckets[n if n is not None else choose(list(self.buckets))]
        result = []
        for _ in range(batch):
            offsets = choose(list(cells.values()))
            parent = choose(list(offsets))
            result.append((parent, choose(offsets[parent])))
        return result

    def state_dict(self):
        return self.rng.getstate()

    def load_state_dict(self, state):
        self.rng.setstate(state)
