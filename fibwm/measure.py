"""Frozen causal partitions and eager functional or gradient protection."""

from dataclasses import dataclass

import torch

from .correlation import block_features


@torch.no_grad()
def descriptors(history, geo):
    """Normalized observations only. The last two frames suffice for activity."""
    z = history[:, -1].float()
    previous = history[:, -2] if history.size(1) > 1 else z
    near = geo.inner_neighbors(z.flatten(-2)).view_as(z)
    local = torch.cat((block_features(z), block_features(z - near).abs(),
                       block_features(z - previous).abs()), -1)
    std, mean = torch.std_mean(local, dim=1, unbiased=False)
    return local, torch.cat((mean, std), -1)


def pooled_features(x):
    """Invariant per-window summaries, preserving any leading time axes."""
    std, mean = torch.std_mean(block_features(x.float()), dim=-2, unbiased=False)
    return torch.cat((mean, std), -1)


def local_features(x, geo):
    """Local invariant statistics, keeping the site axis until after the RFF."""
    values = block_features(x.float())
    # Include the central site with unit weight alongside the normalized shell.
    # Its DC response is zero for an empty shell, leaving just the center.
    inner = geo.inner[:len(x)]
    moments = torch.cat((values, values.square()), -1)
    near = geo.apply(moments, inner)
    mass = 1 + inner[:, 0, 0, 0, 0].view(len(x), *([1] * (values.ndim - 1)))
    mean, second = ((moments + near) / mass).chunk(2, -1)
    std = (second - mean.square()).clamp_min(1e-6).sqrt()
    return torch.cat((mean, std), -1)


@torch.no_grad()
def twoview_descriptors(history, geo):
    """Current structure, one-step activity and unsigned/signed prefix drift."""
    z, first = history[:, -1].float(), history[:, 0].float()
    prev = history[:, -2] if history.size(1) > 1 else z
    current = block_features(z)
    local = torch.cat((current, block_features(z - prev).abs(),
                       block_features(z - first).abs(), current - block_features(first)), -1)
    std, mean = torch.std_mean(local, dim=1, unbiased=False)
    return local, torch.cat((mean, std), -1)


def _nearest(x, centers):
    return torch.cdist(x, centers, compute_mode="donot_use_mm_for_euclid_dist").argmin(-1)


def _farthest_first(x, max_cells, rng):
    """Deterministic CPU Gonzalez cover. Ties follow input order."""
    index = (x - x.mean(0)).square().sum(-1).argmax()
    centers = []
    distance = x.new_full((len(x),), torch.inf)
    for _ in range(min(len(x), max_cells)):
        centers.append(x[index])
        distance = torch.minimum(distance, (x - centers[-1]).square().sum(-1))
        radius2, index = distance.max(0)
        if radius2 <= 1e-12:
            break
    # Each selected point is distinct and owns at least itself.
    return torch.stack(centers)


def _codebook(x, cells, rng):
    """CPU k-means++ with a private generator. Discard cells with no support."""
    centers = [x[torch.randint(len(x), (), generator=rng)]]
    distance = torch.full((len(x),), torch.inf)
    for _ in range(1, min(cells, len(x))):
        distance = torch.minimum(distance, (x - centers[-1]).square().sum(-1))
        if distance.max() <= 1e-12:
            break
        centers.append(x[torch.multinomial(distance, 1, generator=rng).item()])
    centers = torch.stack(centers)
    for _ in range(20):
        labels = _nearest(x, centers)
        counts = torch.bincount(labels, minlength=len(centers))
        sums = torch.zeros_like(centers).index_add_(0, labels, x)
        keep = counts > 0
        updated = sums[keep] / counts[keep, None]
        if torch.equal(centers, updated):
            break
        centers = updated
    return centers[_nearest(x, centers).unique()]


@dataclass(frozen=True)
class PrefixPartition:
    mean: torch.Tensor
    axes: torch.Tensor
    local_centers: torch.Tensor
    global_centers: torch.Tensor
    global_mean: torch.Tensor | None = None
    global_std: torch.Tensor | None = None

    @property
    def eps_net(self):
        return self.global_mean is not None

    @classmethod
    @torch.no_grad()
    def fit(cls, prefixes, seed, *, max_sites=65536, eps_net_cells=0, pooled_batches=None):
        """One pass over (normalized history, geometry) batches. Bound PCA memory
        with a uniform reservoir of sites, retaining every global descriptor.
        """
        rng = torch.Generator().manual_seed(seed)
        samples, priorities, windows = [], [], []
        size = 0
        for history, geo in prefixes:
            if eps_net_cells:
                local, pooled = twoview_descriptors(history, geo)
                # All offsets enter the cover. Bound site transfers for local PCA.
                if local.size(1) > 64:
                    idx = torch.randperm(local.size(1), generator=rng)[:64]
                    local = local.index_select(1, idx.to(local.device))
            else:
                local, pooled = descriptors(history, geo)
            windows.append(pooled.cpu())
            flat = local.flatten(0, 1)
            samples.append(flat.cpu())
            priorities.append(torch.rand(len(flat), generator=rng))
            size += len(flat)
            if size > 2 * max_sites:
                keys, idx = torch.cat(priorities).topk(max_sites)
                samples, priorities, size = [torch.cat(samples)[idx]], [keys], max_sites
        if not windows:
            raise ValueError("Need at least one training prefix")
        x = torch.cat(samples)
        if size > max_sites:
            x = x[torch.cat(priorities).topk(max_sites).indices]
        mean = x.mean(0)
        x = x - mean
        _, axes = torch.linalg.eigh(x.T @ x)
        axes = axes[:, -12:].contiguous()
        if eps_net_cells:
            if pooled_batches is not None:
                pooled_batches.extend(windows)
            pooled = torch.cat(windows)
            std, avg = torch.std_mean(pooled, dim=0, unbiased=False)
            std = std.clamp_min(1e-6)
            centers = _farthest_first((pooled - avg) / std, eps_net_cells, rng)
            return cls(mean, axes, _codebook(x @ axes, 32, rng), centers, avg, std)
        return cls(mean, axes, _codebook(x @ axes, 32, rng),
                   _codebook(torch.cat(windows), 16, rng))

    def to(self, device):
        return type(self)(**{k: None if v is None else v.to(device) for k, v in vars(self).items()})

    def standardize(self, pooled):
        return (pooled - self.global_mean) / self.global_std if self.eps_net else pooled

    def regimes(self, pooled):
        return _nearest(self.standardize(pooled), self.global_centers)

    @torch.no_grad()
    def assign(self, history, geo):
        describe = twoview_descriptors if self.eps_net else descriptors
        local, pooled = describe(history, geo)
        codes = _nearest((local - self.mean) @ self.axes, self.local_centers)
        counts = local.new_zeros(len(local), len(self.local_centers))
        counts.scatter_add_(1, codes, torch.ones_like(codes, dtype=local.dtype))
        occupied = (counts > 0).sum(1, keepdim=True)
        weights = codes.size(1) / (occupied * counts.gather(1, codes))
        return weights, self.regimes(pooled)


def global_weights(probabilities):
    """Inverse mass per supported regime, without batch renormalization."""
    occupied = probabilities > 0
    return torch.where(occupied, (occupied.sum() * probabilities).reciprocal().clamp(max=10.), 0.)


class DOptimalMemory:
    """Frozen prefix/response pairs with a single design across grid sizes."""

    def __init__(self, state=None, device="cpu"):
        self.banks = {}
        self.steps = 0
        self.weights = torch.empty(0, dtype=torch.float64)
        if state is not None:
            self.steps = state["steps"]
            self.banks = {side: tuple(x.to(device) for x in bank)
                          for side, bank in state["banks"].items()}
            self.weights = state["weights"].cpu()

    @property
    def active(self):
        return bool(self.banks)

    def state_dict(self):
        return dict(steps=self.steps, banks=self.banks, weights=self.weights)

    @staticmethod
    @torch.no_grad()
    def design_weights(features):
        """Multiplicative D-design updates using the Kiefer-Wolfowitz sensitivities."""
        x, inverse, counts = torch.unique(features.cpu().double(), dim=0,
                                          return_inverse=True, return_counts=True)
        # Work in the supported principal subspace of the standardized descriptors.
        if x.size(1) > 24:
            u, s, _ = torch.linalg.svd(x, full_matrices=False)
            x = u[:, :24] * s[:24]
        x = torch.cat((torch.ones_like(x[:, :1]), x), 1)
        ridge = torch.eye(x.size(1), dtype=x.dtype) * 1e-7
        w = x.new_full((len(x),), 1 / len(x))
        for _ in range(256):
            info = x.T @ (w[:, None] * x) + ridge
            sensitivity = (x * torch.linalg.solve(info, x.T).T).sum(1)
            average = w @ sensitivity
            if sensitivity.max() <= (1 + 1e-6) * average:
                break
            w = w * sensitivity / average
        return (w / w.sum() / counts)[inverse]

    def _summary(self, model, history, pitch, atoms):
        state = model.initialize(history, pitch, sample=False, atoms=atoms)[0]
        for state, _ in model.rollout(state, self.steps, sample=False):
            pass
        return pooled_features(model.decode_latent(state.z, state.geometry, noise=False))

    @torch.no_grad()
    def freeze(self, model, batches, features, forecast_steps):
        """Batches and feature rows have the same side-major order."""
        if self.active:
            raise ValueError("Anchor targets are already frozen")
        self.steps = min(16, forecast_steps)
        self.weights = self.design_weights(features)
        for side, (history, pitch, atoms) in batches.items():
            history, pitch, atoms = (x.detach().clone() for x in (history, pitch, atoms))
            # Match the replay batch size and bound peak memory on large grids.
            refs = [self._summary(model, *part) for part in
                    zip(history.split(4), pitch.split(4), atoms.split(4), strict=True)]
            self.banks[side] = history, pitch, atoms, torch.cat(refs)

    def loss(self, model, rng, size=4):
        """Sample globally, then batch compatible geometries without reweighting."""
        draws = rng.choice(len(self.weights), size=size, p=self.weights.numpy())
        offset, total = 0, 0.
        for history, pitch, atoms, ref in self.banks.values():
            indices = draws[(draws >= offset) & (draws < offset + len(ref))] - offset
            offset += len(ref)
            if len(indices):
                idx = torch.as_tensor(indices, device=history.device)
                pred = self._summary(model, history[idx], pitch[idx], atoms[idx])
                total = total + (pred - ref[idx]).square().mean(1).sum()
        return model.cfg.dopt_weight * total / size


def _min_norm_weights(gram):
    """Frank-Wolfe on the simplex with exact quadratic line search."""
    n = len(gram)
    vertices = torch.eye(n, device=gram.device, dtype=gram.dtype)
    w = gram.new_full((n,), 1 / n)
    for _ in range(30):
        grad = gram @ w
        direction = vertices.index_select(0, grad.argmin().view(1))[0] - w
        curvature = direction @ gram @ direction
        step = (-direction.dot(grad) / curvature.clamp_min(1e-30)).clamp(0, 1)
        w = w + step * direction
    return w


class RegimeArchiveOptimizer:
    """Replace raw gradients in place between GraphStep and clipping/AdamW."""

    def __init__(self, parameters, cagrad_phi, state=None):
        self.params = [p for p in parameters if p.requires_grad]
        self.sizes = [p.numel() for p in self.params]
        self.phi = cagrad_phi
        self.vectors = torch.zeros(16, sum(self.sizes), device=self.params[0].device,
                                   dtype=torch.float32)
        self.counts = [0] * 16
        if state is not None:
            self.vectors.copy_(state["vectors"])
            self.counts = list(state["counts"])

    def state_dict(self):
        return dict(vectors=self.vectors, counts=self.counts.copy())

    @torch.no_grad()
    def step(self, regime, supported=None):
        if not self.phi:
            return
        raw = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                         for p in self.params]).float()
        self.counts[regime] += 1
        self.vectors[regime].lerp_(raw, max(.15, 1 / self.counts[regime]))
        active = [i for i, count in enumerate(self.counts)
                  if count and (supported is None or i in supported)]
        grads = self.vectors[active].double()
        direction = grads.mean(0)
        if len(active) > 1:
            # Accumulate the tiny Gram system and norms in double even with TF32 enabled.
            w = _min_norm_weights(grads @ grads.T)
            gw = w @ grads
            scale = self.phi * torch.linalg.vector_norm(direction) / torch.linalg.vector_norm(gw).clamp_min(1e-12)
            direction = direction + scale * gw
        for p, part in zip(self.params, direction.float().split(self.sizes), strict=True):
            if p.grad is not None:
                p.grad.copy_(part.view_as(p))
