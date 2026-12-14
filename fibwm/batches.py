"""Interleave full passes without dropping, copying or truncating any training window."""

from collections import Counter, defaultdict
import re
import numpy as np
import torch


def epoch_windows(groups, h, steps):
    """Enumerate all valid origins without crossing parent or clock boundaries."""
    layout = {}
    for side, items in groups.items():
        starts = []
        for i, (x, _) in enumerate(items):
            count = x.shape[1] - h - steps + 1
            if count < 1:
                raise ValueError("Insufficient trajectory length")
            for row in range(len(x)):
                starts.extend((i, row, t) for t in range(count))
        layout[side] = np.asarray(starts, dtype=np.int64)
    return layout


def epoch_batches(layout, batch, rng):
    batches = []
    for side, starts in sorted(layout.items()):
        shuffled = rng.permutation(starts)
        batches.extend((side, shuffled[i : i + batch]) for i in range(0, len(starts), batch))
    for j in rng.permutation(len(batches)):
        yield batches[j]


def stratum(source):
    """Training metadata only. Never packed as an input to the network."""
    match = re.match(r"^([a-zA-Z]+).*?-T(\d+)(?:-|$)", source)
    if not match:
        raise ValueError(f"Unknown training stratum: {source}")
    return match[1].lower() + "-T" + match[2]


@torch.no_grad()
def activity(x, h):
    # Mean squared change of broad-sphere orientational order over the observed
    # h-1 intervals. No future, PTM, class, thermostat or phase at any point.
    if h < 2:
        raise ValueError("History too short for activity")
    q = x[..., 1, 28:41].float().norm(dim=-1)
    return q.diff(dim=1).square().mean(-1).unfold(1, h - 1, 1).mean(-1).cpu().numpy()


def interleave(parts, rng):
    """Evenly spaced slots, with a randomized phase per group of equal size."""
    keys = sorted(parts)
    ties = defaultdict(list)
    for key in keys:
        ties[len(parts[key])].append(key)
    slots = {}
    for n, same in ties.items():
        shift = rng.random()
        for i, key in enumerate(rng.permutation(len(same))):
            slots[same[key]] = (np.arange(n) + (i + shift) / len(same)) / n
    order = np.argsort(np.concatenate([slots[k] for k in keys]), kind="stable")
    return np.concatenate([parts[k] for k in keys])[order]


def stratified(starts, labels, actions, batch, rng):
    """Proportional counts, equal total weight per temperature, without replacement."""
    by_label = defaultdict(dict)
    pools = {}
    for p, label in enumerate(labels):
        indices = np.flatnonzero(starts[:, 0] == p)
        by_label[label][p] = np.full(len(indices), p)
        rows, t = starts[indices, 1:].T
        a = actions[p][rows, t]
        rank = np.lexsort((rng.random(len(a)), a))
        # Shuffle inside time quartiles and cycle through the quartiles.
        for high, ix in enumerate(np.array_split(rank, 2)):
            parts = {}
            for k, ranges in enumerate(np.array_split(np.arange(t.max() + 1), 4)):
                if len(ranges):
                    members = ix[(t[ix] >= ranges[0]) & (t[ix] <= ranges[-1])]
                    if len(members):
                        parts[k] = rng.permutation(indices[members])
            pools[p, high] = interleave(parts, rng).tolist() if parts else []
    parents = interleave({k: interleave(v, rng) for k, v in by_label.items()}, rng)
    sizes = Counter(labels[p] for p in parents)
    weights = np.array([len(starts) / (len(sizes) * sizes[k]) for k in labels])
    order = np.empty(len(starts), dtype=int)
    flags = np.empty(len(starts), dtype=int)
    for i, p in enumerate(parents):
        if i % batch == 0:
            balance = 0
        high = int(balance < 0 or (balance == 0 and rng.integers(2)))
        if not pools[p, high]:
            high = 1 - high
        flags[i] = high
        order[i] = pools[p, high].pop()
        balance += 2 * high - 1
    if not np.array_equal(np.sort(order), np.arange(len(starts))):
        raise ValueError("Window coverage changed")
    return starts[order], weights[parents], flags


def horizon_order(plan, warmup):
    """Keep the original LR per update, distribute long batches after initial warmup."""
    counts = Counter()
    for steps, n in plan:
        counts[steps] += n
    if len(counts) != 2:
        raise ValueError("Mixed training needs two horizons")
    short, long = sorted(counts)
    n = sum(counts.values())
    first = min(counts[short], round(n * warmup))
    result = np.full(n, short)
    slots = ((np.arange(counts[long]) + 0.5) * (n - first) / counts[long]).astype(int)
    result[first + slots] = long
    assert Counter(result) == counts
    return np.array_split(result, len(plan))


class MixedBatches:
    """The mixed epochs are update blocks, the complete sweeps are per horizon."""

    def __init__(self, plan, layouts, groups, specs, h, batch, rng, balanced):
        self.blocks = horizon_order(plan, 0.05)
        labels, actions = {}, {}
        if balanced:
            for side, items in groups.items():
                labels[side] = [stratum(a["source"]) for a in specs if a["side"] == side]
                actions[side] = [activity(x, h) for x, _ in items]
        streams = defaultdict(list)
        self.audit = []
        for horizon, _ in plan:
            stream = streams[horizon]
            if not balanced:
                stream.extend((s, t, None) for s, t in epoch_batches(layouts[horizon], batch, rng))
                continue
            for side, layout in sorted(layouts[horizon].items()):
                starts, weight, high = stratified(layout, labels[side], actions[side], batch, rng)
                n = len(starts) // batch * batch
                if n:
                    parents = starts[:n, 0].reshape(-1, batch)
                    distinct = 1 + (np.diff(np.sort(parents, axis=1), axis=1) > 0).sum(1)
                    hot = high[:n].reshape(-1, batch).sum(1)
                    temp = np.array(labels[side])[starts[:, 0]]
                    self.audit.append(
                        dict(
                            steps=horizon,
                            side=side,
                            samples=len(starts),
                            full_batches=n // batch,
                            tail=len(starts) - n,
                            distinct_min=int(distinct.min()),
                            distinct_mean=float(distinct.mean()),
                            active_mean=float(hot.mean()),
                            half_active=float((hot == batch // 2).mean()),
                            contributions={
                                str(k): float(weight[temp == k].sum()) for k in np.unique(temp)
                            },
                        )
                    )
                for i in range(0, len(starts), batch):
                    # Reduce by nominal batch size even on tails, retaining each origin's mass.
                    w = weight[i : i + batch]
                    stream.append((side, starts[i : i + batch], w * (len(w) / batch)))
        self.epochs = []
        indices = Counter()
        for block in self.blocks:
            parts = []
            for steps in block.tolist():
                parts.append((steps, *streams[steps][indices[steps]]))
                indices[steps] += 1
            self.epochs.append(parts)
        assert all(indices[k] == len(v) for k, v in streams.items())
        self.counts = [dict(Counter(p[0] for p in b)) for b in self.epochs]
        self.samples = [sum(len(p[2]) for p in b) for b in self.epochs]
