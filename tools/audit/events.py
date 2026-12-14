"""Event, survival, skill and growth diagnostics. All times are confirmations."""

import numpy as np
from scipy.stats import wasserstein_distance

CLOCK = (16, 80, 240, 480, 960)
EDGES = (4, 8, 16, 30, 64, 128)
DIST = np.stack(np.unravel_index(np.arange(512), (8,) * 3), 1)
dif = np.abs(DIST[:, None] - DIST)
D = np.linalg.norm(np.minimum(dif, 8 - dif), axis=-1)


def first(mask):
    return np.where(mask.any(-1), mask.argmax(-1) + 1, 0)


def sustained(x, cut, n=5):
    hit = np.lib.stride_tricks.sliding_window_view(x >= cut, n, axis=-1).all(-1)
    return np.where(hit.any(-1), hit.argmax(-1) + n, 0)


def times(counts, atoms=2048):
    mass, largest, shared = counts[..., 0], counts[..., 4], counts[..., 6]
    out = {
        f"core{k}": np.where((t := first(shared[..., 4:] >= k)) > 0, t + 4, 0) for k in (8, 15, 30)
    }
    out.update({f"p{k}": sustained(mass, atoms * k / 100) for k in (1, 5, 10, 20, 50)})
    out.update({f"n{k}": sustained(largest, k) for k in (8, 30, 100)})
    return out


def graph_times(graph):
    a = graph[..., 2]
    single = first(a[..., 4:] >= 30)
    return {
        "graph30": np.where(single > 0, single + 4, 0),
        "double30": sustained(a, 30),
        "graph5": sustained(graph[..., 0], 102.4),
    }


def passage(x, a, b, window=80):
    """Fixed follow-up after reaching a. Unresolved trajectories remain explicit."""
    x = np.atleast_2d(x)
    origin = sustained(x, a)
    i = np.where((origin > 0) & (origin + window <= x.shape[-1]))[0]
    if not len(i):
        return {"at_risk": 0}
    y = x[i[:, None], origin[i, None] + np.arange(window)]
    up = sustained(y, b)
    down = sustained(-y, -(a - 1e-4))
    return {
        "at_risk": len(i) / len(x),
        "grow": (up > 0).mean(),
        "fall": (down > 0).mean(),
        "win": ((up > 0) & ((down == 0) | (up < down))).mean(),
        "delay_ps": np.where(up > 0, up, window).mean() * 0.1,
        "slope": (y[:, -1] - x[i, origin[i] - 1]).mean() / (window * 0.1),
    }


def transitions(x, lag):
    """System maximum. Never equate this with a tracked cluster."""
    b = np.digitize(np.atleast_2d(x), EDGES)
    m = np.bincount((b[:, :-lag] * 7 + b[:, lag:]).ravel(), minlength=49).reshape(7, 7)
    return m


def kinetic(counts):
    largest = counts[..., 4]
    summary = {
        k: counts[..., i].mean()
        for k, i in (("tiny", 1), ("small", 2), ("mass", 0), ("largest", 4))
    }
    for a, b, x in (
        (8, 30, largest),
        (30, 100, largest),
        (1, 5, counts[..., 0] / 20.48),
        (5, 10, counts[..., 0] / 20.48),
        (10, 50, counts[..., 0] / 20.48),
    ):
        for k, v in passage(x, a, b).items():
            summary[f"{a}_{b}_{k}"] = v
    # Failed ordering episodes, and the first return after a gap, before a core.
    durations = []
    returned = []
    attempts = []
    wait = []
    no_core = []
    for row, stop in zip(largest, times(counts)["core30"]):
        y = row[: stop or len(row)] >= 4
        starts = np.flatnonzero(y & ~np.r_[False, y[:-1]])
        stops = np.flatnonzero(~y & np.r_[False, y[:-1]])
        attempts.append(len(stops))
        no_core.append(stop == 0)
        durations.extend(0.1 * (stops - starts[: len(stops)]))
        for end in stops[stops + 80 <= len(y)]:
            k = first(y[end : end + 80])
            returned.append(k > 0)
            if k > 0:
                wait.append(float(k) * 0.1)
    summary.update(failed=np.mean(attempts), no_core=np.mean(no_core))
    for k, l in (("life_ps", durations), ("return8", returned), ("wait_ps", wait)):
        if len(l):
            summary[k] = np.mean(l)
    return summary


def spatial(graph, target, target_t, prefix, mobility):
    """A location is a proxy. Score missing events, then location conditional on hits."""
    t = graph_times(graph)["graph30"]
    guess = graph[np.arange(len(t)), np.maximum(t - 1, 0), 4].astype(int)
    ok = (t > 0) & (guess >= 0)
    a = np.bincount(guess[ok], minlength=512) / len(t)
    probs = np.r_[a, 1 - a.sum()]
    truth = int(target) if target_t else 512
    # Uniform place given the same event forecast. Include non-events.
    uni = np.r_[np.full(512, a.sum() / 512), 1 - a.sum()]
    y = np.eye(1, 513, truth).ravel()
    out = {
        "space_bs": np.sum((probs - y) ** 2),
        "uniform_bs": np.sum((uni - y) ** 2),
        "hit": bool(target_t),
        "loc_rate": a.sum(),
        "joint_coverage": float(ok.any() and target_t > 0),
    }
    if target_t:
        q = np.linalg.norm(prefix, axis=-1)
        for k, score in (("location", a), ("q6", q), ("slow", -mobility)):
            out[k + "_dist"] = np.mean(D[target, np.flatnonzero(score == score.max())])
            for frac in [5, 10, 20]:
                count = round(frac * 512 / 100)
                v = score[target]
                out[k + str(frac)] = np.clip((count - (score > v).sum()) / (score == v).sum(), 0, 1)
        out["random_dist"] = D[target].mean()
        if ok.any():
            out["pred_dist"] = D[target, guess[ok]].mean()
            out["near_cond"] = (D[target, guess[ok]] <= 1.75).mean()
            out["corr_q6"] = np.corrcoef(q, a)[0, 1] if q.std() > 0 else np.nan
        out["near_all"] = (a * (D[target] <= 1.75)).sum()
    return out


def fair_brier(p, y, m):
    return (p - y) ** 2 - p * (1 - p) / (m - 1)


def group_skill(y, p, m):
    """Other melts of the same (material,protocol,T). Exact expected permutation loss."""
    if len(y) < 2:
        raise ValueError("No sibling melt")
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    ref = (y.sum() - y + 0.5) / len(y)
    pp = (p * m + 0.5) / (m + 1)
    bs = (p - y) ** 2
    perm = ((p[None, :] - y[:, None]) ** 2).mean(1)
    bits = y * np.log2(pp / ref) + (1 - y) * np.log2((1 - pp) / (1 - ref))
    return {
        "p": p,
        "y": y,
        "bs": bs,
        "fair": fair_brier(p, y, m) if m > 1 else bs,
        "baseline": (ref - y) ** 2,
        "shuffled": perm,
        "gain": perm - bs,
        "bits": bits,
        "ref": ref,
    }


def survival(t, horizon=960):
    """All parents observed up to the same administrative cutoff. Keep the survivor mass."""
    t = np.asarray(t).ravel()
    hist = np.bincount(t, minlength=horizon + 1)[1:]
    risk = len(t) - np.r_[0, hist.cumsum()[:-1]]
    s = 1 - hist.cumsum() / len(t)
    return s, np.divide(hist, risk, out=np.full(horizon, np.nan), where=risk > 0)


def distribution(y, p, horizon=960):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    s, h = survival(y, horizon)
    a, b = survival(p, horizon)
    obs = np.where(y > 0, y, horizon) * 0.1
    est = np.where(p > 0, p, horizon) * 0.1
    d = {
        "w1_ps": wasserstein_distance(obs, est),
        "surv_mae": np.abs(s - a).mean(),
        "md_rate": 1 - s[-1],
        "sim_rate": 1 - a[-1],
        "md_mean": obs.mean(),
        "sim_mean": est.mean(),
        "md_std": obs.std(),
        "sim_std": est.std(),
    }
    for k in [10, 25, 50, 75, 90]:
        for label, z in (("md", obs), ("sim", est)):
            d[f"{label}_q{k}"] = np.percentile(z, k)
    return d, np.stack([s, a, h, b], -1)


def competing(x, lo, hi, dwell=5):
    """Hits of predeclared basins. Right-censored branches are never counted as losses."""
    if not lo < hi:
        raise ValueError("Basins overlap")
    ia = sustained(-x, -lo, dwell)
    ib = sustained(x, hi, dwell)
    b = (ib > 0) & ((ia == 0) | (ib < ia))
    a = (ia > 0) & ((ib == 0) | (ia < ib))
    return np.where(b, 1, np.where(a, -1, 0))


def committor(md, model, lo, hi, dwell=5):
    """[start,branch,time], same basins, clock and physical restart protocol required."""
    if (
        md.ndim != 3
        or model.ndim != 3
        or min(md.shape[1], model.shape[1]) < 2
        or md.shape[::2] != model.shape[::2]
    ):
        raise ValueError("Independent branches from matched starts required")
    out = {}
    for name, x in (("md", md), ("sim", model)):
        if not np.isfinite(x).all():
            raise ValueError("Invalid data")
        c = competing(x, lo, hi, dwell)
        low = (c == 1).mean(1)
        high = 1 - (c == -1).mean(1)
        out[name + "_lower"] = low
        out[name + "_upper"] = high
        out[name + "_unresolved"] = (c == 0).mean(1)
        out[name + "_q"] = np.where((c == 0).any(1), np.nan, low)
    return out
