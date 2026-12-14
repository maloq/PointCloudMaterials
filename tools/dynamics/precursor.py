"""Audit only. Atomic pre-order, core shells and prospective time landmarks."""

import json
import sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import hypergeom
from fibwm.fields import pair_harmonics, SH_NORMS, estimate_r0, grid, weights, partition
from tools.fate.atoms import paths, read, save, ROOT, N
from tools.fate.lineage import connect
from tools.fate.stages import first

LAGS = (1, 4, 16, 40, 80, 160)
OUT = ROOT / "precursor"


def coherence(x, b, edges):
    q = pair_harmonics(x, b, edges, SH_NORMS)[:, 36:49]
    unit = q / np.linalg.norm(q, axis=1, keepdims=True).clip(min=1.0e-10)
    i, j = edges.T
    corr = np.einsum("ij,ij->i", unit[i], unit[j])
    deg = np.bincount(edges.ravel(), minlength=len(x))
    counts = np.bincount(edges[corr > 0.5].ravel(), minlength=len(x))
    avg = np.bincount(edges.ravel(), weights=np.repeat(corr, 2), minlength=len(x)) / deg.clip(min=1)
    return counts, avg, deg


def markers(x, b, cut, liquid):
    edges = cKDTree(x, boxsize=b).query_pairs(cut, output_type="ndarray")
    solid = ~liquid
    num, avg, degree = coherence(x, b, edges)
    subset = edges[liquid[edges].all(1)]
    count, cor, nn = coherence(x, b, subset)
    u, v = edges.T
    adjacent = np.zeros(len(x), bool)
    adjacent[u[solid[v]]] = True
    adjacent[v[solid[u]]] = True
    pre = liquid & (num >= 7)
    strict = liquid & (num >= 7) & (avg > 0.6)
    independent = liquid & (count >= 7)
    return dict(
        pre=pre,
        strict=strict,
        masked=independent,
        relaxed=liquid & (num >= 6),
        liquid=liquid,
        remote=liquid & ~adjacent,
        score=avg,
        clean_score=cor,
        degree=degree,
        clean_degree=nn,
    ), edges


def sustained(size, nxt, minimum):
    run = np.zeros(len(size), int)
    for i in range(len(size) - 1, -1, -1):
        if size[i] >= minimum:
            run[i] = 1 + (run[nxt[i]] if nxt[i] >= 0 else 0)
    return run >= 5


def exposure(
    mask,
    x,
    keys=(
        "pre",
        "masked",
        "strict",
        "relaxed",
        "score",
        "clean_score",
        "mobile",
        "degree",
        "clean_degree",
    ),
):
    row = dict(n=int(mask.sum()))
    if row["n"]:
        for key in keys:
            row[key] = float(x[key][mask].mean())
    return row


def surface(ids, labels, edges, key):
    core = np.zeros(N, bool)
    core[ids] = True
    i, j = edges.T
    a, b = np.r_[i, j], np.r_[j, i]
    eligible = labels["liquid"]
    mask = core[a] & eligible[b]
    deg = np.bincount(a[mask], minlength=N)
    surface = deg > 0
    hit = np.bincount(a[mask & labels[key][b]], minlength=N) > 0
    if not surface.any():
        return dict(n=0)
    prob = hypergeom.sf(0, eligible.sum(), labels[key].sum(), deg[surface])
    return dict(n=int(surface.sum()), covered=float(hit[surface].mean()), null=float(prob.mean()))


def data(p):
    from tools.paired_md.phase import Observation

    dest = OUT / p.name
    if dest.exists():
        return
    q, b, counts, meta = read(p)
    mat = meta["material"]
    cut = {"Ni": 3.2, "Al": 3.70}[mat]
    obs = Observation(mat, np.ones(N, np.uint8), component_minimum=2)
    with np.load(ROOT / "groups" / p.name) as a:
        assert a["parent"] == meta["parent"] and a["checked"]
        np.testing.assert_array_equal(a["ticks"], meta["ticks"])
        off, size, atom = a["offsets"], a["size"], a["ids"]
    starts = np.r_[0, np.cumsum(size, dtype=int)]
    ids = [atom[i:j].astype(int).tolist() for i, j in zip(starts, starts[1:])]
    _, nxt, _, _ = connect(off, ids)
    times = np.repeat(np.arange(len(off) - 1), np.diff(off))
    stable = sustained(size, nxt, 30)

    def onset(threshold):
        good = np.flatnonzero(sustained(size, nxt, threshold) & (times >= 16))
        if not len(good):
            return -1, np.array([], int)
        t = int(times[good[0]])
        c = good[times[good] == t]
        return t, np.asarray(ids[c[np.argmax(size[c])]])

    r = estimate_r0(q[16], b[16])
    side, pitch = grid(b[16], r)
    cache = {}

    def at(t):
        if t not in cache:
            box = b[t]
            x = np.mod(q[t].astype(float), box)
            assert obs(q[t], box)[0] == counts[t]
            liq = np.asarray(obs.data.particles["Structure Type"]) == 0
            params, edges = markers(x, box, cut, liq)
            # Strictly historical motion, subtracting affine box changes and translation.
            dx = x / box - q[t - 4] / b[t - 4]
            dx -= np.rint(dx)
            params["mobile"] = np.linalg.norm((dx - dx.mean(0)) * box / r, axis=1)
            cache[t] = params, edges, x
        return cache[t]

    marks = {}
    arrays = {}
    before = []
    shells = []
    cover = []
    prospect = []
    # Exclude times already observed at 5% for five frames.
    gate = first(counts[17:] >= 0.05 * N)
    end = 17 + gate + 4 if gate >= 0 else len(counts)
    for level in (8, 30, 60):
        event, core = onset(level)
        marks[str(level)] = event
        if event < 0:
            continue
        take = np.zeros(N, bool)
        take[core] = True
        for lag in LAGS:
            t = event - lag
            if t < 16:
                continue
            z, _, x = at(t)
            for pop in ("liquid", "remote"):
                for group, mask in [("future", take), ("rest", ~take)]:
                    before.append(
                        dict(
                            level=level, lag=lag, group=group, pop=pop, **exposure(z[pop] & mask, z)
                        )
                    )
        z, edges, x = at(event)
        d = cKDTree(x[core], boxsize=b[event]).query(x)[0] / cut
        shell = np.digitize(d, [1, 1.5, 2, 3], right=True)
        for k in range(5):
            shells.append(dict(level=level, layer=k, **exposure(z["liquid"] & (shell == k), z)))
        for key in ("pre", "masked", "strict"):
            cover.append(dict(level=level, metric=key, **surface(core, z, edges, key)))
        if level == 30:
            for label, t in [("lead", event - 16), ("core", event)]:
                if t >= 16:
                    marks[label] = t
                    arrays[label + "_core"] = core
    # Fixed schedule independent of subsequent crystallization. At-risk atoms only.
    for t in range(16, end, 20):
        if t + 8 >= len(off) - 1:
            break
        z, _, _ = at(t)
        for lag in (4, 16, 80):
            j = t + lag
            if j + 4 >= len(off) - 1:
                continue
            future = np.zeros(N, bool)
            for k in range(off[j], off[j + 1]):
                if stable[k]:
                    future[ids[k]] = True
            for pop in ("liquid", "remote"):
                eligible = z[pop]
                for key in ("pre", "masked", "strict"):
                    positive = z[key] & eligible
                    prospect.append(
                        (
                            t,
                            lag,
                            pop,
                            key,
                            int(positive.sum()),
                            int(eligible.sum()),
                            int((future & positive).sum()),
                            int((future & eligible).sum()),
                        )
                    )
        if t not in marks.values() and t != 16:
            cache.pop(t, None)
    marks["start"] = 16
    for label in ("start", "lead", "core"):
        if label not in marks:
            continue
        t = marks[label]
        z, _, x = at(t)
        w = partition(weights(x, b[t], side))
        # One mass per center and class. Unlabeled liquid and precursor are disjoint.
        masks = np.stack(
            [z[k] for k in ("liquid", "remote", "pre", "masked", "strict")]
            + [z["pre"] & z["remote"], np.ones(N, bool)],
            1,
        )
        arrays[label + "_mass"] = (w @ masks.astype(float)).astype(np.float32)
        if label != "start":
            arrays[label + "_q"] = q[t - 16 : t + 1]
            arrays[label + "_b"] = b[t - 16 : t + 1]
    save(
        dest,
        **meta,
        r0=r,
        side=side,
        pitch=pitch,
        marks=json.dumps(marks),
        before=json.dumps(before),
        shells=json.dumps(shells),
        cover=json.dumps(cover),
        prospective=json.dumps(prospect),
        **arrays,
    )
    print("ORDER", mat, p.name, marks, flush=True)


if __name__ == "__main__":
    files = paths("metals")
    for arg in sys.argv[1:]:
        data(files[int(arg)])
