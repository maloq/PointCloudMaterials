"""Held-out MD only. Atoms are linked before projection to the periodic spheres."""

from pathlib import Path
import sys
import numpy as np
from fibwm import timing, STEP_PS
from fibwm.data import read_md, load, check_clock
from fibwm.fields import partition, weights, project
from tools.kinetics.panel import jobs

ORIGIN = 216
HOLD = 5
LIMITS = (30, 64)
LEADS = (16, 80)


def link(prev, next_ids):
    return 2 * len(prev & next_ids) >= min(len(prev), len(next_ids))


def first(lineage, limit, hold=HOLD):
    """First qualifying path through consecutive maps, preserving at least half the smaller group."""
    found = []
    for start in range(len(lineage) - hold + 1):
        for parent in sorted(lineage[start], key=lambda c: (-len(c), min(c))):
            if len(parent) < limit:
                continue
            paths = [[parent]]
            for children in lineage[start + 1 : start + hold]:
                selected = {}
                for path in paths:
                    for child in children:
                        if len(child) >= limit and link(path[-1], child):
                            candidate = path + [child]
                            score = sum(len(i & j) for i, j in zip(path, candidate[1:]))
                            if child not in selected or selected[child][0] < score:
                                selected[child] = (score, candidate)
                paths = [entry[1] for entry in selected.values()]
                if not paths:
                    break
            if paths:
                found.append(max(paths, key=lambda v: sum(len(i & j) for i, j in zip(v, v[1:]))))
        if found:
            return start, found
    return -1, []


def descendant(path, frames):
    """Track one surviving descendant, including possible drops in size."""
    prev = path[-1]
    result = []
    for groups in frames:
        match = [g for g in groups if link(prev, g)]
        if not match:
            break
        prev = max(match, key=lambda g: (len(g & prev), len(g), -min(g)))
        result.append(prev)
    return result


def map_ids(q, b, g, ids):
    ix = sorted(ids)
    if not ix:
        return np.zeros(g**3, np.float32)
    w = partition(weights(q[ix], b, g))
    v = np.asarray(w.sum(1)).reshape(-1).astype(np.float32)
    assert np.isclose(v.sum(), len(ix), atol=1.0e-4)
    return v


def growing(frames):
    peak, paths = first(frames, 100, 11)
    if peak < 0:
        return -1, [], peak
    # Trace the largest qualifying lineage through merges. The date is the
    # beginning of its uninterrupted run of groups of at least 30 atoms.
    seq = paths[0][:]
    k = peak
    while k > 0:
        choices = [v for v in frames[k - 1] if len(v) >= 30 and link(v, seq[0])]
        if not choices:
            break
        seq.insert(0, max(choices, key=lambda v: (len(v & seq[0]), len(v), -min(v))))
        k -= 1
    return k, [seq[:HOLD]], peak


def job(spec, productive=False):
    mat, temp, idx, name, group, _ = spec
    from tools.paired_md.phase import Observation

    base = Path("continuous") / group / mat / name.stem
    x, a, t = load(base / "fields.npz")
    key = a["seed"]
    root = Path("spatial/growing" if productive else "spatial")
    target = root / "md" / f"{key}.npz"
    if target.exists():
        return
    md = read_md(name)
    ticks = md["timesteps"]
    q, b = md["positions"], md["box"]
    g = a["side"]
    L = len(q) - ORIGIN - 1
    assert a["split"] == md["split"] == "test" and md["seed"] == key
    assert x.shape == (1, 16, g**3, 2, 44) and a["n_atoms"] == 2048
    with np.load(base / "truth.npz") as r:
        count = np.rint(r["fraction"] * 2048).astype(int)
        assert r["seed"] == key and r["T_K"] == temp and len(count) == L
        np.testing.assert_array_equal(ticks[ORIGIN:], r["ticks"])
        np.testing.assert_array_equal(ticks[ORIGIN - 16 : ORIGIN + 1], t[0])
        check_clock(np.r_[t[0, :-1], r["ticks"]], md["md_step_ps"])
    obs = Observation(mat, np.ones(2048, np.uint8), component_minimum=2)
    cache = {}

    def clusters(k):
        if k not in cache:
            n, _ = obs(q[k], b[k])
            if k > ORIGIN:
                assert count[k - ORIGIN - 1] == n, (name, k, n)
            cache[k] = [frozenset(c.tolist()) for c in obs.components]
        return cache[k]

    # The bulk PTM count is an upper bound on the size of any one component.
    # This avoids redoing PTM on long intervals with no candidate.
    frames = [[] for _ in range(L + 1)]
    frames[0] = clusters(ORIGIN)
    needed = np.flatnonzero(count >= min(LIMITS))
    if productive and not np.any(
        np.convolve((count >= 100).astype(int), np.ones(11), "valid") >= 11
    ):
        needed = []
    for i in needed:
        frames[i + 1] = clusters(ORIGIN + i + 1)
        if (
            i % 10 == 0
            and i > 60
            and first(frames[: i + 2], 100 if productive else 64, 11 if productive else 5)[0] >= 0
        ):
            break

    def field(k):
        return project(q[k], q[k - 1].astype(float) / b[k - 1] * b[k], b[k], a["r0_A"], g).astype(
            np.float16
        )

    info = dict(
        material=mat,
        T_K=temp,
        group=group,
        seed=key,
        source=str(name.stem),
        side=g,
        pitch_r0=a["pitch_r0"],
        r0_A=a["r0_A"],
        ticks=ticks[ORIGIN - 16 :],
        md_step_ps=md["md_step_ps"],
        hold=HOLD,
        span_ps=(HOLD - 1) * STEP_PS,
        initial_largest=max(map(len, frames[0]), default=0),
        **timing(16, L),
    )
    for lim in (30,) if productive else LIMITS:
        if productive:
            start, paths, peak = growing(frames)
            info.update(
                peak=peak,
                peak_ps=peak * STEP_PS if peak >= 0 else np.nan,
                peak_hold=11,
                peak_span_ps=1.0,
            )
        else:
            start, paths = first(frames, lim)
        info[f"event{lim}"] = start
        info[f"event_ps{lim}"] = start * STEP_PS if start >= 0 else np.nan
        if start < 0:
            continue
        k = ORIGIN + start
        path = paths[0]
        ids = path[0]
        info[f"ties{lim}"] = len(paths)
        info[f"atoms{lim}"] = sorted(ids)
        info[f"sizes{lim}"] = list(map(len, path))
        info[f"map{lim}"] = map_ids(q[k], b[k], g, ids)
        info[f"field{lim}"] = field(k)
        if lim != 30:
            continue
        trajectory = path + descendant(
            path, [clusters(t) for t in range(k + HOLD, min(k + 51, len(q)))]
        )
        info["survived_steps"] = len(trajectory) - 1
        for dt in (10, 50):
            if k + dt >= len(q):
                continue
            trace = trajectory[dt] if len(trajectory) > dt else frozenset()
            info[f"size_at_{dt}"] = len(trace)
            info[f"growth_{dt}"] = map_ids(q[k + dt], b[k + dt], g, trace)
            info[f"new_{dt}"] = map_ids(q[k + dt], b[k + dt], g, trace - ids)
            info[f"field_at_{dt}"] = field(k + dt)
        origins = {}
        for lead in (start, *LEADS):
            if lead < 1 or start < lead:
                continue
            origin = k - lead
            groups = clusters(origin)
            info[f"prior_size_{lead}"] = max(map(len, groups), default=0)
            info[f"prior_shared_{lead}"] = max((len(ids & v) for v in groups), default=0)
            if lead in LEADS:
                origins[f"x{lead}"] = np.stack([field(t) for t in range(origin - 15, origin + 1)])
                origins[f"ticks{lead}"] = ticks[origin - 16 : origin + 1]
                check_clock(ticks[origin - 16 : k + 1], a["md_step_ps"])
        if origins:
            with (root / "histories" / f"{key}.tmp").open("wb") as h:
                np.savez(h, seed=key, source=a["source"], **origins)
            (root / "histories" / f"{key}.tmp").replace(root / "histories" / f"{key}.npz")
    with target.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **info)
    target.with_suffix(".tmp").replace(target)
    print(
        "ok",
        key,
        mat,
        temp,
        info["event30"],
        info.get("event64", info.get("peak")),
        len(cache),
        flush=True,
    )


if __name__ == "__main__":
    cases = [x for x in jobs() if x[4] != "train"]
    assert len(cases) == 58
    job(cases[int(sys.argv[1])], "--growing" in sys.argv)
