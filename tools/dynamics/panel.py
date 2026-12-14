"""Build audit histories from held-out melts. Selection and future observations are for scoring."""

import sys
import numpy as np
import pandas as pd
from fibwm import timing
from fibwm.fields import estimate_r0, project, grid, weights, partition
from tools.fate.atoms import ROOT, paths, read, save
from tools.fate.lineage import center, near
from tools.fate.stages import first

OUT = ROOT / "interruptions"


def examples(events):
    # One return and the closest negative by initial size, then time, per eligible melt.
    for _, g in events.sort_values(["frame", "index"]).groupby("parent"):
        pos = g[g.core16 == 1]
        neg = g[g.core16 == 0]
        if len(pos) and len(neg):
            a = pos.iloc[0]
            key = abs(neg.start_size - a.start_size) * 10000 + abs(neg.frame - a.frame)
            yield a, neg.loc[key.idxmin()]


def field(q, b, r, side, k):
    prev = q[k - 1].astype(float) / b[k - 1] * b[k]
    return project(q[k], prev, b[k], r, side).astype(np.float16)


def extract(i):
    pairs = list(examples(pd.read_csv(ROOT / "gaps.csv.gz").query("material != 'LJ'")))
    assert len(pairs) == 77
    if i >= len(pairs):
        return
    pair = pairs[i]
    p = next(p for p in paths("metals") if p.stem == pair[0].source)
    q, b, _, meta = read(p)
    r = estimate_r0(q[16], b[16])
    side, pitch = grid(b[16], r)
    with np.load(ROOT / "groups" / p.name) as z:
        offsets, ids, size = z["offsets"], z["ids"], z["size"]
        np.testing.assert_array_equal(z["ticks"], meta["ticks"])
        assert meta["parent"] == int(z["parent"])
    starts = np.r_[0, np.cumsum(size, dtype=int)]
    for row in pair:
        t = 16 + int(row.frame)
        j = int(row["index"])
        assert row.parent == meta["parent"] and offsets[t] <= j < offsets[t + 1]
        ix = ids[starts[j] : starts[j + 1]]
        assert len(ix) == row.start_size
        site = center(q[t, ix] / b[t])
        empty = []
        for k in range(t + 1, t + 16):
            idx = ids[starts[offsets[k]] : starts[offsets[k + 1]]]
            empty.append(not np.isin(idx, ix).any() and not near((q[k, idx] / b[k]) % 1, site))
        last = first(empty, 4)
        assert last >= 0
        gap = last + 4
        w = partition(weights(q[t, ix], b[t], side))
        weight = np.asarray(w.sum(axis=1)).ravel() / len(ix)
        x = np.stack([field(q, b, r, side, k) for k in range(t - 15, t + 1)])
        y = np.stack([field(q, b, r, side, k) for k in (t + gap, t + 16)])
        assert np.isfinite(x).all() and np.isfinite(y).all()
        dest = OUT / f"{meta['parent']}-{int(row.core16)}.npz"
        save(
            dest,
            history=x,
            observed=y,
            weight=weight,
            gap=gap,
            frame=int(row.frame),
            ticks=meta["ticks"][t - 16 : t + 17],
            md_step_ps=meta["md_step_ps"],
            material=meta["material"],
            temperature=meta["temperature"],
            parent=meta["parent"],
            side=side,
            pitch_r0=pitch,
            split="test",
            start_size=len(ix),
            returned=int(row.core16),
            **timing(16, 16),
        )
    print("PAIR", i, p.name, flush=True)


def lj(i):
    # A separate, dimensionless stress test. Draw the first eight independent test melts.
    p = paths("LJ")[(i // 8) * 24 + i % 8]
    q, b, _, meta = read(p)
    r = estimate_r0(q[16], b[16])
    side, pitch = grid(b[16], r)

    def frame(k):
        return project(q[k], q[k - 1], b[k], r, side).astype(np.float16)

    save(
        ROOT / "mobility" / p.name,
        history=np.stack([frame(t) for t in range(1, 17)]),
        observed=np.stack([frame(t) for t in [20, 32, 96]]),
        ticks=meta["ticks"][:97],
        material="LJ",
        temperature=meta["temperature"],
        parent=meta["parent"],
        side=side,
        pitch_r0=pitch,
        split="test",
        step_tau=0.1,
        history_fields=16,
        history_tau=1.6,
        forecast_steps=80,
        forecast_tau=8.0,
    )
    print("LJ", i, p.name, flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        i = int(arg)
        if i < 77:
            extract(i)
        else:
            lj(i - 77)
