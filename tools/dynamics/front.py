"""Follow the same crystal and its liquid surface, including failed continuations."""

import sys
import json
import numpy as np
from scipy.spatial import cKDTree
from tools.fate.atoms import ROOT, paths, read, save, N
from tools.fate.lineage import connect
from tools.dynamics.precursor import OUT, markers, sustained, exposure
from fibwm.fields import partition, weights


def sample(p):
    from tools.paired_md.phase import Observation

    q, b, _, m = read(p)
    mat = m["material"]
    cut = {"Ni": 3.2, "Al": 3.70}[mat]
    obs = Observation(mat, np.ones(N, np.uint8))
    with np.load(OUT / p.name) as z, np.load(ROOT / "groups" / p.name) as g:
        np.testing.assert_array_equal(m["ticks"], g["ticks"])
        marks = json.loads(str(z["marks"]))
        t = marks["30"]
        target = np.isin(np.arange(N), z["core_core"]) if t >= 16 else np.zeros(N, bool)
        off, sz, atom = g["offsets"], g["size"], g["ids"]
        side = int(z["side"])
    bounds = np.r_[0, np.cumsum(sz, dtype=int)]
    ids = [atom[i:j].astype(int).tolist() for i, j in zip(bounds, bounds[1:])]
    _, nxt, _, _ = connect(off, ids)
    stable = sustained(sz, nxt, 30)

    def frame(i):
        x = np.mod(q[i].astype(float), b[i])
        obs(q[i], b[i])
        liq = np.asarray(obs.data.particles["Structure Type"]) == 0
        return x, markers(x, b[i], cut, liq)[0]

    x, start = frame(16)
    masks = np.stack([target & start[k] for k in ("liquid", "remote")], 1)
    first = (partition(weights(x, b[16], side)) @ masks.astype(float)).astype(np.float32)
    rows = []
    layers = []
    if t >= 16:
        (j,) = [
            k
            for k in range(off[t], off[t + 1])
            if stable[k] and len(ids[k]) == target.sum() and target[ids[k]].all()
        ]
        line = [j]
        for _ in range(160):
            line.append(nxt[line[-1]] if line[-1] >= 0 else -1)
        for dt in (0, 16, 80):
            i = t + dt
            k = line[dt]
            if k < 0 or i >= len(q):
                continue
            x, d = frame(i)
            core = np.array(ids[k])
            dist = cKDTree(x[core], boxsize=b[i]).query(x)[0] / cut
            near = d["liquid"] & (dist <= 1.0)
            far = d["liquid"] & (dist > 3.0)
            attr = dict(age=dt, size=len(core))
            for group, pop in [("near", near), ("far", far)]:
                layers.append(
                    dict(
                        **attr,
                        group=group,
                        **exposure(pop, d, ("pre", "masked", "strict", "score", "clean_score")),
                    )
                )
            # Match on radial distance to the nearest core atom in bins of 0.05 cutoff.
            bins = np.floor(20 * dist).astype(int)
            for lag in (4, 16, 80):
                if i + lag >= len(q):
                    continue
                z = line[dt + lag]
                hit = np.isin(np.arange(N), ids[z]) if z >= 0 else np.zeros(N, bool)
                for key in ("pre", "masked", "strict"):
                    for h in np.unique(bins[near]):
                        eligible = near & (bins == h)
                        positive = eligible & d[key]
                        rows.append(
                            dict(
                                **attr,
                                lag=lag,
                                key=key,
                                live=int(z >= 0),
                                bin=int(h),
                                exposed=int(positive.sum()),
                                eligible=int(eligible.sum()),
                                hits=int((positive & hit).sum()),
                                events=int((eligible & hit).sum()),
                            )
                        )
    save(
        ROOT / "front" / p.name,
        parent=m["parent"],
        start=first,
        layers=json.dumps(layers),
        front=json.dumps(rows),
        event=t,
        ticks=m["ticks"],
        md_step_ps=m["md_step_ps"],
    )
    print("FRONT", p.name, t, flush=True)


if __name__ == "__main__":
    files = paths("metals")
    for arg in sys.argv[1:]:
        sample(files[int(arg)])
