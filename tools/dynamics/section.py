"""Prepare one real Ni example on the CPU cluster. Selection uses MD only."""

import json
import numpy as np
from tools.dynamics.precursor import OUT, markers
from tools.fate.atoms import ROOT, paths, read, save, N
from tools.fate.lineage import center


def example():
    from tools.paired_md.phase import Observation

    candidates = []
    for p in paths("metals"):
        with np.load(OUT / p.name) as z:
            if z["material"] != "Ni" or z["temperature"] != 850:
                continue
            profile = [r["pre"] for r in json.loads(str(z["shells"])) if r["level"] == 30]
            candidates.append((profile[0] - profile[4], p))
    assert len(candidates) == 8
    _, p = sorted(candidates)[4]  # upper median contrast at the observed minimum
    q, b, _, m = read(p)
    with np.load(OUT / p.name) as z:
        j = json.loads(str(z["marks"]))["30"]
        ids = z["core_core"]
        origin = center(q[j, ids] / b[j])
    assert m["parent"] == 392611589
    obs = Observation("Ni", np.ones(N, np.uint8))
    offsets = [-80, -16, 0, 16]
    out = []
    for dt in offsets:
        t = j + dt
        obs(q[t], b[t])
        st = np.asarray(obs.data.particles["Structure Type"])
        x = np.mod(q[t].astype(float), b[t])
        z, _ = markers(x, b[t], 3.2, st == 0)
        dr = x / b[t] - origin
        dr = (dr - np.rint(dr)) * b[t]
        out.append(np.column_stack([dr, st, z["pre"], z["masked"], np.isin(np.arange(N), ids)]))
    save(ROOT / "section" / p.name, example=np.stack(out), offsets=offsets, frame=j, **m)


if __name__ == "__main__":
    example()
