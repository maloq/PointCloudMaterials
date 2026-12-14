"""Audit independent extended-temperature MD and transfer only prefixes and evaluation truth."""

import json
from pathlib import Path
import sys
import numpy as np
from fibwm import timing
from fibwm.data import check_clock, prepare, load

DATA = Path("../../datasets")
RAW = DATA / "thermal_ttt_shape_010ps"
CACHE = Path("../../thermal_ttt/shape/cache")
OUT = Path("edge_data")
BOUNDS = {
    "Ni": (350, 1200),
    "Al": (240, 850),
    "Fe": (700, 1450),
    "Al2O3": (1450, 2500),
    "Carbon": (2200, 4700),
}
COUNTS = {"metal": 64, "other": 128, "interior": 224}
SLOPES = {"slope_metal": 104, "slope_other": 144}


def check_group(a, group):
    mat, temp = str(a["material"]), int(a["T_K"])
    if group not in SLOPES:
        assert cohort(mat, temp) == group
        return
    from tools.rate.slopes import POINTS, group as slope_group, spec

    i = POINTS.index((mat, temp, float(a["density"])))
    assert group == slope_group(mat) and a["seed"] == spec(i, int(a["rep"]))[1]["seed"]


def cohort(mat, t):
    lo, hi = BOUNDS[mat]
    if lo <= t <= hi:
        return "interior"
    return "metal" if mat in ("Ni", "Al") else "other"


def original(mat):
    root = DATA / "ni_ttt_2048_010ps" if mat == "Ni" else DATA / "thermal_ttt_010ps" / mat
    with np.load(sorted(root.glob("*-*.npz"))[0]) as r:
        return json.loads(str(r["metadata"]))


def collect(filename, mat):
    from tools.paired_md.phase import Observation

    ref = original(mat)
    with np.load(CACHE / mat / filename.name) as cache:
        meta = json.loads(str(cache["metadata"]))
        assert meta["split"] == "test" and meta["material"] == mat
        steps = cache["md_step"]
        counts = cache["tracked"]
    key = "potential_sha256" if mat == "Ni" else "sha256"
    with np.load(filename) as f:
        a = json.loads(str(f["metadata"]))
        np.testing.assert_array_equal(steps, f["md_step"])
        dt = a.get("dt", a.get("md_step_ps"))
        check_clock(steps, dt)
        n = meta["n"]
        assert meta["seed"] == a["seed"] and meta[key] == a[key] == ref[key]
        assert meta["T"] == a.get("T", a.get("temperature_K")) and meta["rho"] == a.get("rho", 0)
        assert meta["hold_start_ps"] == a.get("hold_start_ps", a.get("cooling_ps")) == 20
        assert meta["rep"] == a.get("rep", a.get("replicate"))
        assert a.get("split", "test") == "test" and len(steps) == 201 + 10 * a["hold_ps"]
        assert steps[0] == 0 and len(counts) == len(steps) and n == ref.get("n", ref.get("n_atoms"))
        np.testing.assert_array_equal(f["atom_id"], np.arange(1, n + 1))
        types = f["types"] if mat != "Ni" else np.ones(n, np.uint8)
        q = f["positions_A"]
        b = f["box_A"]
    assert q.shape == (len(steps), n, 3) and np.all((counts >= 0) & (counts <= n))
    length = 1984 if mat == "Ni" else 984
    end = 217 + length
    assert end <= len(steps)
    obs = Observation(mat, types, component_minimum=2)
    checks = sorted({216, 217, 216 + length // 2, end - 1, int(217 + counts[217:end].argmax())})
    for i in checks:
        assert obs(q[i], b[i])[0] == counts[i], (filename, i)
    group = cohort(mat, meta["T"])
    dest = OUT / "raw" / group / f"{a['seed']}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        with np.load(dest) as f:
            assert f["source"] == filename.stem and f["seed"] == a["seed"]
        return
    with dest.with_suffix(".tmp").open("xb") as stream:
        np.savez_compressed(
            stream,
            positions=q[200:217],
            box=b[200:217],
            ticks=steps[200:],
            md_step_ps=dt,
            source=filename.stem,
            material=mat,
            T_K=meta["T"],
            density=meta["rho"],
            seed=a["seed"],
            n_atoms=n,
            rep=meta["rep"],
            split=meta["split"],
            potential=a[key],
            checked=checks,
            tracked=counts[217:],
            **timing(16, length),
        )
    dest.with_suffix(".tmp").replace(dest)


def project_prefix(p):
    with np.load(p) as a:
        assert a["split"] == "test"
        ticks = a["ticks"]
        check_clock(ticks, float(a["md_step_ps"]))
        md = dict(
            positions=a["positions"],
            box=a["box"].astype(float),
            timesteps=ticks[:17],
            md_step_ps=float(a["md_step_ps"]),
            seed=int(a["seed"]),
            source="shape-" + str(a["source"]),
            split="test",
        )
    out = OUT / "prefix" / p.parent.name / p.name
    if not out.exists():
        tmp = out.with_suffix(".tmp")
        prepare(md, tmp, start=0, forecast=0)
        tmp.replace(out)
    x, meta, t = load(out)
    np.testing.assert_array_equal(t[0], ticks[:17])
    assert meta["seed"] == md["seed"] and x.shape[1] == 16


def verify(counts=COUNTS):
    from collections import Counter

    seen = set()
    identity = set()
    for group, n in counts.items():
        paths = sorted((OUT / "raw" / group).glob("*.npz"))
        assert len(paths) == n
        cells = Counter()
        for p in paths:
            with np.load(p) as a:
                key = int(a["seed"])
                t = (str(a["material"]), float(a["density"]), int(a["T_K"]))
                sample = (*t, int(a["rep"]))
                assert key not in seen and sample not in identity
                check_group(a, group)
                cells[t] += 1
                seen.add(key)
                identity.add(sample)
        assert set(cells.values()) == {8}
        print(group, len(paths), len(cells), flush=True)
    return seen


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify()
    elif sys.argv[1] == "prefix":
        for arg in sys.argv[2:]:
            project_prefix(Path(arg))
    else:
        for i in sys.argv[1:]:
            p = Path(i)
            collect(p, p.parent.name)
