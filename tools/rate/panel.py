"""Only evaluation. Keep held-out MD separate from the training trajectories."""

import json
from pathlib import Path
import sys
import numpy as np
from fibwm import timing
from fibwm.data import read_md, read_segments, prepare, load, check_clock
from fibwm.fields import project
from tools.kinetics.panel import jobs

ROOT = Path("../../datasets")
OUT = Path("rate_data")
LAGS = (1, 4, 16, 80)


def cases():
    for mat, t, _, p, group, _ in jobs():
        if group != "train":
            yield group, mat, t, 0.0, p
    for mat in ("Fe", "Al2O3", "Carbon"):
        for p in sorted((ROOT / "thermal_ttt_010ps" / mat).glob("*-*.npz")):
            with np.load(p) as f:
                a = json.loads(str(f["metadata"]))
            if a["split"] == "test":
                assert a["hold_start_ps"] == 20
                yield "transfer", mat, a["T"], a["rho"], p
    large = json.loads((ROOT / "ni_precursors_010ps/sources.json").read_text())
    seen = set()
    for a in sorted(large, key=lambda a: a["source"]):
        t = a["temperature_K"]
        if a["split"] == "test" and t not in seen:
            assert a["hold_start_ps"] == 20 and a["frames"] >= 1017
            seen.add(t)
            yield "large", "Ni", t, 0.0, a


def measure(md, mat, types):
    from tools.paired_md.phase import Observation

    obs = Observation(mat, types, component_minimum=2)
    membership = np.zeros(len(types), bool)
    stats = []
    for t in range(216, len(md["positions"])):
        count, _ = obs(md["positions"][t], md["box"][t])
        small = np.zeros_like(membership)
        large = 0
        for ids in obs.components:
            if len(ids) < 4:
                small[ids] = True
            if len(ids) >= 30:
                large += len(ids)
        if t > 216:
            stats.append(
                [
                    count,
                    large,
                    small.sum(),
                    (small & ~membership).sum(),
                    (membership & ~small).sum(),
                ]
            )
        membership = small
    return np.asarray(stats, dtype=np.int32)


def build(row):
    group, mat, temp, rho, source = row
    if group == "large":
        md = read_segments(source, 0, 1017)
        types = np.ones(len(md["positions"][0]), np.uint8)
        assert len(types) == 32000
    else:
        md = read_md(source)
        with np.load(source) as raw:
            types = raw["types"] if "types" in raw else np.ones(len(md["positions"][0]), np.uint8)
    assert md["split"] == "test"
    seed = md["seed"]
    path = OUT / group / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    file = path / "fields.npz"
    if not file.exists():
        tmp = path / "prefix.tmp"
        if tmp.exists():
            raise RuntimeError(f"Unfinished prefix {tmp}")
        prepare(md, tmp, start=200, forecast=0)
        tmp.replace(file)
    x, a, t = load(file)
    assert a["seed"] == seed and a["source"] == md["source"]
    q, b = md["positions"], md["box"]
    ticks = md["timesteps"][200:]
    check_clock(ticks, md["md_step_ps"])
    np.testing.assert_array_equal(ticks[:17], t[0])
    h = path / "truth.npz"
    if not h.exists():
        future = []
        for lag in LAGS:
            i = 216 + lag
            prev = q[i - 1].astype(float) / b[i - 1] * b[i]
            future.append(project(q[i], prev, b[i], a["r0_A"], a["side"]))
        counts = measure(md, mat, types)
        assert len(counts) == len(ticks) - 17 and np.isfinite(future).all()
        if group in ("dev", "blind"):
            with np.load(Path("continuous") / group / mat / md["source"] / "truth.npz") as ref:
                np.testing.assert_array_equal(ticks[16:], ref["ticks"])
                np.testing.assert_allclose(
                    counts[:, 0] / a["n_atoms"], ref["fraction"], atol=1.0e-7
                )
        with (path / "truth.tmp").open("wb") as stream:
            np.savez(
                stream,
                **timing(16, len(counts)),
                group=group,
                material=mat,
                T_K=temp,
                density=rho,
                seed=seed,
                source=md["source"],
                counts=counts,
                n_atoms=len(types),
                columns=["four", "thirty", "small", "enter_small", "leave_small"],
                ticks=ticks,
                md_step_ps=md["md_step_ps"],
                lags=LAGS,
                lag_ps=np.array(LAGS) * 0.1,
                future=np.array(future, dtype=np.float16),
            )
        (path / "truth.tmp").replace(h)
    print(group, mat, temp, seed, a["side"], flush=True)


if __name__ == "__main__":
    items = list(cases())
    assert len(items) == 147
    if sys.argv[1] == "count":
        print(len(items))
    else:
        build(items[int(sys.argv[1])])
