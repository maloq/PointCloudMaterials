"""Extract a fixed prefix, blind evaluation frames and the first tracked nucleus."""

import json
from pathlib import Path
import sys
import numpy as np
from fibwm import timing
from fibwm.data import check_clock
from tools.fate.atoms import save, N
from tools.fate.lineage import links

RAW = Path("../../datasets")
OUT = Path("fate/audit")
SIZES = (8, 30, 60)


def track(q, b, mat, largest):
    from tools.paired_md.phase import Observation

    obs = Observation(mat, np.ones(N, np.uint8), component_minimum=4)
    previous = {}
    chain = {}
    result = {}
    max0 = 0
    for t, (x, box) in enumerate(zip(q, b)):
        if largest is not None and largest[t] < 4:
            previous, chain = {}, {}
            continue
        obs(x, box)
        now = {i: a for i, a in enumerate(obs.components)}
        if t == 16:
            max0 = max((len(v) for v in now.values()), default=0)
        pairs = {j: i for i, j, main in links(previous, now) if main}
        new = {}
        for i, ids in now.items():
            seq = chain.get(pairs.get(i), [])[-4:] + [ids]
            new[i] = seq
            if len(seq) == 5:
                for k in SIZES:
                    if min(map(len, seq)) >= k:
                        if k not in result or (
                            result[k][0] == t - 4 and len(seq[0]) > len(result[k][1])
                        ):
                            result[k] = (t - 4, seq[0].copy())
        previous, chain = now, new
        if t >= 16 and len(result) == len(SIZES):
            break
    return result, max0


def record(p):
    mat = p.parent.name
    blind = "slopes" in str(p)
    with np.load(p) as z:
        a = json.loads(str(z["metadata"]))
        seed = a["seed"]
        dest = OUT / f"{seed}.npz"
        if dest.exists():
            return
        assert (
            a.get("split", "test") == "test" and a.get("cooling_ps", a.get("hold_start_ps")) == 20
        )
        dt = a.get("dt", a.get("md_step_ps"))
        check_clock(z["md_step"], dt)
        np.testing.assert_array_equal(z["atom_id"], np.arange(1, N + 1))
        n = 1984 if mat == "Ni" else 984
        sl = slice(200, 217 + n)
        q = z["positions_A"][sl]
        b = z["box_A"][sl].astype(float)
        v = z["velocities_A_ps"][200:217]
        ticks = z["md_step"][sl]
        assert len(ticks) == len(q) == len(b) == 17 + n and len(v) == 17 and ticks[0] * dt == 20.0
        assert np.isfinite(v).all() and np.isfinite(q).all() and (b > 0).all()
        temp = a.get("T", a.get("temperature_K"))
    largest = None
    cache = Path("edge_data/raw/slope_metal") / dest.name
    if blind and cache.exists():
        with np.load(cache) as z:
            assert z["seed"] == seed and z["source"] == p.stem
            np.testing.assert_array_equal(ticks, z["ticks"][: len(q)])
            largest = z["largest"]
    events, max0 = track(q, b, mat, largest)
    if not blind:
        with np.load(Path("fate/precursor") / p.name) as z:
            assert z["parent"] == seed
            np.testing.assert_array_equal(ticks, z["ticks"])
            ref = json.loads(str(z["marks"]))
            t = events.get(30, (-1, None))[0]
            if t >= 16 and ref["30"] >= 16:
                assert t == ref["30"]
    targets = {}
    for k in SIZES:
        t, ids = events.get(k, (-1, np.array([], dtype=int)))
        targets[f"event{k}"] = t
        targets[f"xyz{k}"] = (q[t, ids].astype(float) / b[t]) % 1.0
        targets[f"ids{k}"] = ids
    rep = int(p.stem[-2:])
    # Simulators use prefix only. The suffix is for independent residual and spectrum checks.
    save(
        dest,
        positions=q[:17],
        velocities=v,
        box=b[:17],
        ticks=ticks,
        material=mat,
        temperature=temp,
        parent=seed,
        source=p.stem,
        blind=blind,
        rep=rep,
        md_step_ps=dt,
        origin_time_ps=1.6,
        max0=max0,
        check_q=q[17:97] if rep < 4 else q[:0],
        check_b=b[17:97] if rep < 4 else b[:0],
        **timing(16, n),
        **targets,
    )
    print("READY", seed, mat, temp, events.get(30, (-1,))[0], flush=True)


if __name__ == "__main__":
    files = [
        p
        for src in ("shape", "slopes")
        for m in ("Ni", "Al")
        for p in sorted((RAW / f"thermal_ttt_{src}_010ps" / m).glob("*.npz"))
    ]
    assert len(files) == 264
    for i in sys.argv[1:]:
        record(files[int(i)])
