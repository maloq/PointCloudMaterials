"""Independent 300 tau confirmation of slow dynamics, with the original quench and clock."""

import json
import sys
import numpy as np
from tools.paired_md.glass import unwrap, profile
from tools.paired_md.lj import N, DT, STRIDE, ORIGIN, spec, generate, validate_clock
from tools.paired_md.lj_data import DEST, TOTAL
from tools.paired_md.lj_order import masses

POINTS = (0.001, 0.002, 0.005, 0.02, 0.04, 0.12, 0.24, 0.36, 0.475, 0.84)
REPEATS = (0, 2, 4, 6, 8, 9, 10, 12)
OUT = DEST / "long"


def selection():
    ids = {(m["T_star"], m["rep"]): i for i in range(TOTAL) for _, m in [spec(i)]}
    return [ids[t, r] for r in REPEATS for t in POINTS]


def check(i):
    from tools.paired_md.phase import Observation

    src, m = spec(i, long=True)
    generate(i, long=True)
    p = OUT / (src.stem + ".json")
    if p.exists():
        return
    with np.load(src) as z:
        validate_clock(z["md_step"], z["time_tau"], ORIGIN + 3000)
        q = z["positions_sigma"][ORIGIN:]
        b = z["box_sigma"]
        k = z["thermo_Tstar_Pstar_PE"][ORIGIN:, 0]
        np.testing.assert_array_equal(z["md_step"][ORIGIN::4], z["avg_md_step"])
        core = np.array([masses(x, b)[0] for x in z["avg_sigma"]])
    hits = np.flatnonzero(core >= 30)
    obs = Observation("LJ", np.ones(N, np.uint8))
    # Direct structural checks at fixed times supplement the 0.4 tau core observations.
    phase = [obs(x, b)[0] for x in q[::50]]
    row = dict(
        seed=m["seed"],
        T_star=m["T_star"],
        rep=m["rep"],
        source=m["source"],
        peak_ptm=max(phase) / N,
        max_core=float(core.max()),
        first_tau=float(hits[0] * 0.4) if len(hits) else None,
        late=float(k[-200:].mean()),
        step_tau=DT * STRIDE,
        forecast_steps=3000,
        forecast_tau=300.0,
    )
    x = unwrap(q, b)
    for begin in (0, 400, 1000, 2000):
        name = f"w{begin // 10}_"
        fs, msd, overlap = profile(x, begin)
        first = np.flatnonzero(fs < np.exp(-1))
        row[name + "alpha_tau"] = float(first[0] * DT * STRIDE) if len(first) else None
        for lag in (200, 400, 1000, 2000, len(fs) - 1):
            if lag < len(fs):
                row[name + f"fs{lag}"] = float(fs[lag])
                row[name + f"msd{lag}"] = float(msd[lag])
                row[name + f"overlap{lag}"] = float(overlap[lag])
    row["arrested"] = (
        not len(hits)
        and row["peak_ptm"] < 0.1
        and row["w40_alpha_tau"] is None
        and row["w200_msd1000"] < 0.09
    )
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False))
    tmp.replace(p)
    print("LONG", i, row["arrested"], row["w40_fs2600"], row["peak_ptm"], flush=True)


def report():
    import pandas as pd

    rows = []
    for i in selection():
        src, m = spec(i, long=True)
        a = json.loads((OUT / (src.stem + ".json")).read_text())
        assert a["seed"] == m["seed"] and src.is_file()
        rows.append(a)
    d = pd.DataFrame(rows)
    assert d.seed.is_unique
    d.to_csv(DEST / "long.csv", index=False)
    d.groupby("T_star").agg(
        n=("seed", "size"),
        arrested=("arrested", "sum"),
        median_fs260=("w40_fs2600", "median"),
        median_msd100=("w200_msd1000", "median"),
        core_events=("first_tau", "count"),
        late=("late", "mean"),
    ).reset_index().to_csv(DEST / "long_curves.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        print(*selection())
    elif sys.argv[1] == "report":
        report()
    else:
        check(int(sys.argv[1]))
