"""Finite-window relaxation after a quench. Report crystal formation separately from arrest."""

from pathlib import Path
import sys
import numpy as np
from tools.paired_md.lj import N, DT, STRIDE, ORIGIN, spec, validate_clock
from tools.paired_md.lj_data import DEST, TOTAL, order_trace, write

K = 7.1
REPS = (0, 2, 20, 22)
GRID = [0, 1, 2, 4, 8, 16, 32, 50, 80, 100, 150, 200, 300, 400, 500, 600]


def unwrap(x, box):
    dr = np.diff(x.astype(float), axis=0)
    dr -= box * np.rint(dr / box)
    dr -= dr.mean(1, keepdims=True)
    return np.concatenate([np.zeros_like(dr[:1]), dr.cumsum(0)])


def profile(x, wait):
    delta = x[wait:] - x[wait]
    rad = np.linalg.norm(delta, axis=-1)
    fs = np.sinc(rad * (K / np.pi)).mean(1)
    msd = (rad**2).mean(1)
    overlap = (rad < 0.30).mean(1)
    return fs, msd, overlap


def relaxation(x, b):
    # All origins are fixed before phase analysis. No conditioning on crystallization.
    y = unwrap(x, b)
    out = {}
    for wait in (0, 200, 400):
        fs, msd, overlap = profile(y, wait)
        hit = np.flatnonzero(fs < np.exp(-1))
        tag = f"w{wait // 10}_"
        out[tag + "alpha_tau"] = hit[0] * DT * STRIDE if len(hit) else np.nan
        out[tag + "window_tau"] = (len(fs) - 1) * DT * STRIDE
        for lag in GRID:
            if lag < len(fs):
                out[tag + f"fs{lag}"] = fs[lag]
                out[tag + f"msd{lag}"] = msd[lag]
                out[tag + f"overlap{lag}"] = overlap[lag]
    r = np.linalg.norm(y[600] - y[400], axis=-1)
    out["fs_low"] = np.sinc(6.5 * r / np.pi).mean()
    out["fs_high"] = np.sinc(7.7 * r / np.pi).mean()
    out["slow"] = (
        np.isnan(out["w20_alpha_tau"])
        and np.isnan(out["w40_alpha_tau"])
        and out["w40_msd200"] < 0.09
        and min(out["fs_low"], out["fs_high"]) > np.exp(-1)
    )
    return out


def measure(i):
    src, m = spec(i)
    p = DEST / "motion" / m["split"] / src.name
    if not p.exists():
        with np.load(src) as z:
            validate_clock(z["md_step"], z["time_tau"])
            x = z["positions_sigma"][ORIGIN:]
            b = z["box_sigma"]
            temp = z["thermo_Tstar_Pstar_PE"][ORIGIN:, 0]
            vals = relaxation(x, b)
        write(
            p,
            **vals,
            seed=m["seed"],
            T_star=m["T_star"],
            rep=m["rep"],
            split=m["split"],
            origin=temp[0],
            late=temp[-200:].mean(),
        )
    return p


def check(i):
    from tools.paired_md.phase import Observation

    src, m = spec(i)
    measure(i)
    order_trace(i)
    p = DEST / "quick" / src.name
    if p.exists():
        return
    with np.load(src) as z:
        q = z["positions_sigma"]
        b = z["box_sigma"]
    obs = Observation("LJ", np.ones(N, np.uint8))
    # Sample instantaneous structure every 5 tau. The full report uses every saved frame.
    counts = [obs(x, b)[0] for x in q[ORIGIN::50]]
    write(p, seed=m["seed"], tracked=counts)


def pick():
    return [i for i in range(TOTAL) if spec(i)[1]["rep"] in REPS]


def summary(quick, deep=False):
    import pandas as pd

    rows = []
    for i in pick() if quick else range(TOTAL):
        src, m = spec(i)
        if deep and (m["split"] != "test" or m["T_star"] not in (0.001, 0.002)):
            continue
        p = DEST / "quick" / src.name if quick else DEST / "truth" / m["split"] / src.name
        with np.load(p) as a, np.load(measure(i)) as r, np.load(order_trace(i)) as z:
            assert r["seed"] == z["seed"] == a["seed"] == m["seed"]
            tracked = a["tracked"] if quick else a["tracked"][ORIGIN:]
            row = {k: r[k].item() for k in r.files}
            hits = np.flatnonzero(z["core"] >= 30)
            first = hits[0] * 0.4 if len(hits) else np.nan
            limited = first if len(hits) else 60.0
            row.update(
                max_ptm=tracked.max() / N,
                max_core=z["core"].max(),
                core_event=bool(len(hits)),
                first_tau=first,
                limited_tau=limited,
                arrested=bool(row["slow"] and not len(hits) and tracked.max() < 0.1 * N),
            )
            rows.append(row)
    data = pd.DataFrame(rows)
    assert data.seed.is_unique
    name = "deep" if deep else "quick" if quick else "full"
    data.to_csv(DEST / f"glass_{name}.csv", index=False)
    agg = (
        data.groupby(["split", "T_star"])
        .agg(
            n=("seed", "size"),
            slow=("slow", "sum"),
            arrested=("arrested", "sum"),
            events=("core_event", "sum"),
            msd20=("w40_msd200", "median"),
            fs20=("w40_fs200", "median"),
            fs40=("w20_fs400", "median"),
            overlap20=("w40_overlap200", "median"),
            peak_ptm=("max_ptm", "max"),
            origin=("origin", "mean"),
            late=("late", "mean"),
        )
        .reset_index()
    )
    agg.to_csv(DEST / f"glass_{name}_curves.csv", index=False)
    print("MOTION", name, len(data))


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for i in pick():
            if not spec(i)[0].is_file():
                raise FileNotFoundError(spec(i)[0])
            print(i)
    elif sys.argv[1] == "summary":
        summary(True)
    elif sys.argv[1] == "full":
        summary(False)
    elif sys.argv[1] == "deep":
        summary(False, deep=True)
    elif sys.argv[1] == "list-deep":
        for i in range(TOTAL):
            _, m = spec(i)
            if m["split"] == "test" and m["T_star"] in (0.001, 0.002):
                print(i)
    else:
        for i in sys.argv[1:]:
            check(int(i))
            print(i, flush=True)
