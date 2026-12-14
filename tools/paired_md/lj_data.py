"""LJ-only causal fields and separately stored PTM targets. Times are multiples of tau_LJ."""

from pathlib import Path
import sys
import numpy as np
from fibwm.fields import estimate_r0, grid, project, SCALES, WIDTH
from tools.paired_md.lj import (
    N,
    DT,
    STRIDE,
    ORIGIN,
    START,
    END,
    TEMPS,
    SPLITS,
    MELT,
    spec,
    read,
    validate_clock,
)

DEST = Path("lj_data")
FORMAT = "fibwm.spheres.lj.1"
TOTAL = len(TEMPS) * len(SPLITS)


def write(p, **arrays):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(p)


def paths(i):
    raw, meta = spec(i)
    return tuple(DEST / k / meta["split"] / raw.name for k in ("inputs", "truth"))


def encode(q, b):
    # The first 17 positions define 16 consecutive fields. Never fit the scale on the future.
    r0 = estimate_r0(q[ORIGIN - START], b)
    side, pitch = grid(b, r0)
    x = np.empty((len(q) - 1, side**3, SCALES, WIDTH), np.float16)
    for k in range(len(x)):
        x[k] = project(q[k + 1], q[k], b, r0, side)
    if not np.isfinite(x).all():
        raise FloatingPointError("Nonfinite LJ field")
    return dict(fields=x, r0_sigma=r0, side=side, pitch_r0=pitch)


def load_fields(i, training=False):
    p, _ = paths(i)
    _, m = spec(i)
    if training and m["split"] != "train":
        raise ValueError("Held-out LJ trajectory")
    end = END if m["split"] == "train" else ORIGIN
    with np.load(p) as a:
        assert a["format"] == FORMAT and a["seed"] == m["seed"] and a["split"] == m["split"]
        assert (
            a["step_tau"] == DT * STRIDE and a["history_fields"] == 16 and a["history_tau"] == 1.6
        )
        np.testing.assert_array_equal(a["md_step"], MELT + np.arange(START, end + 1) * STRIDE)
        fields = a["fields"]
        assert fields.shape == (end - START, int(a["side"]) ** 3, SCALES, WIDTH)
        assert np.isfinite(fields).all()
        return fields, {
            k: a[k].item() for k in ("side", "pitch_r0", "r0_sigma", "step_tau", "seed", "split")
        }


def order_trace(i):
    from tools.paired_md.lj_order import masses

    src, info = spec(i)
    order = DEST / "mass" / info["split"] / src.name
    if not order.exists():
        with np.load(src) as z:
            validate_clock(z["md_step"], z["time_tau"])
            ticks = z["avg_md_step"]
            np.testing.assert_array_equal(ticks, z["md_step"][ORIGIN::4])
            b = z["box_sigma"]
            data = np.array([masses(x, b) for x in z["avg_sigma"]])
            assert data.shape == (151, 2) and np.isfinite(data).all()
        write(
            order,
            core=data[:, 0],
            precursor=data[:, 1],
            md_step=ticks,
            step_tau=0.4,
            seed=info["seed"],
            split=info["split"],
            source=info["source"],
        )
    return order


def prepare(i):
    from tools.paired_md.phase import Observation

    from tools.paired_md.glass import measure

    order_trace(i)
    measure(i)
    src, _ = spec(i)
    prefix, target = paths(i)
    if prefix.exists() and target.exists():
        return
    q, b, t, m, thermo = read(src, i)
    stop = END if m["split"] == "train" else ORIGIN
    clock = {
        k: m[k]
        for k in (
            "seed",
            "split",
            "step_tau",
            "history_fields",
            "history_tau",
            "history_raw_frames",
            "forecast_steps",
            "forecast_tau",
            "training_steps",
            "training_tau",
        )
    }
    write(
        prefix,
        format=FORMAT,
        **clock,
        md_step=t[START : stop + 1],
        **encode(q[START : stop + 1], b),
    )
    load_fields(i)
    obs = Observation("LJ", np.ones(N, np.uint8))
    tracked, largest, histogram = [], [], []
    for x in q:
        count, hist = obs(x, b)
        tracked.append(count)
        largest.append(obs.largest)
        histogram.append(hist)
    write(
        target,
        format=FORMAT,
        **clock,
        T_star=m["T_star"],
        md_step=t,
        time_tau=(t - MELT) * DT,
        T_kinetic=thermo[:, 0],
        tracked=tracked,
        largest=largest,
        histogram=histogram,
        origin=ORIGIN,
        n_atoms=N,
        cutoff_sigma=1.4,
        ptm_rmsd=0.1,
        minimum=4,
    )
    print("OBSERVED", i, m["split"], m["T_star"], max(tracked[ORIGIN + 1 :]), flush=True)


def event(x, threshold):
    # Five consecutive frames, reported at onset. Only use future samples.
    mask = np.lib.stride_tricks.sliding_window_view(x >= threshold, 5).all(-1)
    return (np.flatnonzero(mask)[0] + 1) * DT * STRIDE if mask.any() else np.nan


def report(indices=range(TOTAL), folder=DEST):
    import pandas as pd

    rows = []
    mass_rows = []
    thermal = []
    for i in indices:
        p, m = spec(i)
        prefix, target = paths(i)
        assert p.is_file() and prefix.is_file()
        with np.load(DEST / "mass" / m["split"] / p.name) as z:
            assert z["seed"] == m["seed"] and z["source"] == m["source"]
            np.testing.assert_array_equal(
                z["md_step"], MELT + np.arange(ORIGIN, END + 1, 4) * STRIDE
            )
            core = z["core"]
            hits = np.flatnonzero(core >= 30)
            t = hits[0] * 0.4 if hits.size else np.nan
            mass_rows.append(
                dict(
                    index=i,
                    split=m["split"],
                    T_star=m["T_star"],
                    seed=m["seed"],
                    initial_mass=core[0],
                    max_mass=core.max(),
                    observed=int(hits.size > 0),
                    first_tau=t,
                    limited_tau=t if hits.size else 60.0,
                    step_tau=0.4,
                    forecast_tau=60.0,
                )
            )
        with np.load(target) as a:
            assert (
                a["seed"] == m["seed"] and a["T_star"] == m["T_star"] and a["split"] == m["split"]
            )
            validate_clock(a["md_step"], a["time_tau"])
            x = a["tracked"] / N
            k = a["T_kinetic"]
            thermal.append(
                dict(
                    index=i,
                    source=p.stem,
                    split=m["split"],
                    T_star=m["T_star"],
                    quench=k[32],
                    history_start=k[START],
                    origin=k[ORIGIN],
                    first8=k[ORIGIN + 1 : ORIGIN + 81].mean(),
                    second8=k[ORIGIN + 81 : ORIGIN + 161].mean(),
                    at20=k[ORIGIN + 200],
                    last20=k[-200:].mean(),
                    frac_at20=x[ORIGIN + 200],
                )
            )
            assert len(x) == END + 1 and np.all((0 <= x) & (x <= 1))
            for level in (0.01, 0.05, 0.10, 0.20, 0.50):
                t = event(x[ORIGIN + 1 :], level)
                rows.append(
                    dict(
                        index=i,
                        source=p.stem,
                        seed=m["seed"],
                        split=m["split"],
                        T_star=m["T_star"],
                        mean_T_kinetic=a["T_kinetic"][ORIGIN + 1 :].mean(),
                        step_tau=m["step_tau"],
                        history_fields=16,
                        history_tau=1.6,
                        forecast_steps=600,
                        forecast_tau=60.0,
                        level=level,
                        initial=x[ORIGIN],
                        already=bool((x[ORIGIN - 4 : ORIGIN + 1] >= level).all()),
                        first_tau=t,
                        observed=int(np.isfinite(t)),
                        limited_tau=t if np.isfinite(t) else 59.6,
                    )
                )
    folder.mkdir(exist_ok=True, parents=True)
    total = len(indices)
    df = pd.DataFrame(rows)
    assert df.seed.nunique() == total and not df.duplicated(["seed", "level"]).any()
    df.to_csv(folder / "parents.csv", index=False)
    summary = (
        df.groupby(["split", "T_star", "level"])
        .agg(
            n=("seed", "size"),
            events=("observed", "sum"),
            initial_events=("already", "sum"),
            mean_limited_tau=("limited_tau", "mean"),
            kinetic=("mean_T_kinetic", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(folder / "curves.csv", index=False)
    md = pd.DataFrame(mass_rows)
    md.to_csv(folder / "core_parents.csv", index=False)
    md.groupby(["split", "T_star"]).agg(
        n=("seed", "size"), events=("observed", "sum"), mean_limited_tau=("limited_tau", "mean")
    ).reset_index().to_csv(folder / "core_curves.csv", index=False)
    temperatures = pd.DataFrame(thermal)
    temperatures.to_csv(folder / "thermal.csv", index=False)
    temperatures.drop(columns=["source", "index"]).groupby(
        ["split", "T_star"]
    ).mean().reset_index().to_csv(folder / "thermal_curves.csv", index=False)
    print("VALIDATED", total, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        from tools.paired_md.glass import summary

        report()
        summary(False)
    else:
        for index in sys.argv[1:]:
            prepare(int(index))
