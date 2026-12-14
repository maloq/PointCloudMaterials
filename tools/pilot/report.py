"""Descriptive rates, distortions, diagnostics and censored first passages."""

import re
from pathlib import Path
import numpy as np
import pandas as pd
from fibwm import timing, STEP_PS
from fibwm.data import check_clock, load
from ttt.evaluate import crossings, THRESHOLDS

OUT = Path("summary")


def save(df, name):
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.9g")


def metadata():
    result = {}
    for path in sorted(Path("panel").glob("*/test/*/fields.npz")):
        _, a, t = load(path)
        key = a["seed"]
        mat = path.parents[2].name
        temp = re.search(r"(?:-T|_)([0-9]+)[_-]", a["source"])
        result[key] = dict(a, material=mat, temp=int(temp.group(1)), ticks=t[0])
    assert len(result) == 16
    return result


def events(mode, x, m, seed, tag):
    horizon = x.shape[-1]
    result = []
    for level in THRESHOLDS:
        t = crossings(x, level)
        cap = (horizon - 4) * STEP_PS
        result.append(
            dict(
                run=tag,
                mode=mode,
                material=m["material"],
                T_K=m["temp"],
                parent=seed,
                level=level,
                hold=5,
                span_ps=0.4,
                censor_ps=cap,
                paths=t.size,
                **timing(16, horizon),
                events=int(np.isfinite(t).sum()),
                prob=float(np.isfinite(t).mean()),
                restricted_time=float(np.nan_to_num(t, nan=cap).mean()),
            )
        )
    return result


def reference(seed, m):
    a, b = [np.load(f"reference/{seed}-{i}.npz") for i in (0, 1)]
    for v in (a, b):
        assert int(v["seed"]) == seed and str(v["source"]) == m["source"]
        assert v["md_step_ps"] == m["md_step_ps"] and v["history_fields"] == 16
    ticks = np.r_[m["ticks"][:17], a["ticks"], b["ticks"]]
    check_clock(ticks, m["md_step_ps"])
    np.testing.assert_array_equal(ticks[: len(m["ticks"])], m["ticks"])
    raw = np.r_[a["md"], b["md"]]
    meter = np.r_[a["meter"], b["meter"]]
    with np.load(f"study/joint/test/{seed}.npz") as r:
        np.testing.assert_allclose(r["md"][:, 1], raw[:160], atol=2e-6)
        np.testing.assert_allclose(r["meter_md"][:, 1], meter[:160], atol=2e-5, rtol=1.0e-4)
    a.close()
    b.close()
    return events("md", raw[None], m, seed, "md") + events(
        "meter_md", meter[None], m, seed, "meter_md"
    )


def main():
    OUT.mkdir(exist_ok=True)
    data = metadata()
    rows = []
    for seed, m in data.items():
        if m["n_atoms"] == 2048:
            rows += reference(seed, m)
    short = []
    controls = []
    for path in sorted(Path("study").glob("*/finished")):
        root = path.parent
        name = root.name
        scores = pd.read_csv(root / "test" / "metrics.csv")
        assert set(scores.parent) == set(data)
        short.append(scores.assign(run=name))
        controls.append(pd.read_csv(root / "matched.csv").assign(run=name))
        for mat in ("Ni", "Al"):
            with np.load(root / (mat + "-free.npz")) as r:
                assert r["step_ps"] == STEP_PS and r["history_fields"] == 16
                np.testing.assert_allclose(np.diff(r["time_ps"]), STEP_PS, atol=1e-10)
                assert r["forecast_steps"] == (1984 if mat == "Ni" else 984)
                assert r["generated"].shape == (6, 8, int(r["forecast_steps"]))
                assert np.isfinite(r["op_bpc_step"]).all()
                for s, y in zip(r["parents"], r["generated"]):
                    assert data[s]["material"] == mat
                    rows += events("simulation", y, data[s], s, name)
    assert len(short) == 20
    long = pd.DataFrame(rows)
    long["variant"] = long.run.str.split("-").str[0]
    save(long, "passages")
    g = long.groupby(["variant", "material", "T_K", "level"])
    save(
        g.agg(
            melts=("parent", "nunique"),
            events=("events", "sum"),
            paths=("paths", "sum"),
            probability=("prob", "mean"),
            restricted_time=("restricted_time", "mean"),
            min_time=("restricted_time", "min"),
            max_time=("restricted_time", "max"),
        ).reset_index(),
        "ttt",
    )
    c = pd.concat(controls)
    c["variant"] = c.run.str.split("-").str[0]
    save(
        c.groupby(["variant", "mode", "forecast_ps"])[
            ["scaled_rms", "relative_q6", "relative_mean_q6"]
        ]
        .mean()
        .reset_index(),
        "interventions",
    )
    d = pd.concat(short)
    d["variant"] = d.run.str.split("-").str[0]
    d["T_K"] = d.parent.map({s: m["temp"] for s, m in data.items()})
    save(d, "measurements")
    metrics = [
        "state_bpc",
        "env_bits",
        "op_bpc_step",
        "op_memory_bpc_step",
        "mean_energy",
        "mean_copy",
        "md_corr",
        "sim_corr",
        "to_md",
        "amp",
        "md_amp",
        "location_mae",
    ]
    save(
        d.groupby(["variant", "material", "n_atoms", "forecast_ps"])[metrics].mean().reset_index(),
        "by_size",
    )
    short = d[(d.n_atoms == 2048) & (d.forecast_steps == 80)]
    assert len(short) == 20 * 12
    a = short.groupby("run")[metrics].mean()
    price = pd.read_csv("prices.csv")
    assert len(price) == 12 * 20
    a = a.join(
        price.groupby("tag")[
            ["independent", "persistence", "memory_independent", "memory_persistence"]
        ].mean()
    )
    a["variant"] = a.index.str.split("-").str[0]
    for mat in ("Ni", "Al"):
        t = long[(long.level == 0.1) & (long.material == mat)]
        a[mat + "_hits"] = t.groupby("run").events.sum()
        a[mat + "_time"] = t.groupby("run").restricted_time.mean()
    assert a.notna().all().all()
    save(a.reset_index(), "by_run")
    save(a.groupby("variant").mean(numeric_only=True).reset_index(), "models")
    print(
        a.groupby("variant")[
            ["independent", "persistence", "mean_energy", "sim_corr", "Ni_hits", "Al_hits"]
        ]
        .mean()
        .round(3)
    )
    print(long[long.level == 0.1].groupby(["variant", "material"]).events.sum().unstack())


if __name__ == "__main__":
    main()
