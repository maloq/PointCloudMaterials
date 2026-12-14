"""Compare train and held-out losses on matched starts, independently by material."""

from pathlib import Path
import numpy as np
import pandas as pd
from tools.motion.modes import ROOT, SEEDS
from tools.motion.fit import JOBS, folder, UPDATES

REPORT = ROOT / "report"


def write(frame, name):
    REPORT.mkdir(exist_ok=True, parents=True)
    file = REPORT / (name + ".csv")
    temp = file.with_suffix(".tmp")
    frame.to_csv(temp, index=False, float_format="%.8g")
    temp.replace(file)


def collect():
    records = []
    for src, arm, seed in JOBS:
        files = sorted(folder(src, arm, seed).glob("run-*/learning.csv"))
        if files:
            records.append(("local", src, arm, seed, files[-1]))
        old = ROOT / "reference" / f"{src}-{arm}-{seed}.csv"
        if old.exists():
            records.append(("pilot", src, arm, seed, old))
    for src in ("metals", "lj"):
        for seed in SEEDS:
            p = ROOT / "modes" / f"{src}-{seed}.csv"
            if p.exists():
                records.append(("slow", src, "slow", seed, p))
    rows = []
    for task, source, arm, seed, p in records:
        if not p.stat().st_size:
            continue
        d = pd.read_csv(p)
        n = (80 if source == "metals" else 32) + (
            58 if task == "slow" and source == "metals" else 18
        )
        # A writer may have only partly appended the last check.
        d = d[d.groupby("update").parent.transform("size") == n].copy()
        assert not d.duplicated(["update", "parent"]).any()
        assert np.isfinite(d[["score16", "score80"]]).all().all()
        d["complete"] = d.step_in_epoch.eq(d.steps_in_epoch)
        d["point"] = np.where(
            d.complete, "epoch" + d.epoch.astype(str), "step" + d["update"].astype(str)
        )
        if task == "pilot":
            d["point"] = "old520"
        d["fraction"] = d.epoch - 1 + d.step_in_epoch / d.steps_in_epoch
        rows.append(
            d.assign(
                kind=task,
                source=source,
                arm=arm,
                seed=seed,
                unit="tau" if source == "lj" else "ps",
                history_fields=16,
                step=0.1,
                history=1.6,
                forecast_steps=80,
                horizon=8.0,
            )
        )
    return pd.concat(rows, ignore_index=True)


def paired(first, last, metric):
    x = first.set_index("parent")[metric]
    y = last.set_index("parent")[metric]
    assert set(x.index) == set(y.index)
    v = (y - x).to_numpy()
    idx = np.random.default_rng(515).integers(len(v), size=(3000, len(v)))
    lo, hi = np.quantile(v[idx].mean(1), [0.025, 0.975])
    return dict(n=len(v), start=x.mean(), end=y.mean(), change=v.mean(), lo=lo, hi=hi)


def comparisons(d):
    rows = []
    for (source, arm, seed, m), allx in d.groupby(["source", "arm", "seed", "material"]):
        points = {k: g for k, g in allx.groupby("point")}
        checks = [("epoch1", f"epoch{e}") for e in range(2, 13)]
        checks.extend(
            [
                ("epoch10", "epoch11"),
                ("epoch10", "epoch12"),
                ("epoch11", "epoch12"),
                ("old520", "epoch12"),
                ("step520", "epoch12"),
                ("step1000", "epoch12"),
            ]
        )
        for x, y in checks:
            if x not in points or y not in points:
                continue
            for metric in ("score16", "score80"):
                r = dict(
                    source=source, arm=arm, seed=seed, material=m, metric=metric, first=x, last=y
                )
                for split in ("train", "dev"):
                    a, b = [points[z][points[z].split == split] for z in (x, y)]
                    s = paired(a, b, metric)
                    r.update({split + "_" + k: v for k, v in s.items()})
                r["divergence"] = r["train_change"] < 0 < r["dev_change"]
                r["supported"] = r["train_hi"] < 0 < r["dev_lo"]
                rows.append(r)
    return pd.DataFrame(rows)


def run():
    data = collect()
    by = [
        "kind",
        "source",
        "arm",
        "seed",
        "material",
        "point",
        "epoch",
        "update",
        "complete",
        "fraction",
        "unit",
    ]
    curve = data.groupby(by + ["split"], as_index=False)[["score16", "score80"]].mean()
    write(curve, "learning")
    write(data, "learning_parents")
    write(comparisons(data), "overfit")
    overview = []
    selected = []
    deployments = []
    for source, arm, seed in JOBS:
        path = folder(source, arm, seed)
        attempts = sorted(path.glob("run-*"))
        if attempts:
            for name, result in (("deployment", deployments), ("selection", selected)):
                file = attempts[-1] / (name + ".csv")
                if file.exists() and file.stat().st_size:
                    result.append(pd.read_csv(file).assign(source=source, arm=arm, seed=seed))
        d = data[
            (data.source == source)
            & (data.arm == arm)
            & (data.seed == seed)
            & (data.kind == "local")
        ]
        if not len(d):
            continue
        g = d[d["update"] == d["update"].max()]
        overview.append(
            dict(
                source=source,
                arm=arm,
                seed=seed,
                update=g["update"].iloc[0],
                total=UPDATES[source],
                epoch=g.epoch.iloc[0],
                complete=g.complete.iloc[0],
                fitted=(path / "ready.json").exists(),
                **{
                    f"{split}_score80": g[g.split == split].score80.mean()
                    for split in ("train", "dev")
                },
            )
        )
    write(pd.DataFrame(overview), "progress")
    for name, frames in (("deployment", deployments), ("selection", selected)):
        if frames:
            write(pd.concat(frames, ignore_index=True), name)
    print("LEARNING", len(overview), len(data), flush=True)


if __name__ == "__main__":
    run()
