"""Matched seed comparisons. Positive improvements always favor the unified field."""

import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from tools.field.fit import ROOT, SOURCES, folder, jobs

KEYS = ["source", "target", "material", "reader", "cut", "metric"]


def pair(i):
    rows = []
    for source, arm, seed in jobs("short")[2 * i : 2 * i + 2]:
        for target in SOURCES:
            base = folder("short", source, arm, seed) / "eval" / target
            if not (base / "done.json").is_file():
                raise FileNotFoundError(base)
            shape = pd.read_csv(base / "shape.csv.gz")
            events = pd.read_csv(base / "scores.csv.gz")
            direct = events[
                events.level.isin(["6_direct_joint", "6_direct_spatial"])
                & ~events.physical
                & (events.draw == "mean4")
                & (events["size"] == 30)
            ]
            assert set(direct.material) == set(shape.material)
            for data, metrics in [
                (shape[shape.blind], ["centered_rmse", "shape_corr", "brier", "mae"]),
                (
                    direct.assign(reader=direct.level, cut=0.0),
                    ["site", "top10", "pair_concordance", "brier"],
                ),
            ]:
                ids = ["source", "target", "material", "reader", "cut", "seed", "arm"]
                rows.append(data.melt(id_vars=ids, value_vars=metrics, var_name="metric"))
    table = pd.concat(rows, ignore_index=True).pivot(
        index=KEYS + ["seed"], columns="arm", values="value"
    )
    high = table.index.get_level_values("metric").isin(
        ["shape_corr", "site", "top10", "pair_concordance"]
    )
    table["improvement"] = (table.unified - table.trace) * np.where(high, 1, -1)
    return table.reset_index()


def summary(pairs):
    rows = []
    for keys, g in pairs.groupby(KEYS):
        assert g.seed.is_unique
        v = g.improvement.dropna().to_numpy()
        if len(v) == 10:
            b = np.random.default_rng(411).choice(v, size=(5000, 10)).mean(1)
            lo, hi = np.quantile(b, [0.025, 0.975])
            p = wilcoxon(v, alternative="two-sided").pvalue if np.any(v) else 1.0
        else:
            lo = hi = p = np.nan
        rows.append(
            dict(
                zip(KEYS, keys),
                pairs=len(v),
                wins=(v > 0).sum(),
                ties=(v == 0).sum(),
                improvement=v.mean() if len(v) else np.nan,
                lo=lo,
                hi=hi,
                p=p,
            )
        )
    return pd.DataFrame(rows)


def publish(table, path):
    tmp = path.with_suffix(".tmp")
    table.to_csv(tmp, index=False)
    tmp.replace(path)


if __name__ == "__main__":
    report = ROOT / "report"
    report.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) > 1:
        i = int(sys.argv[1])
        publish(pair(i), report / f"pair-{i}.csv")
    else:
        files = sorted(report.glob("pair-*.csv"))
        print("Completed pairs", len(files), "of", len(jobs("short")) // 2)
        if files:
            pairs = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
            publish(summary(pairs), report / "paired.csv")
