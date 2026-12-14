"""Repeat spatial and forecast tests for different physical group sizes."""

import sys
import time
import pandas as pd
from tools.information.predict import parents, Panel, load_samples, inputs, SAMPLES
from tools.information.fit import SEEDS, REPORT
from tools.information.summary import metrics, IDS, META


def run(lj):
    tag = "native" if lj else "hard_all"
    key = "lj" if lj else "metals"
    sizes = (8, 60)
    data = parents(lj)
    groups = list(data.groupby("material"))
    panels = {(m, k): Panel(g.reset_index(drop=True), k) for m, g in groups for k in sizes}
    for v in panels.values():
        inputs(v.g, v)
        print("INPUTS", v.size, v.training_events, flush=True)
    for seed in SEEDS:
        for i in range(400):
            found = [p for p in SAMPLES.glob(f"{tag}-{seed}-*.npz") if ("-2-" in p.name) == lj]
            if len(found) == (5 if lj else 7):
                break
            time.sleep(5)
        v = load_samples(data, tag, seed, lj)["view"]
        for m, g in groups:
            samples = v[g.index, 1]
            for k in sizes:
                p = panels[m, k]
                p.measure("3_state", samples[:, 0, 0], 0, tag, seed, "mean4", both=False)
                p.measure("4_state", samples[:, 3, 0], 320, tag, seed, "mean4", both=False)
                p.measure("5_decode", samples[:, 3, 1], 320, tag, seed, "mean4", both=False)
    d = pd.concat([x for p in panels.values() for x in p.rows])
    a = d.groupby(IDS + META, as_index=False)[["p", "p32", "estimate", "site", "top10"]].mean()
    REPORT.mkdir(exist_ok=True, parents=True)
    metrics(a).to_csv(REPORT / f"thresholds_{key}.csv", index=False)
    print("END", flush=True)


if __name__ == "__main__":
    run(sys.argv[1] == "lj")
