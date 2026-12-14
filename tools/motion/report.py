"""Report completed arms only. Temperatures and parents have separate statistics."""

import numpy as np
import pandas as pd
from tools.motion.modes import ROOT
from tools.motion.learning import write, run as learning
from tools.motion.evaluate import EVAL
from tools.motion.fit import MIXED

PANEL = ["schedule", "source", "target", "arm", "seed", "material"]


def load(paths, key):
    return pd.concat(
        [
            pd.read_csv(p.parent / (key + ".csv.gz")).assign(
                schedule="old520" if "pilot_eval" in p.parts else ("mixed" if MIXED else "twelve")
            )
            for p in paths
        ],
        ignore_index=True,
    )


def curves(data):
    keys = PANEL + ["unit", "blind", "reader", "cut"]
    data = data.assign(
        brier=(data.predicted - data.event) ** 2, abs_error=abs(data.estimate - data.time)
    )
    line = data.groupby(keys + ["temperature"], as_index=False).agg(
        n=("parent", "size"),
        md=("time", "mean"),
        sim=("estimate", "mean"),
        md_fraction=("event", "mean"),
        sim_fraction=("predicted", "mean"),
        brier=("brier", "mean"),
        mae=("abs_error", "mean"),
        cap=("cap", "first"),
    )
    out = []
    for group, d in line.groupby(keys):
        d = d.sort_values("temperature")
        true = d.md.to_numpy()
        pred = d.sim.to_numpy()
        shape = (
            np.corrcoef(true, pred)[0, 1] if min(np.ptp(true), np.ptp(pred)) > 1.0e-6 else np.nan
        )

        def nose(y):
            return d.temperature.iloc[y.argmin()] if np.sum(np.isclose(y, y.min())) == 1 else np.nan

        out.append(
            dict(
                zip(keys, group),
                n=d.n.sum(),
                brier=d.brier.mean(),
                mae=d.mae.mean(),
                md_fraction=d.md_fraction.mean(),
                sim_fraction=d.sim_fraction.mean(),
                rmse=np.sqrt(((true - pred) ** 2).mean()),
                shape_corr=shape,
                centered_rmse=np.sqrt(((true - true.mean() - pred + pred.mean()) ** 2).mean()),
                md_nose=nose(true),
                sim_nose=nose(pred),
                md_range=np.ptp(true),
                sim_range=np.ptp(pred),
                error_cold=pred[0] - true[0],
                error_hot=pred[-1] - true[-1],
            )
        )
    return line, pd.DataFrame(out)


def update():
    paths = sorted(EVAL.glob("*/*/done.json")) + sorted((ROOT / "pilot_eval").glob("*/*/done.json"))
    if not paths:
        return
    line, shape = curves(load(paths, "ttt"))
    write(line, "curves")
    write(shape, "ttt")
    write(load(paths, "scores"), "events")
    d = load(paths, "physics")
    write(
        d.groupby(PANEL + ["blind", "kind", "channel"], as_index=False).mean(numeric_only=True),
        "physics",
    )
    r = load(paths, "rates")
    write(r.groupby(PANEL + ["blind"], as_index=False).mean(numeric_only=True), "rates")
    e = load(paths, "residual")
    data = e.groupby(PANEL + ["channel"], as_index=False)[
        ["current", "recent", "older", "raw", "persistence"]
    ].mean()
    write(
        data.assign(
            gain_recent=1 - data.recent / data.current, gain_old=1 - data.older / data.recent
        ),
        "residual",
    )
    print("REPORT", len(paths), flush=True)


if __name__ == "__main__":
    learning()
    update()
