"""Replicate the frozen protocols on matched seeds and keep the original TTT endpoints."""

import argparse
from pathlib import Path
import json

import pandas as pd
import torch

from tools.field import fit as field
from tools.field.evaluate import evaluate
from tools.motion import modes, fit as motion
from tools.motion.evaluate import run
from tools.motion.report import curves

SEEDS = (137, 777, 2026, 17)
ARMS = ("ib16", "ib64", "vector_loss")
# Alternate the order so a single device does not get the same model for every seed.
JOBS = [(seed, arm) for i, seed in enumerate(SEEDS) for arm in ARMS[i % 3:] + ARMS[:i % 3]]


def task(stage, index):
    seed, arm = JOBS[index]
    print("GROWTH", stage, seed, arm, torch.cuda.get_device_name(), flush=True)
    torch.cuda.set_per_process_memory_fraction(0.35)
    if stage == "fit":
        if arm == "vector_loss":
            if not modes.slow("metals", seed).exists():
                modes.fit("metals", seeds=(seed,))
                torch.cuda.empty_cache()
            motion.fit("metals", arm, seed)
        else:
            field.fit("full", "metals", arm, seed)
        return
    target = {"direct": "metals", "transfer": "lj"}[stage]
    if arm == "vector_loss":
        run("metals", arm, seed, target)
        path = Path("motion/eval") / f"metals-{arm}-{seed}" / target
    else:
        evaluate("full", "metals", arm, seed, target)
        path = field.folder("full", "metals", arm, seed) / "eval" / target
    meta = json.loads((path / "done.json").read_text())
    unit = "ps" if stage == "direct" else "tau"
    assert meta["step_" + unit] == 0.1 and meta["history_fields"] == 16
    assert meta["forecast_steps"] == (960 if stage == "direct" else 600)
    table = pd.read_csv(path / "ttt.csv.gz")
    assert set(table.seed) == {seed} and set(table.arm) == {arm}
    assert len(table[table.blind]) == (104 if target == "metals" else 128) * 2 * 5
    assert table.predicted.between(0, 1).all() and table.estimate.between(0.1, table.cap).all()
    if arm == "vector_loss":
        points, shape = curves(table.assign(schedule="twelve"))
        points.to_csv(path / "curves.csv.gz", index=False)
        shape.to_csv(path / "shape.csv.gz", index=False)
    print("VERIFIED", stage, index, flush=True)
    if stage == "transfer":
        # Both original protocols are complete before the independent observation pass.
        from tools.growth.audit import free, OUT
        from tools.growth.report import summarize
        tag = f"{arm}-{seed}/free"
        if not (OUT / tag / "done.json").is_file():
            torch.cuda.empty_cache()
            free(arm, seed, original=path.parent / "metals/ttt.csv.gz")
        summarize(tag, reference=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("fit", "direct", "transfer"))
    cli.add_argument("index", type=int, choices=range(len(JOBS)))
    args = cli.parse_args()
    task(args.stage, args.index)
