"""Evaluate *matched* MD restarts, if available. No imputed branch outcomes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fibwm.data import check_clock

from .events import committor


def evaluate(path, lo, hi, dwell):
    with np.load(path) as a:
        if str(a["condition"]) not in ("positions_redrawn_velocities", "matched_history"):
            raise ValueError("Specify which initial state information is conditioned on")
        md, sim = a["md"], a["sim"]
        if md.ndim != 3 or sim.ndim != 3:
            raise ValueError("Expected [start,replica,step]")
        for k, x in (("md", md), ("sim", sim)):
            ticks = a[k + "_ticks"]
            if ticks.shape != x.shape:
                raise ValueError("Branch timing")
            check_clock(ticks, float(a[k + "_dt_ps"]))
            ids = a[k + "_branch"]
            if ids.shape != x.shape[:2] or any(len(set(t)) != len(t) for t in ids):
                raise ValueError("Duplicated branch")
        if str(a["condition"]) == "positions_redrawn_velocities" and bool(a["sim_uses_old_motion"]):
            raise ValueError("Past velocities invalid for new momentum draws")
        np.testing.assert_array_equal(a["md_start"], a["sim_start"])
        if a["md_start"].shape != (len(md),) or len(set(a["md_start"])) != len(md):
            raise ValueError("Duplicate or misaligned origins")
        return pd.DataFrame(
            dict(
                start=a["md_start"],
                condition=str(a["condition"]),
                steps=md.shape[-1],
                ps=md.shape[-1] * 0.1,
                **committor(md, sim, lo, hi, dwell),
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--lo", type=float, required=True)
    p.add_argument("--hi", type=float, required=True)
    p.add_argument("--dwell", type=int, default=5)
    a = p.parse_args()
    evaluate(a.file, a.lo, a.hi, a.dwell).to_csv(a.file.with_suffix(".committor.csv"), index=False)
