"""Spatial forecast conditional on the first core. Include explicit non-events."""

import sys
from pathlib import Path

import numpy as np

from .events import CLOCK, spatial, times
from .panel import panel
from .score import ROOT, writer


def run(tag):
    data = []
    for r in panel():
        name = f"{r['parent']}.npz"
        with np.load(ROOT / "MD" / name) as a, np.load(ROOT / tag / name) as b:
            graph = b["graph"].astype(float)
            if int(a["parent"]) != int(b["parent"]):
                raise ValueError("Origin mismatch")
            t = times(a["truth"][None])["core30"][0]
            target = int(a["peak"][max(t - 1, 0)])
            for steps in CLOCK:
                hit = t if t <= steps else 0
                scores = spatial(graph[:, :steps], target, hit, a["prefix_mass"], a["mobility"])
                data.append(
                    dict(
                        tag=tag,
                        parent=r["parent"],
                        material=r["material"],
                        T=r["T"],
                        cool=r.get("cooling_ps", 20),
                        steps=steps,
                        ps=steps * 0.1,
                        strict=r["strict"],
                        **scores,
                    )
                )
    writer(Path("tables") / tag, {"spacetime": data})


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        run(tag)
