"""Audit only. Measure the original MD for in-sample free runs in a separate tree."""

import numpy as np
from pathlib import Path
import sys
from fibwm import timing
from fibwm.data import read_md
from tools.paired_md.phase import Observation
from tools.kinetics.panel import jobs


def main(job):
    mat, temp, idx, name, group, _ = job
    md = read_md(name)
    assert md["split"] == group == "train"
    out = Path("audit") / group / mat / name.stem
    out.mkdir(parents=True, exist_ok=True)
    n = len(md["positions"][0])
    obs = Observation(mat, np.ones(n, np.uint8), component_minimum=2)
    frac = np.array([obs(q, b)[0] / n for q, b in zip(md["positions"][217:], md["box"][217:])])
    with (out / "truth.tmp").open("wb") as stream:
        np.savez(
            stream,
            **timing(16, len(frac)),
            seed=md["seed"],
            ticks=md["timesteps"][216:],
            md_step_ps=md["md_step_ps"],
            fraction=frac,
            material=mat,
            T_K=temp,
            source=md["source"],
        )
    (out / "truth.tmp").replace(out / "truth.npz")
    print(mat, temp, idx, flush=True)


if __name__ == "__main__":
    main([row for row in jobs() if row[4] == "train"][int(sys.argv[1])])
