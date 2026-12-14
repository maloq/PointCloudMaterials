"""Evaluate the frozen, joint source meter on MD over each entire hold."""

from pathlib import Path
import numpy as np
from fibwm import timing
from fibwm.data import read_md, load, check_clock
from fibwm.fields import project
from tools.pilot.build import panel
import sys


def run(job, part):
    import torch
    from ttt.meter import Meter
    from tools.paired_md.phase import Observation

    mat, path, _ = job
    md = read_md(path)
    x, a, ticks = load(Path("panel") / mat / "test" / path.stem / "fields.npz")
    assert md["seed"] == a["seed"] and a["split"] == "test"
    np.testing.assert_array_equal(ticks[0], md["timesteps"][200 : 200 + ticks.shape[1]])
    h = a["history_fields"]
    n = a["n_atoms"]
    start = 200 + h + 1
    N = len(md["positions"]) - start
    clock = timing(h, N)
    periods = np.array_split(np.arange(start, start + N), 2)
    indices = periods[part]
    out = Path("reference") / f"{md['seed']}-{part}.npz"
    if out.exists():
        return
    meter = Meter()
    ck = torch.load("meter-joint.pt", weights_only=True, map_location="cpu")
    assert a["seed"] not in ck["sources"]
    meter.load_state_dict(ck["model"])
    meter.eval()
    obs = Observation(mat, np.ones(n, np.uint8), component_minimum=2)
    q, boxes = md["positions"], md["box"]
    fields = []
    truth = []
    replay = []
    for i, k in enumerate(indices):
        count, _ = obs(q[k], boxes[k])
        truth.append(count / n)
        prev = q[k - 1].astype(float) / boxes[k - 1] * boxes[k]
        row = project(q[k], prev, boxes[k], a["r0_A"], a["side"]).astype(np.float16)
        if k - 201 < x.shape[1]:
            np.testing.assert_array_equal(row, x[0, k - 201])
        fields.append(row)
        if len(fields) == 32 or i == len(indices) - 1:
            with torch.no_grad():
                pred = meter(torch.from_numpy(np.stack(fields)).float(), n)[..., 1].sum(1) / n
                replay.extend(pred.tolist())
            fields = []
    check_clock(md["timesteps"][indices], md["md_step_ps"])
    with out.with_suffix(".tmp").open("wb") as stream:
        np.savez(
            stream,
            seed=a["seed"],
            source=a["source"],
            material=mat,
            md=truth,
            meter=replay,
            ticks=md["timesteps"][indices],
            md_step_ps=md["md_step_ps"],
            **clock,
        )
    out.with_suffix(".tmp").replace(out)
    print(out, len(indices), flush=True)


if __name__ == "__main__":
    jobs = [j for j in panel() if j[2] == (1, 160)]
    assert len(jobs) == 12
    ix = int(sys.argv[1])
    run(jobs[ix // 2], ix % 2)
