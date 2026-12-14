"""An equal-capacity reconstruction probe on actual MD, separate from the simulator."""

from pathlib import Path
import sys
import numpy as np
import torch
from fibwm import timing, STEP_PS
from fibwm.data import load, read_md, check_clock
from fibwm.fields import project
from fibwm.geometry import geometry
from tools.kinetics.panel import jobs
from tools.spatial.replay import output
from tools.spatial.retention import OBS, gram, solve, relative_error
from tools.spatial.trace import fraction

OUT = Path("retention/reference")


def angular_data(job):
    mat, temp, idx, name, group, _ = job
    base = Path("continuous") / group / mat / name.stem
    x, a, t = load(base / "fields.npz", training=group == "train")
    assert a["history_fields"] == 16 and (a["split"] == "train") == (group == "train")
    check_clock(t, a["md_step_ps"])
    if group == "train":
        return x[0, ..., OBS].copy(), a, t[0]
    md = read_md(name)
    assert md["seed"] == a["seed"] and md["md_step_ps"] == a["md_step_ps"]
    ticks = md["timesteps"][200:]
    check_clock(ticks, md["md_step_ps"])
    np.testing.assert_array_equal(ticks[:17], t[0])
    q, b = md["positions"], md["box"]
    result = np.empty((len(ticks) - 1, a["side"] ** 3, 2, 13), np.float16)
    result[:16] = x[0, ..., OBS]
    for k in range(217, len(q)):
        prev = q[k - 1].astype(float) / b[k - 1] * b[k]
        result[k - 201] = project(q[k], prev, b[k], a["r0_A"], a["side"])[..., OBS]
    return result, a, ticks


@torch.inference_mode()
def run(job):
    mat, temp, idx, name, group, _ = job
    target = OUT / group / (name.stem + ".npz")
    if target.exists():
        return
    x, a, ticks = angular_data(job)
    n = len(x) - 16
    assert n == (1984 if mat == "Ni" else 984)
    geo = geometry(a["side"], torch.tensor([a["pitch_r0"]]), 3.6, 2.8, 0.75)
    tensor = torch.from_numpy(x)
    fields = []
    for chunk in tensor[15:].split(32):
        local = chunk.float()
        near = geo.neighbors(local.flatten(-2)[None])[0].unflatten(-1, (2, 13))
        fields.append(torch.cat((local, near), -2).transpose(1, 2).half())
    records = {}
    cases = [("free", 0, n)]
    truth = None
    key = a["seed"]
    if group != "train":
        with np.load(f"spatial/growing/md/{key}.npz") as r:
            assert r["source"] == a["source"] and r["seed"] == key
            np.testing.assert_array_equal(ticks, r["ticks"])
            onset = int(r["event30"])
            if onset > 0:
                truth = torch.tensor(r["map30"], dtype=torch.float64)
                truth /= truth.sum()
                np.testing.assert_array_equal(x[15 + onset], r["field30"][..., OBS])
                file = Path(f"spatial/growing/histories/{key}.npz")
                for lead in (16, 80):
                    begin = onset - lead
                    if begin >= 0:
                        with np.load(file) as h:
                            np.testing.assert_array_equal(
                                x[begin : begin + 16], h[f"x{lead}"][..., OBS]
                            )
                        cases.append((str(lead), begin, lead))
    for window, begin, steps in cases:
        query = tensor[begin : begin + 16, :, 1].float().mean(0)
        data = []
        caps = []
        start = 0
        for seq in fields:
            lo = max(0, begin - start)
            hi = min(len(seq), begin + steps + 1 - start)
            start += len(seq)
            if hi <= lo:
                continue
            v = seq[lo:hi].float()
            data.append(gram(v[None], query[None])[0].double())
            if truth is not None:
                caps.append(fraction(v[:, 1].norm(dim=-1), truth))
        g = torch.cat(data)
        assert len(g) == steps + 1 and torch.isfinite(g).all()
        records["gram" + window] = g.numpy()
        if caps:
            records["cap" + window] = torch.cat(caps).numpy()
    output(
        target, **timing(16, n), seed=key, source=a["source"], group=group, material=mat, **records
    )
    print(group, key, mat, temp, flush=True)


def combine():
    import pandas as pd

    total = torch.zeros((1985, 2, 5, 5), dtype=torch.float64)
    train = set()
    for file in sorted((OUT / "train").glob("*.npz")):
        with np.load(file) as f:
            assert f["group"] == "train" and f["step_ps"] == STEP_PS
            g = torch.from_numpy(f["gramfree"])
            total[: len(g)] += g
            train.add(int(f["seed"]))
    assert len(train) == 58
    w = solve(total)
    rows = []
    for group in ("dev", "blind"):
        for file in sorted((OUT / group).glob("*.npz")):
            with np.load(file) as f:
                assert int(f["seed"]) not in train and f["group"] == group
                for win in ("free", "16", "80"):
                    if "gram" + win not in f:
                        continue
                    g = torch.tensor(f["gram" + win])
                    score = 1 - relative_error(g, w[: len(g)])
                    steps = np.arange(len(g))
                    rows.append(
                        pd.DataFrame(
                            dict(
                                window=win,
                                step=steps,
                                time_ps=steps * STEP_PS,
                                step_ps=STEP_PS,
                                history_fields=16,
                                history_ps=1.6,
                                material=str(f["material"]),
                                parent=int(f["seed"]),
                                group=group,
                                md_vector=score[:, 0].numpy(),
                                md_order=score[:, 1].numpy(),
                                md_site=f["cap" + win] if "cap" + win in f else np.nan,
                            )
                        )
                    )
    df = pd.concat(rows)
    assert set(df.parent).isdisjoint(train) and df.parent.nunique() == 58
    df.to_csv(OUT / "md.csv.gz", index=False, float_format="%.8g")
    output(
        OUT / "probe.npz",
        w=w.numpy(),
        parents=sorted(train),
        **timing(16, 1984),
        Ni_steps=1984,
        Al_steps=984,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "combine":
        combine()
    else:
        run(sorted(jobs(), key=lambda z: z[4] == "train")[int(sys.argv[1])])
