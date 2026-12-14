"""Reproduce the original frozen edge experiment, retaining each path separately."""

import sys
import pandas as pd
import numpy as np
import torch
from fibwm import timing
from fibwm.train import restore
from fibwm.data import load
from fibwm.simulate import validate_test
from fibwm.collective import restore_collective
from ttt.evaluate import crossings, THRESHOLDS
from ttt.meter import restore_meter
from tools.rate.train import paths, FITS
from tools.rate.edge_run import records, targets, EDGE
from tools.rate.evaluate import forecast
from tools.fate.atoms import ROOT, save


@torch.inference_mode()
def replay(tag, seed, band):
    loc, weights = paths(tag, seed)
    model, ck = restore(loc, "cuda")
    slow, sc = restore_collective(weights, "cuda", loc)
    assert ck["seed"] == sc["seed"] == seed
    forbidden = {a["seed"] for a in sc["sources"] + ck["sources"]}
    meters = [
        restore_meter(p, ck["sources"], "cuda") for p in ("study/meter-joint.pt", "rate/spatial.pt")
    ]
    ref = pd.read_csv(EDGE / "predictions" / band / f"{tag}-{seed}.csv").set_index(
        ["parent", "level", "meter"]
    )
    assert ref.index.is_unique
    torch.manual_seed(5811)
    rows = 0
    # Retain exact batching, RNG order (including intervening transfers) and seeds.
    for (mat, count, side), files in sorted(records(band).items()):
        n = 1984 if mat == "Ni" else 984
        metal = mat in ("Ni", "Al")
        draws, bs = (8, 16) if metal else (4, 12)
        for start in range(0, len(files), bs):
            batch = files[start : start + bs]
            items = [load(p) for p, _ in batch]
            attrs = [a for _, a, _ in items]
            for a in attrs:
                validate_test(a, ck)
                assert (
                    a["seed"] not in forbidden
                    and a["forecast_steps"] == 0
                    and a["history_fields"] == 16
                )
            x = torch.as_tensor(np.stack([v[0] for v, _, _ in items]), device="cuda").float()
            rng = (5811 ^ 0x5854) + rows
            pred = forecast(model, slow, meters, x, attrs, n, draws, 16, rng)
            fractions = pred["flow"].cpu().numpy()
            del pred
            rows += len(items) * 2 * len(THRESHOLDS)
            if not metal:
                continue
            for i, ((_, raw), (_, a, t)) in enumerate(zip(batch, items)):
                temp, _, truth = targets(raw, a, t[0], n)
                parent = a["seed"]
                for level in THRESHOLDS:
                    for j, name in enumerate(("joint", "spatial")):
                        prev = ref.loc[(parent, level, name)]
                        assert prev.slow_seed == rng and prev.T_K == temp
                        times = crossings(fractions[i, :, :, j, 1], level)
                        np.testing.assert_allclose(
                            [
                                np.isfinite(times).mean(),
                                np.nan_to_num(times, nan=prev.censor_ps).mean(),
                            ],
                            [prev.pred_p, prev.pred_ps],
                            atol=1.0e-6,
                            rtol=0,
                        )
                dest = ROOT / "free" / tag / str(seed) / f"{parent}.npz"
                if not dest.exists():
                    save(
                        dest,
                        material=mat,
                        parent=parent,
                        fit=seed,
                        tag=tag,
                        temperature=temp,
                        draws=draws,
                        unit="ps",
                        flow=fractions[i],
                        meters=["joint", "spatial"],
                        truth=truth,
                        ticks=t[0],
                        md_step_ps=a["md_step_ps"],
                        local_seed=5811,
                        slow_seed=rng,
                        **timing(16, n),
                    )
            print(tag, seed, band, mat, start + len(batch), flush=True)
    assert rows == len(ref)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    tasks = [("base", s, b) for b in ("metal", "interior") for s in FITS[:3]]
    tasks.extend((tag, s, "metal") for tag in ("time16", "flat16", "thermal16") for s in FITS[:3])
    for task in tasks[int(sys.argv[1]) :: 2]:
        replay(*task)
    print("END", flush=True)
