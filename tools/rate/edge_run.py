"""Frozen-model TTT on the independent temperature grid. Never load future coordinates."""

from collections import defaultdict
import sys
import numpy as np
import pandas as pd
import torch
from fibwm import timing, STEP_PS
from fibwm.data import check_clock, load
from fibwm.train import restore
from fibwm.simulate import validate_test
from fibwm.collective import restore_collective
from ttt.evaluate import crossings, THRESHOLDS
from ttt.meter import restore_meter
from tools.rate.edges import COUNTS, SLOPES, OUT, check_group
from tools.rate.evaluate import forecast
from tools.rate.train import paths, folder, ROOT, FITS, CONFIRM, matrix
from tools.rate.report import write

EDGE = ROOT / "edges"
SIZES = COUNTS | SLOPES


def jobs(index, slopes=False):
    # First launch all three baseline ensembles, then the main controls at the edges.
    key_tags = ("base", "corr", "flat16", "time16", "thermal16", "both")
    head = [(t, s) for t in key_tags for s in FITS[:3]]
    extra = [(t, s) for t in CONFIRM for s in FITS[:3]]
    if slopes:
        return [(t, s, band) for t, s in extra for band in SLOPES][index::2]
    tasks = [(t, s, "metal") for t, s in head]
    tasks[3:3] = [(t, s, "other") for t, s in extra[:3]]
    tasks.extend((t, s, "other") for t, s in extra[3:])
    tasks.extend((t, s, "interior") for t, s in extra)
    tasks.extend((t, s, "metal") for t, s in matrix() if (t, s) not in head)
    assert len(set(tasks)) == len(tasks) == 124
    return tasks[index::2]


def records(band):
    batches = defaultdict(list)
    for p in sorted((OUT / "raw" / band).glob("*.npz")):
        field = OUT / "prefix" / band / p.name
        with np.load(p) as raw, np.load(field) as f:
            mat = str(raw["material"])
            assert int(raw["seed"]) == int(f["seed"]) == int(p.stem)
            assert "shape-" + str(raw["source"]) == f["source"]
            check_group(raw, band)
            batches[(mat, int(f["n_atoms"]), int(f["side"]))].append((field, p))
    assert sum(map(len, batches.values())) == SIZES[band]
    return batches


def targets(p, a, t, n):
    with np.load(p) as u:
        assert u["seed"] == a["seed"] and u["n_atoms"] == a["n_atoms"]
        assert u["md_step_ps"] == a["md_step_ps"] and u["split"] == "test"
        assert all(u[k] == v for k, v in timing(16, n).items())
        check_clock(u["ticks"], a["md_step_ps"])
        np.testing.assert_array_equal(u["ticks"][:17], t)
        tracked = u["tracked"]
        assert len(tracked) == len(u["ticks"]) - 17 and len(tracked) >= n
        return int(u["T_K"]), float(u["density"]), tracked[:n] / a["n_atoms"]


@torch.inference_mode()
def run(tag, seed, band):
    assert (folder(tag, seed) / "ready.json").is_file()
    loc, weights = paths(tag, seed)
    model, ck = restore(loc, "cuda")
    slow, sc = restore_collective(weights, "cuda", loc)
    assert ck["seed"] == sc["seed"] == seed
    forbidden = {a["seed"] for a in sc["sources"] + ck["sources"]}
    meters = [
        restore_meter(path, ck["sources"], "cuda")
        for path in ("study/meter-joint.pt", "rate/spatial.pt")
    ]
    rows = []
    torch.manual_seed(5811)
    for (mat, count, side), files in sorted(records(band).items()):
        n = 1984 if mat == "Ni" else 984
        draws = 8 if mat in ("Ni", "Al") else 4
        bs = 16 if draws == 8 else 12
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
            rng = (5811 ^ 0x5854) + len(rows)
            pred = forecast(model, slow, meters, x, attrs, n, draws, 16, rng)
            fractions = pred["flow"][..., 1].cpu().numpy()
            rates = pred["op"].sum(-1).mean((1, 2)).cpu().numpy()
            del pred
            cap = (n - 4) * STEP_PS
            for i, ((_, raw), (_, a, t)) in enumerate(zip(batch, items)):
                temp, rho, ref = targets(raw, a, t[0], n)
                for level in THRESHOLDS:
                    truth = crossings(ref, level)
                    for j, meter in enumerate(("joint", "spatial")):
                        dates = crossings(fractions[i, ..., j], level)
                        rows.append(
                            dict(
                                tag=tag,
                                fit=seed,
                                group=band,
                                material=mat,
                                density=rho,
                                T_K=temp,
                                parent=a["seed"],
                                n_atoms=count,
                                side=side,
                                draws=draws,
                                local_seed=5811,
                                slow_seed=rng,
                                **timing(16, n),
                                level=level,
                                meter=meter,
                                censor_ps=cap,
                                md_ps=float(np.nan_to_num(truth, nan=cap)),
                                md_p=float(np.isfinite(truth)),
                                pred_ps=np.nan_to_num(dates, nan=cap).mean(),
                                pred_p=np.isfinite(dates).mean(),
                                op_bpc=rates[i],
                            )
                        )
            print(tag, seed, band, mat, side, start + len(batch), len(files), flush=True)
    table = pd.DataFrame(rows)
    assert table.parent.nunique() == SIZES[band] and len(rows) == len(THRESHOLDS) * 2 * SIZES[band]
    out = EDGE / "predictions" / band
    out.mkdir(parents=True, exist_ok=True)
    write(table, out / f"{tag}-{seed}.csv")


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3])
