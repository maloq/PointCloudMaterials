"""Preserve native LJ latent trajectories exactly while replacing only the readouts."""

import sys
import numpy as np
import pandas as pd
import torch
from tools.dynamics.evaluate import read_meters
from tools.information.native import get
from tools.information.fit import ROOT, REPORT, SEEDS, pair
from tools.information.simulate import roll, read_prefix
from tools.information.predict import parents, Panel, SAMPLES
from tools.information.summary import metrics, IDS, META, write
from tools.fate.atoms import save

CACHE = ROOT / "crossover"


@torch.inference_mode()
def generate(seed):
    files = sorted((ROOT / "lj_prefix").glob("*.npz"))
    assert len(files) == 320
    model, ck, slow, sc = get("native", seed)
    metal = pair("hard_all", seed)[1]
    meters = read_meters(metal)
    CACHE.mkdir(exist_ok=True, parents=True)
    for j in range(0, len(files), 64):
        dest = CACHE / f"metal-{seed}-{j}.npz"
        if dest.exists():
            continue
        x, pitch, ids = read_prefix(files[j : j + 64], ck, sc)
        assert not set(ids) & {r["seed"] for r in metal["sources"]}
        d = roll(model, slow, meters, x, pitch, 139811 + 2 * 1251 + j, 600)
        with np.load(SAMPLES / f"native-{seed}-2-{j}.npz") as z:
            np.testing.assert_array_equal(z["parent"], ids)
            for name in ("view", "context", "rates"):
                np.testing.assert_array_equal(z[name], d[name].cpu().numpy())
        save(
            dest,
            parent=ids,
            **{k: v.cpu().numpy() for k, v in d.items() if k.startswith(("site", "events"))},
            history_fields=16,
            history_tau=1.6,
            forecast_steps=600,
            horizon_tau=60.0,
            step_tau=0.1,
            fit=seed,
        )
        print("MATCH", seed, j, flush=True)


def evaluate():
    g = parents(True)
    p = Panel(g, 30)
    for seed in SEEDS:
        for folder, name in ((CACHE, "metal"), (SAMPLES, "native")):
            arrays = []
            for j in range(0, len(g), 64):
                f = folder / (
                    f"native-{seed}-2-{j}.npz" if name == "native" else f"metal-{seed}-{j}.npz"
                )
                with np.load(f) as z:
                    arrays.append(
                        {k: z[k] for k in ("parent", "site0", "site1", "events0", "events1")}
                    )
            data = {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
            index = pd.Index(data["parent"])
            assert index.is_unique and set(index) == set(g.parent)
            ix = index.get_indexer(g.parent)
            for k, meter in enumerate(("joint", "spatial")):
                ev = data[f"events{k}"][ix]
                score = data[f"site{k}"][ix].mean(1)
                e = ev.mean(1)
                out = np.stack([e[:, 5], e[:, 1], ev[:, :, 0].clip(max=p.cap).mean(1)], -1)
                p.add("6_direct_" + meter, score[:, :, 0], out, 0, name, seed, "mean4")
    d = pd.concat(p.rows)
    a = d.groupby(IDS + META, as_index=False)[["p", "p32", "estimate", "site", "top10"]].mean()
    write(a, "crossover_parents")
    write(metrics(a), "crossover")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        torch.cuda.set_per_process_memory_fraction(0.34)
        for s in SEEDS[int(sys.argv[1]) :: int(sys.argv[2])]:
            generate(s)
    else:
        REPORT.mkdir(exist_ok=True, parents=True)
        evaluate()
