"""Short-horizon forecast vs frozen map. Includes every test melt."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from fibwm.train import restore
from tools.liquid import v3_suite as v3

from .fieldscore import view
from .roll import Replay, load_cases, panel
from .score import writer


@torch.inference_mode()
def run(tag, stage, draws=16):
    device = "cuda"
    ck = Path("liquid/long") / tag / (f"stage-{stage}.pt" if stage else "weights.pt")
    model, meta = restore(ck, device)
    rows = panel()
    if {r["parent"] for r in rows} & {s["seed"] for s in meta["sources"]}:
        raise ValueError("Overlap")
    replay = Replay(model)
    result = []
    start = time.monotonic()
    for index in range(0, len(rows), 5):
        group = rows[index : index + 5]
        if len(group) != 5:
            replay = Replay(model)
        x, p = load_cases(group, device)
        truth = []
        for r in group:
            with np.load(v3.field(r)) as f:
                truth.append(f["fields"][[16, 19, 31], :, 0, :].astype("f4"))
        truth = np.stack(truth)
        torch.manual_seed(group[0]["parent"] + 132)
        s, _, _ = model.initialize(x.repeat_interleave(draws, 0), p.repeat_interleave(draws))
        obs = []
        for _ in range(4):
            zz, _ = replay(s)
            s = s._replace(z=zz[:, -1])
            obs.append(zz)
        z = torch.cat(obs, 1)[:, [0, 3, 15]]
        y = (
            (model.decode_latent(z, s.geometry) * model.scale + model.center)[:, :, :, 0, :]
            .cpu()
            .numpy()
        )
        last = x[:, -1, :, 0].cpu().numpy()
        for k, lag in enumerate((1, 4, 16)):
            for name in ("align", "order", "move", "rho"):
                a = view(y[:, k], name).reshape(len(group), draws, 512)
                real = view(truth[:, k], name)
                copy = view(last, name)
                for label, b in (("draw", a[:, 0]), ("ensemble", a.mean(1)), ("copy", copy)):
                    u, v = rankdata(real, axis=1), rankdata(b, axis=1)
                    corr = ((u - u.mean(1, keepdims=True)) * (v - v.mean(1, keepdims=True))).mean(1)
                    corr /= np.maximum(u.std(1) * v.std(1), 1e-10)
                    mse = np.mean((real - b) ** 2, axis=1)
                    for j, r in enumerate(group):
                        result.append(
                            {
                                "parent": r["parent"],
                                "material": r["material"],
                                "cool": r.get("cooling_ps", 20),
                                "T": r["T"],
                                "strict": bool(r["strict"]),
                                "method": label,
                                "lag": lag,
                                "ps": 0.1 * lag,
                                "metric": name,
                                "spearman": corr[j],
                                "mse": mse[j],
                            }
                        )
        if index % 50 == 0:
            print(index, round(time.monotonic() - start, 1), flush=True)
    writer(Path("tables") / (tag + (f"-s{stage}" if stage else "")), {"short_maps": result})


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
