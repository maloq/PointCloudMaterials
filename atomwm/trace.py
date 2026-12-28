"""Short free simulation from the named training windows for a failure analysis."""

import argparse
from pathlib import Path
import numpy as np
import torch

from . import HISTORY
from .data import load, records
from .train import restore
from .neighbors import radius_graph


@torch.no_grad()
def trace(weights, ids, offsets, folder, steps):
    model, ck = restore(weights, "cuda")
    rows = records(folder, "train", ck["material"])
    x = torch.tensor(
        np.stack(
            [load(folder, rows[i])[o : o + HISTORY + 1] for i, o in zip(ids, offsets, strict=True)]
        ),
        device="cuda",
    ).repeat(2, 1, 1, 1)
    s = model.initialize(x, torch.zeros(len(x), device="cuda"))
    torch.manual_seed(ck["seed"])
    print("step,ps,v_rms,v_max,dx_max,h_max,L_min,L_max,max_neighbors,overflow")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(steps):
            s, bad = model.step(s)
            idx, over = radius_graph(s.q)
            count = (idx != torch.arange(idx.size(1), device=idx.device)[None, :, None]).sum(-1)
            vals = torch.stack(
                (
                    s.v.square().mean().sqrt(),
                    s.v.abs().max(),
                    s.dx.abs().max(),
                    s.h.abs().max(),
                    s.length.min(),
                    s.length.max(),
                    count.max(),
                    bad | over,
                )
            )
            print(i + 1, (i + 1) * ck["step_ps"], *vals.tolist(), sep=",", flush=True)
            if bad or over or not vals.isfinite().all():
                break


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--ids", type=int, nargs="+", required=True)
    cli.add_argument("--offsets", type=int, nargs="+", required=True)
    cli.add_argument("--steps", type=int, default=64)
    cli.add_argument("--folder", type=Path, default=Path("r20"))
    trace(**vars(cli.parse_args()))
