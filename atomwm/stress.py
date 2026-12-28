"""Short-distance stability on the two hot training starts and reproducible noise."""

from pathlib import Path
import numpy as np
import torch
import sys
from .model import Atom
from .train import restore
from .data import load, records
from .neighbors import image, gather, radius_graph, spacing


@torch.no_grad()
def report(q, label):
    i, bad = radius_graph(q)
    d = image(gather(q, i) - q[:, :, None]).norm(dim=-1) / spacing(q.size(1))
    d = d.masked_fill(i == torch.arange(q.size(1), device=q.device)[None, :, None], 5.0)
    low = d.amin(-1)
    print(
        label,
        "min",
        round(low.min().item(), 4),
        "p001",
        round(torch.quantile(low.flatten(), 0.001).item(), 4),
        "frac<.75",
        round((low < 0.75).float().mean().item(), 6),
        "max degree",
        int((d < 2).sum(-1).max()),
        "overflow",
        bool(bad),
        flush=True,
    )


@torch.no_grad()
def check(weights, steps=256):
    train = records(Path("r20"), "train")
    x = torch.tensor(
        np.stack(
            [load(Path("r20"), train[i])[o : o + 977 - 337] for i, o in [(232, 337), (189, 0)]]
        ),
        device="cuda",
    )
    for mat, b in zip(("Al", "Ni"), x):
        report(b[:128, :-1, :3] / b[:128, -1:, :3], mat + " MD")
    model, ck = restore(Path(weights), "cuda") if weights else (Atom().cuda(), None)
    if len(sys.argv) > 3:
        model.sweeps = int(sys.argv[3])
    if len(sys.argv) > 4:
        model.floor = float(sys.argv[4])
    torch.manual_seed(777)
    z = model.initialize(x[:, :17].repeat(4, 1, 1, 1), torch.tensor([0.0, 1.0] * 4, device="cuda"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(steps):
            z, fail = model.step(z)
            if k in [0, 3, 7, 15, 31, 63, 127, 255, 479, 959] or fail:
                report(z.q, str(k + 1))
            if fail:
                raise RuntimeError(f"overflow at {k + 1}")


if __name__ == "__main__":
    check(
        sys.argv[1] if len(sys.argv) > 1 else None, int(sys.argv[2]) if len(sys.argv) > 2 else 256
    )
