"""Evaluate the frozen phase meters on the actual MD fields. No model or fitting."""

import json
import sys
import time
import numpy as np
import torch
from fibwm.geometry import geometry
from fibwm.fields import estimate_r0, project, grid
from ttt.meter import restore_meter
from tools.fate.atoms import paths, read, ROOT, N, save


@torch.inference_mode()
def measure(p, meters, sources):
    dest = ROOT / "real" / p.name
    if dest.exists():
        return
    start = time.monotonic()
    q, b, counts, meta = read(p)
    assert meta["parent"] not in {s["seed"] for s in sources}
    r = estimate_r0(q[16], b[16])
    side, pitch = grid(b[16], r)
    geo = geometry(side, torch.tensor([pitch]), 3.6, 2.8, 0.75)
    flow = []
    for i in range(1, len(q), 32):
        fields = []
        for t in range(i, min(i + 32, len(q))):
            prev = q[t - 1].astype(float) / b[t - 1] * b[t]
            fields.append(project(q[t], prev, b[t], r, side))
        x = torch.tensor(np.asarray(fields, np.float16)[None], dtype=torch.float32)
        row = torch.stack([meter(x, N, geo)[0].sum(-2) / N for meter in meters], dim=1)
        flow.append(row.numpy())
        if i == 1:
            print("BATCH", p.stem, time.monotonic() - start, flush=True)
    y = np.concatenate(flow)
    assert y.shape == (meta["forecast_steps"] + 16, 2, 4) and np.isfinite(y).all()
    save(dest, flow=y, meters=["joint", "spatial"], r0_A=r, side=side, truth=counts, **meta)
    print("METER", p.stem, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    folder = ROOT / "meters"
    sources = json.loads((folder / "sources.json").read_text())
    meters = [
        restore_meter(folder / name, sources, "cpu") for name in ("meter-joint.pt", "spatial.pt")
    ]
    files = paths("metals")
    for arg in sys.argv[1:]:
        measure(files[int(arg)], meters, sources)
