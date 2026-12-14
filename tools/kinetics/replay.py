"""Audit source readout on true uninterrupted trajectories. Separate from optimization."""

from pathlib import Path
import numpy as np
import torch
from fibwm.data import load
from fibwm.train import restore
from ttt.meter import restore_meter


@torch.inference_mode()
def run():
    _, ck = restore("study/joint/weights.pt")
    meter = restore_meter("study/meter-joint.pt", ck["sources"], "cuda")
    target = Path("audit/replay")
    target.mkdir(exist_ok=True, parents=True)
    for path in sorted(Path("dense").glob("*/train/*/fields.npz")):
        x, a, t = load(path, training=True)
        assert a["seed"] in {s["seed"] for s in ck["sources"]}
        h = a["history_fields"]
        n = a["n_atoms"]
        raw = torch.tensor(x[0], device="cuda").float()
        y = torch.cat([meter(z, n)[..., 1].sum(-1) / n for z in raw.split(128)])
        stats = meter.features(raw).mean(1)
        out = target / (str(a["seed"]) + ".npz")
        with out.open("xb") as f:
            np.savez(
                f, **a, ticks=t[0, h:], fraction=y[h:].cpu().numpy(), features=stats.cpu().numpy()
            )
        print(path, y.max().item(), flush=True)
    assert len(list(target.glob("*.npz"))) == 18


if __name__ == "__main__":
    run()
