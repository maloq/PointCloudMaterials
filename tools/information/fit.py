"""Matched 16-bit ablations on the original source histories only."""

import sys
import time
from pathlib import Path
from dataclasses import replace
import torch
from fibwm.train import train, Beta, restore
from fibwm.collective import restore_collective
from tools.dynamics.fit import configuration, SEEDS
from tools.dynamics.evaluate import restore_pair
from tools.kinetics.couple import fit as couple

ROOT = Path("information")
REPORT = ROOT / "report"
MODES = {
    "ou": dict(forcing_share=0.25, forcing_ps=0.4),
    "fresh": dict(forcing_share=0.25),
    "uniform": dict(uniform_retention=True),
    "white": dict(noise_mix=0.0),
}
AUDIT = ("hard_all", "uniform", "white", "fresh", "ou", "all", "base", "hard")


def paths(tag, seed):
    root = ROOT / "fits" / f"{tag}-{seed}"
    return root / "local" / "weights.pt", root / "global" / "weights.pt"


def pair(tag, seed):
    if tag not in MODES:
        return restore_pair(tag, seed)
    x, y = paths(tag, seed)
    model, ck = restore(x, "cuda")
    slow, sc = restore_collective(y, "cuda", x)
    assert model.cfg == replace(configuration("hard_all")[0], **MODES[tag])
    assert ck["seed"] == sc["seed"] == seed and ck["updates"] == 520
    assert ck["step_ps"] == sc["step_ps"] == 0.1 and ck["trained_steps"] == 80
    return model, ck, slow, sc


def run(i, n):
    src = sorted(Path("dense").glob("*/train/*/fields.npz"))
    assert len(src) == 18
    for tag, seed in [(t, s) for t in MODES for s in SEEDS][i::n]:
        x, y = paths(tag, seed)
        if not x.exists():
            cfg, corr = configuration("hard_all")
            print("TRAIN", tag, seed, time.strftime("%T"), flush=True)
            train(
                src,
                x.parent,
                cfg=replace(cfg, **MODES[tag]),
                seed=seed,
                batch=6,
                plan=((16, 400), (80, 120)),
                beta=Beta(operator=0.0),
                correlation_weight=corr,
            )
        if not y.exists():
            couple(
                seed,
                local=x,
                root=y.parent,
                base=Path("dynamics/modes") / f"rolling-{seed}" / "weights.pt",
            )
        pair(tag, seed)
        print("READY", tag, seed, time.strftime("%T"), flush=True)
    print("END", flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    run(int(sys.argv[1]), int(sys.argv[2]))
