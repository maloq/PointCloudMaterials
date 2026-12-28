"""On-device numerical and throughput tests using training starts only."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from . import HISTORY, HORIZON, STEP_PS, VERSION
from .coupled import CoupledAtom
from .data import load, records
from .engine import Engine
from .train import MODELS, restore
from .trajectory import TrajectoryAtom


def inputs(folder, batch, steps, device="cuda", material=None):
    rows = records(folder, "train", material)
    chosen = [next(r for r in rows if r["material"] == m) for m in sorted({r["material"] for r in rows})]
    chosen = (chosen + [r for r in rows if r not in chosen])[:batch]
    x = torch.tensor(
        np.stack([load(folder, r)[: HISTORY + 1 + steps] for r in chosen]), device=device
    )
    species = torch.tensor([r["material"] == "Ni" for r in chosen], device=device).float()
    return x, species


def bench(batch, block, folder, version, material=None, steps=None, lock_noise=False, checkpoint=None):
    torch.manual_seed(777)
    steps = 2 * block if steps is None else steps
    if not 0 < steps <= HORIZON or block <= 0 or steps % block:
        raise ValueError("Expected a positive whole number of blocks within the forecast horizon")
    x, species = inputs(folder, batch, steps, material=material)
    if checkpoint is None:
        model = MODELS[version]().cuda()
        if isinstance(model, TrajectoryAtom):
            model.calibrate(x)
    else:
        model, ck = restore(checkpoint, "cuda")
        if model.version != version or ck.get("material") not in (None, material):
            raise ValueError("Checkpoint version or material differs from benchmark")
        model.train()
        lock_noise = lock_noise or ck.get("fork_md", False)
    if isinstance(model, CoupledAtom):
        model.lock_noise = lock_noise
    # Long horizons can otherwise capture on the fourth segment of the eager baseline.
    engine = Engine(model, batch, x.size(2) - 1, block, graphs=False)
    noise = torch.randn(steps, 2 * batch, x.size(2), model.noise_width, device="cuda")
    print("history", HISTORY, HISTORY * STEP_PS, "ps, forecast", steps, steps * STEP_PS,
          "ps, lock_noise", lock_noise, flush=True)
    torch.cuda.reset_peak_memory_stats()

    def run():
        torch.manual_seed(12345)
        stats, z = engine(x, species, noise)
        assert torch.isfinite(stats).all() and stats[-1] == 0
        return stats.clone(), z.q.clone(), torch.cat([p.grad.flatten() for p in model.parameters()])

    base = run()
    for _ in range(2):
        run()
    print("eager", base[0].tolist(), "peak GB", torch.cuda.max_memory_allocated() / 1e9, flush=True)
    eager, capture = [], []
    for mode in [False, True]:
        for op in engine.blocks.values():
            op.graphs = mode
        for i in range(11):
            t = time.perf_counter()
            result = run()
            torch.cuda.synchronize()
            if i >= 3:
                (capture if mode else eager).append(1000 * (time.perf_counter() - t))
    for label, u, v in zip(["scores", "q", "gradient"], base, result):
        diff = (u - v).norm() / u.norm().clamp_min(1.0e-8)
        print(label, "relative", diff.item(), "abs max", (u - v).abs().max().item())
        assert diff < (0.03 if label == "gradient" else 0.003)
    print(
        "batch",
        batch,
        "block",
        block,
        "eager ms",
        np.median(eager),
        "capture ms",
        np.median(capture),
        "speedup",
        np.median(eager) / np.median(capture),
        "peak GB",
        torch.cuda.max_memory_allocated() / 1e9,
    )
    # Replay with different MD inputs and noise against a fresh eager run.
    x = x.flip(0)
    species = species.flip(0)
    noise.normal_()
    changed = run()
    assert not torch.equal(changed[1], result[1])
    for op in engine.blocks.values():
        op.graphs = False
    check = run()
    for u, v in zip(check, changed):
        assert (u - v).norm() / u.norm() < 0.03
    print("PASS changed inputs", engine.summary(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path, default=Path("r20"))
    cli.add_argument("--batch", type=int, default=2)
    cli.add_argument("--block", type=int, default=16)
    cli.add_argument("--steps", type=int, help="Forecast frames (defaults to two blocks)")
    cli.add_argument("--lock-noise", action="store_true", help="Benchmark detached RK2 replay")
    cli.add_argument("--checkpoint", type=Path, help="Load trained weights and scales read-only")
    cli.add_argument("--version", choices=tuple(MODELS), default=VERSION)
    cli.add_argument("--material", choices=("Al", "Ni"))
    args = cli.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(**vars(args))
