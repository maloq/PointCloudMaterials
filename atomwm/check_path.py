"""Short CPU/GPU verification using matched Al and Ni training starts."""

import torch
from pathlib import Path
import sys
from .bench import inputs
from .train import MODELS
from .engine import Engine
from .simulate import Simulator
from . import HISTORY
from .data import records, load


def probe(device):
    x, sp = inputs(Path("r20"), 2, 16, device)
    for version in ("1.1", "1.2"):
        torch.manual_seed(777)
        m = MODELS[version]().to(device)
        m.calibrate(x)
        update = Engine(m, 2, x.size(2) - 1, 16, graphs=False)
        opt = torch.optim.AdamW(m.parameters(), lr=0.001)
        for i in range(2):
            stats, z = update(x, sp)
            grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            print(version, "step", i + 1, stats.tolist(), float(grad), flush=True)
            assert stats[-1] == 0 and torch.isfinite(stats).all()
            opt.step()
        gen = Simulator(m, graphs=False)
        pred = gen(x[:, : HISTORY + 1], sp, 16, 777)
        swapped = gen(x[:, : HISTORY + 1], 1 - sp, 16, 777)
        for u, v in zip(pred, swapped):
            torch.testing.assert_close(u, v)
        print(version, "PASS label independence", flush=True)


def memory_probe(device, material):
    """Two block replays on one train melt. Compare one free rollout at fixed noise."""
    folder = Path("r20")
    row = records(folder, "train", material)[0]
    torch.manual_seed(777)
    m = MODELS["1.3"]().to(device)
    full = torch.tensor(load(folder, row), device=device)[None]
    m.calibrate(full)
    print(material, row["parent"], m.time_units[:, [0, 3, 6]].tolist(), flush=True)
    n = row["n"]
    update = Engine(m, 1, n, 16, graphs=False, amp=False)
    window = full[:, : HISTORY + 1 + 32]
    noise = torch.randn((32, 2, n + 1, 6), device=device)
    stats, z = update(window, torch.zeros(1, device=device), noise)
    grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    print(material, "memory replay", stats.tolist(), float(grad), flush=True)
    assert torch.isfinite(stats).all() and stats[-1] == 0 and stats[3] > 0
    with torch.no_grad():
        from .loss import start

        s = start(m, window[:, : HISTORY + 1], torch.ones(1, device=device))
        for state, bad in m.rollout(s, 32, noise):
            assert not bad
        for a, b in zip(z[:-1], state[:-1], strict=True):
            torch.testing.assert_close(a, b)
    print("PASS", material, "free simulation, 32 steps / 3.2 ps", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        memory_probe(sys.argv[1], sys.argv[2])
    else:
        probe(sys.argv[1] if len(sys.argv) > 1 else "cpu")
