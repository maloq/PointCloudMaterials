"""Fit one source meter per training split. Evaluate the named controls on common parents."""

from pathlib import Path
import sys
import torch
from ttt.evaluate import evaluate
from ttt.meter import fit


def run(tag):
    root = Path("study") / tag
    if not (root / "finished").exists():
        raise ValueError("Incomplete checkpoint")
    variant = tag.partition("-")[0]
    group = variant if variant in ("Ni", "Al") else "*"
    path = Path("study") / ("meter-" + (group if group != "*" else "joint") + ".pt")
    if not path.exists():
        fit(list(Path("panel").glob(f"{group}/train/*/fields.npz")), path, device="cuda")
    if (root / "test/metrics.csv").exists():
        return
    evaluate(
        root / "weights.pt",
        path,
        list(Path("panel").glob("*/test/*/fields.npz")),
        root / "test",
        device="cuda",
    )


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    for tag in sys.argv[1:]:
        run(tag)
