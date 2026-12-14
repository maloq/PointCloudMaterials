"""Paired source-only interventions. Never inspect a test file in training."""

from pathlib import Path
import sys
import torch
from fibwm.train import Beta, Config, train


def run(tag):
    out = Path("study") / tag
    if (out / "finished").exists():
        return
    variant, _, sid = tag.partition("-")
    material = variant if variant in ("Ni", "Al") else "*"
    sources = sorted(Path("panel").glob(f"{material}/train/*/fields.npz"))
    assert len(sources) == (18 if material == "*" else 9)
    factor = {"zero": 0.0, "high": 5.0}.get(variant, 1.0)
    beta = Beta(
        0.0001 * factor, (0.00001 if variant == "softenv" else 0.001) * factor, 0.0001 * factor
    )
    print(tag, "sources", len(sources), flush=True)
    reference = "persistence" if variant == "conditional" else "independent"
    train(
        sources,
        out,
        cfg=Config(memory=variant != "fast", reference=reference),
        beta=beta,
        seed=int(sid or 42),
        plan=((16, 400), (80, 120)),
        batch=6,
    )
    (out / "finished").touch()


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    for name in sys.argv[1:]:
        if name.partition("-")[0] not in (
            "joint",
            "zero",
            "high",
            "fast",
            "softenv",
            "conditional",
            "Ni",
            "Al",
        ):
            raise ValueError(name)
        run(name)
