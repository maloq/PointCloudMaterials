"""Controlled dense-window trials on exactly the same 18 training parents."""

from pathlib import Path
import sys
import torch
from fibwm.train import Beta, Config, train
from tools.kinetics.simulate import run as score


def fit(tag):
    name, _, seed = tag.partition("-")
    if name not in ("dense", "moments", "context", "mobile"):
        raise ValueError(tag)
    dest = Path("kinetics") / tag
    paths = sorted(Path("dense").glob("*/train/*/fields.npz"))
    assert len(paths) == 18
    if not (dest / "finished").exists():
        train(
            paths,
            dest,
            seed=int(seed or 42),
            batch=6,
            plan=((16, 400), (80, 120)),
            cfg=Config(reference="persistence", memory=name != "mobile"),
            beta=Beta(environment=0.00001 if name in ("context", "mobile") else 0.001),
            distribution_weight=0 if name == "dense" else 0.45,
        )
        (dest / "finished").touch()
    for g in ("train", "pilot"):
        score(dest, g, 8, 2681)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    for tag in sys.argv[1:]:
        fit(tag)
