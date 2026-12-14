"""Train slow spherical modes on unlabeled MD statistics, independently of the readout."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from fibwm import timing
from fibwm.data import check_clock, FORMAT
from fibwm.collective import Collective, train_collective


def bank(paths):
    sources, ys = [], []
    seen = set()
    for path in sorted(paths):
        with np.load(path) as a:
            h = int(a["history_fields"])
            f = int(a["forecast_steps"])
            clock = timing(h, f)
            ticks = a["md_steps"]
            check_clock(ticks, float(a["md_step_ps"]))
            if (
                ticks.shape != (1, h + f + 1)
                or str(a["split"]) != "train"
                or h != 16
                or any(a[k] != v for k, v in clock.items())
                or int(a["seed"]) in seen
            ):
                raise ValueError(f"Bad training parent {path}")
            seen.add(int(a["seed"]))
            sources.append(dict(seed=int(a["seed"]), source=str(a["source"]), **clock))
            v = np.concatenate([a["mean"], a["std"]], axis=-1)
            if v.shape != (h + f, 40) or not np.isfinite(v).all():
                raise ValueError(path)
            ys.append(torch.from_numpy(v))
    return sources, ys


def fit(root, tag, seed):
    dest = root / (tag + "-" + str(seed))
    if (dest / "weights.pt").exists():
        return
    paths = list(Path("continuous/train").glob("*/*/stats.npz"))
    if tag == "matched":
        names = {p.parent.name for p in Path("panel").glob("*/train/*/fields.npz")}
        paths = [p for p in paths if p.parent.name in names]
    sources, ys = bank(paths)
    assert len(ys) == (18 if tag == "matched" else 58)
    dest.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    y = pad_sequence(ys, batch_first=True).cuda()
    lengths = torch.tensor(list(map(len, ys)), device="cuda")
    cfg = dict(modes=2, context=8, width=32, scalar_control=tag in ("scalar", "rolling"))
    model = Collective(**cfg).cuda()
    beta = 1.0e-4
    resample = tag in ("scalar", "resample", "rolling")
    minimum = 80 if tag == "rolling" else 0
    logs = train_collective(
        y, lengths, 16, model, updates=1000, beta=beta, resample=resample, rolling_min_steps=minimum
    )
    torch.save(
        dict(
            format=FORMAT,
            **timing(16, max(map(len, ys)) - 16),
            sources=sources,
            config=cfg,
            seed=seed,
            logs=logs,
            beta=beta,
            resample=resample,
            rolling_minimum=timing(16, minimum) if minimum else None,
            model=model.state_dict(),
        ),
        dest / "weights.tmp",
    )
    (dest / "weights.tmp").replace(dest / "weights.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["matched", "expanded", "scalar", "resample", "rolling"])
    p.add_argument("seeds", type=int, nargs="+")
    args = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.29)
    for seed in args.seeds:
        fit(Path("dynamics/modes") if args.tag == "rolling" else Path("slow"), args.tag, seed)
