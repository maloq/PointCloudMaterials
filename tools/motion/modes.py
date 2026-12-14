"""Train shared slow models for the unconstrained physics comparison."""

from pathlib import Path
import sys
import csv
import numpy as np
from tools.motion.validation import dev_paths, material
import torch
from torch.nn.utils.rnn import pad_sequence
from fibwm import timing
from fibwm.collective import Collective, measure, train_collective
from fibwm.data import FORMAT, load
from tools.kinetics.modes import bank
from tools.information.native import SOURCES, load_lj

SEEDS = (42,)
ROOT = Path("motion")
SOURCES_LIST = ("metals", "lj")


def inputs(source):
    if source not in SOURCES_LIST:
        raise ValueError(source)
    if source == "lj":
        files, loader = sorted(SOURCES.glob("*.npz")), load_lj
    else:
        files, loader = sorted(Path("dense").glob("*/train/*/fields.npz")), load
    assert len(files) == 18
    return files, loader


def slow(source, seed):
    return ROOT / "modes" / f"{source}-{seed}.pt"


def validation(source, y, sources):
    labels = [("train", int(a["seed"]), material(a["source"])) for a in sources]
    windows = [y[:, :96]]
    for p, parent, mat, _ in dev_paths(source):
        with np.load(p) as a:
            windows.append(measure(torch.as_tensor(a["x"], device=y.device))[None])
        labels.append(("dev", parent, mat))
    assert len({r[1] for r in labels}) == len(labels)
    return torch.cat(windows), labels


@torch.inference_mode()
def check(path, x, labels, model, update, epoch, j, n):
    torch.cuda.manual_seed(1871)
    draws = 16
    state = model.initialize(x[:, :16].repeat_interleave(draws, 0))[0]
    forecast = model.advance(state, 80)[0].unflatten(0, (len(x), draws))

    def norm(a):
        return ((a / model.delta).square().mean(-1) + 1.0e-6).sqrt()

    e = norm(forecast - x[:, None, 16:]).mean(1) - 0.5 * norm(
        forecast[:, ::2] - forecast[:, 1::2]
    ).mean(1)
    values = torch.stack((e[:, :16].mean(1), e.mean(1)), 1)
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite collective validation")
    with path.open("a", newline="") as stream:
        out = csv.writer(stream)
        if not stream.tell():
            out.writerow(
                "epoch update step_in_epoch steps_in_epoch split parent material score16 score80".split()
            )
        for key, row in zip(labels, values.tolist()):
            out.writerow([epoch, update, j, n, *key, *row])


def fit(source, seeds=SEEDS):
    unit = "tau" if source == "lj" else "ps"
    if source == "lj":
        sources, ys = [], []
        paths, loader = inputs(source)
        for p in paths:
            x, a, _ = loader(p, training=True)
            sources.append(a)
            ys.append(measure(torch.as_tensor(x[0], device="cuda")))
    else:
        sources, ys = bank(Path("continuous/train").glob("*/*/stats.npz"))
        assert len(ys) == 58
    lengths = torch.tensor(list(map(len, ys)), device="cuda")
    y = pad_sequence(ys, batch_first=True).cuda()
    clock = timing(16, max(map(len, ys)) - 16, unit=unit)
    x, labels = validation(source, y, sources)
    for seed in seeds:
        path = slow(source, seed)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        cfg = dict(modes=2, context=8, width=32, scalar_control=True)
        model = Collective(**cfg).cuda()

        def monitor(*args):
            check(path.with_suffix(".csv"), x, labels, *args)

        logs = train_collective(
            y,
            lengths,
            16,
            model,
            epochs=12,
            batch=2 * len(ys),
            cosine_lr=True,
            beta=0.0,
            resample=True,
            rolling_min_steps=80,
            unit=unit,
            monitor=monitor,
        )
        assert logs[-1]["update"] == (3132 if source == "lj" else 8544)
        assert all(torch.isfinite(t).all() for t in model.state_dict().values())
        torch.save(
            dict(
                format=FORMAT + (".tau" if unit == "tau" else ""),
                time_unit=unit,
                **clock,
                sources=sources,
                config=cfg,
                seed=seed,
                logs=logs,
                beta=0.0,
                resample=True,
                epochs_completed=12,
                batch=2 * len(ys),
                lr=0.004,
                lr_schedule="cosine",
                rolling_minimum=timing(16, 80, unit=unit),
                model=model.state_dict(),
            ),
            path.with_suffix(".tmp"),
        )
        path.with_suffix(".tmp").replace(path)
        print("READY", source, seed, flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.24)
    fit(sys.argv[1])
    print("END", flush=True)
