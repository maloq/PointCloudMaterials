"""Cross the choice of slow training origins with two paid local mechanisms."""

from dataclasses import replace
from pathlib import Path
import json
import sys
import torch
from fibwm import timing
from fibwm.train import train, restore, Beta
from fibwm.collective import restore_collective
from tools.rate.train import config, paths, FITS
from tools.kinetics.couple import fit as couple

ROOT = Path("dynamics")
SEEDS = FITS[:3]
NEW = ("both", "memory", "clock", "hard_both", "hard_memory")
VARIANTS = (
    "base",
    "rolling",
    "memory",
    "clock",
    "both",
    "roll_memory",
    "roll_clock",
    "all",
    "hard",
    "hard_memory",
    "hard_both",
    "hard_all",
)


def parts(tag):
    if tag not in VARIANTS:
        raise ValueError(tag)
    origin = tag in ("rolling", "roll_memory", "roll_clock", "all", "hard_all")
    local = {"rolling": "base", "all": "both", "hard_all": "hard_both"}.get(
        tag, tag.removeprefix("roll_")
    )
    return local, origin


def files(tag, seed):
    local, rolling = parts(tag)
    if local in ("base", "hard"):
        loc, slow = paths("base" if local == "base" else "flat16", seed)
        if not rolling:
            return loc, slow
    else:
        loc = ROOT / "local" / f"{local}-{seed}" / "weights.pt"
    return loc, ROOT / "coupled" / f"{tag}-{seed}" / "weights.pt"


def configuration(tag):
    local, _ = parts(tag)
    cfg, corr = config("flat16" if local.startswith("hard") else "base")
    return replace(
        cfg,
        adaptive_memory=local.endswith(("both", "memory")),
        local_clock=local.endswith(("both", "clock")),
    ), corr


def fit(tag, seed):
    loc, _ = files(tag, seed)
    cfg, corr = configuration(tag)
    if tag in NEW and not loc.is_file():
        source = sorted(Path("dense").glob("*/train/*/fields.npz"))
        assert len(source) == 18
        train(
            source,
            loc.parent,
            seed=seed,
            batch=6,
            plan=((16, 400), (80, 120)),
            cfg=cfg,
            beta=Beta(operator=0.0 if cfg.allocation == "flat" else 1.0e-4),
            correlation_weight=corr,
        )
    m, ck = restore(loc)
    assert (
        m.cfg == cfg and ck["seed"] == seed and ck["updates"] == 520 and ck["trained_steps"] == 80
    )
    for name in VARIANTS:
        local, rolling = parts(name)
        if tag != local or (not rolling and local in ("base", "hard")):
            continue
        _, out = files(name, seed)
        base = (
            ROOT / "modes" / f"rolling-{seed}" if rolling else Path("slow") / f"scalar-{seed}"
        ) / "weights.pt"
        couple(seed, local=loc, root=out.parent, base=base)
        _, sc = restore_collective(out, "cpu", loc)
        assert sc["seed"] == seed and bool(sc.get("rolling_minimum")) == rolling
        assert sorted(sc["response_parents"]) == sorted(a["seed"] for a in ck["sources"])
        (out.parent / "ready.json").write_text(
            json.dumps(dict(local=str(loc), tag=name, fit=seed, **timing(16, 80), rolling=rolling))
        )
        print("READY", name, seed, flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.34)
    fit(sys.argv[1], int(sys.argv[2]))
