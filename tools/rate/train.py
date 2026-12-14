"""Source-only controls, ablations and confirmation runs. One writer per (tag,seed)."""

import argparse
import json
from pathlib import Path
import time
import torch
from fibwm.train import Config, Beta, train, restore
from fibwm.budget import HARD
from fibwm.collective import restore_collective
from tools.kinetics import couple, modes

ROOT = Path("rate")
FITS = (42, 137, 777, 2026, 17, 89, 317, 509, 1093, 4099)
CONTROL = ("base", "corr", "decoder", "both")
PILOT = (
    "time16",
    "flat16",
    "corr",
    "decoder",
    "both",
    "dual16",
    "channel16",
    "space16",
    "fast16",
    "memory16",
    "thermal16",
)
SWEEP = tuple(k + str(b) for b in (8, 32, 4, 64) for k in ("time", "flat", "dual"))
CONFIRM = ("base", "flat16", "time16", "thermal16")


def matrix():
    yield from (("base", s) for s in FITS[:3])
    yield from ((tag, s) for tag in PILOT for s in FITS[:3])
    yield from ((tag, s) for tag in SWEEP for s in FITS[:3])
    yield from ((tag, s) for s in FITS[3:] for tag in CONFIRM)


def config(tag):
    name = tag.rstrip("0123456789")
    bits = int(tag[len(name) :] or 16)
    if tag not in (*CONTROL, *PILOT, *SWEEP):
        raise ValueError(tag)
    mode = (
        "none"
        if tag in CONTROL
        else ("flat" if name in ("fast", "memory") else "time" if name == "thermal" else name)
    )
    cfg = Config(
        reference="persistence",
        allocation=mode,
        bits=bits,
        thermal=0.2 if name == "thermal" else 0.0,
        spatial_decode=tag not in ("base", "corr"),
        emphasis=name if name in ("fast", "memory") else "none",
    )
    corr = 0.0 if tag in ("base", "decoder") else 0.3
    return cfg, corr


def folder(tag, seed):
    return ROOT / "fits" / f"{tag}-{seed}"


def paths(tag, seed):
    if tag == "base" and seed in FITS[:3]:
        loc = Path("kinetics") / ("dense" if seed == 42 else f"dense-{seed}")
        slow = Path("slow") / f"coupled-{seed}"
    else:
        loc = folder(tag, seed) / "local"
        slow = loc.parent / "coupled"
    return loc / "weights.pt", slow / "weights.pt"


def fit(tag, seed):
    root = folder(tag, seed)
    root.mkdir(exist_ok=True, parents=True)
    loc, slow = paths(tag, seed)
    cfg, corr = config(tag)
    if not loc.exists():
        src = sorted(Path("dense").glob("*/train/*/fields.npz"))
        assert len(src) == 18
        dest = loc.parent
        if dest.exists():
            dest.rename(root / f"incomplete-{time.time_ns()}")
        train(
            src,
            dest,
            seed=seed,
            batch=6,
            plan=((16, 400), (80, 120)),
            cfg=cfg,
            beta=Beta(operator=0.0 if cfg.allocation in HARD else 1.0e-4),
            correlation_weight=corr,
        )
    m, ck = restore(loc)
    if (
        m.cfg != cfg
        or ck.get("correlation_weight", 0) != corr
        or ck["seed"] != seed
        or ck["updates"] != 520
        or ck["trained_steps"] != 80
    ):
        raise ValueError(f"Unexpected or partial checkpoint {loc}")
    if not slow.exists():
        home = Path("slow") if seed in FITS[:3] else ROOT / "modes"
        modes.fit(home, "scalar", seed)
        couple.fit(seed, local=loc, root=slow.parent, base=home / f"scalar-{seed}" / "weights.pt")
    _, sc = restore_collective(slow, "cpu", loc)
    assert sc["seed"] == seed and sorted(s["seed"] for s in ck["sources"]) == sorted(
        sc["response_parents"]
    )
    result = dict(
        tag=tag,
        seed=seed,
        step_ps=ck["step_ps"],
        history_fields=ck["history_fields"],
        history_ps=ck["history_ps"],
        forecast_steps=ck["trained_steps"],
        forecast_ps=ck["trained_ps"],
        config=ck["config"],
        corr=corr,
        path=str(loc),
        coupled=str(slow),
    )
    temp = root / "ready.tmp"
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(root / "ready.json")
    print("READY", tag, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("seed", type=int)
    args = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.31)
    fit(args.tag, args.seed)
