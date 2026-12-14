"""Local physics comparison with all KL charges logged and zero KL price."""

import os
import sys
import pandas as pd
import time
import json
from tools.motion.validation import Monitor
from dataclasses import replace
import torch
from fibwm import timing
from fibwm.joint import Coupling
from tools.motion.selection import ranking
from fibwm.train import Beta, train, restore
from fibwm.collective import restore_collective
from tools.motion.modes import inputs, slow, ROOT, SEEDS, SOURCES_LIST
from tools.kinetics.couple import fit as couple
from tools.dynamics.fit import configuration

EPOCHS = (16,) * 10 + (80,) * 2
BATCH = 12
UPDATES = {"metals": 26256, "lj": 10344}
ARMS = {
    "signed_loss": ("signed", True),
    "base": ("none", False),
    "loss": ("none", True),
    "signed": ("signed", False),
    "level_loss": ("control", True),
    "vector_loss": ("equivariant", True),
    "level": ("control", False),
}
# v3 runs in an isolated working directory with the same MD, slow pretraining and readers.
MIXED = os.environ.get("FIBWM_MIXED", "0") == "1"
# Reference architecture, balance, spatial score, feedback during fitting.
TRIALS = {
    "joint": ("signed_loss", True, 0.15, "joint"),
    "balance": ("signed_loss", True, 0.0, "post"),
    "space": ("signed_loss", True, 0.15, "post"),
    "mix": ("signed_loss", False, 0.0, "post"),
    "frozen": ("signed_loss", True, 0.15, "frozen"),
    "mix_base": ("base", False, 0.0, "post"),
}
JOBS = [
    (source, tag, seed)
    for seed in SEEDS
    for tag in (TRIALS if MIXED else ARMS)
    for source in SOURCES_LIST
]
EVAL_JOBS = JOBS + ([(s, t + "_dev", k) for s, t, k in JOBS] if MIXED else [])
PRICE = Beta(state=0.0, environment=0.0, operator=0.0)


def config(tag):
    base, corr = configuration("hard_all")
    if tag in TRIALS:
        tag = TRIALS[tag][0]
    mode, extra = ARMS[tag]
    return (
        replace(base, motion=mode, allocation="none", bits=None),
        corr,
        (0.15, 0.15, 0.10) if extra else (0.0, 0.0, 0.0),
    )


def folder(source, tag, seed):
    tag = tag.removesuffix("_dev")
    return ROOT / ("mixed" if tag in TRIALS else "twelve") / f"{source}-{tag}-{seed}"


def restore_run(path, source, tag, seed, device="cuda", epoch=12):
    unit = "tau" if source == "lj" else "ps"
    name = "weights.pt" if epoch == 12 else f"epoch-{epoch}.pt"
    local = path / "local" / name
    m, ck = restore(local, device, unit=unit)
    s, sc = restore_collective(path / "global" / name, device, local, unit=unit)
    cfg, corr, extra = config(tag)
    assert m.cfg == cfg and m.operator.allocation is None and not any(ck["beta"].values())
    assert ck["correlation_weight"] == corr and ck["change_weights"] == list(extra)
    assert (
        ck["epochs_completed"] == epoch
        and ck["batch"] == BATCH
        and ck["lr_schedule"] == "stage_cosine"
        and ck["updates"] == UPDATES[source] * epoch // 12
        and ck["trained_steps"] == 80
        and ck["history_fields"] == 16
    )
    assert (
        ck["seed"] == sc["seed"] == seed
        and sc["beta"] == 0
        and sc["epochs_completed"] == 12
        and sc["lr_schedule"] == "cosine"
    )
    if tag in TRIALS:
        _, balanced, weight, mode = TRIALS[tag]
        assert ck["mixed"] and ck["balanced"] == balanced and ck["shell_weight"] == weight
        assert sc["local_epoch"] == epoch and ck["coupling"] == sc["coupling"]
        assert sc["coupling"]["mode"] == mode and sc["phase"] == ck["phase"]
        assert sc["joint_updates"] == (
            max(0, epoch - 10) * (UPDATES[source] // 12) if mode == "joint" else 0
        )
    assert ck[f"step_{unit}"] == sc[f"step_{unit}"] == 0.1 and s.feedback is not None
    assert sorted(sc["response_parents"]) == sorted(a["seed"] for a in ck["sources"])
    assert all(torch.isfinite(t).all() for obj in (m, s) for t in obj.state_dict().values())
    return m, ck, s, sc


def get(source, tag, seed, device="cuda"):
    root = folder(source, tag, seed)
    info = json.loads((root / "ready.json").read_text())
    epoch = info["best_epoch"] if tag.endswith("_dev") else 12
    return restore_run(
        root / info["attempt"], source, tag.removesuffix("_dev"), seed, device, epoch
    )


def fit(source, tag, seed):
    dest = folder(source, tag, seed)
    ready = dest / "ready.json"
    if ready.is_file():
        get(source, tag, seed)
        return
    base = slow(source, seed)

    paths, loader = inputs(source)
    cfg, corr, extra = config(tag)
    work = dest / f"run-{time.time_ns()}"
    work.mkdir(parents=True)
    unit = "tau" if source == "lj" else "ps"
    options = {}
    if tag in TRIALS:
        _, balanced, weight, mode = TRIALS[tag]
        options = dict(
            mixed=True,
            balanced=balanced,
            shell_weight=weight,
            coupling=Coupling(base, mode, unit=unit, device="cuda"),
        )
    print("BEGIN", source, tag, seed, time.strftime("%T"), flush=True)
    train(
        paths,
        work / "local",
        loader=loader,
        seed=seed,
        epoch_steps=EPOCHS,
        batch=BATCH,
        cosine_lr=True,
        monitor=Monitor(work / "learning.csv", source),
        log_every=50,
        cfg=cfg,
        beta=PRICE,
        correlation_weight=corr,
        change_weights=extra,
        **options,
    )
    torch.cuda.empty_cache()
    best = 12
    if options:
        table = pd.read_csv(work / "deployment.csv")
        assert set(table.epoch) == set(range(1, 13))
        best, diagnostics = ranking(table)
        diagnostics.to_csv(work / "selection.csv", index=False)
        restore_run(work, source, tag, seed, epoch=best)
    else:
        while not base.exists():
            time.sleep(20)
        couple(
            seed,
            local=work / "local/weights.pt",
            root=work / "global",
            base=base,
            sources=paths,
            loader=loader,
        )
    restore_run(work, source, tag, seed)
    tmp = ready.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(
                source=source,
                arm=tag,
                seed=seed,
                attempt=work.name,
                updates=UPDATES[source],
                epochs=12,
                best_epoch=best,
                mixed=bool(options),
                batch=BATCH,
                lr_schedule="stage_cosine",
                limit=None,
                beta=0.0,
                **timing(16, 80, unit=unit),
            )
        )
    )
    tmp.replace(ready)
    print("READY", dest, time.strftime("%T"), flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.36 if MIXED else 0.29)
    fit(*JOBS[int(sys.argv[1])])
