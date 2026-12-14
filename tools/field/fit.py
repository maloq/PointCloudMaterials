"""Paired schedules for a single stochastic recurrent field, with no external driver."""

from dataclasses import asdict
from pathlib import Path
import json
import sys
import time

import torch
import pandas as pd

from fibwm.model import Config
from fibwm.train import Beta, train, restore
from tools.motion.fit import EPOCHS, UPDATES, BATCH
from tools.motion.modes import inputs
from tools.motion.selection import ranking
from tools.motion.validation import Monitor
from tools.rate.train import FITS

ROOT = Path("field")
SOURCES = ("lj", "metals")
PAIR = ("unified", "trace")
FULL = PAIR + ("ib16", "ib64")
SHORT = ((16, 400), (80, 120))


def jobs(schedule, *, full_seeds=(42,)):
    if schedule == "short":
        return [(s, a, k) for k in FITS for s in SOURCES for a in PAIR]
    if schedule == "full":
        return [(s, a, k) for k in full_seeds for a in FULL for s in SOURCES]
    raise ValueError(schedule)


def configuration(arm):
    if arm not in FULL:
        raise ValueError(arm)
    unified = arm != "trace"
    bits = int(arm[2:]) if arm.startswith("ib") else None
    cfg = Config(
        unified=unified,
        memory=not unified,
        spatial_decode=not unified,
        reference="persistence",
        allocation="channel" if bits else "none",
        bits=bits,
    )
    return cfg, Beta(operator=0) if bits else Beta(0, 0, 0)


def folder(schedule, source, arm, seed):
    if (source, arm, seed) not in jobs(schedule, full_seeds=(seed,)):
        raise ValueError("Unexpected job")
    return ROOT / schedule / f"{source}-{arm}-{seed}"


def load_fit(path, schedule, source, arm, seed, device="cuda"):
    cfg, beta = configuration(arm)
    model, ck = restore(path / "weights.pt", device, unit="tau" if source == "lj" else "ps")
    assert model.cfg == cfg and ck["seed"] == seed and ck["beta"] == asdict(beta)
    assert ck["coupling"] is None and ck["trace_weight"] == ck["tempo_weight"] == 0
    assert ck["history_fields"] == 16 and ck["trained_steps"] == 80
    assert ck["mixed"] == (schedule == "full") and ck["correlation_weight"] == 0.3
    assert ck["updates"] == (UPDATES[source] if schedule == "full" else 520)
    assert ck["epochs_completed"] == (12 if schedule == "full" else None)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    assert len(ck["sources"]) == 18 and sum(model.cfg.layout) == 88
    return model, ck


class Validation(Monitor):
    def record(self, model, update, epoch, j, n, steps):
        super().record(model, update, epoch, j, n, steps)
        if self.long_check and j == n:
            self.deployment(model, None, update, epoch, "local")


def fit(schedule, source, arm, seed):
    path = folder(schedule, source, arm, seed)
    ready = path / "ready.json"
    if ready.is_file():
        load_fit(path / json.loads(ready.read_text())["attempt"], schedule, source, arm, seed)
        return
    work = path / f"run-{time.time_ns()}"
    work.mkdir(parents=True)
    full = schedule == "full"
    cfg, beta = configuration(arm)
    paths, loader = inputs(source)
    print(
        "FIT",
        schedule,
        source,
        arm,
        seed,
        torch.cuda.get_device_name(),
        torch.__version__,
        flush=True,
    )
    model = train(
        paths,
        work / "local",
        cfg=cfg,
        beta=beta,
        seed=seed,
        loader=loader,
        plan=SHORT,
        epoch_steps=EPOCHS if full else (),
        batch=BATCH if full else 6,
        mixed=full,
        cosine_lr=full,
        correlation_weight=0.3,
        log_every=50,
        monitor=Validation(work / "learning.csv", source, long_check=full),
    )
    params = sum(p.numel() for p in model.parameters())
    del model
    torch.cuda.empty_cache()
    _, ck = load_fit(work / "local", schedule, source, arm, seed)
    best = None
    if full:
        table = pd.read_csv(work / "deployment.csv")
        assert set(table.epoch) == set(range(1, 13))
        best, diag = ranking(table)
        diag.to_csv(work / "selection.csv", index=False)
    info = dict(
        schedule=schedule,
        source=source,
        arm=arm,
        seed=seed,
        attempt=str(work.relative_to(path) / "local"),
        parameters=params,
        best_dev_epoch=best,
        updates=ck["updates"],
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    tmp = path / "ready.tmp"
    tmp.write_text(json.dumps(info, indent=2))
    tmp.replace(ready)
    print("SAVED", info, flush=True)


if __name__ == "__main__":
    schedule, index = sys.argv[1:]
    fit(schedule, *jobs(schedule)[int(index)])
