"""Train the same local operator and slow modes on a separate LJ source partition."""

from pathlib import Path
from dataclasses import replace
import time
import sys
import numpy as np
import torch
from fibwm import timing
from fibwm.collective import train_collective, Collective, measure, restore_collective
from fibwm.train import train, restore, Beta
from fibwm.data import FORMAT
from fibwm.fields import PITCH
from ttt.meter import fit as fit_meter, restore_meter, CATEGORIES
from tools.dynamics.fit import configuration, SEEDS
from tools.information.fit import ROOT, MODES
from tools.kinetics.couple import fit as couple
from tools.paired_md.lj import MELT, STRIDE, START, END
from tools.paired_md.lj_data import FORMAT as LJ_FORMAT

LJ = ROOT / "lj"
LABELS = Path("fate/lj_meter")
NATIVE = ("native", "native_fresh", "native_ou", "native_uniform", "native_white")
SOURCES = Path("fate/lj_sources")


def clock(n):
    return timing(16, n, unit="tau")


def load_lj(path, *, training):
    with np.load(path) as a:
        if not training or a["format"] != LJ_FORMAT or a["split"] != "train":
            raise ValueError("This reader accepts only LJ training melts")
        ticks = a["md_step"]
        np.testing.assert_array_equal(ticks, MELT + np.arange(START, END + 1) * STRIDE)
        for k, v in clock(600).items():
            assert a[k] == v
        x = a["fields"]
        assert x.shape == (616, 512, 2, 44) and a["side"] == 8 and np.isfinite(x).all()
        meta = dict(
            seed=int(a["seed"]),
            side=8,
            pitch_r0=float(a["pitch_r0"]),
            target_pitch=PITCH,
            n_atoms=2048,
            source=path.stem,
            split="train",
            **clock(600),
        )
        return x[None], meta, ticks[None]


def panel(p, training):
    x, meta, t = load_lj(p, training=training)
    with np.load(LABELS / p.name) as z:
        assert z["seed"] == meta["seed"] and tuple(z["categories"]) == CATEGORIES
        np.testing.assert_array_equal(z["ticks"], t[0])
        y = z["mass"]
        assert y.shape == (616, 512, 4) and (y >= 0).all() and np.isfinite(y).all()
    return x, y[None], meta, "LJ"


def meters(ck):
    return [restore_meter(LJ / f"meter-{k}.pt", ck["sources"], "cuda") for k in (0, 1)]


def local_paths(tag, seed):
    root = LJ / f"{tag}-{seed}"
    return root / "local" / "weights.pt", root / "global" / "weights.pt"


def get(tag, seed):
    loc, s = local_paths(tag, seed)
    m, ck = restore(loc, "cuda", unit="tau")
    slow, sc = restore_collective(s, "cuda", loc, unit="tau")
    assert ck["seed"] == sc["seed"] == seed and ck["updates"] == 520 and ck["trained_steps"] == 80
    return m, ck, slow, sc


def slow_model(files, seed):
    dest = LJ / f"rolling-{seed}.pt"
    if dest.exists():
        return dest
    torch.manual_seed(seed)
    sources, ys = [], []
    for p in files:
        x, a, _ = load_lj(p, training=True)
        sources.append(a)
        ys.append(measure(torch.as_tensor(x[0], device="cuda")))
    y = torch.stack(ys)
    cfg = dict(modes=2, context=8, width=32, scalar_control=True)
    model = Collective(**cfg).cuda()
    logs = train_collective(
        y,
        torch.full((len(y),), 616, device=y.device),
        16,
        model,
        updates=1000,
        resample=True,
        rolling_min_steps=80,
        unit="tau",
    )
    torch.save(
        dict(
            format=FORMAT + ".tau",
            time_unit="tau",
            **clock(600),
            sources=sources,
            config=cfg,
            seed=seed,
            logs=logs,
            resample=True,
            rolling_minimum=clock(80),
            model=model.state_dict(),
        ),
        dest.with_suffix(".tmp"),
    )
    dest.with_suffix(".tmp").replace(dest)
    return dest


def run(index, total):
    files = sorted(SOURCES.glob("*.npz"))
    assert len(files) == 18
    LJ.mkdir(parents=True, exist_ok=True)
    if index < 0:
        k = -index - 1
        dest = LJ / f"meter-{k}.pt"
        if not dest.exists():
            fit_meter(files, dest.with_suffix(".tmp"), device="cuda", spatial=bool(k), panel=panel)
            dest.with_suffix(".tmp").replace(dest)
        print("METER", k, flush=True)
        return
    for seed in SEEDS[index::total]:
        slow_model(files, seed)
    for tag in NATIVE:
        for seed in SEEDS[index::total]:
            loc, glob = local_paths(tag, seed)
            if not loc.exists():
                print("START", tag, seed, time.strftime("%T"), flush=True)
                cfg, corr = configuration("hard_all")
                cfg = replace(cfg, **MODES.get(tag.removeprefix("native_"), {}))
                train(
                    files,
                    loc.parent,
                    cfg=cfg,
                    beta=Beta(operator=0.0),
                    plan=((16, 400), (80, 120)),
                    seed=seed,
                    batch=6,
                    correlation_weight=corr,
                    loader=load_lj,
                )
            couple(
                seed,
                local=loc,
                root=glob.parent,
                base=slow_model(files, seed),
                sources=files,
                loader=load_lj,
            )
            get(tag, seed)
            print("READY", tag, seed, time.strftime("%T"), flush=True)
    print("END", flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.26)
    run(int(sys.argv[1]), int(sys.argv[2]))
