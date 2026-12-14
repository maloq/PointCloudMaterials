"""Deployment checks on development melts. No meters, PTM labels or test temperatures."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from fibwm import timing
from fibwm.data import check_clock
from fibwm.joint import forecast
from fibwm.train import distance, energy
from tools.information.noise import spectrum
from tools.motion.validation import decode_series
from tools.paired_md.lj import MELT, START, STRIDE


def endpoint(path, source, check):
    unit = "tau" if source == "lj" else "ps"
    with np.load(Path("motion/dev320") / path.name) as z:
        if (
            z["parent"] != check["parent"]
            or z["pitch"] != check["pitch"]
            or check["blind"]
            or any(z[k] != v for k, v in timing(16, 320, unit=unit).items())
        ):
            raise ValueError(f"Unmatched development melt {path}")
        np.testing.assert_array_equal(z["ticks"][:97], check["ticks"])
        if source == "lj":
            np.testing.assert_array_equal(z["ticks"], MELT + (START + np.arange(337)) * STRIDE)
        else:
            check_clock(z["ticks"], check["md_step_ps"])
        np.testing.assert_array_equal(z["check80"], check["x"][-1])
        target = z["endpoint"]
        if len(z["ticks"]) != 337 or target.shape != (512, 2, 44) or not np.isfinite(target).all():
            raise ValueError(f"Invalid long MD endpoint {path}")
        return target


def q6_high(x):
    q = x[..., 1, 28:41].norm(dim=-1, keepdim=True)
    return spectrum(q)["space_high"].squeeze(-1)


@torch.inference_mode()
def physical_batch(model, slow, x, pitch, endpoint320):
    # Simulate the whole suffix using only the prefix. Retain the first 80 steps
    # and final state. The independently stored endpoint enters only the score.
    h = x[:, :16].repeat(2, 1, 1, 1, 1)
    state = model.initialize(h, pitch.repeat(2))[0]
    driving = forecast(slow, h, 320)[0] if slow is not None else None
    states = []
    for j, (state, _) in enumerate(model.rollout(state, 320, driving=driving)):
        if j < 80 or j == 319:
            states.append(state.z)
    y = decode_series(model, torch.stack(states, 1), state.geometry)
    a, b = y.chunk(2)
    truth = model.normalize(x[:, 16:])
    u, v = a[:, :80], b[:, :80]
    score = energy(u, v, truth)
    final = energy(a[:, -1], b[:, -1], model.normalize(endpoint320))
    error = ((u + v) * 0.5 - truth).square().mean((1, 2, 3, 4))
    variance = (u - v).square().mean((1, 2, 3, 4)) * 0.5
    pred = torch.stack([u, v], 1) * model.scale + model.center
    real = x[:, None, 16:]
    return torch.stack(
        [
            score[:, :16].mean((1, 2)),
            score.mean((1, 2)),
            final.mean(1),
            error.sqrt(),
            variance.sqrt(),
            q6_high(pred),
            q6_high(real),
            distance(0.5 * (a[:, -1] + b[:, -1]), model.normalize(endpoint320)).mean(1),
        ],
        1,
    )


@torch.inference_mode()
def deploy(monitor, model, slow, update, epoch, phase):
    torch.cuda.manual_seed(429111) if monitor.x.is_cuda else torch.manual_seed(429111)
    begin = len(monitor.ids) - len(monitor.last)
    rows = []
    for i in range(0, len(monitor.last), 20):
        sl = slice(begin + i, begin + i + 20)
        rows.append(
            physical_batch(model, slow, monitor.x[sl], monitor.pitch[sl], monitor.last[i : i + 20])
        )
    values = torch.cat(rows)
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite 320-step deployment check")
    keys = "score16 score80 score320 rmse80 spread80 space_high md_high error320".split()
    df = pd.DataFrame(values.cpu().numpy(), columns=keys)
    ids = monitor.ids[begin:]
    assert all(split == "dev" for split, _, _ in ids)
    df["parent"] = [p for _, p, _ in ids]
    df["material"] = [m for _, _, m in ids]
    path = monitor.path.parent / "deployment.csv"
    clock = timing(16, 320, unit="tau" if monitor.source == "lj" else "ps")
    df.assign(epoch=epoch, update=update, phase=phase, split="dev", **clock).to_csv(
        path, mode="a", index=False, header=not path.exists()
    )
    print("DEV320", epoch, phase, df.score320.mean(), flush=True)


def ranking(data):
    """Equal-weight mean ranks over materials and six prespecified diagnostics."""
    if set(data.split) != {"dev"} or data.duplicated(["epoch", "parent"]).any():
        raise ValueError("Expected unique development melts")
    parents = [set(d.parent) for _, d in data.groupby("epoch")]
    if not parents or any(s != parents[0] for s in parents):
        raise ValueError("Incomplete paired deployment checks")
    rows = []
    for (m, epoch), d in data.groupby(["material", "epoch"]):
        # For two conditional draws, expected MSE of the mean is 1.5 times
        # conditional variance. Estimate calibration across independent starts.
        ratio = (1.5 * (d.spread80**2).mean() + 1e-8) / ((d.rmse80**2).mean() + 1e-8)
        rows.append(
            dict(
                material=m,
                epoch=epoch,
                phase=d.phase.iloc[0],
                n=len(d),
                score16=d.score16.mean(),
                score80=d.score80.mean(),
                score320=d.score320.mean(),
                tail=d.rmse80.quantile(0.95),
                spectral=(d.space_high - d.md_high).abs().mean(),
                calibration=abs(np.log(ratio)),
            )
        )
    metrics = pd.DataFrame(rows)
    names = ["score16", "score80", "score320", "tail", "spectral", "calibration"]
    rank = metrics.groupby("material")[names].rank().mean(axis=1)
    metrics["rank_mean"] = rank.groupby(metrics.epoch).transform("mean")
    best = int(metrics.sort_values(["rank_mean", "epoch"]).iloc[0].epoch)
    metrics["selected"] = metrics.epoch.eq(best)
    return best, metrics
