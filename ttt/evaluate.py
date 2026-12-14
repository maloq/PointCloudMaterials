"""Evaluate the free simulation and its independent phase readout on held-out melts."""

import csv
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import cosine_similarity as cosine
from fibwm import timing, STEP_PS
from fibwm.train import restore, distance
from fibwm.simulate import simulate, validate_test
from fibwm.collective import restore_collective
from .meter import panel_file, restore_meter

THRESHOLDS = (0.01, 0.05, 0.10, 0.20, 0.50)


def crossings(fractions, level, hold=5):
    """First qualifying run, dated to onset. NaN means not confirmed in this window."""
    a = np.asarray(fractions)
    if a.ndim < 1 or hold < 1 or not 0 < level <= 1 or not np.isfinite(a).all():
        raise ValueError("Invalid trace")
    if a.shape[-1] < hold:
        return np.full(a.shape[:-1], np.nan)
    active = np.lib.stride_tricks.sliding_window_view(a >= level, hold, axis=-1).all(-1)
    return np.where(active.any(-1), (active.argmax(-1) + 1) * STEP_PS, np.nan)


def table(file, rows):
    with Path(file).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def angular(y):
    return y[..., 1, 28:41]


@torch.inference_mode()
def evaluate(weights, meter_path, paths, out, *, device, draws=8, seed=178, collective_path=None):
    if draws < 2 or draws % 2:
        raise ValueError("Need an even ensemble for paired energy scores")
    model, ck = restore(weights, device)
    slow = None
    if collective_path:
        slow, sc = restore_collective(collective_path, device, weights)
        if sc["history_fields"] != ck["history_fields"]:
            raise ValueError("Mismatched collective history")
    meter = restore_meter(meter_path, ck["sources"], device)
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=False)
    metrics, events, seen = [], [], set()
    for path in sorted(map(Path, paths)):
        x, mass, a, mat = panel_file(path, False)
        validate_test(a, ck)
        if slow is not None and a["seed"] in {s["seed"] for s in sc["sources"]}:
            raise ValueError("Collective training overlap")
        if a["seed"] in seen or len(x) != 1 or not a["forecast_steps"]:
            raise ValueError("Expected one forecast per unique parent")
        seen.add(a["seed"])
        torch.manual_seed(seed + int(a["seed"]))
        h = a["history_fields"]
        n = a["n_atoms"]
        p = a["side"] ** 3
        horizon = a["forecast_steps"]
        base = dict(
            material=mat,
            parent=a["seed"],
            source=a["source"],
            n_atoms=n,
            side=a["side"],
            pitch_r0=a["pitch_r0"],
            draws=draws,
            draw_seed=seed + int(a["seed"]),
        )
        prefix = torch.as_tensor(x[:, :h], device=device).float()
        origin = prefix[0, -1]
        pitch = torch.tensor([a["pitch_r0"]], device=device)
        actual = torch.as_tensor(mass[0, h:], device=device)
        truth = actual.sum(1) / n
        estimates, raw_meter, scores, rates = [], [], [], []
        offset = 0
        # The transition receives no labels, metadata, or unobserved frames.
        extra = {}
        for samples, initial, env, rate in simulate(
            model,
            prefix,
            pitch,
            horizon,
            draws=draws,
            collective=slow,
            collective_rates=extra,
            collective_seed=(seed + int(a["seed"])) ^ 0x5854,
        ):
            pred = samples[0]
            block = pred.shape[1]
            y = torch.as_tensor(x[0, h + offset : h + offset + block], device=device).float()
            target = actual[offset : offset + block]
            phase = meter(pred, n)
            estimates.append(phase.sum(-2) / n)
            raw_meter.append(meter(y, n).sum(-2) / n)
            rates.append(rate[0])
            z = model.normalize(pred)
            yy = model.normalize(y)
            copy = distance(model.normalize(origin), yy).mean(-1)
            energy = (distance(z, yy).mean(0) - 0.5 * distance(z[::2], z[1::2]).mean(0)).mean(-1)
            q, q0, qmd = angular(pred), angular(origin), angular(y)
            score = dict(
                energy=energy,
                copy=copy,
                md_corr=cosine(q0, qmd, dim=-1).mean(-1),
                sim_corr=cosine(q0, q, dim=-1).mean((0, 2)),
                to_md=cosine(q.mean(0), qmd, dim=-1).mean(-1),
                amp=q.norm(dim=-1).mean((0, 2)),
                md_amp=qmd.norm(dim=-1).mean(-1),
                location_mae=(phase.mean(0)[..., 1] - target[..., 1]).abs().sum(1) / n,
            )
            scores.append(torch.stack(list(score.values()), -1))
            offset += block
        values = torch.cat(scores)
        op = torch.cat(rates, 1)
        forecast = torch.cat(estimates, 1)
        replay = torch.cat(raw_meter)
        if not all(torch.isfinite(v).all() for v in (values, op, initial, env, forecast, replay)):
            raise FloatingPointError(path)
        # Exact rate accounting across time. Geometry and fitted parameters are shared.
        r0 = initial.mean((0, 1))
        rc = env.mean()
        op_mean = op.mean(0).cumsum(0)
        picks = sorted({k for k in (1, 4, 8, 16, 32, 80, 160, horizon) if k <= horizon})
        for steps in picks:
            k = steps - 1
            r = op_mean[k] / steps
            metrics.append(
                dict(
                    **base,
                    **timing(h, steps),
                    state_bpc=float(r0.sum()),
                    env_bits=float(rc),
                    op_bpc_step=float(r.sum()),
                    state_memory_bpc=float(r0[-1]),
                    op_memory_bpc_step=float(r[-1]),
                    **{k: float(v.mean()) for k, v in extra.items()},
                    total_bits=float(
                        p * (r0.sum() + op_mean[k].sum())
                        + rc
                        + sum(v.mean() for v in extra.values())
                    ),
                    **dict(zip(score, values[k].tolist())),
                    mean_energy=float(values[:steps, 0].mean()),
                    mean_copy=float(values[:steps, 1].mean()),
                    md_fraction=float(truth[k, 1]),
                    replay_fraction=float(replay[k, 1]),
                    generated_fraction=float(forecast[:, k, 1].mean()),
                )
            )
        traces = torch.cat((truth[None], replay[None], forecast)).cpu().numpy()
        for level in THRESHOLDS:
            times = crossings(traces[..., 1], level)
            for tag, group in [
                ("md", times[:1]),
                ("meter_md", times[1:2]),
                ("simulation", times[2:]),
            ]:
                events.append(
                    dict(
                        **base,
                        **timing(h, horizon),
                        mode=tag,
                        level=level,
                        hold=5,
                        span_ps=0.4,
                        paths=len(group),
                        observed=np.isfinite(group).sum(),
                        censored=np.isnan(group).sum(),
                        censor_ps=max(0, horizon - 4) * STEP_PS,
                        median_ps=np.sort(group)[(len(group) - 1) // 2]
                        if 2 * np.isfinite(group).sum() >= len(group)
                        else None,
                    )
                )
        np.savez_compressed(
            dest / f"{a['seed']}.npz",
            **{k: v[0].cpu().numpy() for k, v in extra.items()},
            collective=str(collective_path or ""),
            **base,
            **timing(h, horizon),
            time_ps=np.arange(1, horizon + 1) * STEP_PS,
            md=traces[0],
            meter_md=traces[1],
            generated=traces[2:],
            state_bpc=initial[0].cpu().numpy(),
            env_bits=env[0].cpu().numpy(),
            op_bpc_step=op.cpu().numpy(),
            scores=values.cpu().numpy(),
            columns=list(score),
        )
    if not metrics:
        raise ValueError("No held-out trajectories")
    table(dest / "metrics.csv", metrics)
    table(dest / "crossings.csv", events)
    print(dest, len(seen), "held-out melts", flush=True)
