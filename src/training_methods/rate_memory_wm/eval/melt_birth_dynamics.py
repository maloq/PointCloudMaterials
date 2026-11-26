"""Evaluate predeclared autonomous first-passage forecasts on complete LJ histories."""

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from src.experiment_runner.metric_docs import write_metric_rows
from ..melt_birth_dynamics import load_shard, size_path, component_step, gpu
from ..melt_transition import load_parent, sha
from .melt_component_fields import first_passage
from .melt_figures import write_figure


def correlation(a, b):
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)


@torch.no_grad()
def evaluate(cfg, shard, period):
    root = resolve_path(cfg["output"])
    tech = root / "technical"
    out = tech / "forecasts"
    out.mkdir(parents=True, exist_ok=True)
    ck = tech / "birth-model.pt"
    fit = load_config(tech / "fit.json")
    if sha(ck) != fit["sha256"]:
        raise ValueError("Fit checksum mismatch")
    model = torch.load(ck, map_location="cuda", weights_only=False)
    encoder = load_parent(load_config(cfg["encoder_recipe"], resolve_tokens=True))
    data = load_shard(root, shard, encoder)
    if data["identity"]["seed"] in {s["seed"] for s in fit["train_identities"]}:
        raise ValueError("Train/test MD seed collision")
    t = data["time"]
    np.testing.assert_allclose(np.diff(t), 0.4)
    n = cfg["forecast_branches"]
    block = cfg["period"]
    output = {
        k: []
        for k in (
            "first",
            "mass_first",
            "mass",
            "sample_fields",
            "sample_first",
            "sample_index",
            "onset_r",
            "shift_r",
            "support",
            "duration_frames",
        )
    }
    for parent in range(len(data["state"])):
        rng = torch.Generator(device="cuda").manual_seed(
            cfg["seed"] + data["identity"]["seed"] * 10 + parent
        )
        field = gpu(data["fields"][parent, 0]).expand(n, -1, -1)
        launch = (gpu(data["launch"][parent]) - model["launch_mean"]) / model[
            "launch_std"
        ]
        z0 = gpu(data["state"][parent, 0]).expand(n, -1)
        states = [z0]
        fields = [field]
        overlaps = []
        rs = []
        shift_rs = []
        while len(states) < len(t):
            i = len(states) - 1
            future = size_path(
                model,
                states[-1].sqrt(),
                states[max(0, i - block)].sqrt(),
                cfg,
                rng,
                min(period, len(t) - len(states)),
            )
            for s in future.unbind(1):
                prev = field
                field = component_step(model, prev, launch, s, rng)
                states.append(s)
                fields.append(field)
                c, k = field[..., 0], field[..., 2]
                p, kp = prev[..., 0], prev[..., 2]
                overlaps.append(
                    torch.minimum(k, kp).sum(-1)
                    / torch.minimum(k.sum(-1), kp.sum(-1)).clamp_min(1)
                )
                rs.append(correlation(p, c))
                shift_rs.append(
                    correlation(p, c.unflatten(-1, (8, 8, 8)).roll(4, -3).flatten(-3))
                )
        fields = torch.stack(fields)
        actual = fields[..., 0].sum(-1)
        err = (actual[1:] - torch.stack(states[1:])[..., 0]).abs()
        if not torch.isfinite(actual).all() or err.max() > 0.7:
            raise ValueError(
                f"Invalid core map normalization at {shard}/{parent}: {err.max().item()}"
            )
        m = actual.cpu().numpy()
        ov = torch.stack(overlaps).cpu().numpy()
        first = first_passage(m, ov)
        mass_first = first_passage(m, np.ones_like(ov))
        hit = np.flatnonzero(first >= 0)
        idx = int(hit[0]) if hit.size else 0
        onset_r = np.full(n, np.nan)
        shift_r = onset_r.copy()
        support = onset_r.copy()
        duration = onset_r.copy()
        if len(hit):
            onset = first[hit]
            inds = onset[:, None] + np.arange(5)
            onset_r[hit] = torch.stack(rs).cpu().numpy()[inds, hit[:, None]].mean(1)
            shift_r[hit] = (
                torch.stack(shift_rs).cpu().numpy()[inds, hit[:, None]].mean(1)
            )
            positive = fields[onset, hit, :, 0]
            support[hit] = (
                (positive.sum(-1).square() / positive.square().sum(-1)).cpu().numpy()
            )
            for b in hit:
                tail = m[first[b] :, b]
                below = np.flatnonzero(tail <= 200)
                duration[b] = int(below[0]) if below.size else len(tail)
        values = dict(
            first=first,
            mass_first=mass_first,
            mass=m,
            sample_first=first[idx],
            sample_index=idx,
            sample_fields=fields[:, idx].reshape(len(t), 8, 8, 8, 3).cpu().numpy(),
            onset_r=onset_r,
            shift_r=shift_r,
            support=support,
            duration_frames=duration,
        )
        for k, v in values.items():
            output[k].append(v)
        print(shard, parent, period, len(hit), flush=True)
        del fields
    result = {
        "mdl_" + k: np.stack(v, axis=1 if k in ("sample_fields", "mass") else 0)
        for k, v in output.items()
    }
    np.savez_compressed(
        out / f"{shard}-block{period}.npz",
        **result,
        time=t,
        md_first=data["first"],
        md_grid_first=data["grid_first"],
        md_mass=data["state"][:, :, 0],
    )


def occurred(first, step):
    # Probability of a confirmed event by this frame, not retrospective onset without lookahead.
    return (first >= 0) & (first + 5 <= step)


def report(cfg):
    root = resolve_path(cfg["output"])
    base = root / "technical"
    train = np.concatenate(
        [
            np.load(base / "fields" / f"{s}.npz")["atom_first"]
            for s in cfg["train_shards"]
        ]
    )
    summaries = []
    per_parent = []
    geometry = []
    curves = {}
    for cohort, shards in (
        ("fresh", cfg["fresh_shards"]),
        ("historical", cfg["historical_shards"]),
    ):
        for block in (1, cfg["period"]):
            with np.load(base / "forecasts" / f"{shards[0]}-block{block}.npz") as d:
                times = d["time"]
            dat = [
                np.load(base / "forecasts" / f"{s}-block{block}.npz") for s in shards
            ]
            first = np.concatenate([d["mdl_first"] for d in dat])
            md = np.concatenate([d["md_first"] for d in dat])
            for key in ("onset_r", "shift_r", "support", "duration_frames"):
                v = np.concatenate([d["mdl_" + key] for d in dat])
                means = [np.mean(x[np.isfinite(x)]) for x in v if np.isfinite(x).any()]
                geometry.append(
                    dict(
                        cohort=cohort,
                        block=block,
                        metric=key,
                        parents_with_events=len(means),
                        value=np.mean(means) if means else None,
                    )
                )
            ticks = np.arange(len(times))
            y = occurred(md[:, None], ticks)
            p = occurred(first[:, :, None], ticks).mean(1)
            climatology = occurred(train[:, None], ticks).mean(0)
            if block == cfg["period"]:
                curves[cohort] = (times, y.mean(0), p.mean(0), climatology)
            for end in [199, 299] if len(times) == 300 else [199]:
                for j in range(len(md)):
                    per_parent.append(
                        dict(
                            cohort=cohort,
                            parent=j,
                            block=block,
                            horizon=times[end],
                            md_event=int(y[j, end]),
                            predicted_probability=p[j, end],
                            integrated_brier=np.mean(
                                (p[j, : end + 1] - y[j, : end + 1]) ** 2
                            ),
                        )
                    )
                summaries.append(
                    dict(
                        cohort=cohort,
                        block=block,
                        horizon=times[end],
                        parents=len(md),
                        paths_per_parent=first.shape[1],
                        md_events=y[:, end].sum(),
                        md_fraction=y[:, end].mean(),
                        forecast_fraction=p[:, end].mean(),
                        train_fraction=climatology[end],
                        endpoint_brier=((p[:, end] - y[:, end]) ** 2).mean(),
                        integrated_brier=(
                            (p[:, : end + 1] - y[:, : end + 1]) ** 2
                        ).mean(),
                        train_incidence_integrated_brier=(
                            (climatology[None, : end + 1] - y[:, : end + 1]) ** 2
                        ).mean(),
                        no_birth_integrated_brier=y[:, : end + 1].mean(),
                    )
                )
            for d in dat:
                d.close()
    for name, records in (
        ("endpoints", summaries),
        ("parents", per_parent),
        ("spatial", geometry),
    ):
        write_metric_rows(records, root, name=name, family="lj_component_kinetics")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4), sharey=True, layout="constrained")
    for ax, (cohort, title) in zip(
        axes, (("historical", "Прежние 4 расплава"), ("fresh", "16 новых расплавов"))
    ):
        t, y, p, c = curves[cohort]
        ax.step(t, y, where="post", color="#126672", lw=2.3, label="MD, по атомам")
        ax.plot(t, p, color="#bb592b", lw=2.3, label="Модель, по сетке")
        ax.step(
            t,
            c,
            where="post",
            color="#727983",
            ls="--",
            lw=1.5,
            label="Частота на обучении",
        )
        ax.set(
            title=title,
            xlabel=r"Время от старта, $\tau_{\rm LJ}$",
            xlim=(0, t[-1]),
            ylim=(-0.02, 1.02),
        )
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Доля траекторий с подтверждённым зародышем")
    axes[1].legend(loc="upper left", frameon=False, fontsize=9)
    write_figure(fig, root / "plots/birth-incidence")
    import wandb

    run = wandb.Api().run("teshbek/PointCloudMaterials/" + cfg["run_id"])
    run.summary.update(
        {
            f"{r['cohort']}/{r['horizon']:g}/{k}": float(r[k])
            for r in summaries
            if r["block"] == cfg["period"]
            for k in ("forecast_fraction", "md_fraction", "integrated_brier")
        }
    )
    run.summary.update()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("evaluate", "report"))
    p.add_argument("--shard")
    p.add_argument("--block", type=int, choices=[1, 8])
    p.add_argument("--config", default="configs/training/rmwm_lj3d_birth_dynamics.yaml")
    args = p.parse_args()
    cfg = load_config(args.config, resolve_tokens=True)
    if args.stage == "evaluate":
        evaluate(cfg, args.shard, args.block)
    else:
        report(cfg)
