"""Summarize newly confirmed simulated and native LJ births, keeping independent parents intact."""

import numpy as np
import matplotlib.pyplot as plt
import wandb

from src.runtime.config import load_config
from src.runtime.paths import resolve_path
from src.experiment_runner.metric_docs import write_metric_rows
from .melt_birth_dynamics import occurred
from .melt_figures import write_figure


def summarize(cfg):
    base = load_config(cfg["base"], resolve_tokens=True)
    root = resolve_path(base["output"])
    tech = root / "technical"
    out = root / "analyses/finite-site"
    train = np.concatenate(
        [
            np.load(tech / "fields" / (s + ".npz"))["atom_first"]
            for s in cfg["fit_shards"]
        ]
    )
    records, locations, paths = [], [], []
    rng = np.random.default_rng(26112639)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained", sharey=True)
    for cohort, shards, title, ax in (
        ("historical", ["historical"], "", None),
        ("development", base["fresh_shards"], "16 первых тестовых расплавов", axes[0]),
        (
            "confirmation",
            cfg["confirmation"],
            "16 независимых проверочных расплавов",
            axes[1],
        ),
    ):
        files = [np.load(tech / "forecasts" / (s + "-capped.npz")) for s in shards]
        t = files[0]["time"]
        ticks = np.arange(len(t))
        cat = lambda key: np.concatenate([f[key] for f in files])
        md = occurred(cat("md_first")[:, None], ticks)
        first = cat("mdl_first")
        predictions = occurred(first[:, :, None], ticks).mean(1)
        climate = occurred(train[:, None], ticks).mean(0)
        sim_grid, sim_mass = (cat(k) for k in ("mdl_grid_first", "mdl_mass_first"))
        excess = np.max(cat("mdl_capacity_excess_max"))
        if excess:
            raise ValueError(f"{cohort} exceeds finite packing by {excess}")
        for horizon in cfg["endpoints"]:
            if horizon > t[-1]:
                continue
            end = int(np.flatnonzero(np.isclose(t, horizon))[0])
            diff = ((predictions[:, : end + 1] - md[:, : end + 1]) ** 2).mean(1)
            reference = ((climate[None, : end + 1] - md[:, : end + 1]) ** 2).mean(1)
            sample = rng.integers(len(md), size=(10000, len(md)))
            lo, hi = np.quantile((diff - reference)[sample].mean(1), [0.025, 0.975])
            records.append(
                dict(
                    cohort=cohort,
                    parents=len(md),
                    branches=first.shape[1],
                    horizon=horizon,
                    md_events=int(md[:, end].sum()),
                    md_fraction=md[:, end].mean(),
                    site_fraction=predictions[:, end].mean(),
                    grid_fraction=occurred(sim_grid, end).mean(),
                    mass_fraction=occurred(sim_mass, end).mean(),
                    train_fraction=climate[end],
                    brier=((predictions[:, end] - md[:, end]) ** 2).mean(),
                    integrated_brier=diff.mean(),
                    train_integrated_brier=reference.mean(),
                    paired_delta_lower=lo,
                    paired_delta_upper=hi,
                    max_over_capacity=excess,
                )
            )
            for i in range(len(md)):
                paths.append(
                    dict(
                        cohort=cohort,
                        parent=i,
                        horizon=horizon,
                        md=int(md[i, end]),
                        model_positives=int(occurred(first[i], end).sum()),
                        branches=first.shape[1],
                        probability=predictions[i, end],
                    )
                )
        for metric in (
            "mdl_onset_r",
            "mdl_shift_r",
            "mdl_churn",
            "mdl_support",
            "mdl_peak_members",
        ):
            v = cat(metric)
            by_parent = [
                row[np.isfinite(row)].mean() for row in v if np.isfinite(row).any()
            ]
            locations.append(
                dict(
                    cohort=cohort,
                    metric=metric,
                    parents=len(by_parent),
                    median=float(np.median(by_parent)) if by_parent else None,
                )
            )
        if ax is not None:
            ax.step(
                t,
                md.mean(0),
                where="post",
                color="#126672",
                lw=2.4,
                label="MD, по атомам",
            )
            ax.plot(
                t,
                predictions.mean(0),
                color="#ad4e27",
                lw=2.2,
                label="Модель, по занятым местам",
            )
            ax.step(
                t,
                climate,
                where="post",
                color="#697482",
                ls="--",
                lw=1.5,
                label="Частота в обучающих данных",
            )
            ax.set(
                title=title,
                xlabel=r"Время от старта, $\tau_{\rm LJ}$",
                xlim=(0, t[-1]),
                ylim=(-0.025, 1.025),
            )
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        for f in files:
            f.close()
    axes[0].set_ylabel("Доля траекторий с подтверждённым событием")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    write_figure(fig, out / "plots/incidence")
    for name, rows in (
        ("endpoints", records),
        ("spatial", locations),
        ("parents", paths),
    ):
        write_metric_rows(rows, out, name=name, family="lj_finite_site_birth")
    run = wandb.Api().run("teshbek/PointCloudMaterials/" + cfg["run_id"])
    run.summary.update(
        {
            f"{r['cohort']}/{r['horizon']:g}/{k}": float(r[k])
            for r in records
            for k in ("site_fraction", "md_fraction", "integrated_brier")
        }
    )
    run.summary.update()


if __name__ == "__main__":
    summarize(
        load_config("configs/training/rmwm_lj3d_birth_sites.yaml", resolve_tokens=True)
    )
