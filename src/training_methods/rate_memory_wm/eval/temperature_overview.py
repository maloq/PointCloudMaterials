"""Compare identical liquid launches across three thermostat setpoints."""

import csv
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from ..envs.learned_temperature import settings
from ..melt_transition import sha
from .birth_launch_specificity import load_events
from .lj_force_match import bootstrap
from .melt_figures import write_figure

ARMS = ("force-matched", "coordinate-matched")
OLD = resolve_path("output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses")


def read_csv(path):
    receipt = load_config(
        path.parent.parent
        / "technical/table-contracts"
        / path.with_suffix(".json").name
    )
    if sha(path) != receipt["sha256"]:
        raise ValueError(f"Unverified source {path}")
    with path.open() as f:
        return list(csv.DictReader(f))


def core_figure(root, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    for ax, (temp, title) in zip(axes, [("t050", "T* = 0.50"), ("t060", "T* = 0.60")]):
        for arm, colour, label in [
            ("force-matched", "#ac512d", "По силам"),
            ("coordinate-matched", "#127a7e", "По координатам"),
        ]:
            rows = read_csv(root / arm / temp / "tables/kinetics.csv")
            for role in ["MD", "learned"]:
                if role == "MD" and arm != ARMS[0]:
                    continue
                subset = [r for r in rows if r["method"] == role]
                time = np.array([float(r["time_tau"]) for r in subset])
                med = np.array([float(r["median_core"]) for r in subset])
                col = "#29323b" if role == "MD" else colour
                ax.plot(
                    time, med, color=col, lw=1.8, label="МД" if role == "MD" else label
                )
                if role == "MD":
                    lo = np.array([float(r["core_p10"]) for r in subset])
                    hi = np.array([float(r["core_p90"]) for r in subset])
                    ax.fill_between(
                        time,
                        lo,
                        hi,
                        color=col,
                        alpha=0.12,
                        lw=0,
                        label="10–90% ветвей МД",
                    )
        ax.set(title=title, xlabel="Время после запуска, τ", xlim=(0, 119.6))
        ax.grid(alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Мягкая масса ядра, экв. атомов")
    fig.legend(
        *axes[0].get_legend_handles_labels(), ncol=4, loc="lower center", frameon=False
    )
    fig.suptitle(
        "Как меняется медианная масса ядра при охлаждении расплава", fontsize=13
    )
    fig.subplots_adjust(top=0.81, bottom=0.26, left=0.09, right=0.99, wspace=0.1)
    write_figure(fig, out / "plots/core-mass-by-temperature")


def report():
    plan, cfg = settings(ARMS[0], "t050")
    root = resolve_path(plan["output"]) / "analyses"
    out = root / "atomistic-transfer"
    idx = np.random.default_rng(cfg["confidence_seed"]).integers(32, size=(2000, 32))
    forecasts = {}
    summary = []
    response = []
    history = {}
    for t, temp in [("t055", 0.55), ("t050", 0.50), ("t060", 0.60)]:
        for arm in ARMS:
            bundle = OLD / arm / "replication" if t == "t055" else root / arm / t
            src = bundle / "tables/birth-geometry.csv"
            read_csv(src)
            ids, a = load_events(src, 32, 4)
            identity = [v.removeprefix("replication/") for v in ids]
            if identity != [f"test-{s:02d}/{i}" for s in range(4) for i in range(8)]:
                raise ValueError(f"Parent sort changed in {src}")
            forecasts[t, arm] = a["learned"]
            forecasts[t, "MD"] = a["MD"]
            details = read_csv(bundle / "tables/events.csv")
            proper = read_csv(bundle / "tables/scores.csv")
            checks = read_csv(bundle / "tables/acceptance.csv")
            subset = [r for r in proper if r["period"] == "full"]
            row = dict(
                temperature=temp,
                method=arm,
                native_events=details[0]["events"],
                learned_events=details[1]["events"],
                paths=128,
                native_median_observed_onset=details[0]["median_onset_tau"],
                learned_median_observed_onset=details[1]["median_onset_tau"],
                cdf_sup=next(
                    r["difference"] for r in checks if r["check"] == "CDF_sup"
                ),
                native_fair_Brier=subset[0]["native_noise_reference"],
                learned_fair_Brier=subset[0]["learned"],
                native_mass_CRPS=subset[1]["native_noise_reference"],
                learned_mass_CRPS=subset[1]["learned"],
                criteria_passed=sum(r["passed"] == "True" for r in checks),
                criteria_failed=sum(r["passed"] == "False" for r in checks),
                criteria_unavailable=sum(not r["passed"] for r in checks),
                failed_checks="|".join(
                    r["check"] for r in checks if r["passed"] == "False"
                ),
            )
            summary.append(row)
            history[str(src)] = sha(src)
    thermo = [("t050", 0.50), ("t055", 0.55), ("t060", 0.60)]
    fig, axs = plt.subplots(1, 3, figsize=(11.4, 3.9), sharey=True)
    times = np.arange(300) * 0.4
    for ax, (t, temp) in zip(axs, thermo):
        for method, color, label in [
            ("MD", "#29323b", "МД"),
            ("force-matched", "#ac512d", "По силам"),
            ("coordinate-matched", "#127a7e", "По координатам"),
        ]:
            parent = forecasts[t, method].mean(1)
            ref = forecasts["t055", method].mean(1)
            if t != "t055":
                for period, sl in [
                    ("full", slice(None)),
                    ("79.6", slice(199, 200)),
                    ("119.6", slice(299, 300)),
                ]:
                    delta, lo, hi = bootstrap((parent[:, sl] - ref[:, sl]).mean(1), idx)
                    response.append(
                        dict(
                            method=method,
                            temperature=temp,
                            relative_to=0.55,
                            period=period,
                            incidence=parent[:, sl].mean(),
                            at_fit_temperature=ref[:, sl].mean(),
                            difference=delta,
                            low95=lo,
                            high95=hi,
                        )
                    )
            ax.step(times, parent.mean(0), where="post", color=color, lw=2, label=label)
            if method == "MD":
                low, high = np.quantile(parent[idx].mean(1), [0.025, 0.975], axis=0)
                ax.fill_between(
                    times, low, high, step="post", color=color, alpha=0.13, lw=0
                )
        ax.set(
            title=f"T* = {temp:.2f}",
            xlabel="Время после запуска, τ",
            ylim=(-0.025, 1.025),
            xlim=(0, 119.6),
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    axs[0].set_ylabel("Доля с подтверждённым ядром")
    fig.legend(
        *axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    fig.suptitle(
        "Рождение из одних и тех же 32 расплавов при трёх температурах", fontsize=14
    )
    fig.subplots_adjust(left=0.073, right=0.99, top=0.82, bottom=0.25, wspace=0.09)
    write_figure(fig, out / "plots/birth-by-temperature")
    core_figure(root, out)
    for name, rows in [("summary", summary), ("paired-temperature-response", response)]:
        write_metric_rows(
            rows, out, family="lj_temperature_response_overview", name=name
        )
    save_json(out / "technical/source-event-tables.json", history)


if __name__ == "__main__":
    report()
