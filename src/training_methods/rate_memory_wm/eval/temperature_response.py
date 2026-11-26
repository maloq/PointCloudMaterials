"""Measure the change of first-confirmation kinetics under a paired thermostat intervention."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.config import save_json
from src.runtime.paths import REPO
from ..melt_transition import sha
from .birth_launch_specificity import cost_matrices, load_events, summarize
from .melt_figures import write_figure
from .melt_spatial_kinetics import events

BASE = REPO / "output/rate_memory_wm"
STUDY = BASE / "lj-temperature-transfer-20261126"
OLD = BASE / "lj-spatial-dynamics-20261126/analyses"
OUT = STUDY / "analyses/temperature-response"
FAMILY = "lj_temperature_response"
ATOMIC = ("force-matched", "coordinate-matched")
TEMPS = ("t050", "t055", "t060")
BATH = dict(zip(TEMPS, [0.50, 0.55, 0.60]))
SLOW = "slow-field"
SPECTRAL = "spectral128"
ARMS = ("MD", *ATOMIC, SLOW, SPECTRAL)
FRAME = 0.4 * np.arange(300)


def collect():
    data, hashes = {}, {}
    parent_ids = [f"test-{shard:02d}/{cell}" for shard in range(4) for cell in range(8)]
    for key in TEMPS:
        condition = {}
        for model in ATOMIC:
            folder = (
                OLD / model / "replication"
                if key == "t055"
                else STUDY / "analyses" / model / key
            )
            path = folder / "tables/birth-geometry.csv"
            ids, x = load_events(path, 32, 4)
            if [i.removeprefix("replication/") for i in ids] != parent_ids:
                raise ValueError(f"Unexpected identities or ordering in {path}")
            if "MD" in condition:
                np.testing.assert_array_equal(condition["MD"], x["MD"])
            condition["MD"] = x["MD"]
            condition[model] = x["learned"]
            hashes[str(path.relative_to(REPO))] = sha(path)
        data[key] = condition
    latent = OLD / "prospective-spatial-comparison/technical/parent-trajectories.npz"
    with np.load(latent) as f:
        np.testing.assert_array_equal(events(f["native_first"]), data["t055"]["MD"])
        for model, draws in ((SLOW, 16), (SPECTRAL, 8)):
            frozen = events(f[model + "_first"])
            if frozen.shape != (32, draws, 300):
                raise ValueError(
                    f"Unexpected stored ensemble for {model}: {frozen.shape}"
                )
            for key in TEMPS:
                data[key][model] = frozen
    hashes[str(latent.relative_to(REPO))] = sha(latent)
    return data, hashes


def estimates(x, resamples):
    low, high = np.quantile(x[resamples].mean(1), [0.025, 0.975])
    return dict(estimate=x.mean(), low95=low, high95=high)


def plot(curves):
    colors = {
        "MD": "#162832",
        "force-matched": "#007f79",
        "coordinate-matched": "#d06a22",
        SLOW: "#76539c",
    }
    labels = {
        "MD": "Эталонная MD",
        "force-matched": "По силам",
        "coordinate-matched": "По координатам",
        SLOW: "Латентная z",
    }
    styles = {"MD": "-", "force-matched": "-", "coordinate-matched": "--", SLOW: ":"}
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.85), sharex=True, sharey=True)
    for ax, k in zip(axes, TEMPS):
        for arm in colors:
            curve, lo, hi = curves[k, arm]
            if arm == "MD":
                ax.fill_between(
                    FRAME,
                    lo,
                    hi,
                    step="post",
                    color=colors[arm],
                    alpha=0.12,
                    linewidth=0,
                )
            ax.step(
                FRAME,
                curve,
                where="post",
                lw=2.1,
                label=labels[arm],
                color=colors[arm],
                linestyle=styles[arm],
            )
        ax.set_title(
            f"$T^*={BATH[k]:.2f}$"
            + ("  ·  обучение" if k == "t055" else "  ·  перенос")
        )
        ax.set(
            xlim=(0, 119.6),
            ylim=(0, 1.015),
            xticks=[0, 40, 80, 119.6],
            xticklabels=["0", "40", "80", "119,6"],
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Доля траекторий с подтверждённым ядром")
    fig.supxlabel(
        r"Время после смены термостата, $\tau_{\mathrm{LJ}}$", y=0.04, fontsize=11
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False
    )
    fig.subplots_adjust(top=0.78, bottom=0.21, wspace=0.12, left=0.08, right=0.985)
    write_figure(fig, OUT / "plots/confirmed-birth")


def main():
    data, hashes = collect()
    resamples = np.random.default_rng(261127511).integers(32, size=(5000, 32))
    w = np.array([np.bincount(ix, minlength=32) for ix in resamples]) / 32
    conditions, contrasts, comparisons, pairing, incidence = [], [], [], [], []
    curves, stats = {}, {}
    for key in TEMPS:
        for arm in ARMS:
            v = data[key][arm]
            parent_curves = v.mean(1)
            curve = parent_curves.mean(0)
            low, high = np.quantile(w @ parent_curves, [0.025, 0.975], axis=0)
            curves[key, arm] = curve, low, high
            who = dict(bath=BATH[key], arm=arm, parents=len(v), draws=v.shape[1])
            incidence.extend(
                dict(**who, tau=t, probability=p, low95=l, high95=h)
                for t, p, l, h in zip(FRAME, curve, low, high)
            )
            metrics = {
                "F79.6": parent_curves[:, 199],
                "F119.6": parent_curves[:, -1],
                "restricted_mean_tau": (1 - parent_curves[:, :-1]).sum(1) * 0.4,
            }
            stats[key, arm] = metrics
            for name, x in metrics.items():
                count = (
                    int(v[:, :, 199 if name == "F79.6" else -1].sum())
                    if name.startswith("F")
                    else None
                )
                conditions.append(
                    dict(**who, metric=name, confirmed=count, **estimates(x, resamples))
                )
            if arm == "MD":
                continue
            target = data[key]["MD"]
            same = cost_matrices(v, target)["full"]
            pairing.append(dict(**who, **summarize([same])))
            if key != "t055":
                old = cost_matrices(data["t055"][arm], target)["full"]
                benefit = np.diag(old) - np.diag(same)
                comparisons.append(
                    dict(
                        **who,
                        matched_bath_brier=np.diag(same).mean(),
                        reused_055_brier=np.diag(old).mean(),
                        **estimates(benefit, resamples),
                    )
                )
    for arm in ARMS:
        for metric in stats["t050", arm]:
            response = stats["t050", arm][metric] - stats["t060", arm][metric]
            native = stats["t050", "MD"][metric] - stats["t060", "MD"][metric]
            dims = dict(arm=arm, metric=metric, cold_bath=0.50, warm_bath=0.60)
            contrasts.append(
                dict(
                    **dims, contrast="cold_minus_warm", **estimates(response, resamples)
                )
            )
            if arm != "MD":
                contrasts.append(
                    dict(
                        **dims,
                        contrast="response_minus_native",
                        **estimates(response - native, resamples),
                    )
                )
    for name, table in [
        ("conditions", conditions),
        ("contrasts", contrasts),
        ("confirm-cdf", incidence),
        ("bath-score-benefit", comparisons),
        ("parent-specificity", pairing),
    ]:
        write_metric_rows(table, OUT, family=FAMILY, name=name)
    save_json(OUT / "technical/input-sha256.json", hashes)
    plot(curves)


if __name__ == "__main__":
    main()
