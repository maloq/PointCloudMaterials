"""Draw parent-aware birth-score contrasts from the registered numeric export."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from src.runtime.paths import resolve_path
from .birth_launch_specificity import BUNDLE
from .melt_figures import write_figure


def render():
    root = resolve_path(BUNDLE)
    with (root / "tables/specificity.csv").open() as f:
        rows = {(r["cohort"], r["method"], r["period"]): r for r in csv.DictReader(f)}
    groups = [
        ("2048-primary", "2 048 · 32 × 4"),
        ("2048-replication", "2 048 · повтор, 32 × 4"),
        ("2048-stratified", "2 048 · обе серии, 64 × 4"),
        ("4000-primary", "4 000 · 16 × 2"),
        ("4000-replication", "4 000 · повтор, 24 × 4"),
    ]
    methods = [
        ("force-matched", "Обучение по силам", "#b25429", "o"),
        ("coordinate-matched", "Обучение по координатам", "#156c74", "s"),
        ("MD-disjoint", "Независимые ветви МД", "#666678", "^"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.4), sharey=True)
    for ax, period, title in zip(
        axes,
        ["full", "79.6", "119.6"],
        ["Среднее за 0–119,6 τ", "К моменту 79,6 τ", "К моменту 119,6 τ"],
    ):
        ax.axvline(0, color="#777777", lw=1)
        for y, (key, _) in enumerate(groups):
            for k, (method, _, color, marker) in enumerate(methods):
                r = rows[key, method, period]
                v, lo, hi = (float(r[x]) for x in ("gain", "low95", "high95"))
                ypos = y + (k - 1) * 0.19
                ax.plot([lo, hi], [ypos, ypos], color=color, lw=1.4)
                ax.plot(v, ypos, marker=marker, color=color, ms=4.9)
        ax.set_title(title, fontsize=12)
        ax.grid(axis="x", alpha=0.18)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(4.55, -0.55)
        ax.set_yticks(np.arange(len(groups)), [x[1] for x in groups])
    fig.subplots_adjust(left=0.20, right=0.993, bottom=0.23, top=0.81, wspace=0.18)
    fig.suptitle(
        "Даёт ли правильный начальный расплав более точный прогноз рождения?",
        fontsize=15,
        y=0.97,
    )
    fig.supxlabel(
        "Ошибка для чужого старта минус ошибка для своего · положительное значение означает выигрыш",
        fontsize=10,
        y=0.115,
    )
    fig.legend(
        [Line2D([0], [0], color=c, marker=m, lw=1.2) for _, _, c, m in methods],
        [t for _, t, _, _ in methods],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    write_figure(fig, root / "plots/launch-gain")


if __name__ == "__main__":
    render()
