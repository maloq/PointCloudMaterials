"""Visualize parent-matched fair Brier improvement for both frozen spatial cohorts."""

import matplotlib.pyplot as plt

from src.runtime.config import load_config
from .latent_launch_specificity import OUT
from .melt_figures import write_figure


def plot():
    records = load_config(OUT / "technical/results.json")["rows"]
    fig, axes = plt.subplots(
        1, 2, figsize=(10.1, 4.2), sharey=True, sharex=True, layout="constrained"
    )
    labels = {"full": "Весь горизонт", "79.6": "К 79,6 τ", "119.6": "К 119,6 τ"}
    for ax, (cohort, title, methods) in zip(
        axes,
        (
            ("prospective", "Новая когорта", ("slow-field", "spectral128")),
            ("earlier", "Предыдущая когорта", ("macro64", "macro256")),
        ),
    ):
        for j, (method, col) in enumerate(zip(methods, ("#187780", "#ba542b"))):
            subset = [
                r for r in records if r["cohort"] == cohort and r["method"] == method
            ]
            for i, r in enumerate(subset):
                y = 2 - i + 0.10 * (-1) ** j
                ax.plot(
                    [r["low95"], r["high95"]],
                    [y, y],
                    color=col,
                    lw=2,
                    solid_capstyle="round",
                )
                ax.plot(
                    r["gain"], y, "o", ms=6, color=col, label=method if i == 0 else None
                )
        ax.axvline(0, color="0.35", ls="--", lw=1)
        ax.set(
            ylim=(-0.58, 2.48),
            title=title,
            yticks=[2, 1, 0],
            yticklabels=list(labels.values()),
        )
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(loc="lower left", frameon=False, ncol=2)
        ax.grid(axis="x", alpha=0.18)
    fig.supxlabel(
        "Выигрыш от правильного старта, Brier чужого старта минус Brier своего"
    )
    fig.suptitle("Насколько исходный расплав помогает предсказывать рождение ядра")
    write_figure(fig, OUT / "plots/launch-gain")


if __name__ == "__main__":
    plot()
