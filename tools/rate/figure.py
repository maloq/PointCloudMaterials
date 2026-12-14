"""Paired pilot. Plot only complete three-fit ensembles with the original phase meter."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tools.rate.report import OUT

SERIES = [
    ("md", "МД", "#132c48", "-"),
    ("base", "Базовая модель", "#4365af", "-"),
    ("flat16", "Равномерно, 16 бит", "#c75c2f", "-"),
    ("time16", "Адаптивно, 16 бит", "#00796d", "--"),
]


def plot(directory):
    a = pd.read_csv(directory / "ensemble_curves.csv")
    d = a[(a.level == 0.1) & (a.meter == "joint") & (a.models == 3)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    fig.subplots_adjust(left=0.067, right=0.978, bottom=0.263, top=0.712, wspace=0.155)
    ink = SERIES[0][2]
    fig.text(
        0.047,
        0.906,
        "TTT при ограничении скорости передачи информации",
        color=ink,
        weight="bold",
        size=19,
    )
    fig.text(
        0.047,
        0.834,
        "58 расплавов вне обучения    ·    3 модели × 8 реализаций    ·    единый измеритель    ·    порог кристаллизации 10 %",
        color=ink,
        size=11.4,
    )
    for ax, mat, lim in zip(axes, ("Ni", "Al"), (198, 98)):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce6ee")
        ax.axhline(lim, lw=1, color="#849ab0", ls=":")
        base = d[(d.material == mat) & (d.tag == "base")].sort_values("T_K")
        assert len(base) == (10 if mat == "Ni" else 7)
        for tag, label, tint, ls in SERIES:
            s = base if tag == "md" else d[(d.material == mat) & (d.tag == tag)].sort_values("T_K")
            np.testing.assert_array_equal(s.T_K, base.T_K)
            np.testing.assert_allclose(s.md_ps, base.md_ps)
            ax.plot(
                s.T_K,
                s.md_ps if tag == "md" else s.pred_ps,
                label=label,
                c=tint,
                marker="o",
                ms=5,
                lw=2.1,
                ls=ls,
            )
        ax.set_title(mat, loc="left", weight="bold", color=ink, fontsize=13)
        ax.set_xticks(base.T_K)
        ax.set_ylim(0, lim + 4)
        ax.tick_params(length=0, colors=ink, pad=6)
        ax.tick_params(axis="x", rotation=35 if mat == "Ni" else 0, labelsize=9.6)
        for edge in ("left", "right", "top"):
            ax.spines[edge].set_visible(False)
        ax.spines["bottom"].set_color("#bccbd7")
        ax.set_xlabel("Температура, К", labelpad=7)
    axes[0].set_ylabel("Ограниченное среднее время, пс", labelpad=9)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.505, 0.773),
        ncol=4,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.047,
        0.061,
        "Бюджет оператора задан на сферу за 0,1 пс. При отсутствии события учтена граница 198 пс для Ni или 98 пс для Al.",
        color=ink,
        fontsize=10.4,
    )
    fig.savefig(directory / "pilot.png", dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(OUT / "main")
