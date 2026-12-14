"""Plot measured validation scores and the prescribed per-update learning rate."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fibwm.schedule import stage_schedule
from tools.motion.fit import EPOCHS
from tools.motion.learning import REPORT

INK = "#142e46"
TEAL = "#007d72"
BLUE = "#2669b3"
GRAY = "#57718a"
ORANGE = "#b44920"

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#dce4ed",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": GRAY,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "font.size": 11,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.axisbelow": True,
        "grid.color": "#dce4ed",
    }
)
MATERIALS = ("Ni", "Al", "LJ")


def learning():
    d = pd.read_csv(REPORT / "learning.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.7, 5.5))
    fig.subplots_adjust(left=0.075, right=0.97, bottom=0.23, top=0.72, wspace=0.31)
    fig.text(
        0.028, 0.90, "Медленные моды   ·   Ошибка прогноза на 80 шагов", fontsize=19, weight="bold"
    )
    fig.text(
        0.028,
        0.818,
        "Изменение относительно первой эпохи, %. Отрицательное значение означает улучшение.  Один сид, 42.",
        color=GRAY,
    )
    for m, ax in zip(MATERIALS, axes):
        g = d[(d.material == m) & (d.kind == "slow") & d.complete]
        ax.set_title(m + ("   ·   8 τ" if m == "LJ" else "   ·   8 пс"), loc="left", fontsize=14)
        ax.axhline(0, color=GRAY, lw=1, ls="--")
        for split, c, name in (
            ("train", BLUE, "Обучающие расплавы"),
            ("dev", TEAL, "Отложенные расплавы"),
        ):
            x = g[g.split == split].sort_values("epoch")
            assert len(x) == 12
            y = (x.score80 / x.score80.iloc[0] - 1) * 100
            ax.plot(x.epoch, y, marker="o", ms=5, color=c, lw=2, label=name)
        ax.grid(axis="y")
        ax.set_xticks([1, 3, 6, 9, 12])
        ax.set_xlabel("Эпоха", labelpad=7)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.061),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.026,
        0.028,
        "Шкалы по вертикали различаются. Для LJ изменение ошибки составляет сотые доли процента. Оценка относится к глобальным полям.",
        fontsize=10,
        color=GRAY,
    )
    fig.savefig(REPORT / "slow.png", dpi=135)
    plt.close(fig)


def schedule():
    fig, ax = plt.subplots(figsize=(11.5, 4.7))
    fig.subplots_adjust(left=0.09, right=0.965, bottom=0.22, top=0.76)
    fig.text(0.035, 0.886, "Скорость обучения локального оператора", weight="bold", fontsize=18)
    plan = [(h, 2204 if h == 16 else 2108) for h in EPOCHS]
    rates = np.array(list(stage_schedule(plan, 0.002)))
    ax.plot(
        np.concatenate([i + np.arange(k) / k for i, (_, k) in enumerate(plan)]),
        rates * 1000,
        lw=2.7,
        color=BLUE,
    )
    ax.axvspan(10, 12, color="#ffefe3", zorder=-1)
    ax.axvline(10, ls="--", color=ORANGE)
    ax.set_xticks(range(13))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2.25)
    ax.set_ylabel("LR × 1 000", labelpad=8)
    ax.grid(axis="y")
    ax.text(4.5, 1.9, "16 шагов", weight="bold", color=INK, ha="center")
    ax.text(11, 1.9, "80 шагов", weight="bold", color=ORANGE, ha="center")
    ax.set_xlabel("Завершённые эпохи", labelpad=7)
    fig.text(
        0.036,
        0.035,
        "Показан план для Ni и Al. Для LJ те же значения LR и границы эпох при меньшем числе обновлений.",
        color=GRAY,
        fontsize=10,
    )
    fig.savefig(REPORT / "schedule.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    learning()
    schedule()
