"""Show endpoints and censoring explicitly. No interpolation across temperatures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from tools.rate.edges import BOUNDS
from tools.rate.edge_report import DEST

INK = "#142e49"
TEAL = "#007d72"
ORANGE = "#bc512a"
SLATE = "#4b637d"


def style(ax):
    ax.tick_params(length=0, pad=7, colors=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce6ee")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#acc1d3")


def main():
    data = pd.read_csv(DEST / "md_curves.csv")
    data = data[data.level == 0.1]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 7.3), sharex="col", height_ratios=[2, 1])
    fig.subplots_adjust(left=0.073, right=0.973, top=0.75, bottom=0.177, wspace=0.16, hspace=0.22)
    fig.text(
        0.046, 0.921, "Где заканчиваются наблюдаемые ветви TTT", size=21, weight="bold", color=INK
    )
    fig.text(
        0.046,
        0.866,
        "Молекулярная динамика   ·   218 расплавов Ni и Al   ·   2 048 атомов   ·   порог 10 %",
        size=12,
        color=INK,
    )
    legend = [
        Line2D([], [], color=INK, lw=2.3, marker="o", label="Все доступные температуры"),
        Line2D([], [], color=TEAL, marker="o", lw=0, label="Новые холодные точки"),
        Line2D([], [], color=ORANGE, marker="o", lw=0, label="Новые горячие точки"),
        Line2D([], [], color=SLATE, lw=1, ls="--", label="Граница наблюдения"),
    ]
    fig.legend(
        handles=legend,
        loc="center",
        bbox_to_anchor=(0.503, 0.810),
        frameon=False,
        ncol=4,
        fontsize=10.6,
    )
    for i, mat in enumerate(("Ni", "Al")):
        d = data[data.material == mat].sort_values("T_K")
        top, bottom = axes[:, i]
        x = d.T_K.to_numpy()
        left, right = BOUNDS[mat]
        limit = d.max_ps.iloc[0]
        colors = [TEAL if t < left else ORANGE if t > right else INK for t in x]
        for ax in (top, bottom):
            style(ax)
            margin = (x.max() - x.min()) * 0.04
            ax.set_xlim(x.min() - margin, x.max() + margin)
            ax.axvspan(x.min() - margin, left, color="#e7f6f4", zorder=-2)
            ax.axvspan(right, x.max() + margin, color="#fdf0e9", zorder=-2)
        top.set_ylim(0, limit * 1.10)
        top.axhline(limit, lw=1, ls="--", color=SLATE)
        top.plot(x, d.md_ps, color=INK, lw=2.25)
        top.scatter(x, d.md_ps, c=colors, s=46, zorder=3, linewidths=0.8, edgecolors="white")
        top.set_title(
            f"{mat}   ·   {len(x)} температур   ·   {int(d.n.sum())} расплавов",
            loc="left",
            pad=9,
            color=INK,
            fontsize=12,
            weight="bold",
        )
        bottom.bar(x, 100 * d.events / d.n, color=colors, width=19 if mat == "Ni" else 15)
        bottom.set_ylim(0, 107)
        bottom.set_yticks([0, 50, 100])
        labels = [str(t) if not (mat == "Ni" and t == 1025) else "" for t in x]
        bottom.set_xticks(x, labels=labels, rotation=57, fontsize=9)
        bottom.set_xlabel("Температура, К")
    axes[0, 0].set_ylabel("Ограниченное среднее время, пс")
    axes[1, 0].set_ylabel("Есть событие, %")
    fig.text(
        0.046,
        0.035,
        "Без события учитывается 198 пс для Ni или 98 пс для Al. Точки на границе показывают предел измерения времени.",
        color=INK,
        size=10.8,
    )
    fig.savefig(DEST / "temperature_range.png", dpi=135, facecolor="white")
    plt.close(fig)


def paired():
    a = pd.read_csv(DEST / "metal_outer_ensemble.csv")
    d = a[(a.level == 0.1) & (a.tag == "base") & (a.models == 3) & (a.meter == "joint")]
    if len(d) != 25:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.7))
    fig.subplots_adjust(left=0.065, right=0.969, bottom=0.265, top=0.71, wspace=0.17)
    fig.text(
        0.046, 0.905, "Проверка базовой модели на краях TTT", color=INK, weight="bold", fontsize=20
    )
    fig.text(
        0.046,
        0.836,
        "Прежняя сетка и четыре новые температуры на материал    ·    122 расплава    ·    3 модели × 8 реализаций    ·    порог 10 %",
        color=INK,
        fontsize=11.2,
    )
    for ax, mat, cap in zip(axes, ("Ni", "Al"), (198, 98)):
        s = d[d.material == mat].sort_values("T_K")
        style(ax)
        x = s.T_K.to_numpy()
        margin = (x.max() - x.min()) * 0.04
        lo, hi = BOUNDS[mat]
        ax.set_xlim(x.min() - margin, x.max() + margin)
        ax.axvspan(x.min() - margin, lo, color="#e7f6f4", zorder=-2)
        ax.axvspan(hi, x.max() + margin, color="#fdf0e9", zorder=-2)
        ax.set_ylim(0, cap * 1.08)
        ax.axhline(cap, lw=1, ls=":", color=SLATE)
        ax.plot(x, s.md_ps, color=INK, lw=2.3, marker="o", label="МД")
        ax.plot(
            x, s.pred_ps, color=ORANGE, lw=2.3, ls="--", marker="o", label="Свободная симуляция"
        )
        ax.set_xticks(x, labels=x.astype(str), rotation=50, fontsize=9.6)
        ax.set_xlabel("Температура, К")
        ax.set_title(mat, color=INK, weight="bold", loc="left")
    axes[0].set_ylabel("Ограниченное среднее время, пс")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.50, 0.773),
        frameon=False,
        ncol=2,
    )
    fig.text(
        0.046,
        0.056,
        "Цветом выделены добавленные диапазоны. При отсутствии события учтено 198 пс для Ni и 98 пс для Al.",
        color=INK,
        fontsize=10.8,
    )
    fig.savefig(DEST / "edge_baseline.png", dpi=135, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
    if (DEST / "metal_outer_ensemble.csv").exists():
        paired()
