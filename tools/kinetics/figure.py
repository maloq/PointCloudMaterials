"""Plot censored first passages without interpolating the minimum."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tools.kinetics.report import OUT


def plot():
    t = pd.read_csv(OUT / "ttt.csv")
    d = t[t.level == 0.1]
    ink = "#182e49"
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b9ccdb",
            "axes.titleweight": "bold",
            "xtick.color": ink,
            "ytick.color": ink,
            "text.color": ink,
            "axes.titlecolor": ink,
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(13.6, 11.3))
    fig.subplots_adjust(left=0.065, right=0.969, bottom=0.14, top=0.858, wspace=0.15, hspace=0.48)
    fig.text(
        0.05, 0.952, "TTT   /   Свободная симуляция из 1,6 пс истории", fontsize=21, weight="bold"
    )
    fig.text(
        0.05,
        0.921,
        "Время до 10 % атомов в кристаллических группах от четырёх атомов, пс. Подтверждение на пяти кадрах подряд.",
        fontsize=11.8,
    )
    handles = {}
    for i, (group, title) in enumerate(
        [
            ("train", "18 общих обучающих расплавов¹"),
            ("alltrain", "Все 58 расплавов медленной модели"),
            ("blind", "Отдельная проверка на 24 расплавах²"),
        ]
    ):
        for j, (mat, cap) in enumerate([("Ni", 198), ("Al", 98)]):
            a = axes[i, j]
            g = d[(d.group == group) & (d.material == mat)].sort_values("T_K")
            a.set_title(f"{mat}   ·   {title}", loc="left", pad=9, fontsize=12)
            a.set_axisbelow(True)
            a.grid(axis="y", color="#dce6ee", lw=0.8)
            a.tick_params(length=0, pad=6)
            a.set_ylim(0, cap * 1.07)
            a.set_yticks(range(0, cap + 3, 50 if mat == "Ni" else 25))
            a.axhline(cap, lw=1, color="#8497a7", ls=":")
            for key, label, color, style in [
                ("conditional", "Исходный оператор", "#bb5c38", "--"),
                ("coupled", "Связанные поля", "#00817b", "-"),
                ("md", "Молекулярная динамика", ink, "-"),
            ]:
                r = g[g.variant == key]
                if r.empty:
                    continue
                (h,) = a.plot(
                    r.T_K, r.time, linestyle=style, color=color, lw=2.1, marker="o", ms=5.5
                )
                handles[label] = h
                if key == "md":
                    missing = r[r.events == 0]
                    a.scatter(
                        missing.T_K,
                        missing.time,
                        s=68,
                        facecolor="white",
                        edgecolor=ink,
                        marker="^",
                        linewidth=1.6,
                        zorder=6,
                    )
                    a.set_xticks(r.T_K)
                    if len(r) > 7:
                        a.tick_params(axis="x", labelrotation=32, labelsize=9.4)
                if i == 2:
                    a.set_xlabel("Температура, К")
    fig.legend(
        list(handles.values())[::-1],
        list(handles)[::-1],
        loc="center",
        bbox_to_anchor=(0.5, 0.893),
        frameon=False,
        ncol=3,
        fontsize=11.7,
        handlelength=3.5,
        columnspacing=3.2,
    )
    fig.text(
        0.05,
        0.059,
        "¹ Верхний ряд показывает общие обучающие расплавы. Для связанной модели использованы 18 локальных и 58 глобальных траекторий.",
        fontsize=10,
    )
    fig.text(
        0.05,
        0.037,
        "² Внизу на температуру приходится 1 МД для Ni и 2 для Al. На каждый расплав приходится 3 обучения × 8 генераций.",
        fontsize=10,
    )
    fig.text(
        0.05,
        0.015,
        "В среднее для незавершённых траекторий входит граница окна в 198 пс для Ni или 98 пс для Al. Пустой треугольник — ни одного события МД.",
        fontsize=10,
    )
    fig.savefig(OUT / "curves.png", dpi=128, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
