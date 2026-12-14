"""Make a static TTT and information-budget comparison from report.py outputs."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("summary")
INK = "#162c46"
TEAL = "#00807a"
ORANGE = "#c8522c"
GRAY = "#6e8197"
NAMES = {
    "md": "МД",
    "meter_md": "Считыватель на МД",
    "joint": "Независимый prior",
    "conditional": "Условный prior",
    "fast": "Без медленной памяти",
}
COLORS = dict(zip(NAMES, [INK, GRAY, ORANGE, TEAL, "#8154a4"]))


def figure():
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#b9ccdb",
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
        }
    )
    d = pd.read_csv(OUT / "ttt.csv")
    d = d[d.level == 0.1]
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.835, bottom=0.13, hspace=0.58, wspace=0.23)
    fig.text(
        0.055, 0.949, "Сферическая Tri-IB   /   Где возникает минимум TTT", size=20, weight="bold"
    )
    fig.text(
        0.055,
        0.912,
        "Доля атомов в группах от 4 атомов достигает 10 % на пяти кадрах подряд. Два независимых расплава на температуру.",
        size=11,
    )
    for a in ax.flat:
        a.grid(axis="y", color="#dce6ee", lw=0.8)
        a.tick_params(length=0, pad=6)
        a.set_axisbelow(True)
    for a, mat, cap in zip(ax[0], ["Ni", "Al"], [198, 98]):
        for key in NAMES:
            y = d[(d.variant == key) & (d.material == mat)].sort_values("T_K")
            a.plot(
                y.T_K,
                y.restricted_time,
                ls="--" if key in ("fast", "meter_md") else "-",
                marker="s" if key == "meter_md" else "o",
                label=NAMES[key],
                color=COLORS[key],
                lw=2.3 if key != "meter_md" else 1.5,
                ms=5 if key != "meter_md" else 8,
                markerfacecolor="white" if key in ("meter_md", "fast") else COLORS[key],
                zorder=4 if key == "md" else 2,
            )
        a.set_xticks(y.T_K)
        a.axhline(cap, lw=1, color=GRAY, ls=":")
        a.set_ylim(0, cap * 1.07)
        a.set_title(mat + "   ·   среднее время до порога, пс", loc="left", pad=10)
        a.set_xlabel("Температура, К")
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.51, 0.877),
        ncol=5,
        frameon=False,
        fontsize=10.4,
        columnspacing=1.6,
    )
    rates = pd.read_csv(OUT / "models.csv").set_index("variant")
    a = ax[1, 0]
    x = np.arange(2)
    a.set_title("Стоимость шага на общей шкале KL", loc="left", pad=10)
    for shift, key in [(-0.175, "joint"), (0.175, "conditional")]:
        b = a.bar(
            x + shift, rates.loc[key, ["independent", "persistence"]], 0.32, color=COLORS[key]
        )
        a.bar_label(b, fmt="%.1f", padding=3, fontsize=11)
    a.set_ylim(0, 190)
    a.set_ylabel("бит / центр / шаг")
    a.set_xticks(x, ["При независимом prior", "При условном prior"])
    a = ax[1, 1]
    a.set_title("Доля траекторий, достигших порога", loc="left", pad=10)
    for i, key in enumerate(["md", "joint", "conditional", "fast"]):
        y = d[d.variant == key].groupby("material")[["events", "paths"]].sum().loc[["Ni", "Al"]]
        b = a.bar(x + (i - 1.5) * 0.198, 100 * y.events / y.paths, width=0.18, color=COLORS[key])
        a.bar_label(b, labels=[f"{v:.0f}%" for v in b.datavalues], padding=3, fontsize=10)
    a.set_ylim(0, 116)
    a.set_yticks([0, 25, 50, 75, 100])
    a.set_xticks(x, ["Ni", "Al"])
    a.set_ylabel("Доля, %")
    fig.text(
        0.055,
        0.052,
        "Без события учитывается последний проверяемый момент (пунктир) — 198 пс для Ni и 98 пс для Al. Время от конца истории.",
        fontsize=10,
    )
    fig.text(
        0.055,
        0.027,
        "По 6 траекторий МД и 144 генерации на материал и вариант. KL за первые 8 пс пересчитан для двух prior на одних и тех же состояниях.",
        fontsize=10,
    )
    fig.savefig(OUT / "curves.png", dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    figure()
