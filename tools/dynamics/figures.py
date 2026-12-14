"""Static figures. Run on the same host as the aggregate tables."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, FuncFormatter
from tools.dynamics.order_report import REPORT
from fibwm.data import check_clock

ink = "#19334a"
blue = "#2965af"
teal = "#008877"
red = "#bd4737"
gold = "#c58118"
violet = "#74569f"
grey = "#667a89"
grid = "#dee6ed"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titleweight": "bold",
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "axes.edgecolor": grid,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": grid,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "lines.linewidth": 2.4,
        "lines.markersize": 6,
        "legend.fontsize": 10,
    }
)


def read(name):
    return pd.read_csv(REPORT / (name + ".csv"))


def begin(w, h, title, sub):
    fig = plt.figure(figsize=(w, h))
    fig.text(0.05, 0.955, title, fontsize=19, weight="bold", va="top")
    fig.text(0.05, 0.955 - 0.47 / h, sub, fontsize=11, color=grey, va="top")
    return fig


def finish(fig, key, foot):
    fig.text(0.05, 0.029, foot, fontsize=10, color=grey, va="bottom")
    fig.savefig(REPORT / (key + ".png"), dpi=140, facecolor="white")
    plt.close(fig)


def pct(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y")


def comma(v):
    return f"{v:.3f}".replace(".", ",")


def ni():
    fig = begin(
        13.2,
        9.3,
        "Никель   /   Порядок в жидкости вокруг растущей группы",
        "Сверху показан один расплав при 850 К. Внизу — статистика по первым устойчивым группам ≥ 30 атомов.",
    )
    g = fig.add_gridspec(
        2,
        3,
        left=0.07,
        right=0.97,
        top=0.81,
        bottom=0.15,
        hspace=0.48,
        wspace=0.31,
        height_ratios=[1.05, 1],
    )
    (path,) = Path("fate/section").glob("*.npz")
    with np.load(path) as z:
        check_clock(z["ticks"], z["md_step_ps"])
        data = z["example"]
        assert z["offsets"].tolist() == [-80, -16, 0, 16]
    colors = ["#c0cbd3", teal, red]
    for i, title in enumerate(["За 8 пс", "За 1,6 пс", "Достигнут порог 30 атомов"]):
        ax = fig.add_subplot(g[0, i])
        x, y, h, st, pre, _, ids = data[i].T
        use = (abs(h) <= 2.5) & (abs(x) < 14.0) & (abs(y) < 14.0)
        label = np.where(np.isin(st, [1, 2, 3]), 2, pre.astype(int))
        for k, c in enumerate(colors):
            m = use & (label == k) & ((st == 0) | (k == 2))
            ax.scatter(
                x[m], y[m], s=42 if k != 2 else 55, color=c, edgecolor="white", lw=0.4, zorder=k + 1
            )
        m = use & (ids == 1)
        ax.scatter(x[m], y[m], s=92, facecolors="none", edgecolor=ink, lw=1.2, zorder=6)
        ax.set(xlim=(-14, 14), ylim=(-14, 14), aspect="equal", xticks=[], yticks=[])
        ax.set_facecolor("#f6f8fa")
        ax.set_title(title, pad=7)
        if i == 0:
            ax.plot([-13, -8], [-12.6, -12.6], lw=2.7, c=ink)
            ax.text(-10.5, -11.6, "5 Å", ha="center", size=9)
    handles = [
        Line2D([], [], ls="", marker="o", ms=9, color=c, label=s)
        for c, s in zip(colors, ["Остальная жидкость", "Прекурсор", "Кристалл по PTM"])
    ]
    handles.append(
        Line2D(
            [], [], ls="", marker="o", color=ink, ms=10, mfc="none", label="Атомы выбранной группы"
        )
    )
    fig.legend(handles=handles, ncol=4, loc="center", bbox_to_anchor=(0.50, 0.865))
    ax = fig.add_subplot(g[1, 0])
    x = (
        read("before_pairs")
        .query(
            "level==30 and minimum==3 and scope=='all' and pop=='liquid' and material=='Ni' and metric=='pre'"
        )
        .sort_values("lag", ascending=False)
    )
    ax.set_title("Доля прекурсора до события", loc="left", fontsize=12, pad=12)
    ax.plot(range(6), x["first"], "o-", c=teal, label="Будущая группа")
    ax.plot(range(6), x.other, "o-", c=grey, label="Остальная жидкость")
    ax.set_xticks(range(6), ["16", "8", "4", "1,6", "0,4", "0,1"])
    ax.set_xlabel("Время до события, пс", labelpad=7)
    pct(ax)
    ax.legend(loc="lower right", bbox_to_anchor=(1.03, -0.02))
    ax = fig.add_subplot(g[1, 1])
    x = (
        pd.read_csv(REPORT / "shells.csv.gz")
        .query("level==30 and material=='Ni'")
        .groupby("layer")
        .mean(numeric_only=True)
    )
    ax.set_title("Доля прекурсора в слоях", loc="left", fontsize=12, pad=12)
    ax.plot(range(5), x.pre, "o-", c=teal, label="Исходный критерий")
    ax.plot(range(5), x.masked, "s--", c=blue, label="Без связей с PTM")
    ax.set_xticks(range(5), ["≤1", "1–1,5", "1,5–2", "2–3", ">3"])
    ax.set_xlabel("Расстояние до группы / 3,2 Å", labelpad=7)
    pct(ax)
    ax.legend(loc="upper right", bbox_to_anchor=(1.04, 1.02))
    ax = fig.add_subplot(g[1, 2])
    x = (
        read("incorporation")
        .query("age==0 and material=='Ni' and key=='masked'")
        .sort_values("lag")
    )
    ax.set_title("Включение в ту же группу", loc="left", fontsize=12, pad=12)
    ax.axhline(1, color=grey, ls="--", lw=1.3)
    ax.errorbar(
        range(3), x.rr, yerr=[x.rr - x.lo, x.hi - x.rr], color=blue, fmt="o", capsize=5, ms=8
    )
    ax.set_xticks(range(3), ["0,4", "1,6", "8"])
    ax.set(xlim=(-0.48, 2.48), ylim=(0.6, 3))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×".replace(".", ",")))
    ax.set_xlabel("Время после события, пс", labelpad=7)
    ax.grid(axis="y")
    for j, row in enumerate(x.itertuples()):
        ax.text(
            j,
            row.hi + 0.09,
            f"{row.rr:.2f}×".replace(".", ","),
            ha="center",
            color=blue,
            weight="bold",
        )
    finish(
        fig,
        "ni_precursor",
        "Срез толщиной 5 Å центрирован на группе в момент события. Один и тот же участок в трёх кадрах.\nСправа внизу — относительный риск в первом слое с поправкой на расстояние, без связей с PTM. Интервалы 95 % по расплавам.",
    )


def maps():
    fig = begin(
        12.4,
        6.4,
        "Никель   /   Что сохраняет информационное горлышко",
        "Новая модель. Внешнее считывание обучалось на начальных кадрах других расплавов. Случайное ранжирование даёт AUC 0,5.",
    )
    g = fig.add_gridspec(
        1, 2, left=0.166, right=0.955, bottom=0.23, top=0.727, wspace=0.66, width_ratios=[1, 1.18]
    )
    ax = fig.add_subplot(g[0, 0])
    a = (
        read("maps_blind_summary")
        .query(
            "material=='Ni' and mode=='all' and signal=='liquid' and point=='start' and metric=='auc'"
        )
        .set_index("code")
    )
    ax.set_title("Исходный расплав", loc="left", pad=16)
    labels = ["Скаляры", "Все поля", "Быстрый код", "Весь код", "Декодер"]
    for i, k in enumerate(["scalar", "raw", "fast", "latent", "decode"]):
        r = a.loc[k]
        c = [grey, blue, violet, teal, ink][i]
        ax.hlines(i, 0.5, r["mean"], color=c, lw=2)
        ax.scatter(r["mean"], i, color=c, s=62)
        ax.text(r["mean"] + 0.018, i, comma(r["mean"]), va="center", size=10, weight="bold")
    ax.set_yticks(range(5), labels)
    ax.set(xlim=(0.5, 0.963), ylim=(4.5, -0.5), xlabel="AUC по картам   ·   80 расплавов")
    ax.grid(axis="x")
    ax = fig.add_subplot(g[0, 1])
    ax.set_title("Прогноз через 1,6 пс", loc="left", pad=16)
    s = read("changes_summary").query("material=='Ni' and mode=='all'")
    for k, c, title, delta in [
        ("copy", ink, "Копия", -0.20),
        ("rollout", gold, "1 траектория", 0.0),
        ("ensemble", teal, "Среднее 4", 0.20),
    ]:
        for i, (region, metric) in enumerate(
            [("whole", "auc"), ("shell", "shell_auc"), ("shell", "auc")]
        ):
            r = s[(s.region == region) & (s.metric == metric) & (s.source == k)].iloc[0]
            m = r["mean"]
            ax.errorbar(
                m,
                i + delta,
                xerr=[[m - r.lo], [r.hi - m]],
                fmt="o",
                color=c,
                label=title if i == 0 else None,
                capsize=3,
            )
    ax.set_yticks(range(3), ["Вся жидкость", "Слой или фон", "Внутри слоя"])
    ax.set(xlim=(0.69, 0.92), ylim=(2.45, -0.5), xlabel="AUC по картам   ·   52 расплава")
    ax.grid(axis="x")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=3,
        fontsize=9,
        handletextpad=0.1,
        columnspacing=0.7,
    )
    finish(
        fig,
        "ni_maps",
        "Слой или фон — отличить ближайшую к группе жидкость от далёкой. Внутри слоя — отличить прекурсор от остальной жидкости.\nДля прогноза и копии использован один и тот же декодер. Отрезки справа дают 95 % интервалы по расплавам.",
    )


def curves():
    fig = begin(
        13.2,
        8.5,
        "Время до 10 % кристаллизации   /   Свободная симуляция",
        "Среднее ограниченное время в пс. На температуру приходится 8 расплавов, по 3 обучения и 4 реализации на каждый расплав.",
    )
    g = fig.add_gridspec(
        2, 2, left=0.08, right=0.965, top=0.774, bottom=0.146, wspace=0.20, hspace=0.41
    )
    curves = read("curves").query("meter=='joint'")
    handles = []
    for j, m in enumerate(["Ni", "Al"]):
        for i, (old, new, lim) in enumerate(
            [("base", "all", "штраф KL"), ("hard", "hard_all", "16 бит на шаг")]
        ):
            ax = fig.add_subplot(g[i, j])
            d = curves[curves.material == m]
            x = d[d["mode"] == old].sort_values("temperature")
            y = d[d["mode"] == new].sort_values("temperature")
            ax.set_title(m + "    /    " + lim, loc="left", pad=9, fontsize=12)
            h = ax.plot(x.temperature, x.md10, "o-", c=ink, ms=6, label="МД · PTM", zorder=5)
            h += ax.plot(x.temperature, x.t10, "s--", c=gold, ms=5, label="Исходная модель")
            h += ax.plot(y.temperature, y.t10, "o-", c=teal, ms=5, label="Все три изменения")
            if not handles:
                handles = h
            ax.grid(axis="y")
            ax.set_ylim(0, 210 if j == 0 else 106)
            ax.set_xticks(
                [200, 425, 650, 850, 950, 1025, 1150, 1275, 1400]
                if j == 0
                else [120, 300, 450, 550, 650, 925, 1000]
            )
            ax.tick_params(axis="x", labelsize=9.5)
            if i:
                ax.set_xlabel("Температура, К")
            ax.set_ylabel("Время, пс")
    fig.legend(handles=handles, ncol=3, loc="center", bbox_to_anchor=(0.5, 0.842))
    finish(
        fig,
        "ttt",
        "Основной измеритель joint. Уровень должен удерживаться 5 кадров. Без события время ограничено 198 пс для Ni и 98 пс для Al.\nВ нижнем ряду фиксирован только бюджет оператора на одну сферу. Сравнения проводятся внутри ряда.",
    )


if __name__ == "__main__":
    ni()
    maps()
    curves()
