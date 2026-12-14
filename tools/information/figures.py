"""Static reports; plots use only the held-out tables."""

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tools.information.compare import PRIMARY, REPORT

INK = "#142e46"
TEAL = "#007d72"
BLUE = "#2669b3"
RED = "#b54223"
GOLD = "#b47411"
GRAY = "#57718a"
LIGHT = "#e2eaf0"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": LIGHT,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": GRAY,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "axes.axisbelow": True,
        "grid.color": LIGHT,
        "grid.linewidth": 0.8,
    }
)
STAGES = [
    ("0_T_age_V", 0, "Температура, возраст, объём"),
    ("1_atoms", 0, "Поля и атомные признаки"),
    ("2_fields", 0, "Сферические поля"),
    ("3_state", 0, "После энкодера"),
    ("4_state", 16, "Через 1,6"),
    ("4_state", 80, "Через 8"),
    ("4_state", 320, "Через 32"),
    ("5_decode", 320, "Декодирование на 32"),
    ("6_direct_joint", 0, "Детектор в симуляции"),
    ("6_probe_joint", 0, "Прогноз по всей симуляции"),
]


def table(name):
    return pd.read_csv(REPORT / (name + ".csv"))


def num(x, k=2):
    return f"{x:.{k}f}".replace(".", ",")


def main_panel():
    scores = table("scores")
    rows = []
    for m, tag in PRIMARY.items():
        d = scores[
            (scores.material == m)
            & (((scores.model == tag) & (scores.draw == "mean4")) | (scores.model == "input"))
        ]
        d = d[d.physical == (d.level == "0_T_age_V")].set_index(["level", "lag"])
        rows.append(d.loc[[(a, b) for a, b, _ in STAGES]])
    return rows


def head(fig, title, subtitle):
    fig.text(0.035, 0.946, title, weight="bold", fontsize=19, va="center")
    fig.text(0.035, 0.886, subtitle, color=GRAY, fontsize=11.5, va="center")


def save(fig, key):
    fig.savefig(REPORT / (key + ".png"), dpi=135, facecolor="white")
    plt.close(fig)


def where():
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 6.6))
    head(
        fig,
        "Где впервые соберётся устойчивая группа из 30 или более атомов?",
        "Ранг её будущего положения среди 512 центров. Случайный выбор даёт 0,50. Полосы показывают 95% интервалы по расплавам.",
    )
    fig.subplots_adjust(left=0.244, right=0.953, bottom=0.152, top=0.76, wspace=0.27)
    for j, (ax, m, d) in enumerate(zip(axs, PRIMARY, main_panel())):
        ax.set_title(f"{m}   ·   {d.events.iloc[0]} из {d.n.iloc[0]}", loc="left", fontsize=14)
        ax.axvspan(0.45, 0.5, color="#f7f9fb")
        ax.axhspan(2.5, 6.5, color="#eaf4fb")
        for y in [2.5, 6.5, 7.5]:
            ax.axhline(y, color=LIGHT, lw=1)
        ax.axvline(0.5, color=GRAY, lw=1.1, ls="--")
        ax.set_yticks(range(len(d)), [s[-1] for s in STAGES] if j == 0 else [""] * len(d))
        ax.tick_params(axis="y", pad=12)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8], ["0,50", "0,60", "0,70", "0,80"])
        ax.set_xlim(0.43, 0.865)
        ax.set_ylim(len(d) - 0.5, -0.5)
        ax.grid(axis="x")
        for i, r in enumerate(d.itertuples()):
            c = GRAY if i == 0 else TEAL if i < 3 else BLUE if i < 7 else RED if i == 8 else INK
            ax.plot(
                [r.site_lo, r.site_hi], [i, i], color=c, alpha=0.72, lw=2.2, solid_capstyle="round"
            )
            ax.plot(r.site, i, "o", ms=7, color=c, mec="white", mew=0.7)
            ax.text(
                1.01,
                i,
                num(r.site, 3),
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=10,
                color=c,
            )
    fig.text(
        0.035,
        0.052,
        "Время по Ni и Al в пс, по LJ в τ. В каждой колонке указаны число событий и число расплавов. Положение оценивается только при событии в МД.",
        color=GRAY,
        fontsize=10,
    )
    save(fig, "site")


def errors():
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 6.6))
    head(
        fig,
        "Вероятность и время первого события",
        "Слева ошибка Брайера, справа средняя абсолютная ошибка времени. Для обеих метрик меньшее значение лучше.",
    )
    fig.subplots_adjust(left=0.24, right=0.973, bottom=0.15, top=0.725, wspace=0.17)
    for j, (ax, m, d) in enumerate(zip(axs, PRIMARY, main_panel())):
        ax.set_title(
            f"{m}   ·   " + ("60 τ" if m == "LJ" else "96 пс"), fontsize=14, loc="left", pad=32
        )
        ax.set_yticks(range(len(d)), [s[-1] for s in STAGES] if j == 0 else [""] * len(d))
        ax.tick_params(axis="y", pad=12)
        ax.set_xticks([])
        ax.set_xlim(0, 1.04)
        ax.set_ylim(len(d) - 0.5, -0.5)
        ax.spines["bottom"].set_visible(False)
        for offset, label, c in [
            (0, "Брайер", BLUE),
            (0.55, "MAE, " + ("τ" if m == "LJ" else "пс"), TEAL),
        ]:
            ax.text(offset, 1.023, label, transform=ax.transAxes, color=c, weight="bold")
        for i, r in enumerate(d.itertuples()):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f2f6f9")
            for x, v, c, ref, k in [
                (0, r.brier, BLUE, 0.32, 3),
                (0.55, r.mae, TEAL, 8 if m == "LJ" else 32, 1),
            ]:
                w = 0.26 * v / ref
                ax.barh(i, w, left=x, height=0.42, color=c)
                ax.text(x + 0.46, i, num(v, k), va="center", ha="right", color=INK, fontsize=10.6)
    fig.text(
        0.035,
        0.052,
        "При отсутствии события время ограничено концом доступного окна. Масштаб полос времени для LJ отдельный. Все прогнозы сделаны из начальной истории.",
        color=GRAY,
        fontsize=10,
    )
    save(fig, "errors")


def lj():
    fig, axs = plt.subplots(1, 2, figsize=(13.2, 6.1))
    head(
        fig,
        "LJ  ·  Соседние изменения локального порядка теряют связь",
        "Корреляция двух последовательных приращений |q₆|. Справа показан временной спектр тех же приращений за первые 8 τ.",
    )
    fig.subplots_adjust(left=0.075, right=0.963, bottom=0.255, top=0.74, wspace=0.25)
    data = table("replay_by_T").query("material=='LJ' and channel=='q6'")
    spec = table("replay").query("material=='LJ' and channel=='q6'")
    ax, bx = axs
    ax.set_title("Корреляция при шаге 0,1 τ", loc="left", fontsize=14)
    bx.set_title("Доля мощности в полосе, %", loc="left", fontsize=14)
    ax.axhline(0, color=GRAY, ls="--", lw=1)
    for tag, kind, c, marker, label in [
        ("native", "md", INK, "o", "Исходная МД"),
        ("native", "common", BLUE, "s", "МД через код, общий шум"),
        ("native", "iid", TEAL, "D", "МД через код, свежий шум"),
        ("native", "sim", RED, "o", "Свободная симуляция"),
        ("native_ou", "sim", GOLD, "^", "С коррелированным шумом"),
    ]:
        d = data[(data.model == tag) & (data.kind == kind)].sort_values("temperature")
        assert len(d) == 8
        ax.plot(d.temperature, d.d1, color=c, marker=marker, lw=2, ms=5.8, label=label)
        r = spec[(spec.model == tag) & (spec.kind == kind)].iloc[0]
        bx.plot(
            np.arange(5),
            [r[f"omega{i}"] * 100 for i in range(5)],
            color=c,
            marker=marker,
            lw=2,
            ms=5.8,
        )
    ax.set_xticks([0, 0.15, 0.30, 0.45, 0.6, 0.75], ["0", "0,15", "0,30", "0,45", "0,60", "0,75"])
    ax.set_yticks([-0.1, 0, 0.1, 0.2, 0.3, 0.4], ["−0,1", "0", "0,1", "0,2", "0,3", "0,4"])
    ax.set_xlabel("Приведённая температура T*", labelpad=9)
    bx.set_xticks(range(5), [f"{i}–{i + 1}" for i in range(5)])
    bx.set_xlabel("Частота, τ⁻¹", labelpad=9)
    for sub in axs:
        sub.grid(axis="y")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        frameon=False,
        ncol=3,
        fontsize=10.7,
    )
    save(fig, "lj_memory")


if __name__ == "__main__":
    where()
    errors()
    lj()
