"""Plot measured values for the same forecast origins. No event-time interpolation."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tools.spatial.retention_report import OUT

INK = "#142e49"
TEAL = "#007b73"
GOLD = "#bf5632"
SLATE = "#536e8a"
BLUE = "#4263ab"
PURPLE = "#8554a2"


def axis(a):
    a.tick_params(length=0, pad=6)
    a.set_axisbelow(True)
    a.grid(axis="y", color="#dce6ee", lw=0.8)


def trajectory():
    d = pd.read_csv(OUT / "curves.csv")
    d = d[(d.scope == "all") & (d.condition == "full") & (d.step >= 0)]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.3))
    fig.subplots_adjust(left=0.065, right=0.969, top=0.81, bottom=0.139, hspace=0.53, wspace=0.18)
    fig.text(
        0.045, 0.941, "Что остаётся от исходной карты порядка ℓ = 6", fontsize=21, weight="bold"
    )
    fig.text(
        0.045,
        0.898,
        "Линейное восстановление исходной карты по одной реализации. Для каждого шага независимая проверка на тех же расплавах.",
        fontsize=11.6,
    )
    for a in axes.flat:
        axis(a)
    for a, window, xmax, title in [
        (axes[0, 0], "free", 16, "Начало выдержки   ·   58 расплавов"),
        (axes[0, 1], "80", 8, "За 8 пс до зарождения   ·   37 расплавов"),
    ]:
        g = d[(d.window == window) & (d.time_ps <= xmax)]
        for col, label, color, ls in [
            ("r2_latent_order", "Латентное состояние", TEAL, "-"),
            ("r2_decoded_order", "После декодера", BLUE, "-"),
            ("r2_md_order", "Кадры МД", INK, "--"),
        ]:
            a.plot(g.time_ps, g[col], color=color, lw=2.2, ls=ls, label=label)
        a.axhline(0, color=SLATE, lw=0.8)
        a.set_xlim(0, xmax)
        a.set_xticks(np.linspace(0, xmax, 9))
        a.set_ylim(
            min(
                -0.08, g[["r2_latent_order", "r2_decoded_order", "r2_md_order"]].min().min() - 0.03
            ),
            1.01,
        )
        a.set_ylabel("R²")
        a.set_xlabel("Время после истории, пс")
        a.set_title(title, loc="left", pad=12, fontsize=12.4)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.859),
        frameon=False,
        ncol=3,
        fontsize=11.3,
        columnspacing=3.0,
        handlelength=3.0,
    )
    a, b = axes[1]
    g = d[d.window == "80"]
    a.set_title(
        "Будущее место зарождения   ·   верхние 10 % центров", loc="left", pad=12, fontsize=12
    )
    for col, name, color in [
        ("cap_latent_probe", "Латентное поле", TEAL),
        ("cap_decoded_probe", "После декодера", BLUE),
        ("cap_meter", "Считыватель групп", GOLD),
    ]:
        a.plot(g.time_ps, 100 * g[col], label=name, color=color, lw=2.0)
    a.set_xlim(0, 8)
    a.set_ylim(40, 70)
    a.set_xlabel("Время после истории, пс")
    a.set_ylabel("Доля массы зародыша, %")
    a.legend(frameon=False, loc="lower left", fontsize=9.6)
    b.set_title("Что меняет локализацию через 8 пс", loc="left", pad=12, fontsize=12)
    s = pd.read_csv(OUT / "stages.csv")
    y = s[(s.stage == "onset") & (s.window == "80")].groupby("condition").cap_meter.mean()
    vals = 100 * y.loc[["full", "mean_start", "local", "mean_steps"]]
    handles = b.bar(np.arange(4), vals, width=0.65, color=[GOLD, SLATE, SLATE, SLATE])
    b.set_xticks(
        np.arange(4),
        ["Полная\nмодель", "Среднее\nна старте", "Без глобальной\nсвязи", "Среднее\nна шагах"],
        fontsize=10,
    )
    b.set_ylim(0, 70)
    b.set_ylabel("Доля массы зародыша, %")
    b.bar_label(
        handles,
        labels=[f"{v:.1f}".replace(".", ",") for v in vals],
        padding=4,
        fontsize=11,
        weight="bold",
    )
    fig.text(
        0.045,
        0.065,
        "Верхний ряд — восстановление нормы усреднённого вектора за 16 полей истории. Ноль на оси времени соответствует концу истории.",
        fontsize=10.4,
    )
    fig.text(
        0.045,
        0.032,
        "Нижний ряд — локализация по 24 реализациям на расплав. «Среднее» означает замену случайного локального кода его условным средним.",
        fontsize=10.4,
    )
    fig.savefig(OUT / "retention.png", dpi=133, facecolor="white")
    plt.close(fig)


def comparisons():
    d = pd.read_csv(OUT / "paired.csv").set_index(["window", "metric"])
    figure, (first, last) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    figure.subplots_adjust(left=0.225, right=0.97, bottom=0.237, top=0.703, wspace=0.14)
    figure.text(
        0.042,
        0.9,
        "Даёт ли динамика преимущество перед исходной картой?",
        fontsize=19,
        weight="bold",
    )
    figure.text(
        0.042,
        0.828,
        "Доля массы растущего зародыша в 51 из 512 центров с наибольшим прогнозом. Парные 95 % интервалы по расплавам.",
        fontsize=11.2,
    )
    labels = [
        "За 1,6 пс   ·   39",
        "За 8 пс   ·   37",
        "С начала   ·   39",
        "С начала, без общей\nгруппы в истории*   ·   26",
    ]
    groups = ["16", "80", "free", "free_no_shared"]
    for a, key, title, tint in [
        (first, "mean_steps_cap_meter", "Средний шаг минус штатная модель", TEAL),
        (last, "mean_steps_vs_history", "Средний шаг минус карта истории", GOLD),
    ]:
        a.set_title(title, fontsize=11.8, loc="left", pad=12)
        a.axvline(0, color=SLATE, ls="--", lw=1.1)
        a.tick_params(length=0, pad=6)
        a.set_axisbelow(True)
        a.grid(axis="x", color="#dce6ee", lw=0.8)
        a.set_ylim(3.55, -0.55)
        a.set_yticks(range(4), labels if a is first else [""] * 4)
        for i, win in enumerate(groups):
            row = d.loc[(win, key)]
            m, lo, hi = row[["mean", "lo", "hi"]] * 100
            a.errorbar(
                m, i, xerr=[[m - lo], [hi - m]], color=tint, lw=2.3, marker="o", ms=7, capsize=4
            )
            a.text(
                hi + 0.9, i, f"{m:+.1f}".replace(".", ","), fontsize=11, weight="bold", va="center"
            )
        a.set_xlim(-8, 26)
        a.set_xticks(np.arange(-5, 25, 5))
        a.set_xlabel("Разность, п.п.", labelpad=7)
    figure.text(
        0.042,
        0.067,
        "* В последнем кадре истории ни один атом будущего зародыша не входил в группу из двух и более атомов.",
        fontsize=10.4,
    )
    figure.savefig(OUT / "history.png", dpi=140, facecolor="white")
    plt.close(figure)


def time_curves():
    d = pd.read_csv(OUT / "ttt.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.7))
    fig.subplots_adjust(left=0.068, right=0.969, top=0.725, bottom=0.24, wspace=0.20)
    fig.text(0.045, 0.914, "Что происходит с TTT при подавлении шума", fontsize=20, weight="bold")
    fig.text(
        0.045,
        0.842,
        "58 расплавов вне обучения. Ограниченное среднее время до 10 % кристаллической массы, пс.",
        fontsize=11.6,
    )
    for a, mat, cap in zip(axes, ["Ni", "Al"], [198, 98]):
        axis(a)
        for key, label, color, ls in [
            ("md", "МД", INK, "-"),
            ("full", "Полная модель", TEAL, "-"),
            ("mean_start", "Среднее на старте", BLUE, "--"),
            ("mean_steps", "Среднее на шагах", GOLD, "--"),
        ]:
            g = d[(d.level == 0.1) & (d.material == mat) & (d.method == key)].sort_values("T_K")
            a.plot(
                g.T_K,
                g.time,
                color=color,
                ls=ls,
                label=label,
                lw=2.1,
                marker="o",
                ms=5 if key != "mean_start" else 4,
            )
        a.set_title(mat, loc="left", fontsize=12.5)
        a.axhline(cap, lw=0.8, color=SLATE, ls=":")
        a.set_ylim(0, cap * 1.07)
        a.set_xticks(g.T_K)
        if mat == "Ni":
            a.tick_params(axis="x", labelrotation=32, labelsize=9.5)
        a.set_xlabel("Температура, К")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.52, 0.782),
        frameon=False,
        ncol=4,
        fontsize=10.7,
        columnspacing=2.7,
        handlelength=3.0,
    )
    fig.text(
        0.045,
        0.051,
        "При отсутствии события учитывается граница окна в 198 пс для Ni или 98 пс для Al. Температура используется только при анализе.",
        fontsize=10.5,
    )
    fig.savefig(OUT / "noise_ttt.png", dpi=130, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b9ccdb",
            "axes.titleweight": "bold",
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.titlecolor": INK,
        }
    )
    trajectory()
    comparisons()
    time_curves()
