"""Spatial localization and directly paired memory interventions on held-out melts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import numpy as np
from tools.spatial.score import OUT

INK = "#142e49"
TEAL = "#007b73"
GOLD = "#b45a30"
SLATE = "#536e8a"
BASE = 100 * 51 / 512


def style():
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


def bars():
    style()
    scores = pd.read_csv(OUT / "scores.csv")
    s = scores[(scores.event == "growing") & (scores.scope == "all") & (scores.target == "birth")]
    eff = pd.read_csv(OUT / "effect.csv")
    more = pd.read_csv(OUT / "decomposition.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.6), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.954, top=0.75, bottom=0.235, wspace=0.61)
    fig.text(0.04, 0.925, "Где появится растущий зародыш", weight="bold", fontsize=21)
    fig.text(
        0.04,
        0.858,
        "Доля массы зародыша в 51 из 512 центров с наибольшим прогнозом. Случайное размещение даёт 9,96 %.",
        fontsize=12,
    )
    a, b = axes
    for ax in axes:
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    a.grid(axis="y", color="#dce6ee", lw=0.8)
    x = np.arange(3)
    for step, method, name, color in [
        (-0.185, "ensemble", "Свободная симуляция", TEAL),
        (0.185, "orient", "Порядок в истории", SLATE),
    ]:
        t = s[s.method == method].set_index("mode").loc[["free", "recent80", "recent16"]]
        v = 100 * t.capture
        a.bar(x + step, v, 0.34, color=color, label=name)
        a.errorbar(
            x + step,
            v,
            yerr=np.stack([v - 100 * t.cap_lo, 100 * t.cap_hi - v]),
            fmt="none",
            ecolor=INK,
            elinewidth=1.1,
            capsize=3,
        )
        for k, r in enumerate(t.itertuples()):
            a.text(
                x[k] + step,
                100 * r.cap_hi + 2.6,
                f"{r.capture * 100:.1f}".replace(".", ","),
                ha="center",
                weight="bold",
                fontsize=10,
            )
    a.axhline(BASE, color=GOLD, lw=1.8, ls="--")
    a.set_ylim(0, 94)
    a.set_xticks(
        x, ["От начала¹\n39 расплавов", "За 8 пс\n37 расплавов", "За 1,6 пс\n39 расплавов"]
    )
    a.set_title("Локализация, %", loc="left", pad=14)
    a.legend(frameon=False, loc="upper left", fontsize=10)
    b.set_title("Сдвиг памяти за 8 пс, %", loc="left", pad=14)
    b.grid(axis="x", color="#dce6ee", lw=0.8)
    data = pd.concat([eff, more[more.method != "full"]])
    labels = {
        "full": "Без сдвига",
        "fast": "Быстрые угловые\nпризнаки",
        "length_all": "Длины векторов\nпамяти",
        "direction_all": "Направления\nвекторов памяти",
        "both_six": "Только блок ℓ = 6\nв памяти",
        "memory": "Вся угловая\nпамять",
    }
    vals = 100 * data[data.lead_ps == 8].set_index("method").loc[list(labels)].capture
    b.barh(np.arange(len(vals)), vals, color=[TEAL, SLATE, SLATE, SLATE, GOLD, GOLD], height=0.62)
    b.set_yticks(np.arange(len(vals)), list(labels.values()), fontsize=10)
    b.invert_yaxis()
    b.set_xlim(0, 58)
    b.set_xticks([0, 10, 20, 30, 40, 50])
    b.axvline(BASE, color=GOLD, lw=1.6, ls="--", zorder=1)
    for j, value in enumerate(vals):
        b.text(
            value + 1, j, f"{value:.1f}".replace(".", ","), va="center", weight="bold", fontsize=10
        )
    fig.text(
        0.04,
        0.105,
        "¹ Прогноз после первых 1,6 пс. Медиана времени до события — 44,8 пс. При коротких прогнозах история заканчивается ближе к событию.",
        fontsize=10.4,
    )
    fig.text(
        0.04,
        0.062,
        "Группа от 30 атомов прослежена до 100 атомов на протяжении 1 пс. Усики — 95 % интервал по повторным выборкам расплавов.",
        fontsize=10.4,
    )
    fig.text(
        0.04,
        0.019,
        "Сдвиг на полкоробки по трём осям в начальном состоянии. Веса и шум одинаковые. Пунктир показывает случайный уровень.",
        fontsize=10.4,
    )
    fig.savefig(OUT / "locations.png", dpi=132, facecolor="white")
    plt.close(fig)


def slices():
    style()
    frames = pd.read_csv(OUT / "per_melt.csv")
    f = frames[
        (frames.event == "growing") & (frames.target == "birth") & (frames.method == "ensemble")
    ]
    cases = f.pivot(index="parent", columns="mode", values="capture").dropna()
    mats = f.set_index("parent").material.to_dict()
    fig, axes = plt.subplots(2, 5, figsize=(14, 7.15))
    fig.subplots_adjust(left=0.057, right=0.96, top=0.79, bottom=0.16, hspace=0.48, wspace=0.15)
    fig.text(
        0.04, 0.926, "Место зарождения   /   Срез через максимум МД", fontsize=20, weight="bold"
    )
    fig.text(
        0.04,
        0.868,
        "Цвет показывает относительную массу в пределах карты. Рамка отмечает центр с наибольшей массой зародыша в МД.",
        fontsize=11.2,
    )
    palette = LinearSegmentedColormap.from_list(
        "mass", ["#f0f5f7", "#9bd6ce", "#278d89", "#00525f", "#102d46"]
    )
    with np.load(OUT / "maps.npz") as a:
        for i, mat in enumerate(["Ni", "Al"]):
            s = cases.loc[[p for p in cases.index if mats[p] == mat]]
            p = (s - s.median()).abs().sum(1).idxmin()
            meta = f[f.parent == p].iloc[0]
            print("Example", mat, p, meta.source)

            def get(mode, name):
                mask = (a["parent"] == p) & (a["mode"] == mode) & (a["event"] == "growing")
                assert mask.sum() == 1
                return a[name][mask][0].reshape(8, 8, 8)

            rows = [
                get("free", "target"),
                get("free", "ensemble"),
                get("recent80", "ensemble"),
                get("recent16", "ensemble"),
                get("recent80", "orient"),
            ]
            x, y, z = np.unravel_index(rows[0].argmax(), (8, 8, 8))
            titles = [
                "Атомная МД",
                f"За {meta.onset_ps:.1f} пс".replace(".", ","),
                "За 8 пс",
                "За 1,6 пс",
                "Порядок за 8 пс",
            ]
            for j, (ax, arr) in enumerate(zip(axes[i], rows)):
                ax.set_title(titles[j], fontsize=11, pad=9)
                planar = arr[:, :, z].T
                ax.imshow(
                    planar,
                    origin="lower",
                    vmin=arr.min(),
                    vmax=arr.max(),
                    cmap=palette,
                    interpolation="nearest",
                )
                ax.add_patch(
                    Rectangle(
                        (x - 0.46, y - 0.46), 0.92, 0.92, fill=False, edgecolor="#ef762f", lw=2.2
                    )
                )
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(
                        f"{mat} · {int(meta.T_K)} К", fontweight="bold", color=INK, fontsize=12
                    )
                if j in (1, 2, 3):
                    frac = 100 * s.loc[p, ["free", "recent80", "recent16"][j - 1]]
                    ax.set_xlabel(f"{frac:.1f} %".replace(".", ","), color=INK, labelpad=5)
    fig.text(
        0.04,
        0.063,
        "Для каждого материала выбран расплав с наименьшим суммарным отклонением от медианы по трём горизонтам.",
        fontsize=10.4,
    )
    fig.text(
        0.04,
        0.025,
        "Под прогнозом указана доля массы в верхних 10 % центров по всему объёму. Цвета нормированы отдельно для каждой трёхмерной карты.",
        fontsize=10.4,
    )
    fig.savefig(OUT / "slices.png", dpi=126, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    bars()
    slices()
