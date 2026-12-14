"""Static diagnostics for the held-out kinetic panel."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from tools.fate.summarize import OUT


INK = "#182c46"
GRAY = "#50647b"
DARK = "#163e68"
GREEN = "#008577"
ORANGE = "#ce5a21"
PURPLE = "#8556a8"
LINE = "#d8e2ed"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": GRAY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": LINE,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def save(fig, name):
    fig.savefig(
        OUT / f"{name}.png", dpi=145, facecolor="white", bbox_inches="tight", pad_inches=0.2
    )
    plt.close(fig)


def head(fig, title, note):
    fig.text(0.025, 0.955, title, fontsize=19, weight="bold")
    fig.text(0.026, 0.90, note, color=GRAY, fontsize=11.2)


def matched():
    d = pd.read_csv(OUT / "matched.csv")
    v = d[(d.landmark == "five") & (d.meter != "spatial")]
    order = ["md", "read", "base", "local", "flat16", "time16", "thermal16"]
    names = [
        "МД по атомам",
        "МД через измеритель",
        "Базовая модель",
        "Без медленной связи",
        "flat16",
        "time16",
        "thermal16",
    ]
    columns = [("Ni", "cold"), ("Ni", "middle"), ("Al", "cold"), ("Al", "middle")]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.6))
    fig.subplots_adjust(left=0.195, right=0.98, bottom=0.18, top=0.75, wspace=0.10)
    head(
        fig,
        "Что происходит после подтверждения 5 % кристаллизации",
        "Одинаковые старты из МД  ·  80 шагов по 0,1 пс  ·  24 продолжения каждой модели на расплав",
    )
    for j, (ax, metric, title, top, colors) in enumerate(
        zip(
            axes,
            ["reach10", "excess80"],
            ["Дошли до 10 % за 8 пс, %", "Избыток порядка в исходном месте, атомы"],
            [100, 50],
            [["#f0f5fb", "#7ab0dc", "#0c4275"], ["#eef8f3", "#6bbdb0", "#005c56"]],
        )
    ):
        table = v.pivot(index="mode", columns=["material", "band"], values=metric)
        x = table.reindex(index=order, columns=columns).to_numpy() * (
            100 if metric == "reach10" else 1
        )
        palette = LinearSegmentedColormap.from_list("vals", colors)
        ax.imshow(x, cmap=palette, aspect="auto", vmin=0, vmax=top)
        ax.set_xticks(
            range(4),
            [
                "Ni · холод\n8 стартов",
                "Ni · внутри\n41 старт",
                "Al · холод\n5 стартов",
                "Al · внутри\n30 стартов",
            ],
            fontsize=10,
        )
        ax.xaxis.tick_top()
        ax.set_yticks(range(7), names if j == 0 else [""] * 7, fontsize=11)
        ax.set_title(title, pad=40, fontsize=13, color=INK, weight="bold")
        ax.axvline(1.5, color="white", lw=3)
        ax.axhline(1.5, color="white", lw=3)
        for (r, c), y in np.ndenumerate(x):
            ax.text(
                c,
                r,
                f"{y:.1f}".replace(".", ","),
                ha="center",
                va="center",
                fontsize=12,
                color="white" if y / top > 0.65 else INK,
                weight="bold" if r in (0, 2) else "normal",
            )
    fig.text(
        0.026,
        0.091,
        "Холод — 200 и 275 К у Ni, 120 и 180 К у Al. Внутри — шесть температур исходного диапазона каждого металла.",
        fontsize=10.4,
        color=GRAY,
    )
    fig.text(
        0.026,
        0.043,
        "Справа показана разность между областью у крупнейшей группы и смещённой областью через 8 пс. Измеритель — joint.",
        fontsize=10.4,
        color=GRAY,
    )
    save(fig, "matched")


def line(ax, x, y, color, label, style="-", marker="o"):
    return ax.plot(
        x, y, style, color=color, lw=2, marker=marker, ms=5, mec="white", mew=0.7, label=label
    )[0]


def style(ax):
    ax.grid(axis="y", color=LINE, alpha=0.75, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9.5)


def kinetics():
    v = pd.read_csv(OUT / "kinetics.csv")
    fig, axes = plt.subplots(3, 3, figsize=(13.8, 9.3))
    fig.subplots_adjust(left=0.085, right=0.98, top=0.79, bottom=0.135, wspace=0.22, hspace=0.39)
    head(
        fig,
        "Как часто появляются, сохраняются и растут упорядоченные группы",
        "МД  ·  2048 атомов  ·  160 расплавов металлов и 192 расплава LJ  ·  до первого подтверждённого входа в 5 %",
    )
    for j, label in enumerate(
        [
            "Группы от 8 атомов за единицу времени",
            "Сохранение через 1,6 единицы, %",
            "Рост до 30 атомов за 8 единиц, %",
        ]
    ):
        axes[0, j].set_title(label, fontsize=11.2, weight="bold", pad=13, color=INK)
    for row, mat in enumerate(["Ni", "Al", "LJ"]):
        d = v[(v.material == mat) & (v["sample"] == "all")].sort_values("temperature")
        x = d.temperature.to_numpy()
        left, mid, right = axes[row]
        for ax in axes[row]:
            style(ax)
            ax.set_xlim(x.min() * 0.9, x.max() * 1.04)
            ax.set_xlabel("T*, приведённая" if mat == "LJ" else "Температура, К", fontsize=9.5)
            if mat == "LJ":
                ax.set_xscale("log")
                ax.set_xticks(
                    [0.001, 0.01, 0.1, 0.4, 0.84], ["0,001", "0,01", "0,1", "0,4", "0,84"]
                )
                ax.minorticks_off()
        left.set_ylabel(
            mat + "  ·  " + ("1/τ" if mat == "LJ" else "1/пс"),
            weight="bold",
            color=INK,
            fontsize=12,
        )
        line(left, x, d.entry8_rate, DARK, "Входы")
        left.set_ylim(bottom=-0.05 * d.entry8_rate.max())
        lines = []
        for key, color, label, ls, m in [
            ("alive16", DARK, "Непрерывная связь по атомам", "-", "o"),
            ("core16", GREEN, "Снова вместе ≥ ½ исходных атомов", "-", "s"),
            ("local16", PURPLE, "Порядок на месте", "--", "D"),
            ("ctrl", GRAY, "Смещённая область", ":", "^"),
        ]:
            lines.append(line(mid, x, 100 * d[key].where(d.trials >= 20), color, label, ls, m))
        mid.set_ylim(-3, 87)
        line(right, x, 100 * d.growth.where(d.eligible >= 20), ORANGE, "Рост")
        right.set_ylim(-0.12, 5.1)
    fig.legend(
        handles=lines,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.886),
        frameon=False,
        fontsize=10.4,
    )
    fig.text(
        0.025,
        0.045,
        "Время измерено в пс для Ni и Al, в τ для LJ. В двух правых столбцах показаны доли по эпизодам с 8–29 атомами при наличии ≥ 20 эпизодов.",
        fontsize=10,
        color=GRAY,
    )
    fig.text(
        0.025,
        0.012,
        "Связь может прерваться из-за изменения метки PTM или слияния. Для роста нужны пять последовательных кадров с размером ≥ 30.",
        fontsize=10,
        color=GRAY,
    )
    save(fig, "kinetics")


def long_paths():
    v = pd.read_csv(OUT / "temperature.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.5))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.75, bottom=0.17, wspace=0.20, hspace=0.36)
    head(
        fig,
        "Вход в упорядоченное состояние и последующий рост в свободной симуляции",
        "От начала прогноза до 198,4 пс у Ni и 98,4 пс у Al  ·  8 расплавов на точку  ·  3 обучения × 8 генераций",
    )
    for j, label in enumerate(
        ["Вход в 5 % за весь прогноз", "Вход в 10 % за весь прогноз", "Переход 5 → 10 % за 8 пс"]
    ):
        axes[0, j].set_title(label, fontsize=12, weight="bold", pad=11, color=INK)
    for row, mat in enumerate(["Ni", "Al"]):
        for col, key in enumerate(["p5", "p10", "p_hit8"]):
            ax = axes[row, col]
            style(ax)
            ax.set_xlabel("Температура, К", fontsize=10)
            ax.set_ylim(-5, 105)
            ax.set_yticks([0, 25, 50, 75, 100])
            if not col:
                ax.set_ylabel(mat + "  ·  доля, %", weight="bold", color=INK, fontsize=12)
            lines = []
            for tag, color, name, ls, m in [
                ("md", DARK, "МД по атомам", "-", "o"),
                ("read", GREEN, "МД через joint", "--", "s"),
                ("base", ORANGE, "Базовая модель через joint", "-", "D"),
            ]:
                d = v[
                    (v.material == mat) & (v["mode"] == tag) & (v.meter != "spatial")
                ].sort_values("temperature")
                y = 100 * d[key]
                if col == 2:
                    y = y.where(d.complete >= 3)
                lines.append(line(ax, d.temperature, y, color, name, ls, m))
    fig.legend(
        handles=lines,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.879),
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.026,
        0.065,
        "Справа отсчёт ведётся от собственного входа каждой траектории. Для последних четырёх кадров нельзя подтвердить начало события.",
        fontsize=10.2,
        color=GRAY,
    )
    fig.text(
        0.026,
        0.025,
        "Исключены неполные окна и точки с менее чем тремя полными окнами. В двух левых колонках использованы все траектории.",
        fontsize=10.2,
        color=GRAY,
    )
    save(fig, "free")


def reappearance():
    gaps = pd.read_csv(OUT / "gaps.csv.gz")
    pick = (
        gaps[(gaps.material == "Ni") & (gaps.temperature == 275) & (gaps.core16 == 1)]
        .sort_values(["parent", "frame"])
        .iloc[0]
    )
    with np.load(OUT.parent / "groups/ni2048-T275-melt00.npz") as f:
        assert pick.parent == f["parent"]
        idx, off = f["ids"], f["offsets"]
        row = np.r_[0, np.cumsum(f["size"])]
        i = int(pick["index"])
        ids = idx[row[i] : row[i + 1]]
        times = 16 + int(pick.frame) + np.arange(17)
        grid = np.stack([np.isin(ids, idx[row[off[t]] : row[off[t + 1]]]) for t in times], axis=1)
    sample = gaps.dropna(subset=["angle", "other_angle"])
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.9), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.245, top=0.75, wspace=0.25)
    head(
        fig,
        "После перерыва в разметке частицы могут вернуться с прежней ориентацией",
        "Пример Ni при 275 К  ·  справа все возвраты Ni, Al и LJ с сопоставимыми ориентациями",
    )
    ax = axes[0]
    ax.set_title(
        "Какие из восьми атомов входят в группу от четырёх",
        color=INK,
        weight="bold",
        pad=12,
        fontsize=11.4,
    )
    ax.imshow(
        grid,
        cmap=LinearSegmentedColormap.from_list("tag", ["#eef3f8", GREEN]),
        aspect="auto",
        interpolation="nearest",
    )
    for k in range(len(ids)):
        ax.axhline(k - 0.5, color="white", lw=1.8)
    for k in range(len(times)):
        ax.axvline(k - 0.5, color="white", lw=1.8)
    ax.set_xticks(np.arange(0, 17, 2), [f"{i / 10:.1f}".replace(".", ",") for i in range(0, 17, 2)])
    ax.set_yticks(np.arange(len(ids)), ids + 1)
    ax.set_ylabel("Номер атома")
    ax.set_xlabel("Время от появления группы, пс")
    ax = axes[1]
    ax.set_title(
        "Доля возвратов с углом меньше заданного", color=INK, weight="bold", pad=12, fontsize=11.4
    )
    style(ax)
    for key, color, label in [
        ("angle", GREEN, "Тот же атом"),
        ("other_angle", GRAY, "Другой расплав"),
    ]:
        values = np.sort(sample[key])
        ax.step(
            values,
            100 * np.arange(1, len(values) + 1) / len(values),
            where="post",
            lw=2.6,
            color=color,
            label=label,
        )
    ax.axvline(10, ls="--", color=INK, lw=1)
    ax.text(12, 65, "10°", color=INK)
    ax.legend(frameon=False, loc="center right", fontsize=10)
    ax.set_ylim(-2, 105)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Разница ориентаций с учётом симметрии, °")
    ax.set_ylabel("Доля случаев, %")
    fig.text(
        0.024,
        0.09,
        "Зелёный цвет слева означает участие в группе по PTM. С 0,3 до 1,4 пс ни один из этих атомов не входит в такую группу.",
        fontsize=10.4,
        color=GRAY,
    )
    fig.text(
        0.024,
        0.04,
        "Справа 468 возвратов. Для контроля подобран атом того же структурного типа при той же температуре в другом расплаве.",
        fontsize=10.4,
        color=GRAY,
    )
    save(fig, "gaps")


if __name__ == "__main__":
    matched()
    kinetics()
    long_paths()
    reappearance()
