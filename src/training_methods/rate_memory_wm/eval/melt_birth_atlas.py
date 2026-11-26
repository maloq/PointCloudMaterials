"""Compare projected structure around an observed and a simulated birth from one launch."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.runtime.config import save_json
from .melt_component_audit import birth_geometry
from .melt_component_fields import first_passage, grid_overlap
from .melt_figures import write_figure


def training_color_limit(fields):
    columns = []
    for path in sorted(fields.glob("train-*.npz")):
        with np.load(path) as f:
            grids = f["fields"]
            first = f["atom_first"]
            for cell in np.flatnonzero(first >= 0):
                window = grids[first[cell] : first[cell] + 6, cell, ..., 0]
                columns.append(window.sum(-1).ravel())
    return float(np.quantile(np.concatenate(columns), 0.99))


def figure(root, variant):
    directory = root / "technical/fields"
    forecasts = root / "technical/forecasts"
    public = variant == "capped"
    destination = root / (
        "plots/birth-structure" if public else "technical/block8-atlas/birth-structure"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    diagnostic = root / (
        "technical/onset-atlas.json"
        if public
        else "technical/block8-atlas/onset-atlas.json"
    )
    all_rows = {}
    shards = ("historical", "test-00", "test-01")
    if public:
        shards += ("confirm-00", "confirm-01")
    for name in shards:
        with (
            np.load(forecasts / f"{name}-{variant}.npz") as pred,
            np.load(directory / f"{name}.npz") as truth,
        ):
            grids = pred["mdl_sample_fields"]
            first = pred["mdl_sample_first"]
            n, c = grids.shape[:2]
            core = grids[..., 0].sum((2, 3, 4))
            count = grids[..., 2].reshape(n, c, -1)
            grid_first = first_passage(core, grid_overlap(count))
            recomputed = (
                first_passage(core, pred["mdl_sample_slot_overlap"])
                if public
                else grid_first
            )
            np.testing.assert_array_equal(recomputed, first)
            geoms = birth_geometry(grids, first)
            for row in geoms:
                row["sample_branch"] = int(pred["mdl_sample_index"][row["path"]])
            all_rows[name] = dict(
                sample_geometry=geoms,
                md_geometry=birth_geometry(truth["fields"], truth["atom_first"]),
                first_as_saved=first.tolist(),
                recomputed_from_core_and_continuity=recomputed.tolist(),
                recomputed_grid_first=grid_first.tolist(),
            )
            if name == "historical":
                native = truth["atom_first"]
                matches = np.flatnonzero((native >= 0) & (first >= 0))
                cell = (
                    int(matches[0])
                    if len(matches)
                    else int(np.flatnonzero(native >= 0)[0])
                )
                times = truth["time"]
                mdfield = truth["fields"][:, cell, ..., 0]
                wmfield = grids[:, cell, ..., 0].copy()
                mdmass = truth["mass"][:, cell, 0]
                wmmass = core[:, cell].copy()
                md_on = int(native[cell])
                pred_on = int(first[cell])
                branch = int(pred["mdl_sample_index"][cell])
    limit = training_color_limit(directory)
    save_json(
        diagnostic,
        dict(
            variant=variant,
            shards=all_rows,
            cell=cell,
            model_branch=branch,
            MD_first_frame=md_on,
            model_first_frame=pred_on,
            scale=limit,
            scale_rule="training: 99th percentile of xy projected core mass over all nodes and six frames at each first atom-ID birth",
        ),
    )
    np.testing.assert_array_equal(mdfield[0], wmfield[0])
    fig = plt.figure(figsize=(10.5, 6.9), layout="constrained")
    gs = fig.add_gridspec(
        3,
        6,
        height_ratios=(1, 1, 0.94),
        width_ratios=(1, 1, 1, 1, 1, 0.065),
        hspace=0.08,
    )
    start_ax = fig.add_subplot(gs[:2, 0])
    start_ax.imshow(
        mdfield[0].sum(-1).T,
        origin="lower",
        interpolation="nearest",
        cmap="magma",
        vmin=0,
        vmax=limit,
    )
    start_ax.set(xticks=[], yticks=[], title="Общий старт", xlabel="t = 0")
    for spine in start_ax.spines.values():
        spine.set_visible(False)
    relative = (-5, 0, 2, 5)
    for i, (order, onset, label) in enumerate(
        ((mdfield, md_on, "MD"), (wmfield, pred_on, "Модель"))
    ):
        center = onset if onset >= 0 else md_on
        for j, lag in enumerate(relative):
            ax = fig.add_subplot(gs[i, j + 1])
            step = center + lag
            if 0 <= step < len(order):
                image = ax.imshow(
                    order[step].sum(-1).T,
                    origin="lower",
                    interpolation="nearest",
                    cmap="magma",
                    vmin=0,
                    vmax=limit,
                )
                ax.text(
                    0.96,
                    0.04,
                    f"t = {times[step]:.1f}".replace(".", ","),
                    color="white",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=9,
                    bbox={
                        "facecolor": "#120f1a",
                        "alpha": 0.82,
                        "edgecolor": "none",
                        "pad": 2,
                    },
                )
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j == 0:
                ax.set_ylabel(label, fontsize=13)
            if i == 0:
                title = ("За 2,0 τ", "Начало", "Через 0,8 τ", "Через 2,0 τ")[j]
                ax.set_title(title, fontsize=11)
    cb = fig.colorbar(image, cax=fig.add_subplot(gs[:2, 5]), extend="max")
    cb.set_label("Масса ядра в столбце сетки", fontsize=10)
    timeline = fig.add_subplot(gs[2, :5])
    timeline.plot(times, mdmass, color="#197181", lw=1.7, label="MD")
    timeline.plot(
        times[: len(wmmass)],
        wmmass,
        color="#bd5226",
        lw=1.4,
        label=f"Модель, ветвь {branch}",
    )
    timeline.axhline(200, color="#66717c", lw=1, ls="--", label="Порог 200")
    for on, series, color in ((md_on, mdmass, "#197181"), (pred_on, wmmass, "#bd5226")):
        if on >= 0:
            timeline.scatter(times[on], series[on], color=color, s=25, zorder=4)
    timeline.set(
        xlabel=r"Время от общего старта, $\tau_{\rm LJ}$",
        ylabel="Масса ядра",
        xlim=(0, times[-1]),
    )
    timeline.spines[["top", "right"]].set_visible(False)
    timeline.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    fig.suptitle(
        f"Первый устойчивый зародыш в расплаве {cell}",
        fontsize=17,
        fontweight="semibold",
    )
    write_figure(fig, destination)
    if pred_on >= 0:
        continuity = (
            "перекрытия множеств фиксированных позиций"
            if public
            else "пространственного перекрытия"
        )
        selection = f"Из 128 симуляций ретроспективно показана первая по номеру ветвь, достигшая критерия {continuity}. Её номер — {branch}, время начала — {times[pred_on]:.1f}."
    else:
        selection = f"Показана ветвь {branch} без пространственного события. Кадры взяты в те же абсолютные моменты, что и в MD."
    caption = f"""# Структура ядра при первом устойчивом переходе

Обе траектории начинаются из одного исторического расплава {cell}. Верхний ряд показывает крупнейшую связную компоненту MD, прослеженную на интервале рождения по ID атомов. Её начало зафиксировано при {times[md_on]:.1f} τ. Нижний ряд показывает сгенерированные моделью пространственные поля компоненты. {selection} Сравнение времени по всей совокупности прогнозов приведено в таблицах эксперимента.

Цвет обозначает сумму мягкой массы ядра вдоль оси z. Проекция использует все восемь слоёв сетки и одинаковые периодические координаты x и y. Верхняя граница шкалы ({limit:.2f} эквивалента атома) зафиксирована по 99-му процентилю всех столбцов сетки в первых шестикадровых окнах рождения обучающих MD-траекторий. Пространственного совмещения двух зародышей по результату нет. Время каждого кадра указано в единицах LJ. Нижний график показывает две полные истории с общей шкалой от старта. Маркеры выделяют первые кадры подтверждённых окон.
"""
    destination.with_suffix(".md").write_text(caption)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--variant", choices=("block8", "capped"), default="capped")
    args = p.parse_args()
    figure(args.root, args.variant)
