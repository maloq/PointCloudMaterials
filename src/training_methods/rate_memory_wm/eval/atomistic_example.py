"""Preselected atom-resolved comparison on a fixed periodic slab and ensemble kinetics."""

import argparse
import csv

import h5py
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from .melt_figures import write_figure


def render(cfg):
    root = resolve_path(cfg["evaluation_output"])
    tag = cfg["test_shards"][0]
    reference = resolve_path(cfg["reference_root"]) / tag / "history.h5"
    learned = resolve_path(cfg["simulation_output"]) / tag / "draw-00/history.h5"
    times = [0, 99, 199, 299]
    fig = plt.figure(figsize=(12.8, 7.8), layout="constrained")
    gs = fig.add_gridspec(
        3, 5, width_ratios=[1, 1, 1, 1, 0.06], height_ratios=[1, 1, 0.94]
    )
    cmap = "viridis"
    norm = Normalize(0.12, 0.55)
    for i, (name, path) in enumerate([("МД", reference), ("Модель", learned)]):
        with h5py.File(path) as f:
            side = float(f["box_length"][()])
            n = f["positions"].shape[2]
            assert f["step"][times[-1]] * f.attrs["dt_md"] > 119
            for j, frame in enumerate(times):
                ax = fig.add_subplot(gs[i, j])
                pos = f["smoothed_positions"][frame, 0].astype(float)
                slab = np.abs(pos[:, 2] - side / 2) < 0.70
                w = f["q6_bar"][frame, 0]
                member = f["largest_member"][frame, 0]
                rings = slab & member & (f["w_core"][frame, 0] > 0.5)
                sc = ax.scatter(
                    pos[slab, 0],
                    pos[slab, 1],
                    s=10,
                    c=w[slab],
                    norm=norm,
                    cmap=cmap,
                    edgecolors="none",
                )
                ax.scatter(
                    pos[rings, 0],
                    pos[rings, 1],
                    s=17,
                    facecolors="none",
                    linewidths=0.5,
                    edgecolors="#cb482e",
                )
                ax.set(
                    xticks=[], yticks=[], xlim=(0, side), ylim=(0, side), aspect="equal"
                )
                if j == 0:
                    ax.set_ylabel(name, weight="semibold")
                if i == 0:
                    ax.set_title(f"$t={frame * 0.4:g}\\,\\tau_{{LJ}}$")
                if frame:
                    ax.text(
                        0.03,
                        0.97,
                        f"$n_{{core}}={f['n_core_pre'][frame, 0, 0]:.0f}$",
                        transform=ax.transAxes,
                        va="top",
                        fontsize=8,
                        bbox=dict(
                            facecolor="white", alpha=0.85, edgecolor="none", pad=2
                        ),
                    )
    cb = fig.colorbar(sc, cax=fig.add_subplot(gs[:2, 4]))
    cb.set_label("Локальный порядок $\\bar q_6$")
    with (root / "tables/birth-geometry.csv").open() as inp:
        rows = list(csv.DictReader(inp))
    parent_ids = list(dict.fromkeys(r["parent"] for r in rows))
    t = np.arange(300) * 0.4
    index = {s: i for i, s in enumerate(parent_ids)}
    con = {}
    for name in ["MD", "learned"]:
        arm = [r for r in rows if r["method"] == name]
        a = np.full((len(parent_ids), max(int(r["draw"]) for r in arm) + 1), np.inf)
        for r in arm:
            if r["confirmed_tau"]:
                a[index[r["parent"]], int(r["draw"])] = float(r["confirmed_tau"])
        con[name] = a
    rng = np.random.default_rng(271127508)
    md = con["MD"]
    bank = md[np.arange(len(md))[None], rng.integers(md.shape[1], size=(2000, len(md)))]
    lo, hi = np.percentile((bank[:, :, None] <= t).mean(1), [10, 90], axis=0)
    ax = fig.add_subplot(gs[2, :2])
    ax.fill_between(
        t, lo, hi, color="#176a78", alpha=0.16, label="МД, 10–90% по ветвям"
    )
    for method, label, color in [
        ("MD", "МД", "#176a78"),
        ("learned", "Модель", "#b64b2c"),
    ]:
        ax.step(
            t,
            (con[method][:, :, None] <= t).mean((0, 1)),
            where="post",
            lw=1.8,
            c=color,
            label=label,
        )
    ax.set(
        xlabel="Время, $\\tau_{LJ}$",
        ylabel="Доля с подтверждённым ядром",
        ylim=(-0.03, 1.04),
    )
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax2 = fig.add_subplot(gs[2, 2:4])
    for name, p, color in (
        ("МД", reference, "#176a78"),
        ("Модель", learned, "#b64b2c"),
    ):
        with h5py.File(p) as f:
            ax2.plot(t, f["n_core_pre"][:300, 0, 0], color=color, lw=1.4, label=name)
    ax2.axhline(200, color="#999", ls="--", lw=0.8)
    ax2.set(xlabel="Время, $\\tau_{LJ}$", ylabel="Масса ядра · показанный старт")
    ax2.legend(frameon=False, fontsize=8)
    for ax in [ax, ax2]:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"Кристаллизация расплава · {n} атомов · первый заранее выбранный старт",
        fontsize=15,
    )
    write_figure(fig, root / "plots/atoms-and-kinetics")
    save_json(
        root / "technical/atom-figure.json",
        dict(
            parent=f"{tag}/0",
            draw=0,
            frames=times,
            slab="same physical midplane box/2 ±0.70 sigma; fixed periodic box coordinates",
            color="q6_bar in [0.12, 0.55]",
            rings="w_core >0.5 within largest joint component",
            band="10–90% of aggregate incidence in 2000 independent resamplings of one observed native branch per fixed parent; conditional on finite native ensemble, not a population interval",
            palette="viridis",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coordinate", action="store_true")
    p.add_argument("--transfer", action="store_true")
    args = p.parse_args()
    cfg = load_config(
        "configs/training/lj3d_total_force_match_20261126.yaml", resolve_tokens=True
    )
    if args.coordinate:
        cfg.update(
            load_config(
                "configs/training/lj3d_coordinate_match_20261126.yaml",
                resolve_tokens=True,
            )
        )
    cfg["evaluation_output"] = cfg["output"]
    if args.transfer:
        cfg.update(
            load_config(
                "configs/analysis/lj_force_match_transfer_20261126.yaml",
                resolve_tokens=True,
            )
        )
        if args.coordinate:
            cfg.update(
                evaluation_output=cfg["transfer_output"],
                simulation_output=cfg["transfer_simulation_output"],
            )
    render(cfg)
