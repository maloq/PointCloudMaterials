"""Spatial examples of the lowest- and highest-mass futures of the same fixed small LJ nucleus."""

import argparse
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from .melt_figures import write_figure


def panel(ax, pos, q, first, member, center, box, norm):
    xyz = (pos - center + box / 2) % box - box / 2
    keep = abs(xyz[:, 2]) < 0.8
    ax.scatter(xyz[keep, 0], xyz[keep, 1], s=13, color="#dadcde", linewidths=0)
    active = keep & member
    sc = ax.scatter(
        xyz[active, 0],
        xyz[active, 1],
        s=25,
        c=q[active],
        norm=norm,
        cmap="viridis",
        edgecolors="none",
    )
    orig = keep & first
    ax.scatter(
        xyz[orig, 0],
        xyz[orig, 1],
        s=31,
        facecolors="none",
        edgecolors="#d84b39",
        linewidths=0.85,
    )
    ax.set(
        xlim=(-box / 2, box / 2),
        ylim=(-box / 2, box / 2),
        xticks=[],
        yticks=[],
        aspect="equal",
    )
    for side in ax.spines.values():
        side.set_edgecolor("#b9bdc0")
    return sc


def draw(cfg, band):
    root = resolve_path(cfg["output"])
    native = resolve_path(cfg["reference_root"])
    model = resolve_path(cfg["simulation_output"])
    with np.load(root / "technical" / f"{band}-descendants.npz") as d:
        parent = str(d["parents"][0])
        shard, cell = parent.split("/")
        native_mass = d["MD_mass"][0]
        learned_mass = d["model_mass"][0]
    with np.load(native / shard / "anchors" / f"{band}.npz") as z:
        i = int(np.flatnonzero(z["source_cell"] == int(cell))[0])
        base = z["initial_member"][i]
        bar = z["smoothed_positions"][i]
        q = z["q6_bar"][i]
        mass = z["n_core_pre"][i, 0]
    with h5py.File(native / shard / "history.h5") as f:
        side = float(f["box_length"][()])
    center = (
        np.angle(np.mean(np.exp(2j * np.pi * bar[base] / side), 0)) * side / (2 * np.pi)
    ) % side
    fig = plt.figure(figsize=(11.3, 6.3), layout="constrained")
    gs = fig.add_gridspec(2, 4, width_ratios=(1.05, 1, 1, 0.065))
    norm = Normalize(0.12, 0.55)
    ax = fig.add_subplot(gs[:, 0])
    panel(ax, bar, q, base, base, center, side, norm)
    ax.set_title(f"Общий старт, $t=0$\nмасса {mass:.1f}", fontsize=12)
    selected = []
    for row, (name, values, folder) in enumerate(
        [("МД", native_mass, native / "futures"), ("Модель", learned_mass, model)]
    ):
        for col, (label, draw_id) in enumerate(
            [
                ("Минимум", int(values[:, -1].argmin())),
                ("Максимум", int(values[:, -1].argmax())),
            ]
        ):
            path = folder / shard / band / f"draw-{draw_id:02d}" / "history.h5"
            with h5py.File(path) as f:
                pos = f["smoothed_positions"][-1, i].astype(float)
                q = f["q6_bar"][-1, i]
                ids = f["component_id"][-1, i]
            counts = np.bincount(ids[base], minlength=len(base) + 1)
            counts[0] = 0
            active = (ids == counts.argmax()) if counts.max() else np.zeros_like(base)
            ax = fig.add_subplot(gs[row, col + 1])
            sc = panel(ax, pos, q, base, active, center, side, norm)
            ax.set_title(f"{label} · масса {values[draw_id, -1]:.1f}", fontsize=11)
            if col == 0:
                ax.set_ylabel(name, weight="semibold")
            selected.append(
                dict(
                    method=name,
                    draw=draw_id,
                    final_mass=values[draw_id, -1],
                    retention=float((base & active).sum() / base.sum()),
                )
            )
    cb = fig.colorbar(sc, cax=fig.add_subplot(gs[:, 3]))
    cb.set_label("$\\bar q_6$ в кластере-потомке")
    fig.suptitle(
        f"Судьбы одного зародыша через 12.8 $\\tau_{{LJ}}$ · старт {parent}\nКольца — исходные атомы; показаны крайние по массе ветви из восьми",
        fontsize=13,
    )
    write_figure(fig, root / f"plots/{band}-atom-fates")
    save_json(
        root / f"technical/{band}-atom-figure.json",
        dict(
            band=band,
            parent=parent,
            selection="first eligible parent; minimum and maximum final descendant mass of eight draws per arm, outcome-selected illustration",
            center=center.tolist(),
            slab="same centroid coordinate system across all panels, half-width 0.8",
            selected=selected,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", default="configs/analysis/lj_coordinate_dissolution_20261126.yaml"
    )
    cfg = load_config(p.parse_args().config, resolve_tokens=True)
    for band in cfg["bands"]:
        draw(cfg, band)
