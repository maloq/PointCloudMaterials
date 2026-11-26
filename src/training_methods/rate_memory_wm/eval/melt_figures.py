"""Atom-resolved figures for unseeded LJ histories and measured shooting swarms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import torch

from src.runtime.config import save_json
from src.runtime.paths import resolve_path
from ..envs.order_params import (
    compute_steinhardt_lechner_dellago,
    largest_cluster_membership,
)


def write_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(
            path.with_suffix(suffix), dpi=190, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def reference_atom(pos, mask, box):
    center = np.angle(np.exp(2j * np.pi * pos[mask] / box).mean(0)) * box / (2 * np.pi)
    d = (pos - center + box / 2) % box - box / 2
    return int(np.where(mask, (d * d).sum(1), np.inf).argmin())


def snapshot(ax, pos, center, box, order, mask):
    d = (pos - center + box / 2) % box - box / 2
    slab = np.abs(d[:, 2]) < 1.1
    ring = mask & slab
    sc = ax.scatter(
        d[slab, 0],
        d[slab, 1],
        c=order[slab],
        s=22,
        edgecolors="none",
        cmap="viridis",
        norm=Normalize(0.12, 0.53),
    )
    ax.scatter(
        d[ring, 0],
        d[ring, 1],
        s=27,
        facecolors="none",
        edgecolors="#272735",
        linewidths=0.55,
    )
    ax.set(
        xlim=(-box / 2, box / 2),
        ylim=(-box / 2, box / 2),
        aspect="equal",
        xticks=[],
        yticks=[],
    )
    return sc


def lineage(f, cell, confirmed, last):
    """Follow a component by largest atom-ID overlap in both directions from confirmation."""
    labels = f["component_id"][: last + 1, cell]
    trace = np.zeros_like(labels, dtype=bool)
    trace[confirmed] = f["largest_member"][confirmed, cell]
    for direction in (-1, 1):
        for i in range(
            confirmed + direction, -1 if direction < 0 else last + 1, direction
        ):
            prev = trace[i - direction]
            counts = np.bincount(labels[i, prev], minlength=labels.shape[1] + 1)
            counts[0] = 0
            best = counts.argmax()
            cur = labels[i] == best
            if counts[best] < 3 or counts[best] < 0.5 * min(cur.sum(), prev.sum()):
                break
            trace[i] = cur
    return trace


def interior_figure(f, cell, frames, trace, atom, box, times, out):
    from src.md.descriptors.ptm import ptm_labels

    fig = plt.figure(figsize=(12.6, 5.3), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=(1, 0.09))
    axes = [fig.add_subplot(gs[0, j]) for j in range(3)]
    colors = ("#aeb8bf", "#2e8e83", "#c57a36", "#7156a8")
    names = ("Прочие", "ГЦК", "ГПУ", "ОЦК")
    counts = []
    for j, (ax, frame) in enumerate(zip(axes, frames)):
        p = f["smoothed_positions"][frame, cell].astype(float)
        labels = ptm_labels(p, np.repeat(box, 3), cutoff=0.1, backend="ovito")
        d = (p - p[atom] + box / 2) % box - box / 2
        slab = np.abs(d[:, 2]) < 1.1
        core = trace[frame] & (f["w_core"][frame, cell] >= 0.5)
        counts.append(
            dict(
                frame=int(frame),
                time=float(times[frame]),
                n=int(core.sum()),
                other=int(np.sum(core & ~np.isin(labels, [1, 2, 3]))),
                fcc=int(np.sum(core & (labels == 1))),
                hcp=int(np.sum(core & (labels == 2))),
                bcc=int(np.sum(core & (labels == 3))),
            )
        )
        ax.scatter(d[slab, 0], d[slab, 1], s=12, c="#e6eaec")
        for code, (color, name) in enumerate(zip(colors, names)):
            sel = (
                slab
                & core
                & ((labels == code) if code else ~np.isin(labels, [1, 2, 3]))
            )
            ax.scatter(
                d[sel, 0],
                d[sel, 1],
                s=37,
                c=color,
                edgecolor="#53606b",
                linewidth=0.4,
                label=name,
            )
        ax.set(
            aspect="equal",
            xlim=(-box / 2, box / 2),
            ylim=(-box / 2, box / 2),
            xticks=[],
            yticks=[],
            title=f"{times[frame]:.1f} τ    ·    {core.sum()} атомов в ядре",
        )
    handles, legend = axes[-1].get_legend_handles_labels()
    legend_axis = fig.add_subplot(gs[1, :])
    legend_axis.axis("off")
    legend_axis.legend(handles, legend, loc="center", ncol=4, frameon=False)
    fig.suptitle("Внутренняя структура растущего ядра", fontsize=18, weight="bold")
    fig.supxlabel(
        "PTM по полному периодическому объёму, порог RMSD 0,10. Цвет показан для атомов отслеженной компоненты с весом ядра ≥ 0,5.",
        fontsize=9,
    )
    write_figure(fig, out / "plots" / "interior")
    return counts


def birth(cold, warm, out):
    result = json.loads((cold / "complete.json").read_text())
    e = result["event"]
    with h5py.File(cold / "history.h5") as f, h5py.File(warm / "history.h5") as ref:
        last, cell = result["last_macro"], e["cell"]
        box = float(f["box_length"][()])
        t = f["step"][: last + 1] * f.attrs["dt_md"]
        masses = f["n_core_pre"][: last + 1, :, 0]
        trace = lineage(f, cell, e["confirmed"], last)
        traced_mass = (trace * f["w_core"][: last + 1, cell]).sum(1)
        pre = int(
            np.flatnonzero((traced_mass >= 15) & (np.arange(last + 1) < e["first"]))[0]
        )
        frames = (0, pre, last)
        atom = reference_atom(
            f["smoothed_positions"][e["confirmed"], cell].astype(float),
            trace[e["confirmed"]],
            box,
        )
        fig = plt.figure(figsize=(13.1, 7), layout="constrained")
        gs = fig.add_gridspec(
            2, 4, height_ratios=(1.55, 1), width_ratios=(1, 1, 1, 0.05)
        )
        fig.suptitle(
            "Рождение кристалла из расплава Леннарда–Джонса",
            fontsize=19,
            fontweight="bold",
        )
        for j, (name, idx) in enumerate(
            zip(("Расплав", "Локальное упорядочение", "Растущее ядро"), frames)
        ):
            ax = fig.add_subplot(gs[0, j])
            p = f["smoothed_positions"][idx, cell].astype(float)
            sc = snapshot(ax, p, p[atom], box, f["q6_bar"][idx, cell], trace[idx])
            ax.set_title(
                f"{name}\n"
                + rf"$t={t[idx]:.1f}\,\tau_{{LJ}}$   ·   $n_{{core}}={masses[idx, cell]:.1f}$"
            )
        fig.colorbar(
            sc, cax=fig.add_subplot(gs[0, 3]), label=r"Локальный порядок $\bar q_6$"
        )
        ax = fig.add_subplot(gs[1, :2])
        ax.plot(t, masses[:, 1:], color="#adb6be", lw=1)
        ax.plot(t, masses[:, cell], color="#175c72", lw=2, label="Выбранный расплав")
        ax.axhline(200, color="#955d37", ls="--", lw=1, label="Порог 200")
        ax.axvspan(t[e["first"]], t[e["confirmed"]], color="#eeb352", alpha=0.4)
        ax.set(
            xlabel=r"Время после охлаждения, $\tau_{LJ}$",
            ylabel=r"Масса ядра $n_{core}$",
            xlim=(0, t[-1]),
        )
        ax.legend(frameon=False, loc="upper left")
        ax.spines[["right", "top"]].set_visible(False)
        ax = fig.add_subplot(gs[1, 2:])
        ax.axis("off")
        ax.text(
            0, 0.96, "Четыре независимых расплава", fontsize=13, weight="bold", va="top"
        )
        ax.text(
            0,
            0.78,
            "2 048 атомов  ·  ρ* = 0,982  ·  T* = 0,55\n"
            f"Порог превышен с {t[e['first']]:.1f} до {t[e['confirmed']]:.1f} τ подряд.\n"
            "Обводка отмечает атомы одной компоненты,\nсвязанной по ID между соседними кадрами.\n"
            f"Срез толщиной 2,2 σ следует за атомом {atom}.",
            va="top",
            linespacing=1.5,
        )
        write_figure(fig, out / "plots" / "birth")
        q4 = f["q4_bar"][: last + 1, cell]
        q6 = f["q6_bar"][: last + 1, cell]
        core = trace[last] & (f["w_core"][last, cell] >= 0.5)
        metrics = dict(
            event=e,
            threshold=200,
            ptm=interior_figure(f, cell, frames, trace, atom, box, t, out),
            times=t[list(frames)].tolist(),
            masses=masses[list(frames), cell].tolist(),
            first_mass=float(masses[e["first"], cell]),
            confirmed_mass=float(masses[e["confirmed"], cell]),
            first_time=float(t[e["first"]]),
            confirmed_time=float(t[e["confirmed"]]),
            frame_indices=list(frames),
            reference_atom=atom,
            final_core_atoms=int(core.sum()),
            final_core_q4_median=float(np.median(q4[last, core])),
            final_core_q6_median=float(np.median(q6[last, core])),
            original_temperature_max=ref["n_core_pre"][:, :, 0].max(0).tolist(),
            original_temperature_horizon=float(ref["step"][-1] * ref.attrs["dt_md"]),
        )
        save_json(out / "technical" / "birth.json", metrics)
        np.savez_compressed(
            out / "technical" / "birth-lineage.npz",
            atom_id=f["atom_id"][:],
            frame=t,
            tracked=trace,
            tracked_mass=traced_mass,
            largest_mass=masses,
        )


def fates(f, anchor, branches, out, name):
    mass = f["n_core_pre_fut"][anchor, :, :, 0]
    start = f["n_core_pre_curr"][anchor, 0]
    if branches is None:
        branches = (int(mass[:, -1].argmin()), int(mass[:, -1].argmax()))
    box = float(f["box_length"][anchor])
    p = f["obs_hist"][anchor, -1]

    def structure(coords):
        op = compute_steinhardt_lechner_dellago(
            torch.from_numpy(coords.astype("float32"))[None], box
        )
        _, members, _ = largest_cluster_membership(
            op["w_core"], op["w_pre"], op["nbr_idx"], op["dist"]
        )
        return op["q6_bar"][0].numpy(), members[0].numpy()

    _, m0 = structure(f["obs_bar_hist"][anchor, -1])
    center = p[reference_atom(p, m0, box)]
    fig = plt.figure(figsize=(13.5, 6.8), layout="constrained")
    gs = fig.add_gridspec(
        2, 6, height_ratios=(1.1, 1), width_ratios=(1, 1, 1, 1, 1, 0.07)
    )
    sc = snapshot(fig.add_subplot(gs[0, 0]), p, center, box, *structure(p))
    fig.axes[-1].set_title(f"Общий старт {anchor}\n" + rf"$n_{{core}}={start:.1f}$")
    colors = ("#a95036", "#07767e")
    for row, b in enumerate(branches):
        for col, k in enumerate((5, 11)):
            pos = f["obs_swarm_fut"][anchor, b, k].astype("float32")
            ax = fig.add_subplot(gs[0, 1 + 2 * row + col])
            snapshot(ax, pos, center, box, *structure(pos))
            ax.set_title(
                f"Ветвь {b} · {(k + 1) * 0.4:.1f} τ\n"
                + rf"$n_{{core}}={mass[b, k]:.1f}$",
                fontsize=11,
                color=colors[row],
            )
    fig.colorbar(sc, cax=fig.add_subplot(gs[0, 5]), label=r"$\bar q_6$")
    ax = fig.add_subplot(gs[1, :5])
    curves = np.column_stack((np.full(32, start), mass))
    t = np.arange(13) * 0.4
    ax.plot(t, curves.T, color="0.78", lw=1)
    for b, color in zip(branches, colors):
        ax.plot(t, curves[b], color=color, lw=2.4, label=f"Ветвь {b}")
    ax.set(xlabel=r"Время, $\tau_{LJ}$", ylabel=r"Масса ядра $n_{core}$")
    ax.legend(frameon=False)
    fig.suptitle(
        "32 будущих состояния из одних начальных координат", fontsize=18, weight="bold"
    )
    fig.supxlabel(
        r"Цвет атомов — $\bar q_6$ по мгновенным координатам. Масса рассчитана по сглаженным позициям. Камера фиксирована.",
        fontsize=10,
    )
    write_figure(fig, out / "plots" / name)
    save_json(
        out / "technical" / f"{name}.json",
        dict(
            anchor=anchor,
            branches=list(branches),
            time=t.tolist(),
            mass=curves.tolist(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("birth", "fates"))
    p.add_argument("--cold")
    p.add_argument("--warm")
    p.add_argument("--swarm")
    p.add_argument("--anchor", type=int)
    p.add_argument("--branches", nargs=2, type=int)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = resolve_path(args.out)
    if args.stage == "birth":
        birth(resolve_path(args.cold), resolve_path(args.warm), out)
    else:
        from contextlib import nullcontext
        import zarr

        path = resolve_path(args.swarm)
        store = (
            nullcontext(zarr.open_group(str(path), mode="r"))
            if path.suffix == ".zarr"
            else h5py.File(path)
        )
        with store as f:
            fates(f, args.anchor, args.branches, out, f"fates-{args.anchor}")
