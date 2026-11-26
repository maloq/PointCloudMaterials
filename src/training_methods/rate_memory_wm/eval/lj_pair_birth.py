"""Verify atomic persistence and summarize matched native-MD/force-table birth histories."""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from ..envs.unseeded import persistent_start
from ..lj_pair_surrogate import digest
from .melt_figures import write_figure


def evaluate_history(path, cohort, method, threshold=200):
    rec = load_config(path.parent / "complete.json")
    if digest(path) != rec["history_sha256"]:
        raise ValueError(f"History fingerprint changed {path}")
    with h5py.File(path) as f:
        n = int(f.attrs["saved_frames"])
        times = f["step"][:n] * float(f.attrs["dt_md"])
        np.testing.assert_allclose(times, np.arange(n) * 0.4, atol=1e-13)
        np.testing.assert_array_equal(f["atom_id"][:], np.arange(2048))
        m = f["n_core_pre"][:n]
        masks = f["largest_member"][:n]
        parents = (
            f["source_cell"][:] if method == "surrogate" else np.arange(m.shape[1])
        )
        draws = (
            f["draw_id"][:]
            if method == "surrogate"
            else np.zeros(m.shape[1], dtype=int)
        )
        results = []
        for cell in range(m.shape[1]):
            core = m[:, cell, 0]
            windows = np.lib.stride_tricks.sliding_window_view(core, 6)
            candidates = np.flatnonzero(
                (windows.min(1) > threshold) & (windows[:, -1] > windows[:, 0])
            )
            first = next(
                (
                    a
                    for a in candidates
                    if persistent_start(
                        m[:, cell : cell + 1],
                        masks[:, cell : cell + 1],
                        a + 5,
                        dict(persistence_frames=6, minimum_overlap=0.5),
                        threshold,
                    )
                    is not None
                ),
                None,
            )
            if method == "surrogate":
                ev = rec["events"][cell]
                if (int(first) if first is not None else None) != (
                    ev["first"] if ev else None
                ):
                    raise ValueError(
                        f"Producer event and independent archive check disagree: {path}/{cell}"
                    )
            overlaps = None
            if first is not None:
                ids = masks[first : first + 6, cell]
                overlaps = (
                    (ids[1:] & ids[:-1]).sum(1)
                    / np.minimum(ids[:-1].sum(1), ids[1:].sum(1))
                ).tolist()
            results.append(
                dict(
                    cohort=cohort,
                    shard=path.parent.name,
                    method=method,
                    cell=int(parents[cell]),
                    draw=int(draws[cell]),
                    time=times.tolist(),
                    core=core.tolist(),
                    ever_cross=bool((core > threshold).any()),
                    n_start=float(core[0]),
                    n_end=float(core[-1]),
                    maximum=float(core.max()),
                    onset=None if first is None else float(times[first]),
                    confirmed=None if first is None else float(times[first + 5]),
                    right_censor=float(times[-1]),
                    adjacent_overlaps=overlaps,
                )
            )
    return results


def summary(rows, cohort, method):
    ys = [r for r in rows if r["cohort"] == cohort and r["method"] == method]
    parents = set((r["shard"] if cohort == "fresh" else "", r["cell"]) for r in ys)
    e = [r for r in ys if r["onset"] is not None]
    out = dict(
        n_paths=len(ys),
        n_parents=len(parents),
        ever_cross=sum(r["ever_cross"] for r in ys),
        confirmed=len(e),
        onset_median_tau_among_observed=None
        if not e
        else float(np.median([r["onset"] for r in e])),
        min_observed_adjacent_overlap=None
        if not e
        else min(min(r["adjacent_overlaps"]) for r in e),
        by_parent=[
            dict(
                shard=tag,
                cell=cell,
                confirmed=sum(
                    r["onset"] is not None
                    for r in ys
                    if r["cell"] == cell
                    and (cohort == "historical" or r["shard"] == tag)
                ),
                n=sum(
                    1
                    for r in ys
                    if r["cell"] == cell
                    and (cohort == "historical" or r["shard"] == tag)
                ),
            )
            for tag, cell in sorted(parents)
        ],
    )
    if len(parents) == len(ys):
        ci = binomtest(len(e), len(ys)).proportion_ci(0.95, method="wilson")
        out["birth_fraction_wilson95"] = [ci.low, ci.high]
    return out


def report(cfg):
    result = resolve_path(cfg["output"])
    data = resolve_path(cfg["simulation_output"])
    rows = evaluate_history(resolve_path(cfg["historical"]), "historical", "MD")
    for i in range(cfg["historical_batches"]):
        rows += evaluate_history(
            data / f"historical-{i:02d}" / "history.h5", "historical", "surrogate"
        )
    for tag in ("test-00", "test-01"):
        rows += evaluate_history(
            resolve_path(cfg["long"]) / tag / "history.h5", "fresh", "MD"
        )
        rows += evaluate_history(data / tag / "history.h5", "fresh", "surrogate")
    stats = {
        c: {m: summary(rows, c, m) for m in ("MD", "surrogate")}
        for c in ("historical", "fresh")
    }
    by_cell = {
        m: {
            (r["shard"], r["cell"]): r["onset"] is not None
            for r in rows
            if r["method"] == m and r["cohort"] == "fresh"
        }
        for m in ("MD", "surrogate")
    }
    stats["paired_fresh"] = {
        f"md_{int(a)}_surrogate_{int(b)}": sum(
            v == a and by_cell["surrogate"][k] == b for k, v in by_cell["MD"].items()
        )
        for a in (False, True)
        for b in (False, True)
    }
    save_json(result / "technical/event-histories.json", rows)
    save_json(result / "technical/events.json", stats)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    palette = {"MD": "#106876", "surrogate": "#cc632d"}
    for m in palette:
        sample = [r for r in rows if r["method"] == m and r["cohort"] == "fresh"]
        times = np.asarray(sample[0]["time"])
        cumulative = np.mean(
            [
                times >= (r["confirmed"] if r["confirmed"] is not None else np.inf)
                for r in sample
            ],
            axis=0,
        )
        axs[0].step(
            times,
            cumulative,
            where="post",
            lw=2.3,
            color=palette[m],
            label=("Исходная MD" if m == "MD" else "Аппроксимация сил"),
        )
    axs[0].set(
        title="16 новых расплавов",
        xlabel=r"Время, $\tau_{\rm LJ}$",
        ylabel="Доля с подтверждённым ядром",
        ylim=(-0.035, 1.035),
    )
    axs[0].legend(frameon=False)
    case = [r for r in rows if r["cohort"] == "historical" and r["cell"] == 0]
    for r in [r for r in case if r["method"] == "surrogate"]:
        axs[1].plot(r["time"], r["core"], lw=1, color=palette["surrogate"], alpha=0.45)
    md = next(r for r in case if r["method"] == "MD")
    axs[1].plot(md["time"], md["core"], lw=2, color=palette["MD"])
    axs[1].axhline(200, color="#666", ls="--", lw=1)
    axs[1].set(
        title="Исторический расплав 0 · MD и 8 ветвей",
        xlabel=r"Время, $\tau_{\rm LJ}$",
        ylabel="Масса ядра",
    )
    for ax in axs:
        ax.spines[["right", "top"]].set_visible(False)
    write_figure(fig, result / "plots/birth")
    import wandb

    run = wandb.Api().run("teshbek/PointCloudMaterials/" + cfg["run_id"])
    run.summary.update(
        {
            f"birth/{c}/{m}/fraction": stats[c][m]["confirmed"] / stats[c][m]["n_paths"]
            for c in ("historical", "fresh")
            for m in ("MD", "surrogate")
        }
    )
    run.summary.update()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", default="configs/training/lj3d_radial_force_20261126.yaml"
    )
    args = p.parse_args()
    report(load_config(args.config, resolve_tokens=True))
