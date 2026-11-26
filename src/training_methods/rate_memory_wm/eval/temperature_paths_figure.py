"""Show the actual spread of core trajectories from the first common test launch."""

import h5py
import matplotlib.pyplot as plt
import numpy as np

from src.runtime.config import load_config, save_json
from src.runtime.paths import REPO, resolve_path, storage_path
from ..melt_transition import sha
from .melt_figures import write_figure
from .temperature_response import ARMS, BATH, FRAME, OLD, SLOW, STUDY, TEMPS


def main():
    transfer = load_config(
        "configs/analysis/lj_atomistic_temperature_transfer_20261126.yaml"
    )
    fit = load_config(
        "configs/analysis/lj_atomistic_replication_20261126.yaml", resolve_tokens=True
    )
    sims = storage_path("simulation_runs")
    out = STUDY / "analyses/common-launch"
    archive = OLD / "prospective-spatial-comparison/technical/parent-trajectories.npz"
    sources = {str(archive.relative_to(REPO)): sha(archive)}
    with np.load(archive) as f:
        z = f["slow-field_mass"][0]
        md55 = f["native_mass"][0]
    arms = ARMS[:4]
    c = {
        "MD": "#14384a",
        "force-matched": "#007f79",
        "coordinate-matched": "#bd5e1b",
        SLOW: "#815ca7",
    }
    label = {
        "MD": "Эталонная MD",
        "force-matched": "Модель по силам",
        "coordinate-matched": "По координатам",
        SLOW: "Латентная z",
    }
    fig, axes = plt.subplots(4, 3, sharex=True, sharey=True, figsize=(10.9, 7.7))
    paths = {}
    for col, k in enumerate(TEMPS):
        for row, arm in enumerate(arms):
            if arm == SLOW:
                traces = z
            elif k == "t055" and arm == "MD":
                traces = md55
            elif k == "t055":
                root = resolve_path(
                    fit[
                        "force_matching"
                        if arm == "force-matched"
                        else "coordinate_matching"
                    ]["simulation_output"]
                )
                traces = []
                for j in range(4):
                    file = root / "test-00" / f"draw-{j:02d}" / "history.h5"
                    with h5py.File(file) as f:
                        traces.append(f["n_core_pre"][:, 0, 0])
                    sources[str(file)] = sha(file)
            else:
                t = transfer["temperatures"][k]
                collection = t["native"] if arm == "MD" else t[arm]["collection"]
                traces = []
                for j in range(4):
                    file = (
                        sims
                        / collection
                        / "compact/test-00"
                        / f"draw-{j:02d}"
                        / "summary.npz"
                    )
                    with np.load(file) as d:
                        traces.append(d["n_core_pre"][:, 0, 0])
                        np.testing.assert_array_equal(d["step"], np.arange(300) * 100)
                    sources[str(file)] = sha(file)
            paths[k + "_" + arm] = traces
            ax = axes[row, col]
            ax.axhline(200, color="#686e70", linewidth=0.8, linestyle="--", zorder=0)
            for x in traces:
                ax.plot(
                    FRAME, x, color=c[arm], lw=1, alpha=0.26 if arm == SLOW else 0.72
                )
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", alpha=0.15)
            if col == 0:
                ax.set_ylabel(
                    label[arm] + f"\n{len(traces)} ветви"
                    if len(traces) == 4
                    else label[arm] + "\n16 ветвей",
                    fontsize=10,
                )
            if row == 0:
                ax.set_title(f"$T^*={BATH[k]:.2f}$")
            ax.set(
                xlim=(0, 119.6),
                ylim=(-20, 2048),
                xticks=[0, 40, 80, 119.6],
                xticklabels=["0", "40", "80", "119,6"],
                yticks=[0, 1000, 2000],
            )
    max_mass = max(np.asarray(x).max() for x in paths.values())
    axes[0, 0].set_ylim(-20, max(2048, float(max_mass) * 1.02))
    fig.suptitle(
        "Масса кристаллического ядра в независимых ветвях одного расплава",
        y=0.98,
        fontsize=15,
    )
    fig.supxlabel(r"Время, $\tau_{\rm LJ}$", y=0.03, fontsize=11)
    fig.subplots_adjust(
        top=0.90, bottom=0.11, left=0.13, right=0.98, wspace=0.13, hspace=0.25
    )
    write_figure(fig, out / "plots/core-trajectories")
    (out / "technical").mkdir(exist_ok=True)
    np.savez_compressed(out / "technical/core-trajectories.npz", tau=FRAME, **paths)
    save_json(
        out / "technical/provenance.json",
        dict(
            parent="lj3d-spatial-extension-20261126/test-00/0",
            selection="First test shard and first cell in frozen source order, every draw.",
            inputs=sources,
        ),
    )


if __name__ == "__main__":
    main()
