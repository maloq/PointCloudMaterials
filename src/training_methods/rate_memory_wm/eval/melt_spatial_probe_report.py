"""Summarize same-frame readout performance and a registered view for one true MD birth."""

import h5py
import matplotlib.pyplot as plt
import numpy as np

from src.runtime.config import load_config, save_json
from ..melt_spatial_cache import TECH
from ..melt_spatial_readout import RECIPE
from .melt_figures import write_figure


def report(cfg):
    output = TECH.parent / "analyses/spatial-readout"
    held = TECH / "readout/heldout"
    rows = [r for s in cfg["test"] for r in load_config(held / f"{s}.json")["rows"]]
    result = {"parents": len(rows), "endpoints": {}}
    for frame in (199, 299):

        def positive(key):
            t = np.array([r[key] for r in rows])
            return (t >= 0) & (t + 5 <= frame)

        md = positive("native_first")
        data = {}
        for key in ("coarse_md_first", "raw_decoded_first", "decoded_first"):
            y = positive(key)
            error = [
                (row[key] - row["native_first"]) * 0.4
                for row, correct in zip(rows, md & y)
                if correct
            ]
            data[key] = dict(
                tp=int(np.sum(md & y)),
                fn=int(np.sum(md & ~y)),
                fp=int(np.sum(~md & y)),
                tn=int(np.sum(~md & ~y)),
                matched_mean_onset_bias_tau=float(np.mean(error)) if error else None,
                matched_mean_absolute_onset_error_tau=float(np.mean(np.abs(error)))
                if error
                else None,
            )
        result["endpoints"][f"{frame * 0.4:.1f}"] = data
    for k in (
        "connected_mass_mae",
        "connected_mass_r",
        "raw_mass_mae",
        "raw_mass_r",
        "spatial_r",
    ):
        result[k] = np.mean([r[k] for r in rows], axis=0).tolist()
    active = [r["at_native_birth"] for r in rows if "at_native_birth" in r]
    result["at_native_birth"] = {
        k: float(np.mean([r[k] for r in active if r[k] is not None])) for k in active[0]
    }
    result["native_birth_windows"] = len(active)
    result["nonempty_readout_at_all_six_frames"] = sum(
        r["core_r"] is not None for r in active
    )
    save_json(output / "technical/summary.json", result)
    row = next(r for r in rows if r["native_first"] >= 0)
    shard, cell, on = row["shard"], row["cell"], row["native_first"]
    with (
        np.load(held / f"{shard}.npz") as f,
        h5py.File(TECH / "encoded" / f"{shard}.h5") as h,
    ):
        time = f["time"]
        md = h["target"][cell, :, 0].astype(np.float32)
        dec = f["decoded_fields"][cell, :, 0].astype(np.float32)
        m = f["md_mass"][cell]
        y = f["decoded_mass"][cell]
    columns = []
    for s in cfg["train"]:
        with h5py.File(TECH / "encoded" / f"{s}.h5") as h:
            for p, t in enumerate(h["atom_first"][:]):
                if t >= 0:
                    columns.append(
                        h["target"][p, t : t + 6, 0].astype(np.float32).sum(-1).ravel()
                    )
    upper = float(np.quantile(np.concatenate(columns), 0.99))
    fig = plt.figure(figsize=(9, 6.5), layout="constrained")
    gs = fig.add_gridspec(
        3, 5, height_ratios=(1, 1, 0.9), width_ratios=(1, 1, 1, 1, 0.06)
    )
    for i, (maps, label) in enumerate(((md, "MD"), (dec, "Из z MD"))):
        for j, t in enumerate(np.clip(on + np.array([-5, 0, 5, 20]), 0, len(time) - 1)):
            ax = fig.add_subplot(gs[i, j])
            image = ax.imshow(
                maps[t].sum(-1).T,
                cmap="magma",
                origin="lower",
                vmin=0,
                vmax=upper,
                interpolation="nearest",
            )
            ax.set(xticks=[], yticks=[])
            if i == 0:
                ax.set_title(f"t = {time[t]:.1f}".replace(".", ","))
            if j == 0:
                ax.set_ylabel(label)
    fig.colorbar(image, cax=fig.add_subplot(gs[:2, 4]), extend="max").set_label(
        "Масса ядра в столбце сетки"
    )
    ax = fig.add_subplot(gs[2, :4])
    ax.plot(time, m, color="#197181", label="MD")
    ax.plot(time, y, color="#bd5226", label="Прочитано из z этого кадра")
    ax.axhline(200, ls="--", lw=1, color="0.5")
    ax.axvline(time[on], ls=":", lw=1, color="#197181")
    ax.set(
        xlabel=r"Время от старта, $\tau_{\rm LJ}$",
        ylabel="Масса ядра",
        xlim=(time[0], time[-1]),
    )
    ax.legend(frameon=False)
    fig.suptitle("Структура, сохранённая в латентном поле реального MD-кадра")
    write_figure(fig, output / "plots/true-encoded-md")
    c = result["endpoints"]["119.6"]["decoded_first"]
    (output / "README.md").write_text(f"""# Frozen local readout on true MD frames

The readout receives the frozen posterior of the same instantaneous atomic geometry in every frame. It uses 12 scalars and four multiplet norms on the periodic 8³ grid, applies three periodic convolution layers and conditions their outputs on two learned spatial moments. All supervised targets, input/output scales and 20 training epochs used the 96 training parent histories. Input coordinates are instantaneous. Reference connectivity, soft masses and occupancies use the native smoothed MD geometry.

The 32 primary held-out paths yield {c["tp"]} correctly identified births, {c["fn"]} missed births and {c["fp"]} false positives through 119.6 LJ units, compared with the native mobile-atom-ID criterion. The mean per-parent MAE of connected core mass is {result["connected_mass_mae"]:.2f}, and mean within-parent mass correlation is {result["connected_mass_r"]:.3f}. At native birth the mean spatial core correlation is {result["at_native_birth"]["core_r"]:.3f} and the half-box-shift control gives {result["at_native_birth"]["half_box_r"]:.3f}. These local estimates use {result["nonempty_readout_at_all_six_frames"]} of {result["native_birth_windows"]} native windows with nonempty decoded maps in all six frames.

The figure takes the first native positive parent in shard and cell order ({shard}, cell {cell}), uses the same periodic coordinates and the same actual MD times for both rows. Colors are xy projections of core mass. The upper limit {upper:.3f} is the training-only 99th percentile over projected columns in six-frame windows starting at native onset. The bottom map row shows the periodic connected component selected from the decoded field. The mass history is decoded frame by frame.

[Readout reconstructions](plots/true-encoded-md.png) · [Cohort summary and endpoint confusion matrices](technical/summary.json)
""")


if __name__ == "__main__":
    report(load_config(RECIPE))
