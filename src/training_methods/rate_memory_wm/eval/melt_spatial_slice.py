"""Compare a train-selected orientational bottleneck coordinate on a fixed xy slice."""

import argparse

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from ..melt_transition import invariants, load_parent, sha
from ..melt_latent_only import posterior
from .melt_figures import write_figure


def train_channel(cache, aliases):
    amplitudes, correlations = [], []
    for name in aliases:
        with h5py.File(cache / (name + ".h5")) as f:
            for parent in range(len(f["z"])):
                for frame in range(0, len(f["time"]), 32):
                    z = f["z"][parent, frame, 14:16].reshape(2, -1).astype("f8")
                    core = f["target"][parent, frame, 0].reshape(-1).astype("f8")
                    amplitudes.append(z)
                    zc, yc = z - z.mean(1, keepdims=True), core - core.mean()
                    norm = np.linalg.norm(zc, axis=1) * np.linalg.norm(yc)
                    if np.all(norm > 0):
                        correlations.append((zc @ yc) / norm)
    r = np.mean(correlations, axis=0)
    offset = int(np.argmax(r))
    scale = np.quantile(np.stack(amplitudes)[:, offset], (0.01, 0.99))
    return 14 + offset, r, scale


@torch.no_grad()
def encode_atomic(prospective, frames, channel):
    cfg = load_config(
        "configs/training/lj3d_total_force_match_20261126.yaml", resolve_tokens=True
    )
    if prospective:
        cfg.update(
            load_config(
                "configs/analysis/lj_atomistic_replication_20261126.yaml",
                resolve_tokens=True,
            )["force_matching"]
        )
    encoder = load_parent(
        load_config(
            "configs/training/rmwm_lj3d_frozen_transition.yaml", resolve_tokens=True
        )
    )
    shard = resolve_path(cfg["simulation_output"]) / "test-00"
    mass, digests = [], []
    for draw in range(cfg["draws_per_parent"]):
        folder = shard / f"draw-{draw:02d}"
        path = folder / "history.h5"
        digest = sha(path)
        if digest != load_config(folder / "complete.json")["history_sha256"]:
            raise ValueError(f"Changed atomic forecast {path}")
        digests.append(digest)
        with h5py.File(path) as f:
            mass.append(f["n_core_pre"][:, 0, 0])
            if draw == 0:
                xyz = torch.as_tensor(
                    np.stack([f["positions"][k, 0] for k in frames]), device="cuda"
                ).float()
                z = invariants(posterior(encoder, xyz, float(f["box_length"][()])))
                xy = (
                    z[:, :, channel]
                    .reshape(-1, 8, 8, 8)[:, :, :, 4]
                    .transpose(1, 2)
                    .half()
                    .cpu()
                    .numpy()
                )
    return xy, np.stack(mass), digests


def draw(prospective, atomistic):
    first = load_config("configs/training/rmwm_lj3d_spatial_diffusion.yaml")
    root = resolve_path(first["output"])
    cache = root / "technical/encoded"
    channel, r, scale = train_channel(cache, first["training"])
    if prospective:
        cohort, arms, bundle = (
            "prospect-00",
            {"spectral128": "Прогноз z"},
            "prospective-spatial-comparison",
        )
    else:
        cohort, arms, bundle = (
            "holdout-00",
            {"macro64": "Прогноз z, шаг 64", "macro256": "Прогноз z, шаг 256"},
            "spatial-comparison",
        )
    out = root / "analyses" / bundle
    (out / "technical").mkdir(parents=True, exist_ok=True)
    frames = np.array([0, 96, 192, 299])
    with h5py.File(cache / (cohort + ".h5")) as f:
        md = np.stack([f["z"][0, k, channel, :, :, 4].T for k in frames])
        time = f["time"][:][frames]
    maps = {"MD → z": md}
    for name, label in arms.items():
        with h5py.File(
            root / "analyses" / name / "technical/forecasts" / (cohort + ".h5")
        ) as f:
            idx = np.searchsorted(f["saved_latent_frames"][:], frames)
            np.testing.assert_array_equal(f["saved_latent_frames"][:][idx], frames)
            maps[label] = np.stack(
                [f["sampled_z"][0, 0, i, channel, :, :, 4].T for i in idx]
            )
            np.testing.assert_allclose(maps[label][0], md[0], rtol=0.003, atol=2e-4)
    with np.load(out / "technical/parent-trajectories.npz") as paths:
        masses = {
            label: paths[name + "_mass"][0]
            for name, label in [("native", "МД"), *arms.items()]
        }
    stem = "latent-slice"
    digests = []
    if atomistic:
        stem = "latent-slice-with-atoms"
        label = "Атомная модель → z"
        maps[label], masses["Атомная модель"], digests = encode_atomic(
            prospective, frames, channel
        )
        np.testing.assert_allclose(maps[label][0], md[0], rtol=0.003, atol=0.0002)
    fig = plt.figure(figsize=(13.5, len(maps) * 2.15), layout="constrained")
    grid = fig.add_gridspec(len(maps), 6, width_ratios=[1, 1, 1, 1, 0.09, 2.35])
    for row, (label, series) in enumerate(maps.items()):
        for col, (t, xy) in enumerate(zip(time, series)):
            ax = fig.add_subplot(grid[row, col])
            im = ax.imshow(
                xy,
                vmin=scale[0],
                vmax=scale[1],
                cmap="viridis",
                origin="lower",
                interpolation="nearest",
            )
            ax.set(xticks=[], yticks=[])
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(f"{t:g} τ", fontsize=11)
    fig.colorbar(
        im,
        cax=fig.add_subplot(grid[:, 4]),
        extend="both",
        label="Амплитуда канала ℓ = 6",
    )
    ax = fig.add_subplot(grid[:, 5])
    for (label, mass), color in zip(
        masses.items(), ["#005b70", "#bd4d27", "#70833d", "#5e508e"]
    ):
        lo, middle, hi = np.quantile(mass, [0.1, 0.5, 0.9], axis=0)
        t = np.arange(len(middle)) * 0.4
        ax.fill_between(t, lo, hi, color=color, alpha=0.16)
        ax.plot(t, middle, color=color, lw=2, label=label)
    ax.axhline(200, color="0.45", ls=":", lw=1)
    ax.set(xlabel="Время, τ LJ", ylabel="Масса ядра", title="Медиана и 10–90% ветвей")
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    write_figure(fig, out / "plots" / stem)
    np.savez_compressed(
        out / "technical" / (stem + ".npz"),
        time=time,
        xy=np.stack(list(maps.values())),
        labels=list(maps),
        limits=scale,
    )
    save_json(
        out / "technical" / (stem + ".json"),
        dict(
            channel=channel,
            learned_atomic_history_sha256=digests,
            training_framewise_mean_r=r.tolist(),
            training=first["training"],
            selection="Larger mean per-frame spatial correlation with native soft core between the two degree-six amplitudes. Every 32nd frame of all 96 original training parents, skipping spatially constant fields.",
            limits=scale.tolist(),
            limit_rule="1st and 99th percentiles over sampled training frames and voxels",
            test=cohort,
            parent=0,
            draw=0,
            z_index=4,
            native_frames=frames.tolist(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prospective", action="store_true")
    parser.add_argument(
        "--atomistic",
        action="store_true",
        help="Also encode independently simulated atoms (GPU)",
    )
    args = parser.parse_args()
    draw(args.prospective, args.atomistic)
