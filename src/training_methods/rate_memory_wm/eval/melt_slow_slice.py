"""Show one train-defined time-lagged coordinate of MD and free evolution on the same plane."""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import torch

from src.runtime.config import load_config, save_json
from ..melt_slow_field import RECIPE, paths, slow
from ..melt_transition import sha
from .melt_figures import write_figure


@torch.no_grad()
def make_figure(cfg):
    tech, out = paths(cfg)
    fit = load_config(out / "fit.json")
    ck = out / "final.pt"
    if sha(ck) != fit["sha256"]:
        raise ValueError("Unverified slow-coordinate checkpoint")
    rep = torch.load(ck, map_location="cpu", weights_only=True)["representation"]
    coords = []
    # Same sampling design in every training liquid. Both displayed rows use this frozen scale.
    for name in cfg["training"]:
        with h5py.File(tech / "encoded" / f"{name}.h5") as f:
            sample = torch.from_numpy(f["z"][:, ::32]).flatten(0, 1)
            coords.append(slow(sample, rep)[:, 0].flatten().numpy())
    lo, hi = np.quantile(np.concatenate(coords), [0.01, 0.99])
    ids = np.array([0, 96, 192, 299])
    name = cfg["test"][0]
    iz = 4
    cell = 0
    draw = 0
    with h5py.File(tech / "encoded" / f"{name}.h5") as f:
        z = torch.from_numpy(f["z"][cell, ids])
        md = slow(z, rep)[:, 0, :, :, iz].numpy()
        time = f["time"][ids]
    with h5py.File(out / "forecasts" / f"{name}.h5") as f:
        frames = f["saved_latent_frames"][:]
        indices = np.searchsorted(frames, ids)
        np.testing.assert_array_equal(frames[indices], ids)
        model = f["sampled_slow"][cell, draw, indices, 0, :, :, iz].astype(np.float32)
    launch_error = float(np.abs(md[0] - model[0]).max())
    np.testing.assert_allclose(md[0], model[0], rtol=0.006, atol=0.003)
    norm = TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi)
    fig, ax = plt.subplots(2, 4, figsize=(8.4, 4.3), layout="constrained")
    for i, (data, label) in enumerate(((md, "MD"), (model, "Прогноз"))):
        for j, m in enumerate(data):
            image = ax[i, j].imshow(
                m.T, norm=norm, origin="lower", cmap="RdBu_r", interpolation="nearest"
            )
            ax[i, j].set(xticks=[], yticks=[])
            if i == 0:
                ax[i, j].set_title(f"{time[j]:.1f} τ".replace(".", ","))
            if j == 0:
                ax[i, j].set_ylabel(label)
    fig.colorbar(
        image, ax=ax, shrink=0.84, extend="both", label="Первая медленная координата"
    )
    fig.suptitle("Один и тот же срез пространственного латентного поля")
    write_figure(fig, out.parent / "plots/slow-coordinate")
    save_json(
        out / "slice.json",
        dict(
            shard=name,
            parent=cell,
            draw=draw,
            channel=0,
            z_plane=iz,
            frames=ids.tolist(),
            scale_quantiles=[0.01, 0.99],
            scale=[float(lo), float(hi)],
            train_time_stride=32,
            maximum_initial_difference=launch_error,
            same_frame_voxel_correlations=[
                float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
                for a, b in zip(md, model)
            ],
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    make_figure(load_config(RECIPE, resolve_tokens=True))
