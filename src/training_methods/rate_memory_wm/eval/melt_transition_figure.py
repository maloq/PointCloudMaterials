"""Plot physical ensemble forecasts at the previously declared LJ illustration start."""

import h5py
import numpy as np
import matplotlib.pyplot as plt
import torch

from src.runtime.config import load_config
from src.runtime.paths import resolve_path
from ..melt_physical_transition import propagate
from ..melt_transition import simulate
from .melt_figures import write_figure
from .melt_forecast import tensor


@torch.no_grad()
def plot(spec):
    cfg = load_config(spec["latent_plan"], resolve_tokens=True)
    example = load_config(cfg["original_study"])["evaluation"]
    root = resolve_path(spec["output"])

    def read_ck(tech, file):
        return torch.load(tech / file, map_location="cuda", weights_only=False)

    physical = read_ck(root / "technical", "physical.pt")
    latent = read_ck(resolve_path(cfg["output"]) / "technical", "transition.pt")
    row = example["anchor"]
    with (
        h5py.File(resolve_path(cfg["cache"]) / "test.h5") as test,
        h5py.File(resolve_path(cfg["dataset"])) as f,
    ):
        (i,) = np.flatnonzero(test["row"][:] == row)
        z0, p0, m0 = [
            tensor(a, "cuda")
            for a in (test["latent0"][i], test["pre0"][i], f["n_core_pre_curr"][row])
        ]
        seed = cfg["seed"] + row
        z = simulate(
            latent,
            z0,
            cfg["test_steps"],
            cfg["test_branches"],
            torch.Generator(device="cuda").manual_seed(seed),
        )
        p, m = propagate(physical, z0, p0, m0, z, seed + 730173)
        means = [test["pre"][i].mean(0), p.mean(0).cpu().numpy()]
        m0 = m0.cpu().numpy()
        masses = [f["n_core_pre_fut"][row], m.cpu().numpy()]
    with h5py.File(resolve_path(cfg["cache"]) / "train.h5") as tr:
        limits = np.quantile(tr["pre"][:], [0.01, 0.99])
    t = np.arange(cfg["test_steps"] + 1) * 0.4
    fig = plt.figure(figsize=(10.8, 7.2), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.3, 1])
    axs = top.subplots(2, 3)
    for i, mean in enumerate(means):
        for j, k in enumerate((0, 5, 11)):
            ax = axs[i, j]
            grid = mean[k].reshape(8, 8, 8)[:, :, example["iz"]].T
            im = ax.imshow(
                grid,
                origin="lower",
                cmap="viridis",
                interpolation="nearest",
                vmin=limits[0],
                vmax=limits[1],
            )
            ax.set(xticks=[], yticks=[])
            if j == 0:
                ax.set_ylabel(("MD", "Симуляция")[i])
            if i == 0:
                ax.set_title(f"{t[k + 1]:.1f}".replace(".", ",") + r" $\tau_{\rm LJ}$")
    top.colorbar(im, ax=axs.ravel().tolist(), label="Локальный вес предструктуры")
    top.suptitle(f"Старт {row}  ·  среднее поле по 32 траекториям", weight="semibold")
    for j, (ax, title) in enumerate(
        zip(bottom.subplots(1, 2), ("Масса ядра", "Масса предструктуры"))
    ):
        ax.axhline(m0[j], color="#687380", ls=":", lw=1.3, label="Старт")
        for paths, name, c in zip(masses, ("MD", "Симуляция"), ("#166b79", "#ba5529")):
            q = np.quantile(paths[..., j], [0.1, 0.5, 0.9], axis=0)
            q = np.column_stack([np.repeat(m0[j], 3), q])
            ax.fill_between(t, q[0], q[2], color=c, alpha=0.16)
            ax.plot(t, q[1], color=c, label=name)
        ax.set(
            title=title,
            xlabel=r"Время от старта, $\tau_{\rm LJ}$",
            ylabel="Эквивалент атомов",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    bottom.suptitle("Медиана и диапазон 10–90%", fontsize=12)
    write_figure(fig, root / "plots/physical-forecast")


if __name__ == "__main__":
    plot(
        load_config(
            "configs/training/rmwm_lj3d_physical_transition.yaml", resolve_tokens=True
        )
    )
