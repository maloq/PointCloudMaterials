"""Synchronize a measured LJ shooting trajectory and an autonomous trajectory in latent space."""

import argparse
import hashlib
import json
from pathlib import Path

import av
import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm, Normalize
from PIL import Image

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from src.training_methods.core import build_method
from ..envs.order_params import compute_steinhardt_lechner_dellago
from ..probes.info_probes import _node_invariant_features
from .melt_figures import write_figure
from .melt_forecast import launch_state, tensor


def scalar_and_amplitude(model, flat, channel, scalar):
    shape = flat.shape[:-1]
    scalar_size = model.num_nodes * model.d_s
    s = flat[..., :scalar_size].reshape(*shape, model.num_nodes, model.d_s)
    e = flat[..., scalar_size:].reshape(*shape, model.num_nodes, model.d_v, -1)
    amp = _node_invariant_features(s, e, model.bottleneck.degree_dims)[..., channel]
    return s[..., scalar], amp


def plane(x, grid, iz):
    return x.reshape(-1, grid, grid, grid)[:, :, :, iz].transpose(1, 2)


@torch.no_grad()
def collect(root, out):
    spec = load_config(root / "technical/study.json")["evaluation"]
    (parent,) = load_config(root / "technical/verified-fits.json")
    arm = root / f"beta-{parent['beta']:g}" / "technical"
    cfg = load_config(arm / "resolved_config.json")
    checkpoint = arm / "last.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != parent["checkpoint_sha256"]:
        raise ValueError(f"Unexpected checkpoint {checkpoint}")
    model = build_method(cfg).cuda().eval()
    model.load_state_dict(
        torch.load(checkpoint, map_location="cuda", weights_only=False)["model"]
    )
    ref = load_config(root / "analyses/prestructure-layers/technical/m4.json")
    channel = ref["raw_channel"]["mu"]["invariant"]
    if (
        ref["checkpoint_sha256"] != digest
        or channel != model.d_s + 3
        or model.l_degrees != (4, 6)
    ):
        raise ValueError(
            "Expected the verified second degree-six channel for this checkpoint"
        )
    with np.load(arm / "forecast.npz") as saved:
        scalar = int(saved["channel"])
        scalar_refs = [saved[k] for k in ("md_maps", "wm_maps")]
    anchor, iz = spec["anchor"], spec["iz"]
    mb, wb = spec["md_branch"], spec["model_branch"]
    device = torch.device("cuda")
    grid = model.grid_size
    with h5py.File(cfg["data"]["swarm_path"]) as f:
        meta = json.loads(f.attrs["metadata_json"])
        dt = meta["dt_macro"]
        train = np.flatnonzero(f["split"][:] == 0)
        np.testing.assert_array_equal(
            np.unique(f["source_id"][train]), spec["source_ids_train"]
        )
        if (
            int(f["source_id"][anchor]) not in spec["source_ids_test"]
            or anchor in train
        ):
            raise ValueError("Illustration must use a held-out launch")
        steps = f["obs_swarm_fut"].shape[2]
        np.testing.assert_allclose(
            dt, meta["dt_md"] * meta["config"]["steps_per_macro"]
        )
        np.testing.assert_allclose(dt, model.dt_macro)
        training = {"initial": [], "md": [], "model": [], "order": []}
        for row in [*train, anchor]:
            box = float(f["box_length"][row])
            torch.manual_seed(spec["seed"] + int(row))
            initial, past = launch_state(model, f, row, device)
            packed, _, _ = model.rollout(
                initial.mu_s, initial.mu_eq, past_zs=past, steps=steps, swarm_size=4
            )
            sw, aw = scalar_and_amplitude(model, packed[0, wb], channel, scalar)
            future = f["obs_swarm_fut"][row, mb]
            coords = tensor(future, device)[None, None]
            encoded = model.encode_ema_targets(coords, tensor([box], device))
            sm, am = scalar_and_amplitude(model, encoded[0, 0], channel, scalar)
            a0 = _node_invariant_features(
                initial.mu_s, initial.mu_eq, model.bottleneck.degree_dims
            )[0, :, channel]
            xyz0 = f["obs_hist"][row, -1]
            if row != anchor:
                for name, value in (("initial", a0), ("md", am), ("model", aw)):
                    training[name].append(value.cpu().numpy().ravel())
                training["order"].append(
                    compute_steinhardt_lechner_dellago(tensor(xyz0, device)[None], box)[
                        "q6_bar"
                    ]
                    .cpu()
                    .numpy()
                    .ravel()
                )
                continue
            md, wm = [
                plane(torch.cat([a0[None], a]), grid, iz).cpu().numpy()
                for a in (am, aw)
            ]
            # The scalar archived in the earlier three-frame comparison independently checks
            # branch identity, flattening, plane orientation and time index at three horizons.
            indices = np.asarray(spec["macros"]) - 1
            for check, target in zip((sm, sw), scalar_refs):
                np.testing.assert_allclose(
                    plane(check, grid, iz).cpu().numpy()[indices],
                    target,
                    rtol=2e-4,
                    atol=5e-5,
                )
            xyz = np.concatenate([xyz0[None], future.astype("f4")]) % box
            order = np.stack(
                [
                    compute_steinhardt_lechner_dellago(
                        tensor(frame, device)[None], box
                    )["q6_bar"][0]
                    .cpu()
                    .numpy()
                    for frame in xyz
                ]
            )
            source = int(f["source_id"][row])
    quantiles = {
        k: np.quantile(np.concatenate(v), [0.01, 0.99]).tolist()
        for k, v in training.items()
    }
    ranges = np.array([quantiles[k] for k in ("initial", "md", "model")])
    limits = [ranges[:, 0].min(), ranges[:, 1].max()]
    np.testing.assert_array_equal(md[0], wm[0])
    for array in (md, wm, xyz, order):
        if not np.isfinite(array).all():
            raise ValueError("Nonfinite trajectory data")
    tech = out / "technical"
    tech.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        tech / "paths.npz",
        time=np.arange(steps + 1) * dt,
        md=md,
        wm=wm,
        xyz=xyz,
        order=order,
        limits=limits,
        order_limits=quantiles["order"],
        box=box,
        iz=iz,
        grid=grid,
        trained_until=model.rollout_steps * dt,
    )
    save_json(
        tech / "provenance.json",
        dict(
            checkpoint_sha256=digest,
            epoch=parent["epoch"],
            anchor=anchor,
            source=source,
            md_branch=mb,
            wm_branch=wb,
            seed=spec["seed"] + anchor,
            gpu=torch.cuda.get_device_name(),
            md_future="instantaneous archived float16 coordinates, native EMA future targets",
            initial="common M4 launch mean with four causal memory frames",
            channel=channel,
            degree=6,
            multiplicity_index=1,
            slice_z_index=iz,
            train_rows=train.tolist(),
            train_quantiles=quantiles,
            latent_limits=limits,
            md_step=meta["dt_md"],
            macro_dt=dt,
            measured_scalar_check_macros=spec["macros"],
            forecast_training_horizon=model.rollout_steps * dt,
        ),
    )


def render(out):
    a = np.load(out / "technical/paths.npz")
    times, box, iz, g = a["time"], float(a["box"]), int(a["iz"]), int(a["grid"])
    info = load_config(out / "technical/provenance.json")
    atom_norm = Normalize(*a["order_limits"], clip=True)
    lat_norm = LogNorm(*a["limits"], clip=True)
    titles = ["Атомы MD", "Код кадров MD", "Латентная симуляция"]
    colors = ["#126c78", "#c55426"]
    means = [a[k].mean((1, 2)) for k in ("md", "wm")]

    def panels(fig, axes, i):
        xyz = a["xyz"][i]
        slab = np.floor(xyz[:, 2] / box * g) == iz
        atoms = axes[0].scatter(
            xyz[slab, 0],
            xyz[slab, 1],
            s=22,
            c=a["order"][i, slab],
            norm=atom_norm,
            cmap="cividis",
            edgecolors="none",
        )
        for ax, key in zip(axes[1:], ("md", "wm")):
            field = ax.imshow(
                a[key][i],
                origin="lower",
                extent=(0, box, 0, box),
                cmap="magma",
                norm=lat_norm,
                interpolation="nearest",
            )
        for ax in axes:
            ax.set(aspect="equal", xlim=(0, box), ylim=(0, box), xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_color("#cabfb4")
        return atoms, field

    def colorbars(fig, gs, atoms, field):
        for mapping, slot, title in (
            (atoms, gs[0, 0], r"Локальный порядок атомов  $\bar q_6$"),
            (
                field,
                gs[0, 1:],
                r"Амплитуда канала  $\ell=6$  ·  общая логарифмическая шкала",
            ),
        ):
            cbar = fig.colorbar(
                mapping, cax=fig.add_subplot(slot), orientation="horizontal"
            )
            ticks = (
                np.geomspace(*a["limits"], 4)
                if mapping is field
                else np.linspace(*a["order_limits"], 3)
            )
            cbar.set_ticks(ticks, labels=[f"{v:.2g}".replace(".", ",") for v in ticks])
            cbar.ax.minorticks_off()
            cbar.outline.set_visible(False)
            cbar.ax.tick_params(labelsize=8, length=2)
            cbar.set_label(title, fontsize=9, labelpad=2)

    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, t in enumerate(times):
        fig = plt.figure(figsize=(9.6, 6.6), dpi=120)
        gs = fig.add_gridspec(
            3,
            3,
            left=0.11,
            right=0.965,
            bottom=0.12,
            top=0.81,
            height_ratios=(1, 0.045, 0.55),
            wspace=0.12,
            hspace=0.50,
        )
        fig.text(0.075, 0.925, "Один старт расплава LJ", fontsize=22, weight="semibold")
        fig.text(
            0.075,
            0.87,
            f"Старт {info['anchor']}  ·  плоскость XY  ·  время от старта",
            fontsize=12,
        )
        fig.text(
            0.965,
            0.887,
            f"{t:.1f}".replace(".", ",") + r"  $\tau_{\rm LJ}$",
            ha="right",
            fontsize=20,
        )
        axs = [fig.add_subplot(gs[0, j]) for j in range(3)]
        for ax, name in zip(axs, titles):
            ax.set_title(name, fontsize=13, pad=6)
        dots, im = panels(fig, axs, i)
        colorbars(fig, gs[1, :].subgridspec(1, 3, wspace=0.45), dots, im)
        trace = fig.add_subplot(gs[2, :])
        trace.axvspan(a["trained_until"], times[-1], color="#eeebe7", zorder=0)
        for v, c, name in zip(means, colors, titles[1:]):
            trace.plot(times[: i + 1], v[: i + 1], color=c, lw=2.3, label=name)
            trace.plot(t, v[i], "o", color=c, ms=4)
        trace.set(
            yscale="log",
            xlim=(times[0], times[-1]),
            ylim=(min(map(min, means)) * 0.8, max(map(max, means)) * 1.22),
            xlabel=r"Время от старта, $\tau_{\rm LJ}$",
            ylabel="Средняя\nамплитуда",
        )
        trace.set_xticks(times[::2])
        trace.grid(axis="y", alpha=0.2)
        trace.spines[["top", "right"]].set_visible(False)
        trace.legend(loc="center right", frameon=False, ncol=2, fontsize=9)
        fig.text(
            0.075,
            0.023,
            "Серый интервал — продолжение за горизонтом обучения.",
            fontsize=10,
        )
        fig.canvas.draw()
        frames.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        )
        plt.close(fig)
    frames[0].save(
        plots / "trajectory.gif",
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=[800] + [600] * (len(frames) - 2) + [1400],
        disposal=2,
    )
    with av.open(
        str(plots / "trajectory.mp4"), "w", options={"movflags": "+faststart"}
    ) as movie:
        stream = movie.add_stream("libx264", rate=5)
        stream.width, stream.height = frames[0].size
        stream.pix_fmt = "yuv420p"
        for i, im in enumerate(frames):
            for _ in range(4 if i == 0 else 7 if i == len(frames) - 1 else 3):
                for packet in stream.encode(av.VideoFrame.from_image(im)):
                    movie.mux(packet)
        for packet in stream.encode():
            movie.mux(packet)
    indices = [0, len(times) // 2, len(times) - 1]
    fig = plt.figure(figsize=(8.0, 7.7))
    gs = fig.add_gridspec(
        4,
        3,
        left=0.15,
        right=0.95,
        bottom=0.10,
        top=0.86,
        height_ratios=(1, 1, 1, 0.065),
        hspace=0.2,
        wspace=0.1,
    )
    fig.text(
        0.06, 0.95, "Реальная и латентная траектории", fontsize=20, weight="semibold"
    )
    fig.text(
        0.06,
        0.91,
        f"Расплав LJ  ·  старт {info['anchor']}  ·  один срез XY",
        fontsize=11,
    )
    for row, i in enumerate(indices):
        axs = [fig.add_subplot(gs[row, j]) for j in range(3)]
        if row == 0:
            for ax, name in zip(axs, titles):
                ax.set_title(name, fontsize=12)
        dots, im = panels(fig, axs, i)
        axs[0].set_ylabel(
            f"{times[i]:.1f}".replace(".", ",") + r" $\tau_{\rm LJ}$",
            rotation=0,
            ha="right",
            va="center",
            labelpad=8,
        )
    colorbars(fig, gs[3, :].subgridspec(1, 3, wspace=0.45), dots, im)
    write_figure(fig, plots / "snapshots")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    args = p.parse_args()
    root = resolve_path(args.study)
    out = root / "analyses/paired-trajectory"
    collect(root, out)
    render(out)
