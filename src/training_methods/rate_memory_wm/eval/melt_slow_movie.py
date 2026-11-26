"""Render an existing native and slow-field trajectory at their shared native cadence."""

from fractions import Fraction

import av
import h5py
import matplotlib.pyplot as plt
import numpy as np

from src.runtime.config import load_config, save_json
from ..melt_spatial_cache import TECH
from ..melt_spatial_readout import RECIPE
from ..melt_transition import sha
from .melt_voxel_component import connected_fields


def make_movie():
    arm = TECH.parent / "analyses/slow-field"
    tag = "prospect-00"
    primary = TECH / "reference" / f"{tag}-draw-0.h5"
    forecast = arm / "technical/forecasts" / f"{tag}.h5"
    with h5py.File(primary) as f, h5py.File(forecast) as sim:
        times = f["time"][:]
        np.testing.assert_allclose(times, np.arange(300) * 0.4)
        np.testing.assert_allclose(times, sim["time"][:])
        md = f["target"][0, :, 0].astype(np.float32)
        predicted = connected_fields(sim["fields"][0, 0])[:, 0]
        native_raw_sha = f.attrs["source_sha256"]
        model_sha = sim.attrs["model_sha256"]
        probe_sha = sim.attrs["readout_sha256"]
    comparison = (
        TECH.parent
        / "analyses/prospective-spatial-comparison/technical/parent-trajectories.npz"
    )
    with np.load(comparison) as d:
        masses = np.stack((d["native_mass"][0, 0], d["slow-field_mass"][0, 0]))
    np.testing.assert_allclose(
        predicted.sum((1, 2, 3)), masses[1], rtol=1e-5, atol=1e-4
    )
    # Match the previously published true-encoded-MD readout scale exactly.
    columns = []
    for name in load_config(RECIPE)["train"]:
        with h5py.File(TECH / "encoded" / f"{name}.h5") as f:
            for p, ix in enumerate(f["atom_first"][:]):
                if ix >= 0:
                    columns.append(
                        f["target"][p, ix : ix + 6, 0].astype("f4").sum(-1).ravel()
                    )
    ceiling = float(np.quantile(np.concatenate(columns), 0.99))
    colors = ["#13767c", "#bd4d2c"]
    fig = plt.figure(figsize=(10, 6.6), dpi=110, facecolor="white")
    grid = fig.add_gridspec(
        2,
        3,
        left=0.09,
        right=0.93,
        bottom=0.09,
        top=0.87,
        width_ratios=(1, 1, 0.045),
        height_ratios=(1.63, 1),
        hspace=0.28,
        wspace=0.15,
    )
    fig.text(
        0.09,
        0.966,
        "Расплав из одного старта",
        fontsize=20,
        weight="bold",
        ha="left",
        va="top",
    )
    clock = fig.text(0.93, 0.955, "", ha="right", va="top", fontsize=15)
    images = []
    maps = np.stack([md.sum(-1), predicted.sum(-1)])
    for i, title in enumerate(
        ("Молекулярная динамика", "Свободный прогноз из z при t = 0")
    ):
        ax = fig.add_subplot(grid[0, i])
        im = ax.imshow(
            maps[i, 0].T,
            cmap="magma",
            origin="lower",
            interpolation="nearest",
            vmin=0,
            vmax=ceiling,
        )
        ax.set(xticks=[], yticks=[])
        ax.set_title(title, fontsize=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
        images.append(im)
    colorbar = fig.colorbar(images[0], cax=fig.add_subplot(grid[0, 2]), extend="max")
    colorbar.set_label("Масса ядра в столбце сетки")
    ax = fig.add_subplot(grid[1, :])
    ax.set(
        xlim=(0, times[-1]),
        ylim=(-8, max(215.0, masses.max() * 1.10)),
        xlabel="Время, τ LJ",
        ylabel="Масса ядра",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ln = []
    markers = []
    for i, name in enumerate(("MD", "Прогноз")):
        ax.plot(times, masses[i], lw=1.2, color=colors[i], alpha=0.28)
        (live,) = ax.plot([], [], lw=2.0, color=colors[i], label=name)
        (dot,) = ax.plot([], [], "o", ms=5, color=colors[i])
        ln.append(live)
        markers.append(dot)
    ax.axhline(200, ls="--", color="#6d737a", lw=1.0, label="Порог 200")
    arrow = ax.axvline(0, color="0.4", lw=0.9, ls=":")
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=9)
    video = arm / "plots/md-vs-slow-trajectory.mp4"
    pending = video.with_suffix(".partial.mp4")
    fps = 20
    with av.open(str(pending), "w", options={"movflags": "+faststart"}) as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.width, stream.height = fig.canvas.get_width_height()
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        for j, t in enumerate(times):
            clock.set_text(f"t = {t:.1f} τ LJ".replace(".", ","))
            for i in (0, 1):
                images[i].set_data(maps[i, j].T)
                ln[i].set_data(times[: j + 1], masses[i, : j + 1])
                markers[i].set_data([t], [masses[i, j]])
            arrow.set_xdata([t, t])
            fig.canvas.draw()
            rgb = np.ascontiguousarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = j
            frame.time_base = Fraction(1, fps)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    plt.close(fig)
    with av.open(str(pending)) as inp:
        stream = inp.streams.video[0]
        elapsed = np.array([float(fr.pts * fr.time_base) for fr in inp.decode(stream)])
        assert len(elapsed) == len(times)
        np.testing.assert_allclose(elapsed, np.arange(len(times)) / fps, atol=1e-7)
        np.testing.assert_allclose(elapsed * fps * 0.4, times, atol=1e-7)
        duration = float(stream.duration * stream.time_base)
        np.testing.assert_allclose(duration, len(times) / fps)
        size = [stream.width, stream.height]
    pending.replace(video)
    save_json(
        arm / "technical/movie.json",
        dict(
            movie=video.name,
            sha256=sha(video),
            source=str(primary),
            source_sha256=native_raw_sha,
            model_sha256=model_sha,
            readout_sha256=probe_sha,
            forecast_sha256=sha(forecast),
            mass_comparison_sha256=sha(comparison),
            shard=tag,
            parent=0,
            draw=0,
            representation="xy projection of largest native MD component and spatially connected decoded free slow forecast, fixed box coordinates",
            color_scale=[0, ceiling],
            scale_source="original 96-parent spatial readout training set, p99 over projected columns in the six frames at each first native birth",
            frame_count=len(elapsed),
            size=size,
            fps=fps,
            seconds=duration,
            native_first=float(times[0]),
            native_last=float(times[-1]),
            native_spacing=0.4,
            mass_at_start=masses[:, 0].tolist(),
            mass_at_end=masses[:, -1].tolist(),
            peak_mass=masses.max(1).tolist(),
            validation="Every decoded video PTS matches its native MD time after linear playback scaling.",
        ),
    )
    print(video, len(times), duration, flush=True)


if __name__ == "__main__":
    make_movie()
