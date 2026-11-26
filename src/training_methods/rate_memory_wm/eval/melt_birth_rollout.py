"""Compare first passage of the core mass in autonomous rollouts and long unseeded LJ histories."""

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from ..envs.unseeded import persistent_start
from ..melt_physical_transition import propagate
from ..melt_transition import load_parent, observe, sha, simulate
from .melt_figures import write_figure


def mass_passage(core, count, threshold):
    windows = np.lib.stride_tricks.sliding_window_view(core, count, axis=-1)
    valid = (windows.min(-1) > threshold) & (windows[..., -1] > windows[..., 0])
    return np.where(valid.any(-1), valid.argmax(-1), -1)


@torch.no_grad()
def main():
    spec = load_config(
        "configs/training/rmwm_lj3d_physical_transition.yaml", resolve_tokens=True
    )
    cfg = load_config(spec["latent_plan"], resolve_tokens=True)
    recipe = load_config("configs/simulation/lj3d_unseeded_cold_20261126.yaml")
    root = resolve_path(cfg["output"])
    out = root / "analyses/birth-rollout"
    count = recipe["persistence_frames"]
    threshold = load_config(recipe["parent_config"])["data"]["generator"][
        "cryst_absorb_threshold"
    ]
    inputs = {}
    for key, file in (
        ("latent", root / "technical/transition.pt"),
        ("physical", resolve_path(spec["output"]) / "technical/physical.pt"),
    ):
        if sha(file) != load_config(file.parent / "fit.json")["sha256"]:
            raise ValueError(f"Checkpoint mismatch: {file}")
        inputs[key] = torch.load(file, map_location="cuda", weights_only=False)
    if sha(resolve_path(spec["long_history"])) != spec["long_sha256"]:
        raise ValueError("Long-history fingerprint mismatch")
    encoder = load_parent(cfg)
    results, trajectories, firsts = [], [], []
    with h5py.File(resolve_path(spec["long_history"])) as f:
        n = int(f.attrs["saved_frames"])
        time = f["step"][:n] * float(f.attrs["dt_md"])
        np.testing.assert_allclose(np.diff(time), encoder.dt_macro)
        md = f["n_core_pre"][:n]
        members = f["largest_member"][:n]
        for cell in range(md.shape[1]):
            xyz = torch.from_numpy(f["positions"][0, cell].astype("f4")).cuda()[None]
            z, p = observe(encoder, xyz, float(f["box_length"][()]))
            m0 = torch.from_numpy(md[0, cell]).cuda()
            paths = []
            for batch in range(4):
                seed = cfg["seed"] + 1000 * cell + batch
                trajectory = simulate(
                    inputs["latent"],
                    z[0],
                    n - 1,
                    32,
                    torch.Generator(device="cuda").manual_seed(seed),
                )
                _, masses = propagate(
                    inputs["physical"], z[0], p[0], m0, trajectory, seed + 730173
                )
                if (
                    not torch.isfinite(trajectory).all()
                    or not torch.isfinite(masses).all()
                ):
                    raise ValueError(
                        f"Nonfinite extrapolation for liquid {cell}, batch {batch}"
                    )
                paths.append(torch.cat([m0.expand(32, 1, 2), masses], 1).cpu().numpy())
            paths = np.concatenate(paths)
            first = mass_passage(paths[..., 0], count, threshold)
            md_first = next(
                (
                    j - count + 1
                    for j in range(count - 1, n)
                    if persistent_start(
                        md[:, cell : cell + 1],
                        members[:, cell : cell + 1],
                        j,
                        recipe,
                        threshold,
                    )
                    is not None
                ),
                None,
            )
            hits = first[first >= 0]
            results.append(
                dict(
                    cell=cell,
                    launch_core=float(m0[0]),
                    md_onset=None if md_first is None else time[md_first],
                    md_confirmed=None
                    if md_first is None
                    else time[md_first + count - 1],
                    md_core_max=float(md[:, cell, 0].max()),
                    model_mass_hits=len(hits),
                    model_ever_above=int((paths[..., 0].max(-1) > threshold).sum()),
                    paths=len(paths),
                    hit_time_quantiles=None
                    if not len(hits)
                    else np.quantile(time[hits], [0.1, 0.5, 0.9]).tolist(),
                    model_core_max=float(paths[..., 0].max()),
                    final_core_quantiles=np.quantile(
                        paths[:, -1, 0], [0.1, 0.5, 0.9]
                    ).tolist(),
                )
            )
            firsts.append(first)
            trajectories.append(paths)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "paths.npz",
        model_mass=trajectories,
        model_first=firsts,
        md_mass=md,
        time=time,
    )
    save_json(
        out / "results.json",
        dict(
            cells=results,
            horizon=time[-1],
            dt=encoder.dt_macro,
            threshold=threshold,
            consecutive=count,
            minimum_adjacent_atom_overlap_md=recipe["minimum_overlap"],
            model_test="mass above threshold for six frames and net growth; no atom membership output",
            base_seed=cfg["seed"],
            batches_per_cell=4,
            batch_size=32,
        ),
    )
    print(results, flush=True)
    fig, ax = plt.subplots(figsize=(8.7, 4), layout="constrained")
    lo, median, hi = np.quantile(trajectories[0][..., 0], [0.1, 0.5, 0.9], axis=0)
    ax.fill_between(time, lo, hi, color="#e8b592", alpha=0.55, label="Модель, 10–90%")
    ax.plot(time, median, color="#b65a28", lw=1.7, label="Модель, медиана")
    ax.plot(time, md[:, 0, 0], color="#126874", lw=1.8, label="MD")
    ax.axhline(threshold, ls="--", color="#686868", lw=1)
    ax.scatter(
        [results[0]["md_onset"]],
        [md[round(results[0]["md_onset"] / encoder.dt_macro), 0, 0]],
        color="#126874",
        zorder=3,
    )
    ax.set(
        xlabel=r"Время от старта, $\tau_{\rm LJ}$",
        ylabel=r"Масса ядра $n_{\rm core}$",
        xlim=(0, time[-1]),
        title="Расплав 0 · одна траектория MD и 128 прогнозов из того же старта",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncol=3)
    write_figure(fig, out / "plots/birth")


if __name__ == "__main__":
    main()
