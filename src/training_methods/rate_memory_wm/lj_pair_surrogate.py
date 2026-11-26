"""Fit and propagate an atomistic radial force table for the LJ birth positive control."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from src.runtime.tracking import make_tracker
from .envs.lj3d import (
    LJ3DSwarmConfig,
    _integrate_verlet_segment,
    _lj_forces_verlet_eager,
    build_fcc_supercell,
    build_verlet_list,
    prepare_lj_liquids,
)
from .envs.order_params import (
    compute_steinhardt_lechner_dellago,
    largest_cluster_membership,
)
from .envs.unseeded import persistent_start


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def teacher(distance2):
    # Unclipped analytic pair supervision. The native generator clips only after summing neighbors.
    q = torch.as_tensor(distance2, dtype=torch.float64).clamp_min(0.68)
    inv = q.reciprocal()
    a = inv**3
    return (-24 * inv * (2 * a * a - a)).numpy()


def pair_fn(table_f, table_e, low, high):
    n = len(table_f) - 1

    def force(p, idx, box, cutoff):
        batch, atoms, k = idx.shape
        neighbor = torch.gather(
            p, 1, idx.long().reshape(batch, -1, 1).expand(-1, -1, 3)
        ).view(batch, atoms, k, 3)
        dx = neighbor - p.unsqueeze(2)
        dx = dx - box * torch.round(dx / box)
        q = dx.square().sum(-1)
        x = (q.clamp(low, high) - low) * (n / (high - low))
        i = x.long().clamp(0, n - 1)
        alpha = x - i
        inside = q < cutoff * cutoff
        coef = (table_f[i] + alpha * (table_f[i + 1] - table_f[i])) * inside
        pot = (table_e[i] + alpha * (table_e[i + 1] - table_e[i])) * inside
        return (coef.unsqueeze(-1) * dx).sum(2).clamp(-150, 150), 0.5 * pot.sum(2)

    return force


def fit(cfg):
    tech = resolve_path(cfg["output"]) / "technical"
    tech.mkdir(parents=True, exist_ok=True)
    training = resolve_path(cfg["training"])
    if digest(training) != cfg["training_sha256"]:
        raise ValueError("Unexpected train dataset")
    with h5py.File(training) as f:
        rows = np.flatnonzero(f["split"][:] == 0)
        np.testing.assert_array_equal(np.unique(f["source_id"][rows]), np.arange(8))
        xyz = f["obs_hist"][rows, -1]
        box = float(f["box_length"][rows[0]])
        cutoff = json.loads(f.attrs["metadata_json"])["r_cut"]
    distances = []
    for p in xyz:
        pos = p.astype(np.float64) % box
        a, b = cKDTree(pos, boxsize=box).query_pairs(cutoff, output_type="ndarray").T
        dx = pos[b] - pos[a]
        dx -= box * np.rint(dx / box)
        distances.append(np.einsum("ij,ij->i", dx, dx))
    # Deterministic disjoint edge samples for fitting and a train-ancestry interpolation audit.
    x = np.sort(np.concatenate([q[::2] for q in distances]))
    query = np.linspace(x[0], x[-1], cfg["knots"])
    i = np.searchsorted(x, query).clip(1, len(x) - 1)
    knots = np.unique(
        np.where(abs(x[i] - query) < abs(x[i - 1] - query), x[i], x[i - 1])
    )
    spline = PchipInterpolator(knots, teacher(knots))
    low = cfg["effective_distance2_floor"]
    high = cutoff**2
    grid = np.linspace(low, high, cfg["table_nodes"])
    values = spline(grid)
    # dU/d(r²) = F_over_r/2. Set the pair energy to zero at cutoff.
    e_spline = spline.antiderivative()
    energy = (e_spline(grid) - e_spline(high)) * 0.5
    check = np.concatenate([q[1::2] for q in distances])
    err = np.interp(check, grid, values) - teacher(check)
    force = pair_fn(
        torch.tensor(values, device="cuda", dtype=torch.float32),
        torch.tensor(energy, device="cuda", dtype=torch.float32),
        low,
        high,
    )
    diff = []
    target = []
    for pos in xyz:
        p = torch.as_tensor(pos[None], device="cuda")
        v = build_verlet_list(p, box)
        native, _ = _lj_forces_verlet_eager(p, v, box, cutoff)
        approx, _ = force(p, v, box, cutoff)
        diff.append((native - approx).cpu().numpy())
        target.append(native.cpu().numpy())
    tab = tech / "radial-table.npz"
    stats = dict(
        heldout_edge_coefficient_rmse=np.sqrt(np.mean(err**2)).item(),
        train_geometry_force_rmse=float(np.sqrt(np.mean(np.square(diff)))),
        train_geometry_force_rms=float(np.sqrt(np.mean(np.square(target)))),
        train_geometry_force_max_abs_error=float(np.max(np.abs(diff))),
    )
    np.savez_compressed(
        tab,
        coefficient=values.astype("f4"),
        energy=energy.astype("f4"),
        low=low,
        high=high,
        knots=knots,
    )
    tracker = make_tracker(cfg, output_dir=tech, run_id=cfg["run_id"])
    tracker.log({"fit/" + k: v for k, v in stats.items()}, step=1)
    tracker.summary(stats)
    tracker.close()
    save_json(
        tech / "fit.json",
        dict(
            **stats,
            table_sha256=digest(tab),
            training_sha256=cfg["training_sha256"],
            rows=rows.tolist(),
            source_ids=list(range(8)),
            knots=len(knots),
            knot_range=knots[[0, -1]].tolist(),
            audit_edges=len(check),
            train_edges=len(x),
            teacher="analytic unclipped LJ radial pair force coefficient at sampled train pair distances",
            force_fn="linear interpolation of frozen table, periodic cutoff and native atom-wise force clipping",
        ),
    )


def historic_restart(cfg):
    path = resolve_path(cfg["historical"])
    recipe = json.loads((path.parent / "recipe.json").read_text())
    c = LJ3DSwarmConfig(**recipe["generator"])
    dev = torch.device("cuda")
    torch.manual_seed(recipe["seed"])
    lattice, box = build_fcc_supercell(c.n_atoms, c.rho_star, dev)
    p, v = prepare_lj_liquids(
        c, lattice, box, torch.zeros(recipe["plan"]["liquids"], device=dev)
    )
    args = segment(c, box, c.t_star)
    for _ in range(c.history_len):
        p, v, _, bar, _, _ = _integrate_verlet_segment(p, v, **args)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(p.cpu().numpy().astype("f2"), f["positions"][0])
        np.testing.assert_array_equal(
            bar.cpu().numpy().astype("f2"), f["smoothed_positions"][0]
        )
    tech = resolve_path(cfg["output"]) / "technical"
    np.savez(
        tech / "historical-start.npz",
        positions=p.cpu().numpy(),
        velocities=v.cpu().numpy(),
        smoothed_positions=bar.cpu().numpy(),
        atom_id=np.arange(c.n_atoms),
    )
    save_json(
        tech / "historical-replay.json",
        dict(
            seed=recipe["seed"],
            gpu=torch.cuda.get_device_name(),
            atom_positions_float16_exact=True,
            smoothed_positions_float16_exact=True,
            source_history=str(path),
        ),
    )


def segment(c, box, t):
    return dict(
        box_len=box,
        steps=c.steps_per_macro,
        dt=c.dt_md,
        t_star=t,
        gamma=c.gamma_langevin,
        r_cut=c.r_cut,
        verlet_k=c.verlet_skin_k,
        rebuild_every=c.verlet_rebuild_every,
        vib_window=c.vib_window_steps,
    )


@torch.no_grad()
def rollout(cfg, shard):
    tech = resolve_path(cfg["output"]) / "technical"
    hist = shard.startswith("historical-")
    ix = int(shard.split("-")[-1])
    if hist:
        old = resolve_path(cfg["historical"]).parent
        start = tech / "historical-start.npz"
        repeats = cfg["historical_draws_per_batch"]
        n_steps = 199
    else:
        old = resolve_path(cfg["long"]) / shard
        start = old / "launch_state.npz"
        repeats = cfg["fresh_draws_per_parent"]
        n_steps = 299
    recipe = load_config(old / "recipe.json")
    c = LJ3DSwarmConfig(**recipe["generator"])
    box = float(recipe["box"])
    with np.load(start) as launch:
        p, v, bar = [
            torch.from_numpy(np.tile(launch[k], (repeats, 1, 1))).cuda()
            for k in ("positions", "velocities", "smoothed_positions")
        ]
        parents = len(launch["positions"])
        np.testing.assert_array_equal(launch["atom_id"], np.arange(c.n_atoms))
    parent_id = np.tile(np.arange(parents), repeats)
    draw_id = np.repeat(np.arange(repeats), parents) + (ix * repeats if hist else 0)
    source = old / "history.h5"
    with h5py.File(source) as f:
        np.testing.assert_array_equal(
            p[:parents].cpu().numpy().astype("f2"), f["positions"][0]
        )
        np.testing.assert_array_equal(
            bar[:parents].cpu().numpy().astype("f2"), f["smoothed_positions"][0]
        )
    tab = tech / "radial-table.npz"
    fit_rec = load_config(tech / "fit.json")
    if digest(tab) != fit_rec["table_sha256"]:
        raise ValueError("Force table fingerprint changed")
    with np.load(tab) as fitted:
        force = torch.compile(
            pair_fn(
                torch.from_numpy(fitted["coefficient"]).cuda(),
                torch.from_numpy(fitted["energy"]).cuda(),
                float(fitted["low"]),
                float(fitted["high"]),
            )
        )
    seed = cfg["thermostat_seed"] + ix + (0 if hist else 1000)
    torch.manual_seed(seed)
    args = segment(c, box, cfg["production_temperature"])
    folder = resolve_path(cfg["simulation_output"]) / shard
    folder.mkdir(parents=True, exist_ok=True)
    save_json(
        folder / "recipe.json",
        dict(
            ancestry=shard if not hist else "lj3d-unseeded-cold-20261126",
            source_restart=str(start),
            restart_sha256=digest(start),
            source_md=str(source),
            potential="force-supervised radial interpolation table",
            table_sha256=fit_rec["table_sha256"],
            physics=dict(
                **asdict(c), production_temperature=cfg["production_temperature"]
            ),
            seed=seed,
            native_output="zero-based stable atom IDs; t=0 shared; trailing-mean structures and instantaneous positions",
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            job=os.getenv("SLURM_JOB_ID"),
            steps=n_steps,
            force_file_sha256=digest(__file__),
        ),
    )
    n = len(p)
    time = np.arange(n_steps + 1, dtype=np.int64) * c.steps_per_macro
    data_path = folder / "history.h5"
    tmp = data_path.with_suffix(".partial.h5")
    event_cfg = dict(persistence_frames=6, minimum_overlap=0.50)
    events = [None] * n
    mass_history = np.empty((n_steps + 1, n, 2), dtype="f4")
    max_error = 0.0
    with h5py.File(tmp, "w") as f:
        f["atom_id"] = np.arange(c.n_atoms, dtype="i4")
        f["source_cell"] = parent_id
        f["draw_id"] = draw_id
        f["step"] = time
        f["box_length"] = np.float32(box)
        f.attrs.update(
            dt_md=c.dt_md, saved_frames=0, table_sha256=fit_rec["table_sha256"]
        )
        for key, dtype, tail in [
            ("positions", "f2", (c.n_atoms, 3)),
            ("smoothed_positions", "f2", (c.n_atoms, 3)),
            ("largest_member", "?", (c.n_atoms,)),
            ("component_id", "i4", (c.n_atoms,)),
            ("w_core", "f4", (c.n_atoms,)),
            ("w_pre", "f4", (c.n_atoms,)),
            ("n_core_pre", "f4", (2,)),
        ]:
            f.create_dataset(
                key, (n_steps + 1, n, *tail), dtype=dtype, chunks=(1, 1, *tail)
            )
        for t in range(n_steps + 1):
            if t:
                p, v, _, bar, _, _ = _integrate_verlet_segment(
                    p, v, **args, force_fn=force
                )
            op = compute_steinhardt_lechner_dellago(bar, box)
            mass, mask, labels = largest_cluster_membership(
                op["w_core"], op["w_pre"], op["nbr_idx"], op["dist"]
            )
            if (
                not torch.isfinite(mass).all()
                or not torch.isfinite(p).all()
                or not torch.isfinite(v).all()
            ):
                raise ValueError(f"Nonfinite trajectory {shard} {t}")
            for key, arr in (("positions", p), ("smoothed_positions", bar)):
                y = arr.cpu().numpy()
                a = y.astype(np.float16)
                max_error = max(max_error, float(abs(a.astype("f4") - y).max()))
                f[key][t] = a
            mass_history[t] = mass.cpu().numpy()
            f["n_core_pre"][t] = mass_history[t]
            for key, tensor in (
                ("largest_member", mask),
                ("component_id", labels),
                ("w_core", op["w_core"]),
                ("w_pre", op["w_pre"]),
            ):
                f[key][t] = tensor.cpu().numpy()
            f.attrs.modify("saved_frames", t + 1)
            count = event_cfg["persistence_frames"]
            if t >= count - 1:
                sl = slice(t - count + 1, t + 1)
                candidates = np.flatnonzero(
                    (mass_history[sl, :, 0] > c.cryst_absorb_threshold).all(0)
                )
                for i in candidates:
                    if (
                        events[i] is None
                        and persistent_start(
                            mass_history[sl, i : i + 1],
                            f["largest_member"][sl, i : i + 1],
                            count - 1,
                            event_cfg,
                            c.cryst_absorb_threshold,
                        )
                        is not None
                    ):
                        events[i] = dict(first=int(t - count + 1), confirmed=t)
            if t % 25 == 0 or t == n_steps:
                f.flush()
                print(
                    shard,
                    "macro",
                    t,
                    "events",
                    sum(e is not None for e in events),
                    flush=True,
                )
        f.attrs["max_quantization_error_sigma"] = max_error
    tmp.replace(data_path)
    np.savez(
        folder / "final_state.npz",
        positions=p.cpu().numpy(),
        velocities=v.cpu().numpy(),
        step=time[-1],
        cuda_rng=torch.cuda.get_rng_state().cpu().numpy(),
    )
    save_json(
        folder / "complete.json",
        dict(
            events=events,
            source_cell=parent_id.tolist(),
            draw_id=draw_id.tolist(),
            last_macro=n_steps,
            dt_macro=c.dt_md * c.steps_per_macro,
            max_quantization_error_sigma=max_error,
            history_sha256=digest(data_path),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "historic-restart", "rollout"])
    p.add_argument(
        "--config", default="configs/training/lj3d_radial_force_20261126.yaml"
    )
    p.add_argument("--shard")
    a = p.parse_args()
    cfg = load_config(a.config, resolve_tokens=True)
    if a.stage == "fit":
        fit(cfg)
    elif a.stage == "historic-restart":
        historic_restart(cfg)
    else:
        rollout(cfg, a.shard)
