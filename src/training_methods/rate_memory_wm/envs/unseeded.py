"""Follow spontaneous ordering in independently melted LJ cells at the Phase 1 working point."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import h5py
import numpy as np
import torch

from src.runtime.config import load_config
from src.runtime.paths import resolve_path
from .lj3d import (
    LJ3DSwarmConfig,
    _integrate_verlet_segment,
    build_fcc_supercell,
    prepare_lj_liquids,
)
from .order_params import compute_steinhardt_lechner_dellago, largest_cluster_membership


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def persistent_start(mass, members, stop, cfg, threshold):
    """Index of the first qualifying cell at this step, with adjacent membership continuity."""
    count = cfg["persistence_frames"]
    if stop < count - 1:
        return None
    sl = slice(stop - count + 1, stop + 1)
    m = mass[sl, :, 0]
    candidates = np.flatnonzero((m > threshold).all(axis=0) & (m[-1] > m[0]))
    for cell in candidates:
        ids = members[sl, cell]
        overlap = (ids[:-1] & ids[1:]).sum(axis=1) / np.minimum(
            ids[:-1].sum(axis=1), ids[1:].sum(axis=1)
        )
        if np.all(overlap >= cfg["minimum_overlap"]):
            return int(cell)
    return None


@torch.no_grad()
def simulate(config):
    cfg = load_config(config, resolve_tokens=True)
    parent = load_config(cfg["parent_config"], resolve_tokens=True)
    generator = dict(parent["data"]["generator"])
    generator.pop("kind")
    c = LJ3DSwarmConfig(**generator)
    out = resolve_path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    n, cap = cfg["liquids"], cfg["max_macros"]
    torch.manual_seed(cfg["seed"])
    dev = torch.device("cuda")
    lattice, box = build_fcc_supercell(c.n_atoms, c.rho_star, dev)
    args = dict(
        box_len=box,
        steps=c.steps_per_macro,
        dt=c.dt_md,
        t_star=c.t_star,
        gamma=c.gamma_langevin,
        r_cut=c.r_cut,
        verlet_k=c.verlet_skin_k,
        rebuild_every=c.verlet_rebuild_every,
        vib_window=c.vib_window_steps,
    )
    path = out / "history.h5"
    with h5py.File(path, "x") as f:
        sources = [
            Path(__file__),
            Path(__file__).with_name("lj3d.py"),
            Path(__file__).with_name("order_params.py"),
            Path(__file__).parents[1] / "models/harmonics.py",
            Path(__file__).parents[1] / "models/grid_encoder.py",
        ]
        for src in sources:
            shutil.copy(src, out / src.name)
        recipe = dict(
            plan=cfg,
            generator=asdict(c),
            seed=cfg["seed"],
            atom_order="fixed zero-based array index",
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            hashes={s.name: digest(s) for s in sources},
            device=torch.cuda.get_device_name(),
            torch=torch.__version__,
            job=os.environ.get("SLURM_JOB_ID"),
            box=box,
            window="trailing 50 MD steps for smoothed positions and order; instantaneous positions separate",
            origin="last preparation history frame after full unpinned melt, quench and 5 production macros",
        )
        (out / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
        f.create_dataset("atom_id", data=np.arange(c.n_atoms, dtype=np.int32))
        f.create_dataset("box_length", data=np.float32(box))
        f.attrs["dt_md"] = c.dt_md
        f.attrs["saved_frames"] = 0

        def series(key, tail, dtype):
            return f.create_dataset(
                key, shape=(cap + 1, n, *tail), chunks=(1, 1, *tail), dtype=dtype
            )

        raw = series("positions", (c.n_atoms, 3), "f2")
        smooth = series("smoothed_positions", (c.n_atoms, 3), "f2")
        mass = series("n_core_pre", (2,), "f4")
        labels = series("component_id", (c.n_atoms,), "i4")
        members = series("largest_member", (c.n_atoms,), "?")
        order = {
            key: series(key, (c.n_atoms,), "f4")
            for key in ("q4_bar", "q6_bar", "w_core", "w_pre")
        }
        steps = f.create_dataset("step", (cap + 1,), dtype="i8")
        p, v = prepare_lj_liquids(c, lattice, box, torch.zeros(n, device=dev))
        for _ in range(c.history_len):
            p, v, _, bar, _, _ = _integrate_verlet_segment(p, v, **args)
        event = None
        err = 0.0
        for t in range(cap + 1):
            if t:
                production = dict(
                    args, t_star=cfg.get("production_temperature", c.t_star)
                )
                p, v, _, bar, _, _ = _integrate_verlet_segment(p, v, **production)
            op = compute_steinhardt_lechner_dellago(bar, box)
            nc, mask, comp = largest_cluster_membership(
                op["w_core"], op["w_pre"], op["nbr_idx"], op["dist"]
            )
            m = nc.cpu().numpy()
            if (
                not np.isfinite(m).all()
                or not torch.isfinite(p).all()
                or not torch.isfinite(v).all()
            ):
                raise FloatingPointError(f"Nonfinite LJ state at macro {t}")
            if t == 0 and (m[:, 0] >= 5).any():
                raise ValueError(
                    f"Prepared cells did not all satisfy liquid mass <5 at t=0: {m[:, 0]}"
                )
            for ds, coords in ((raw, p), (smooth, bar)):
                x = coords.cpu().numpy()
                stored = x.astype(np.float16)
                err = max(err, float(np.abs(stored.astype(np.float32) - x).max()))
                ds[t] = stored
            labels[t], members[t], mass[t] = comp.cpu().numpy(), mask.cpu().numpy(), m
            for key, ds in order.items():
                ds[t] = op[key].cpu().numpy()
            steps[t] = t * c.steps_per_macro
            f.attrs.modify("saved_frames", t + 1)
            f.flush()
            if event is None:
                cell = persistent_start(mass, members, t, cfg, c.cryst_absorb_threshold)
                if cell is not None:
                    event = dict(
                        cell=cell, first=t - cfg["persistence_frames"] + 1, confirmed=t
                    )
            if t % 20 == 0 or t == cap:
                print(
                    f"macro {t}/{cap}, n_core {m[:, 0].round(1)}, event {event}",
                    flush=True,
                )
            if event and t >= event["confirmed"] + cfg["post_frames"]:
                break
        f.attrs["max_quantization_error_sigma"] = err
        np.savez(
            out / "final_state.npz",
            positions=p.cpu().numpy(),
            velocities=v.cpu().numpy(),
            step=t * c.steps_per_macro,
            cuda_rng=torch.cuda.get_rng_state().cpu().numpy(),
        )
    with path.open("rb") as inp:
        sha = hashlib.file_digest(inp, "sha256").hexdigest()
    receipt = dict(
        event=event,
        last_macro=t,
        frames=t + 1,
        max_quantization_error_sigma=err,
        history_sha256=sha,
    )
    (out / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    simulate(parser.parse_args().config)
