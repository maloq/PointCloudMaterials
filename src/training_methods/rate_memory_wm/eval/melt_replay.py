"""Recover the missing cage observations for already saved long LJ histories."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from ..envs.lj3d import (
    LJ3DSwarmConfig,
    _integrate_verlet_segment,
    build_fcc_supercell,
    lj_anchor_compliance,
    prepare_lj_liquids,
)


def recover(source, target):
    if target.exists():
        raise FileExistsError(f"Replay output already exists: {target}")
    recipe = json.loads((source / "recipe.json").read_text())
    c = LJ3DSwarmConfig(**recipe["generator"])
    torch.manual_seed(recipe["seed"])
    device = torch.device("cuda")
    lattice, box = build_fcc_supercell(c.n_atoms, c.rho_star, device)
    count = recipe["plan"]["liquids"]
    p, v = prepare_lj_liquids(c, lattice, box, torch.zeros(count, device=device))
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
    for _ in range(c.history_len):
        p, v, _, bar, cage, _ = _integrate_verlet_segment(p, v, **args)
    args["t_star"] = recipe["plan"]["production_temperature"]
    tmp = target.with_suffix(".partial.h5")
    with h5py.File(source / "history.h5") as src, h5py.File(tmp, "w") as dest:
        frames = int(src.attrs["saved_frames"])
        for key, dim in (("raw", 3), ("smooth", 3), ("cage", 1)):
            dest.create_dataset(key, shape=(frames, count, c.n_atoms, dim), dtype="f4")
        for step in range(frames):
            if step:
                p, v, _, bar, cage, _ = _integrate_verlet_segment(p, v, **args)
            for key, ref, value in (
                ("raw", "positions", p),
                ("smooth", "smoothed_positions", bar),
            ):
                x = value.cpu().numpy()
                if not np.array_equal(x.astype(np.float16), src[ref][step]):
                    raise ValueError(
                        f"Replay differs from archived {ref} at macro {step}"
                    )
                dest[key][step] = x
            dest["cage"][step] = cage.cpu().numpy()
        with np.load(source / "final_state.npz") as end:
            np.testing.assert_array_equal(p.cpu().numpy(), end["positions"])
            np.testing.assert_array_equal(v.cpu().numpy(), end["velocities"])
        dest.attrs["verified_frames"] = frames
        dest.attrs["gpu"] = torch.cuda.get_device_name()
    tmp.replace(target)
    print(
        f"Verified {frames} frames for {count} liquids and final float32 states",
        flush=True,
    )


def measure_compliance(source, target):
    recipe = json.loads((source / "recipe.json").read_text())
    c = LJ3DSwarmConfig(**recipe["generator"])
    generator = torch.Generator(device="cuda").manual_seed(20261127)
    with h5py.File(target, "r+") as replay:
        if "compliance" in replay and replay.attrs.get("compliance_seed") == 20261127:
            return
        shape = replay["raw"].shape
        ds = replay.require_dataset(
            "compliance.partial", shape=(*shape[:-1], c.jvp_directions), dtype="f4"
        )
        for step in range(shape[0]):
            raw = torch.from_numpy(replay["raw"][step]).cuda()
            values, _ = lj_anchor_compliance(raw, recipe["box"], c, generator=generator)
            ds[step] = values.cpu().numpy()
            if step % 40 == 0:
                print("Compliance frame", step, flush=True)
        replay.attrs["compliance_seed"] = 20261127
        replay.move("compliance.partial", "compliance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--compliance", action="store_true")
    args = parser.parse_args()
    (measure_compliance if args.compliance else recover)(args.source, args.target)
