"""Freeze and verify role-disjoint fixed-horizon batches from the existing unseeded LJ producer."""

import argparse
import hashlib
import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from .lj3d import (
    LJ3DSwarmConfig,
    _integrate_verlet_segment,
    build_fcc_supercell,
    prepare_lj_liquids,
)


def freeze(plan, root):
    root.mkdir(parents=True, exist_ok=False)
    if len({v["seed"] for v in plan["shards"].values()}) != len(plan["shards"]):
        raise ValueError("Independent LJ shards require distinct random seeds")
    common = plan["common"]
    if common["post_frames"] < common["max_macros"]:
        raise ValueError("A birth could terminate this fixed-horizon release early")
    save_json(root / "plan.json", plan)
    for tag, spec in plan["shards"].items():
        save_json(
            root / "recipes" / f"{tag}.json",
            {
                **common,
                "collection": plan["collection"],
                "seed": spec["seed"],
                "role": spec["role"],
                "shard": tag,
                "output": str(root / tag),
            },
        )


@torch.no_grad()
def restart(shard):
    recipe = load_config(shard / "recipe.json")
    plan = recipe["plan"]
    c = LJ3DSwarmConfig(**recipe["generator"])
    torch.manual_seed(recipe["seed"])
    dev = torch.device("cuda")
    lattice, box = build_fcc_supercell(c.n_atoms, c.rho_star, dev)
    p, v = prepare_lj_liquids(c, lattice, box, torch.zeros(plan["liquids"], device=dev))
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
        p, v, _, bar, _, _ = _integrate_verlet_segment(p, v, **args)
    args["t_star"] = plan["production_temperature"]
    tmp = shard / "launch_state.partial.npz"
    target = shard / "launch_state.npz"
    with h5py.File(shard / "history.h5") as f:
        np.savez(
            tmp,
            positions=p.cpu().numpy(),
            velocities=v.cpu().numpy(),
            smoothed_positions=bar.cpu().numpy(),
            atom_id=f["atom_id"][:],
            step=0,
            cuda_rng=torch.cuda.get_rng_state().cpu().numpy(),
        )
        with np.load(tmp) as start:
            p = torch.from_numpy(start["positions"]).cuda()
            v = torch.from_numpy(start["velocities"]).cuda()
            torch.cuda.set_rng_state(torch.from_numpy(start["cuda_rng"]))
        for i in range(int(f.attrs["saved_frames"])):
            if i:
                p, v, _, bar, _, _ = _integrate_verlet_segment(p, v, **args)
            for xyz, name in ((p, "positions"), (bar, "smoothed_positions")):
                np.testing.assert_array_equal(
                    xyz.cpu().numpy().astype("f2"),
                    f[name][i],
                    err_msg=f"{name}, frame {i}",
                )
        with np.load(shard / "final_state.npz") as archived:
            for x, key in (
                (p, "positions"),
                (v, "velocities"),
                (torch.cuda.get_rng_state(), "cuda_rng"),
            ):
                np.testing.assert_array_equal(x.cpu().numpy(), archived[key])
    tmp.replace(target)
    save_json(
        shard / "launch-replay.json",
        dict(
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            verified_frames=i + 1,
            final_state_bitwise=True,
            gpu=torch.cuda.get_device_name(),
        ),
    )
    print(
        f"Verified launch through all {i + 1} saved frames and the final float32 restart for {shard.name}"
    )


def verify(root):
    plan = load_config(root / "plan.json")
    heads = set()
    shards = []
    for tag, spec in plan["shards"].items():
        path = root / tag / "history.h5"
        recipe = load_config(path.parent / "recipe.json")
        complete = load_config(path.parent / "complete.json")
        with path.open("rb") as inp:
            digest = hashlib.file_digest(inp, "sha256").hexdigest()
        if digest != complete["history_sha256"] or recipe["plan"] != load_config(
            root / "recipes" / f"{tag}.json"
        ):
            raise ValueError(f"Recipe or history fingerprint mismatch in {tag}")
        n = plan["common"]["max_macros"] + 1
        cells = plan["common"]["liquids"]
        generator = recipe["generator"]
        with h5py.File(path) as f:
            if int(f.attrs["saved_frames"]) != n or f["positions"].shape != (
                n,
                cells,
                generator["n_atoms"],
                3,
            ):
                raise ValueError(f"Incomplete history at {path}")
            np.testing.assert_array_equal(
                f["step"][:], np.arange(n) * generator["steps_per_macro"]
            )
            np.testing.assert_array_equal(
                f["atom_id"][:], np.arange(generator["n_atoms"])
            )
            np.testing.assert_allclose(
                f.attrs["dt_md"], generator["dt_md"], rtol=0, atol=0
            )
            parents = []
            for cell, initial in enumerate(f["positions"][0]):
                head = hashlib.sha256(initial.tobytes()).hexdigest()
                if head in heads:
                    raise ValueError(f"Duplicate initial cell in {tag}/{cell}")
                heads.add(head)
                parents.append(dict(id=f"{tag}/{cell}", initial_positions_sha256=head))
        shards.append(
            dict(
                shard=tag,
                role=spec["role"],
                seed=spec["seed"],
                history=f"{tag}/history.h5",
                sha256=digest,
                frames=n,
                parents=parents,
            )
        )
    save_json(
        root / "manifest.json",
        dict(
            collection=plan["collection"],
            dt_md=generator["dt_md"],
            steps_per_macro=generator["steps_per_macro"],
            shards=shards,
        ),
    )
    print(
        f"Verified {len(heads)} unique parent melts in {len(shards)} batches",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "verify", "restart"))
    parser.add_argument("--shard")
    parser.add_argument(
        "--config", default="configs/simulation/lj3d_melt_birth_fixed_20261126.yaml"
    )
    args = parser.parse_args()
    plan = load_config(args.config, resolve_tokens=True)
    root = resolve_path(plan["output"])
    if args.stage == "freeze":
        freeze(plan, root)
    elif args.stage == "restart":
        restart(root / args.shard)
    else:
        verify(root)
