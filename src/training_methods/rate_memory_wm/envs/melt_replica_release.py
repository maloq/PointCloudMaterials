"""Verify independent parents, shared launch states and native MD replicates without reading event outcomes."""

import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from .melt_cohort import verify
from .melt_replicates import digest


def fingerprint(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def prior_launches(root):
    parent = root.parent
    previous = set()
    for name in ("lj3d-melt-birth-fixed-20261126", "lj3d-melt-birth-confirm-20261126"):
        manifest = load_config(parent / name / "manifest.json")
        for shard in manifest["shards"]:
            previous.update(cell["initial_positions_sha256"] for cell in shard["parents"])
    with h5py.File(parent / "lj3d-unseeded-cold-20261126/history.h5") as f:
        previous.update(fingerprint(x) for x in f["positions"][0])
    with h5py.File(parent / "lj3d-melt-shooting-20261126/swarm.h5") as f:
        previous.update(fingerprint(x.astype(np.float16)) for x in f["obs_hist"][:, -1])
    return previous


def release(root):
    verify(root)
    plan = load_config(root / "plan.json")
    manifest = load_config(root / "manifest.json")
    reference = prior_launches(root)
    for name in plan.get("extra_ancestry_comparisons", []):
        prior = load_config(root.parent / name / "manifest.json")
        reference.update(cell["initial_positions_sha256"] for batch in prior["shards"] for cell in batch["parents"])
    primary_heads = {p["initial_positions_sha256"] for batch in manifest["shards"] for p in batch["parents"]}
    if primary_heads & reference:
        raise ValueError("A new liquid overlaps a historical train, test, confirmation or shooting launch")
    units = plan["common"]
    steps = np.arange(units["max_macros"]+1) * manifest["steps_per_macro"]
    child_seeds = set()
    shape_keys = ("positions", "smoothed_positions", "w_core", "w_pre", "q4_bar", "q6_bar", "largest_member", "component_id", "n_core_pre")
    for batch in manifest["shards"]:
        tag = batch["shard"]
        source = root / tag
        launch = source / "launch_state.npz"
        replay = load_config(source / "launch-replay.json")
        if not replay["final_state_bitwise"] or replay["verified_frames"] != len(steps) or replay["sha256"] != digest(launch):
            raise ValueError(f"Invalid launch replay {tag}")
        batch["launch_state_sha256"] = replay["sha256"]
        batch["final_state_sha256"] = digest(source / "final_state.npz")
        with np.load(launch) as init, h5py.File(source / "history.h5") as parent:
            np.testing.assert_array_equal(init["atom_id"], parent["atom_id"][:])
            for field in ("positions", "smoothed_positions"):
                np.testing.assert_array_equal(init[field].astype(np.float16), parent[field][0])
            batch["restart_cells_sha256"] = [
                {key: fingerprint(init[key][j]) for key in ("positions", "velocities", "smoothed_positions")}
                for j in range(len(init["positions"]))
            ]
            next_frames = [{fingerprint(x)} for x in parent["positions"][1]]
            children = []
            for draw in (plan["replicates"]["draw_ids"] if batch["role"] == "test" else []):
                folder = root / "replicates" / tag / f"draw-{draw:02d}"
                recipe = load_config(folder / "recipe.json")
                rec = load_config(folder / "complete.json")
                sample = folder / "history.h5"
                child_seeds.add(recipe["seed"])
                if recipe["source_restart_sha256"] != replay["sha256"] or recipe["source_native_history_sha256"] != batch["sha256"] or digest(sample) != rec["history_sha256"]:
                    raise ValueError(f"Inconsistent replicate ancestry {folder}")
                with h5py.File(sample) as f:
                    if f.attrs["saved_frames"] != len(steps) or f.attrs["dt_md"] != manifest["dt_md"]:
                        raise ValueError(f"Unverified replicate cadence {folder}")
                    np.testing.assert_array_equal(f["step"][:], steps)
                    np.testing.assert_array_equal(f["atom_id"][:], init["atom_id"])
                    np.testing.assert_array_equal(f["box_length"][()], parent["box_length"][()])
                    for key in shape_keys:
                        if f[key].shape != parent[key].shape or f[key].dtype != parent[key].dtype:
                            raise ValueError(f"{folder}/{key} has a different array contract")
                    for key in ("positions","smoothed_positions","largest_member"):
                        np.testing.assert_array_equal(f[key][0], parent[key][0])
                    for i, x in enumerate(f["positions"][1]):
                        stamp = fingerprint(x)
                        if stamp in next_frames[i]:
                            raise ValueError(f"Duplicate first propagated state {tag}/{i}, draw {draw}")
                        next_frames[i].add(stamp)
                children.append(dict(draw=draw, seed=recipe["seed"], history=str(sample.relative_to(root)),
                                     sha256=rec["history_sha256"], final_state_sha256=digest(folder/"final_state.npz")))
            batch["native_replicates"] = children
    n_children = sum(len(batch["native_replicates"]) for batch in manifest["shards"])
    if len(child_seeds) != n_children or child_seeds & {s["seed"] for s in manifest["shards"]}:
        raise ValueError("Repeated native stream assignment")
    manifest.update(archive_unit="independent physical cohort with linked thermostat continuations",
                    parents=len(primary_heads), historical_heads_compared=len(reference), historical_overlap=0,
                    frames=len(steps), terminal_time=float(steps[-1] * manifest["dt_md"]),
                    production_temperature=units["production_temperature"],
                    fixed_threshold=200, persistence_frames=units["persistence_frames"], min_overlap=units["minimum_overlap"],
                    initial_and_final_restart_verification="Every primary replay reproduces every saved position and smoothed-position frame plus terminal float32 positions, velocities and CUDA RNG. All replicas share the verified full precision launch. First propagated frames differ across all draws within every parent.")
    save_json(root / "manifest.json",manifest)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True)
    args=parser.parse_args()
    cfg=load_config(args.config,resolve_tokens=True)
    release(resolve_path(cfg["output"]))
