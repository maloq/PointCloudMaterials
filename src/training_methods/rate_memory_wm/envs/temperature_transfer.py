"""Native matched-temperature continuations of an existing set of unseeded LJ restarts."""

import argparse
import os
from pathlib import Path
import shutil

import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from src.runtime.paths import storage_path
from .lj3d import LJ3DSwarmConfig, _integrate_verlet_segment
from .melt_replicates import digest
from .order_params import compute_steinhardt_lechner_dellago, largest_cluster_membership
from ..lj_pair_surrogate import segment

PLAN = Path("configs/simulation/lj3d_temperature_transfer_20261126.yaml")


def freeze(cfg):
    base = storage_path("simulation_runs")
    source = base / cfg["source_release"]
    if digest(source / "manifest.json") != cfg["source_manifest_sha256"]:
        raise ValueError("Source melt release changed")
    manifest = load_config(source / "manifest.json")
    shards = {r["shard"]: r for r in manifest["shards"] if r["role"] == "test"}
    if sorted(shards) != cfg["shards"]:
        raise ValueError(
            "Temperature comparison must use all original test parents in order"
        )
    sources = [
        Path(__file__),
        Path(__file__).with_name("lj3d.py"),
        Path(__file__).with_name("lj3d_melt.py"),
        Path(__file__).with_name("order_params.py"),
        Path(__file__).parents[1] / "lj_pair_surrogate.py",
        PLAN,
    ]
    for arm in cfg["temperatures"].values():
        out = base / arm["release"]
        out.mkdir(exist_ok=False)
        (out / "technical").mkdir()
        for f in sources:
            shutil.copyfile(f, out / "technical" / f.name)
        for name, native in shards.items():
            init = source / name / "launch_state.npz"
            if digest(init) != native["launch_state_sha256"]:
                raise ValueError(f"Source restart mismatch in {name}")
            dest = out / name
            dest.mkdir()
            shutil.copyfile(init, dest / init.name)
            shutil.copyfile(
                source / name / "launch-replay.json", dest / "launch-replay.json"
            )
        save_json(
            out / "plan.json",
            dict(
                **cfg,
                arm=arm,
                producer_sha256=digest(Path(__file__)),
                recipe_sha256=digest(PLAN),
                source_root=str(source),
            ),
        )


@torch.no_grad()
def run(cfg, key, shard, draw):
    arm = cfg["temperatures"][key]
    src = storage_path("simulation_runs") / cfg["source_release"] / shard
    root = storage_path("simulation_runs") / arm["release"]
    frozen = load_config(root / "plan.json")
    if frozen["recipe_sha256"] != digest(PLAN) or frozen["producer_sha256"] != digest(
        Path(__file__)
    ):
        raise ValueError("Frozen native temperature protocol or producer changed")
    ix = cfg["shards"].index(shard)
    if draw not in cfg["draws"]:
        raise ValueError(f"Unregistered draw {draw}")
    out = root / shard / f"draw-{draw:02d}"
    out.mkdir(exist_ok=True)
    receipt = out / "complete.json"
    if receipt.exists():
        if digest(out / "history.h5") != load_config(receipt)["history_sha256"]:
            raise ValueError(f"Changed prior run {out}")
        return
    source_cfg = load_config(src / "recipe.json")
    c = LJ3DSwarmConfig(**source_cfg["generator"])
    box = float(source_cfg["box"])
    assert (
        c.n_atoms,
        c.rho_star,
        c.t_star,
        c.gamma_langevin,
        c.dt_md,
        c.steps_per_macro,
    ) == (2048, 0.982, 0.78, 0.5, 0.004, 100)
    init = root / shard / "launch_state.npz"
    sha = digest(init)
    if sha != load_config(src / "launch-replay.json")["sha256"]:
        raise ValueError(f"Incorrect shared phase point {shard}")
    with np.load(init) as f:
        p, v, bar = [
            torch.from_numpy(f[name]).cuda()
            for name in ("positions", "velocities", "smoothed_positions")
        ]
        ids = f["atom_id"]
        assert int(f["step"]) == 0 and np.array_equal(ids, np.arange(c.n_atoms))
    seed = arm["seed_base"] + 10 * ix + draw
    torch.manual_seed(seed)
    n = cfg["frames"]
    kw = segment(c, box, arm["temperature"])
    save_json(
        out / "recipe.json",
        dict(
            collection=arm["release"],
            parent_shard=shard,
            draw=draw,
            seed=seed,
            source_release=cfg["source_release"],
            source_restart=str(init),
            source_restart_sha256=sha,
            restart_sha256=sha,
            source_native_history_sha256=load_config(src / "complete.json")[
                "history_sha256"
            ],
            generator=source_cfg["generator"],
            box=box,
            production_temperature=arm["temperature"],
            preparation_temperature=c.t_star,
            seed_rule=cfg["seed_rule"],
            source_sha256=digest(Path(__file__)),
            job=os.environ.get("SLURM_JOB_ID"),
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
        ),
    )
    context = {k: [] for k in ("positions", "velocities", "smoothed_positions")}
    tmp = out / "history.partial.h5"
    max_error = 0.0
    with h5py.File(src / "history.h5") as template, h5py.File(tmp, "w") as f:
        for name, array in template.items():
            f.create_dataset(
                name, shape=array.shape, dtype=array.dtype, chunks=array.chunks
            )
        f["step"][:] = np.arange(n) * c.steps_per_macro
        f["atom_id"][:] = ids
        f["box_length"][()] = box
        f.attrs.update(
            saved_frames=0, dt_md=c.dt_md, production_temperature=arm["temperature"]
        )
        f.create_dataset("kinetic_temperature", shape=(n, len(p)), dtype="f8")
        for i in range(n):
            if i:
                p, v, _, bar, _, _ = _integrate_verlet_segment(p, v, **kw)
            op = compute_steinhardt_lechner_dellago(bar, box)
            mass, member, labels = largest_cluster_membership(
                op["w_core"], op["w_pre"], op["nbr_idx"], op["dist"]
            )
            vel = v.double()
            kinetic = (vel - vel.mean(1, keepdim=True)).square().sum((1, 2)) / (
                3 * (c.n_atoms - 1)
            )
            if not torch.isfinite(kinetic).all() or not torch.isfinite(mass).all():
                raise FloatingPointError(f"Nonfinite {out}/{i}")
            for name, tensor in (("positions", p), ("smoothed_positions", bar)):
                full = tensor.cpu().numpy()
                quant = full.astype(np.float16)
                max_error = max(max_error, float(np.abs(full - quant).max()))
                f[name][i] = quant
            for name, tensor in (
                ("kinetic_temperature", kinetic),
                ("largest_member", member),
                ("component_id", labels),
                ("n_core_pre", mass),
                *((k, op[k]) for k in ("q4_bar", "q6_bar", "w_core", "w_pre")),
            ):
                f[name][i] = tensor.cpu().numpy()
            if not i:
                for name in (
                    "positions",
                    "smoothed_positions",
                    "largest_member",
                ):
                    np.testing.assert_array_equal(f[name][0], template[name][0])
                # Same atoms and coordinates can sum in a different order across GPU families.
                np.testing.assert_allclose(
                    f["n_core_pre"][0], template["n_core_pre"][0], rtol=3e-6, atol=2e-6
                )
            if draw == 0 and i in cfg["context_frames"]:
                for name, tensor in (
                    ("positions", p),
                    ("velocities", v),
                    ("smoothed_positions", bar),
                ):
                    context[name].append(tensor.cpu().numpy())
            f.attrs.modify("saved_frames", i + 1)
            if i % 75 == 0:
                print(f"{key} {shard}/{draw} {i + 1}/{n}", flush=True)
        f.attrs["max_quantization_error_sigma"] = max_error
    tmp.replace(out / "history.h5")
    if draw == 0:
        np.savez(
            out / "context_state.npz",
            frame=cfg["context_frames"],
            atom_id=ids,
            **{k: np.stack(y) for k, y in context.items()},
        )
    np.savez(
        out / "final_state.npz",
        positions=p.cpu().numpy(),
        velocities=v.cpu().numpy(),
        smoothed_positions=bar.cpu().numpy(),
        cuda_rng=torch.cuda.get_rng_state().cpu().numpy(),
        step=(n - 1) * c.steps_per_macro,
        atom_id=ids,
    )
    save_json(
        receipt,
        dict(
            frames=n,
            last_macro=n - 1,
            history_sha256=digest(out / "history.h5"),
            final_state_sha256=digest(out / "final_state.npz"),
            context_sha256=digest(out / "context_state.npz") if draw == 0 else None,
            maximum_quantization_error_sigma=max_error,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--arm", choices=("t050", "t060"))
    parser.add_argument("--shard")
    parser.add_argument("--draw", type=int)
    args = parser.parse_args()
    plan = load_config(PLAN)
    if args.stage == "freeze":
        freeze(plan)
    else:
        run(plan, args.arm, args.shard, args.draw)
