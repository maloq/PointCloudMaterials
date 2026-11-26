"""Fit a generic central pair interaction using native total atom forces as labels."""

import argparse

import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from src.runtime.tracking import make_tracker
from .envs.lj3d import build_verlet_list, _lj_forces_verlet_eager
from .melt_transition import sha
from .central_radial import design, displacements, learned_kernel, potential_energy


def source_frames(path, ids):
    with h5py.File(path) as f:
        box = float(f["box_length"][()])
        for t in ids:
            yield torch.from_numpy(f["positions"][t]).cuda().float(), box


def total_force_labels(p, box, cutoff, k):
    neighbors = build_verlet_list(p, box, max_k=k)
    force, _ = _lj_forces_verlet_eager(p, neighbors, box, cutoff)
    return neighbors, force


def fit(cfg):
    tech = resolve_path(cfg["output"]) / "technical"
    train = resolve_path(cfg["training_root"])
    manifest = train / "manifest.json"
    if sha(manifest) != cfg["training_manifest_sha256"]:
        raise ValueError("Training ancestry changed")
    receipts = {
        s["shard"]: s for s in load_config(manifest)["shards"] if s["role"] == "train"
    }
    nodes = cfg["nodes"]
    gram = torch.zeros((nodes, nodes), dtype=torch.float64, device="cuda")
    rhs = torch.zeros(nodes, dtype=torch.float64, device="cuda")
    count = 0
    clipped = 0
    with make_tracker(cfg, output_dir=tech, run_id=cfg["run_id"]) as tracker:
        for shard in cfg["train_shards"]:
            recipe = load_config(train / shard / "recipe.json")["generator"]
            path = train / shard / "history.h5"
            if sha(path) != receipts[shard]["sha256"]:
                raise ValueError(f"Incorrect training history {shard}")
            cutoff = recipe["r_cut"]
            for p, box in source_frames(path, cfg["train_frames"]):
                ix, f = total_force_labels(p, box, cutoff, recipe["verlet_skin_k"])
                for pos, ids, labels in zip(p.split(1), ix.split(1), f.split(1)):
                    a = design(displacements(pos, ids, box), cutoff, nodes)
                    y = labels.flatten()
                    mask = y.abs() < 150
                    clipped += int((~mask).sum())
                    a = a[mask].double()
                    y = y[mask].double()
                    gram.addmm_(a.T, a)
                    rhs.addmv_(a.T, y)
                    count += len(y)
            print("Accumulated total-force equations", shard, count, flush=True)
        eye = torch.eye(nodes, dtype=gram.dtype, device=gram.device)
        second = eye[:-2] - 2 * eye[1:-1] + eye[2:]
        h = (
            gram
            + cfg["roughness_weight"] * (second.T @ second)
            + cfg["ridge_weight"] * eye
        )
        coef = torch.linalg.solve(h, rhs).cpu().numpy()
        if not np.isfinite(coef).all():
            raise ValueError("Non-finite force-matching solution")
        energy = potential_energy(coef, cutoff**2 / (nodes - 1))
        target = tech / "learned-interaction.npz"
        np.savez(
            target,
            coefficient=coef.astype("f4"),
            energy=energy.astype("f4"),
            cutoff=cutoff,
        )
        diag = dict(
            train_equations=count,
            train_saturated_components=clipped,
            train_configurations=len(cfg["train_shards"])
            * 8
            * len(cfg["train_frames"]),
        )
        tracker.log(
            {"fit/smoothness_penalty": float(np.square(np.diff(coef, n=2)).sum())},
            step=1,
        )
        tracker.summary(diag)
    save_json(
        tech / "fit.json",
        dict(
            **diag,
            table_sha256=sha(target),
            source_sha256=sha(__file__),
            training_histories={s: receipts[s]["sha256"] for s in cfg["train_shards"]},
        ),
    )
    print("Fit complete", diag, flush=True)


def load_force(cfg, compile_graph=True):
    tech = resolve_path(cfg["output"]) / "technical"
    path = tech / "learned-interaction.npz"
    if sha(path) != load_config(tech / "fit.json")["table_sha256"]:
        raise ValueError("Fitted interaction checksum mismatch")
    with np.load(path) as data:
        kernel = learned_kernel(
            torch.from_numpy(data["coefficient"]).cuda(),
            torch.from_numpy(data["energy"]).cuda(),
        )
    return torch.compile(kernel) if compile_graph else kernel


def audit(cfg, shard):
    base = resolve_path(cfg["reference_root"]) / shard
    recipe = load_config(base / "recipe.json")["generator"]
    kernel = load_force(cfg, False)
    samples = []
    for p, box in source_frames(base / "history.h5", cfg["heldout_force_frames"]):
        ix, target = total_force_labels(
            p, box, recipe["r_cut"], recipe["verlet_skin_k"]
        )
        pred, _ = kernel(p, ix, box, recipe["r_cut"])
        diff = (pred - target).double()
        samples.append(
            torch.stack(
                (
                    diff.square().mean((1, 2)),
                    target.double().square().mean((1, 2)),
                    diff.abs().amax((1, 2)),
                    diff.abs().mean((1, 2)),
                ),
                -1,
            )
            .cpu()
            .numpy()
        )
    target = (
        resolve_path(cfg["evaluation_output"])
        / "technical/force-audit"
        / f"{shard}.npz"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, stats=np.stack(samples), frames=cfg["heldout_force_frames"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("fit", "measure", "audit", "rollout", "report")
    )
    parser.add_argument(
        "--config", default="configs/training/lj3d_total_force_match_20261126.yaml"
    )
    parser.add_argument("--coordinate", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--shard")
    parser.add_argument("--draw", type=int)
    a = parser.parse_args()
    cfg = load_config(a.config, resolve_tokens=True)
    if a.coordinate:
        cfg.update(
            load_config(
                "configs/training/lj3d_coordinate_match_20261126.yaml",
                resolve_tokens=True,
            )
        )
    cfg["evaluation_output"] = cfg["output"]
    cfg["reference_draws"] = 4
    if a.transfer:
        if a.stage == "fit":
            raise ValueError("Size transfer uses the frozen N=2048 coefficients")
        cfg.update(
            load_config(
                "configs/analysis/lj_force_match_transfer_20261126.yaml",
                resolve_tokens=True,
            )
        )
    if a.transfer and a.coordinate:
        cfg.update(
            evaluation_output=cfg["transfer_output"],
            simulation_output=cfg["transfer_simulation_output"],
            thermostat_seed=cfg["transfer_seed"],
        )
    if a.stage == "measure":
        from .envs.coordinate_microtrace import measure

        measure(cfg)
    elif a.stage == "fit" and a.coordinate:
        from .coordinate_match import fit as coordinate_fit

        coordinate_fit(cfg)
    elif a.stage == "fit":
        fit(cfg)
    elif a.stage == "audit":
        audit(cfg, a.shard)
    elif a.stage == "rollout":
        from .envs.force_matched import rollout

        rollout(cfg, a.shard, a.draw)
    else:
        from .eval.lj_force_match import report

        report(cfg)
