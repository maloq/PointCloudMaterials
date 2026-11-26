"""Fork a finished LJ fit into paired constant-rate continuations and audit the resulting checkpoints."""

import argparse
import hashlib
import json
import shutil

import torch

from src.runtime.config import load_config, save_json, save_torch
from src.runtime.paths import resolve_path
from src.training_methods.core import build_method


def freeze(plan):
    release = resolve_path(plan["output"])
    if (release / "technical/plan.json").exists():
        raise FileExistsError(f"A frozen continuation plan already exists in {release}")
    original = load_config(plan["source"], resolve_tokens=True)
    layer_spec = load_config(plan["layers"], resolve_tokens=True)
    source = resolve_path(original["output"])
    source_arm = source / f"beta-{plan['parent_beta']:g}" / "technical"
    parent = source_arm / "last.pt"
    if hashlib.sha256(parent.read_bytes()).hexdigest() != plan["parent_sha256"]:
        raise ValueError(f"Unexpected parent checkpoint {parent}")
    checkpoint = torch.load(parent, map_location="cpu", weights_only=False)
    if (
        checkpoint["epoch"] + 1 != plan["parent_epoch"]
        or int(checkpoint["model"]["_step_count"]) != plan["parent_steps"]
    ):
        raise ValueError("Parent epoch or optimizer step count differs from plan")
    for arm, treatment in plan["arms"].items():
        root = release / arm
        tech = root / "technical"
        tech.mkdir(parents=True, exist_ok=True)
        beta = treatment["beta"]
        tag = f"beta-{beta:g}"
        name = f"{release.name}-{arm}"
        cfg = load_config(source_arm / "resolved_config.json")
        cfg.update(
            epochs=plan["epochs"],
            output_dir=str(root / tag),
            protocol=name,
            run_id=hashlib.sha256(name.encode()).hexdigest()[:16],
        )
        lr = treatment["lr"]
        cfg["optim"].update(lr=lr, min_lr=lr, warmup_epochs=0)
        cfg["rmwm"]["beta"] = beta
        for tracker in cfg["tracking"]:
            if tracker["kind"] == "wandb":
                tracker["name"] = name
        # Keep the complete physical/EMA state, Adam moments, step counts and RNG streams.
        # The first 20-epoch cosine schedule has ended. Initialize a flat continuation.
        optimizer = torch.optim.AdamW(build_method(cfg).parameters(), lr=lr)
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group in optimizer.param_groups:
            group.update(lr=lr, initial_lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=plan["epochs"], eta_min=lr
        )
        fork = tech / "fork.pt"
        save_torch(
            fork,
            {
                **checkpoint,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
        )
        cfg["resume"] = str(fork)
        save_json(tech / f"{tag}.json", cfg)
        save_json(
            tech / "study.json",
            dict(output=str(root), beta=[beta], evaluation=original["evaluation"]),
        )
        save_json(
            tech / "layers.json", {**layer_spec, "study": str(root), "beta": beta}
        )
        for file in ("birth-lineage.npz", "birth.json"):
            shutil.copyfile(source / "technical" / file, tech / file)
    save_json(release / "technical/plan.json", plan)


def audit(plan, arm):
    root = resolve_path(plan["output"]) / arm
    beta = plan["arms"][arm]["beta"]
    tech = root / f"beta-{beta:g}" / "technical"
    checkpoint = tech / "last.pt"
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    epoch = ckpt["epoch"] + 1
    steps = int(ckpt["model"]["_step_count"])
    if (epoch, steps) != (plan["epochs"], plan["final_steps"]):
        raise ValueError(f"Unfinished continuation at epoch {epoch}, step {steps}")
    rates = [g["lr"] for g in ckpt["optimizer"]["param_groups"]]
    if rates != [plan["arms"][arm]["lr"]]:
        raise ValueError(f"Unexpected continuation learning rates {rates}")
    cfg = json.loads((tech / "resolved_config.json").read_text())
    save_json(
        root / "technical/verified-fits.json",
        [
            dict(
                beta=beta,
                epoch=epoch,
                steps=steps,
                parent_sha256=plan["parent_sha256"],
                run_id=cfg["run_id"],
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            )
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "audit"))
    p.add_argument(
        "--config", default="configs/training/rmwm_lj3d_melt_continuation.yaml"
    )
    p.add_argument("--arm")
    args = p.parse_args()
    plan = load_config(args.config)
    if args.action == "freeze":
        freeze(plan)
    else:
        audit(plan, args.arm)
