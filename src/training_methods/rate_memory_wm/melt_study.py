"""Freeze independent LJ rate fits and run one arm with the repository trainer."""

import argparse
from hashlib import sha256
from pathlib import Path

from .envs.lj3d_melt import melt_parent_path
from src.runtime.config import deep_merge, load_config, save_json
from src.runtime.paths import resolve_path
from .runner import run_rmwm_experiment


def freeze(study):
    parent = load_config(melt_parent_path(study["parent"]), resolve_tokens=True)
    root = resolve_path(study["output"])
    for beta in study["beta"]:
        tag = f"beta-{beta:g}"
        cfg = deep_merge(parent, study["shared"])
        cfg["rmwm"]["beta"] = beta
        cfg["data"].pop("save_generated_to")
        cfg["data"].pop("generator")
        cfg["output_dir"] = str(root / tag)
        name = f"{cfg['protocol']}-{tag}"
        cfg["run_id"] = sha256(name.encode()).hexdigest()[:16]
        cfg["tracking"][1]["name"] = name
        save_json(root / "technical" / f"{tag}.json", cfg)
    save_json(root / "technical" / "study.json", study)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "fit"))
    p.add_argument("--config", required=True)
    args = p.parse_args()
    cfg = load_config(args.config, resolve_tokens=True)
    if args.stage == "freeze":
        freeze(cfg)
    else:
        last = Path(cfg["output_dir"]) / "technical/last.pt"
        if last.is_file():
            cfg["resume"] = str(last)
        run_rmwm_experiment(cfg)
