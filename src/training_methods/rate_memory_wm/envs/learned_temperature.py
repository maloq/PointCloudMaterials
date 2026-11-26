"""Roll out the two frozen atomistic LJ models under a different thermostat setpoint."""

import argparse
from pathlib import Path
from src.runtime.config import load_config
from src.runtime.paths import resolve_path
from ..melt_transition import sha
from .force_matched import rollout

PLAN = "configs/analysis/lj_atomistic_temperature_transfer_20261126.yaml"


def settings(arm, temperature):
    plan = load_config(PLAN, resolve_tokens=True)
    model = plan["models"][arm]
    cfg = load_config(
        "configs/training/lj3d_total_force_match_20261126.yaml", resolve_tokens=True
    )
    cfg.update(load_config(model["config"], resolve_tokens=True))
    source = resolve_path(plan["launch_release"])
    if sha(source / "manifest.json") != plan["launch_manifest_sha256"]:
        raise ValueError(
            "Original parent melt manifest does not match frozen temperature test"
        )
    if (
        sha(resolve_path(cfg["output"]) / "technical/learned-interaction.npz")
        != model["sha256"]
    ):
        raise ValueError("Unexpected learned model checkpoint")
    test = plan["temperatures"][temperature]
    cfg.update(
        reference_root=str(source),
        test_shards=plan["test_shards"],
        production_temperature=test["value"],
        n_macros=plan["n_macros"],
        simulation_output=str(source.parent / test[arm]["collection"]),
        thermostat_seed=test[arm]["seed"],
    )
    return plan, cfg


def run(arm, temperature, shard):
    plan, cfg = settings(arm, temperature)
    for draw in range(plan["independent_draws"]):
        folder = Path(cfg["simulation_output"]) / shard / f"draw-{draw:02d}"
        if (folder / "complete.json").exists():
            receipt = load_config(folder / "complete.json")
            if sha(folder / "history.h5") != receipt["history_sha256"]:
                raise ValueError(f"Corrupt completed simulation {folder}")
            continue
        rollout(cfg, shard, draw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=["force-matched", "coordinate-matched"], required=True
    )
    parser.add_argument("--temperature", choices=["t050", "t060"], required=True)
    parser.add_argument("--shard", required=True)
    args = parser.parse_args()
    run(args.arm, args.temperature, args.shard)
