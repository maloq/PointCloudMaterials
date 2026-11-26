"""CLI entrypoint for Rate-Memory World Model (`generate`, `train`, `sweep`)."""
from __future__ import annotations

import argparse
import json

from src.runtime.config import load_config
from src.runtime.paths import resolve_path

from .envs import generate_from_config, save_swarm_dataset
from .runner import run_rmwm_experiment, run_rmwm_sweep


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Rate-Memory World Model workflow CLI.")
    parser.add_argument("stage", nargs="?", default="train", choices=("generate", "train", "sweep"))
    parser.add_argument("--config", required=True, help="Path to YAML/JSON config.")
    parser.add_argument("--output", help="Optional output path override.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, resolve_tokens=True)
    if args.stage == "generate":
        data_cfg = dict(cfg.get("data", cfg))
        if args.output:
            data_cfg["save_generated_to"] = args.output
        target = data_cfg.get("save_generated_to") or data_cfg.get("swarm_path")
        arrays, meta = generate_from_config(data_cfg)
        if target:
            saved = resolve_path(target)
            if not saved.exists():
                save_swarm_dataset(saved, arrays, meta)
            payload: dict[str, object] = {"saved_to": str(saved), "metadata": meta}
            if meta.get("domain") == "lj3d" and saved.suffix == ".zarr":
                from .eval import run_phase1_lj3d_qc

                qc_dir = resolve_path(cfg.get("phase1_qc_dir", "output/rate_memory_wm/phase1_lj3d_n2048"))
                qc = run_phase1_lj3d_qc(saved, qc_dir)
                payload["phase1_qc"] = qc["summary"]
                payload["phase1_plot"] = qc["plot_path"]
            print(json.dumps(payload, indent=2, default=str))
        else:
            print(json.dumps({"metadata": meta, "shapes": {k: list(v.shape) for k, v in arrays.items()}}, indent=2))
        return

    if args.output:
        cfg["output_dir"] = args.output

    if args.stage == "sweep" or cfg.get("grid"):
        results = run_rmwm_sweep(cfg)
        print(json.dumps({"completed_runs": len(results), "rows": [r["summary_row"] for r in results]}, indent=2, default=str))
    else:
        summary = run_rmwm_experiment(cfg)
        print(json.dumps(summary["summary_row"], indent=2, default=str))


if __name__ == "__main__":
    main()
