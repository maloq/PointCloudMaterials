"""CLI entrypoint for unified analysis (`python -m src.analysis --config ...`)."""
from __future__ import annotations

import argparse
import json

from .registry import run_analysis


def main() -> None:
    p = argparse.ArgumentParser(description="Run a config-driven analysis pipeline.")
    p.add_argument("--config", required=True)
    args = p.parse_args()
    results = run_analysis(args.config)
    print(json.dumps({k: type(v).__name__ for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
