"""CLI entrypoint for Pure-PyTorch training methods (`python -m src.training_methods --config ...`)."""
from __future__ import annotations

import argparse
import json

from .core import train_from_config


def main() -> None:
    p = argparse.ArgumentParser(description="Run a config-driven training method.")
    p.add_argument("--config", required=True)
    args = p.parse_args()
    summary = train_from_config(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
