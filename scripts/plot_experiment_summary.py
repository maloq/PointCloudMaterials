"""Plot a bar chart from an experiment summary JSON file."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.plots import plot_experiment_summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--metric", default="loss")
    args = p.parse_args()
    out = plot_experiment_summary(args.input, args.output, metric=args.metric)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
