"""Plot grouped bar charts (mean +/- std) from a CSV file."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.plots import plot_grouped_csv


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--group-col", required=True)
    p.add_argument("--metric-col", required=True)
    p.add_argument("--hue-col", default=None)
    args = p.parse_args()
    out = plot_grouped_csv(
        args.input, args.output, group_col=args.group_col, metric_col=args.metric_col, hue_col=args.hue_col
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
