"""Export replayed precursor readouts using the current LJ generator contract."""
import argparse
from pathlib import Path

from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.config import load_config


def export(source, output):
    scores, localization = [], []
    for mode in ("m4", "ema"):
        receipt = load_config(source / "technical" / f"{mode}.json")
        scores.extend(receipt["metrics"])
        localization.extend({"mode": mode, **row} for row in receipt["localization"])
    write_metric_rows(scores, output, family="lj_prestructure_layers_v2", name="layer-scores")
    write_metric_rows(localization, output, family="lj_prestructure_layers_v2", name="lineage-localization")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Analysis with m4.json and ema.json produced by eval.melt_layers")
    parser.add_argument("output", type=Path, help="Fresh result directory for version 2 tables")
    args = parser.parse_args()
    export(args.source, args.output)
