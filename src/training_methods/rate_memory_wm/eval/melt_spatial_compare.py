"""Apply the identical spatial process and paired-forecast diagnostics to each predeclared test cohort."""

import argparse
from src.runtime.config import load_config
from .melt_spatial_conditional import evaluate
from .melt_spatial_kinetics import report


def compare(prospective):
    if prospective:
        cfg = load_config(
            "configs/training/rmwm_lj3d_spectral_diffusion.yaml", resolve_tokens=True
        )
        slow = load_config(
            "configs/training/rmwm_lj3d_slow_field.yaml", resolve_tokens=True
        )
        if cfg["training"] != slow["training"] or cfg["test"] != slow["test"]:
            raise ValueError("Spatial candidates use different parent cohorts")
        cfg["arms"] = [*cfg["arms"], *slow["arms"]]
        out = "prospective-spatial-comparison"
    else:
        cfg = load_config(
            "configs/training/rmwm_lj3d_spatial_diffusion.yaml", resolve_tokens=True
        )
        out = "spatial-comparison"
    report(cfg, out)
    evaluate(cfg, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prospective", action="store_true")
    compare(p.parse_args().prospective)
