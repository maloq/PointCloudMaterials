"""Short-horizon paired checks on the original 12 development melts."""

from pathlib import Path
import torch
import pandas as pd
from fibwm.data import load
from ttt.evaluate import evaluate


def main():
    torch.cuda.set_per_process_memory_fraction(0.29)
    paths = [p for p in Path("panel").glob("*/test/*/fields.npz") if load(p)[1]["n_atoms"] == 2048]
    assert len(paths) == 12
    scores = []
    for seed in (42, 137, 777):
        local = Path("kinetics") / ("dense" if seed == 42 else f"dense-{seed}") / "weights.pt"
        for variant in ("dense", "scalar", "coupled"):
            path = Path("short") / f"{variant}-{seed}"
            if not (path / "metrics.csv").exists():
                collective = (
                    None
                    if variant == "dense"
                    else Path("slow") / f"{variant}-{seed}" / "weights.pt"
                )
                evaluate(
                    local,
                    "study/meter-joint.pt",
                    paths,
                    path,
                    device="cuda",
                    collective_path=collective,
                )
            scores.append(pd.read_csv(path / "metrics.csv").assign(fit=seed, variant=variant))
    df = pd.concat(scores, ignore_index=True)
    d = Path("comparison")
    d.mkdir(exist_ok=True)
    df.to_csv(d / "short.csv", index=False)
    print(
        df[df.forecast_steps == 80]
        .groupby("variant")[
            ["mean_energy", "mean_copy", "md_corr", "sim_corr", "location_mae", "op_bpc_step"]
        ]
        .mean()
        .to_string()
    )


if __name__ == "__main__":
    main()
