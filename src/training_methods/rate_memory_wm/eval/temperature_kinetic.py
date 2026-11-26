"""Check the imposed LJ bath against center-of-mass-corrected kinetic temperatures."""

import numpy as np

from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.config import load_config, save_json
from src.runtime.paths import REPO, resolve_path, storage_path
from ..melt_transition import sha


def kinetic(path, step, inputs):
    inputs[str(path)] = sha(path)
    with np.load(path) as d:
        if int(d["step"]) != step:
            raise ValueError(f"Unexpected integration step in {path}")
        v = d["velocities"].astype(np.float64)
    v -= v.mean(1, keepdims=True)
    return np.square(v).sum((1, 2)) / (3 * (v.shape[1] - 1))


def main():
    cfg = load_config(
        "configs/analysis/lj_atomistic_temperature_transfer_20261126.yaml",
        resolve_tokens=True,
    )
    ref = load_config(
        "configs/analysis/lj_atomistic_replication_20261126.yaml", resolve_tokens=True
    )
    sims = storage_path("simulation_runs")
    origin = resolve_path(cfg["launch_release"])
    inputs, rows = {}, []
    launch = np.concatenate(
        [
            kinetic(origin / s / "launch_state.npz", 0, inputs)
            for s in cfg["test_shards"]
        ]
    )

    def append(bath, arm, t, v):
        rows.append(
            dict(
                bath=bath,
                arm=arm,
                tau=t,
                parents=32,
                paths=v.size,
                mean_kinetic_temperature=v.mean(),
                sd_across_phase_states=v.std(ddof=1),
            )
        )

    append(None, "common launch", 0.0, launch)
    arms = ("MD", "force-matched", "coordinate-matched")
    for key in ("t050", "t055", "t060"):
        if key == "t055":
            bath = 0.55
            roots = [
                origin,
                resolve_path(ref["force_matching"]["simulation_output"]),
                resolve_path(ref["coordinate_matching"]["simulation_output"]),
            ]
        else:
            c = cfg["temperatures"][key]
            bath = c["value"]
            roots = [sims / c["native"], *(sims / c[a]["collection"] for a in arms[1:])]
        for arm, root in zip(arms, roots):
            terminal = []
            for shard in cfg["test_shards"]:
                for draw in range(cfg["independent_draws"]):
                    p = root / shard / f"draw-{draw:02d}"
                    if key == "t055" and arm == "MD":
                        p = (
                            origin / shard
                            if draw == 0
                            else origin / "replicates" / shard / f"draw-{draw:02d}"
                        )
                    terminal.append(kinetic(p / "final_state.npz", 29900, inputs))
            append(bath, arm, 119.6, np.concatenate(terminal))
    out = REPO / cfg["output"] / "analyses/thermometry"
    write_metric_rows(
        rows, out, family="lj_temperature_response", name="kinetic-temperature"
    )
    save_json(out / "technical/input-sha256.json", inputs)


if __name__ == "__main__":
    main()
