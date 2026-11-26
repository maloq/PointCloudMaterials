"""Assess frozen latent models' launch specificity for confirmed first birth from t=0."""

import hashlib
from pathlib import Path

import h5py
import numpy as np

from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.config import load_config, save_json
from src.runtime.paths import REPO
from ..melt_transition import sha
from .birth_launch_specificity import (
    age_scores,
    cost_matrices,
    summarize,
    summarize_age,
)
from .melt_spatial_kinetics import events


ORIGINAL = REPO / "output/rate_memory_wm/lj-spatial-dynamics-20261126"
OUT = REPO / "output/rate_memory_wm/lj-melt-launch-specificity-20261126/analyses/latent"
ARCHIVES = {
    "prospective": (
        "prospective-spatial-comparison",
        "rmwm_lj3d_slow_field.yaml",
        ("spectral128", "slow-field"),
    ),
    "earlier": (
        "spatial-comparison",
        "rmwm_lj3d_spatial_diffusion.yaml",
        ("macro64", "macro256"),
    ),
}


def main():
    rows, comparisons, age_rows, final_rows, curves = [], [], [], [], []
    provenance = {}
    for cohort, (release, recipe, arms) in ARCHIVES.items():
        config = REPO / "configs/training" / recipe
        cfg = load_config(config)
        compressed = (
            ORIGINAL / "analyses" / release / "technical/parent-trajectories.npz"
        )
        train_first = []
        training = []
        for tag in cfg["training"]:
            with h5py.File(ORIGINAL / "technical/encoded" / f"{tag}.h5") as f:
                first = f["atom_first"][:]
                training.append(
                    dict(
                        shard=tag,
                        source_sha256=f.attrs["source_sha256"],
                        first_sha256=hashlib.sha256(first.tobytes()).hexdigest(),
                    )
                )
                train_first.extend(first)
        raw = events(np.array(train_first)).mean(0)
        curves.extend(
            dict(cohort=cohort, time_tau=0.4 * j, probability=q)
            for j, q in enumerate(raw)
        )
        native = []
        for tag in cfg["test"]:
            draws = []
            for draw in range(4):
                with h5py.File(
                    ORIGINAL / "technical/reference" / f"{tag}-draw-{draw}.h5"
                ) as f:
                    draws.append(f["atom_first"][:])
            native.append(np.stack(draws, 1))
        native = np.concatenate(native)
        with np.load(compressed) as d:
            np.testing.assert_array_equal(native, d["native_first"])
            obs = events(native)
            for name in (*arms, "native_split"):
                if name == "native_split":
                    # Disjoint reference outcomes as a control for experimental power.
                    y = obs[:, 2:]
                    forecast = obs[:, :2]
                else:
                    y = obs
                    forecast = events(d[name + "_first"])
                reference = age_scores(raw, forecast, y)
                always = age_scores(np.ones_like(raw), forecast, y)["119.6"]
                for view, score in cost_matrices(forecast, y).items():
                    pair = summarize([score])
                    baseline = summarize_age([reference[view]])
                    np.testing.assert_allclose(
                        pair["matched"], baseline["matched_fair"], atol=1e-12
                    )
                    who = dict(
                        cohort=cohort,
                        method=name,
                        period=view,
                        parents=len(y),
                        forecast_draws=forecast.shape[1],
                        native_draws=y.shape[1],
                        train_parents=len(train_first),
                    )
                    comparisons.append(dict(**who, **pair))
                    age_rows.append(dict(**who, **baseline))
                    row = dict(**who, **pair, training_incidence=baseline)
                    if view == "119.6":
                        fixed = summarize_age([always])
                        fixed["always_event"] = fixed.pop("train_age")
                        row["always_event"] = fixed
                        final_rows.append(dict(**who, **fixed))
                    rows.append(row)
        provenance[cohort] = dict(
            archive=str(compressed.relative_to(REPO)),
            archive_sha256=sha(compressed),
            recipe=str(config.relative_to(REPO)),
            recipe_sha256=sha(config),
            training=training,
            forecasters=arms,
            test_shards=cfg["test"],
            native_draw_order=[0, 1, 2, 3],
            native_fraction=[
                float(obs[:, :, 199].mean()),
                float(obs[:, :, 299].mean()),
            ],
            training_fraction=[float(raw[199]), float(raw[299])],
        )
    for name, data in (
        ("specificity", comparisons),
        ("train-age-comparison", age_rows),
        ("always-event-final", final_rows),
        ("training-incidence", curves),
    ):
        write_metric_rows(data, OUT, family="lj_birth_launch_specificity", name=name)
    save_json(
        OUT / "technical/results.json",
        dict(
            rows=rows,
            provenance=provenance,
            fixed_baselines="Train empirical first-passage CDF is treated as the fixed published forecast; always-event predicts probability one at the final endpoint only. Positive gains favor correctly paired forecasts. The shared parent bootstrap keeps all repetitions and time frames together.",
            shared_method_sha256=sha(
                Path(__file__).with_name("birth_launch_specificity.py")
            ),
            consumer_sha256=sha(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
