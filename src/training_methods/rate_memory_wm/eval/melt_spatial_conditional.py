"""Conditional spatial and mass skill from observed melts at fixed native frame offsets."""

import h5py
import numpy as np

from src.runtime.config import load_config
from src.runtime.paths import resolve_path
from src.experiment_runner.metric_docs import write_metric_rows
from .melt_spatial_kinetics import es
from .melt_voxel_component import connected_fields


def load_at(path, key, frame_ids):
    with h5py.File(path) as f:
        return np.stack([f[key][:, i] for i in frame_ids], axis=1)


def evaluate(cfg, destination="spatial-comparison"):
    root = resolve_path(cfg["output"])
    ref = root / "technical/reference"
    leads = (1, 6, 16, 32)
    rows = []
    pairs = []
    rng = np.random.default_rng(26112713)
    for offset in (0, 100, 200):
        frames = [offset] + [offset + j for j in leads]
        train = np.concatenate(
            [
                load_at(root / "technical/encoded" / (s + ".h5"), "target", frames)
                for s in cfg["training"]
            ]
        )
        native = np.concatenate(
            [load_at(ref / (s + "-draw-0.h5"), "target", frames) for s in cfg["test"]]
        ).astype("f4")
        for arm in cfg["arms"]:
            base = root / "analyses" / arm / "technical/forecasts"
            samples = []
            for shard in cfg["test"]:
                stem = shard if offset == 0 else f"{shard}-offset{offset}"
                with h5py.File(base / (stem + ".h5")) as f:
                    fields = np.stack(
                        [f["fields"][:, :, j] for j in [0, *leads]], axis=2
                    )
                    samples.append(
                        connected_fields(fields.reshape(-1, 3, 8, 8, 8)).reshape(
                            fields.shape
                        )
                    )
            pred = np.concatenate(samples)
            for it, h in enumerate(leads, 1):
                x = pred[:, :, it, 0]
                y = native[:, it, 0]
                truth_delta = y.sum((1, 2, 3)) - native[:, 0, 0].sum((1, 2, 3))
                guess_delta = x.sum((2, 3, 4)).mean(1) - pred[:, :, 0, 0].sum(
                    (2, 3, 4)
                ).mean(1)
                start = native[:, 0, 0].sum((1, 2, 3))
                mid = (start >= 30) & (start <= 200)
                for i in range(len(y)):
                    candidates = dict(
                        paired=x[i],
                        shuffled=x[(i + 11) % len(y)],
                        train=train[:, it, 0].astype("f4"),
                        readout_persistence=pred[i, :1, 0, 0],
                        native_persistence=native[i : i + 1, 0, 0],
                    )
                    for model, ensemble in candidates.items():
                        pairs.append(
                            dict(
                                arm=arm,
                                offset=offset * 0.4,
                                lead=h * 0.4,
                                parent=i,
                                forecast=model,
                                spatial_es=es(ensemble, y[i : i + 1]),
                                mass_crps=es(
                                    ensemble.sum((1, 2, 3)), y[i : i + 1].sum((1, 2, 3))
                                ),
                            )
                        )
                d = {
                    s: np.array(
                        [
                            [r["spatial_es"], r["mass_crps"]]
                            for r in pairs
                            if r["arm"] == arm
                            and r["offset"] == offset * 0.4
                            and r["lead"] == h * 0.4
                            and r["forecast"] == s
                        ]
                    )
                    for s in candidates
                }
                boot = rng.integers(len(y), size=(4000, len(y)))
                diff = (d["paired"] - d["shuffled"])[boot].mean(1)
                for label, scores in d.items():
                    rows.append(
                        dict(
                            arm=arm,
                            offset=offset * 0.4,
                            lead=h * 0.4,
                            forecast=label,
                            parents=len(y),
                            spatial_es=scores[:, 0].mean(),
                            mass_crps=scores[:, 1].mean(),
                            paired_minus_shuffled_es_lo=np.quantile(diff[:, 0], 0.025),
                            paired_minus_shuffled_es_hi=np.quantile(diff[:, 0], 0.975),
                            intermediate=int(mid.sum()),
                            growth_sign_accuracy=(
                                np.mean(
                                    (guess_delta[mid] > 0) == (truth_delta[mid] > 0)
                                )
                                if mid.any() and label == "paired"
                                else None
                            ),
                        )
                    )
    out = root / "analyses" / destination
    for name, vals in (("conditional", rows), ("conditional_parents", pairs)):
        write_metric_rows(vals, out, name=name, family="lj_spatial_generation")


if __name__ == "__main__":
    evaluate(
        load_config(
            "configs/training/rmwm_lj3d_spatial_diffusion.yaml", resolve_tokens=True
        )
    )
