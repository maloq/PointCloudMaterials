"""Test new six-frame births after a common observation time in as-yet event-free melts."""

import h5py
import numpy as np

from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from ..melt_transition import sha
from .birth_launch_specificity import summarize
from .melt_component_fields import first_passage, grid_overlap
from .melt_voxel_component import connected_fields


OUT = "output/rate_memory_wm/lj-melt-launch-specificity-20261126/analyses/landmark"


def observations(root, names, offset):
    all_mass, all_first, keys = [], [], []
    for name in names:
        with h5py.File(root / "technical/encoded" / f"{name}.h5") as f:
            mass = f["md_mass"][:, offset, 0]
            all_mass.extend(mass)
            all_first.extend(f["atom_first"][:])
            keys.extend(f"{name}/{i}" for i in range(len(mass)))
            np.testing.assert_allclose(
                f["time"][offset : offset + 33], 0.4 * np.arange(offset, offset + 33)
            )
    mass = np.array(all_mass)
    onset = np.array(all_first)
    confirmed = onset + 5
    eligible = ((onset < 0) | (confirmed > offset)) & (mass < 200)
    future = (onset >= 0) & (confirmed > offset) & (confirmed <= offset + 32)
    return np.array(keys), eligible, mass, future


def forecasts(root, tags, arm, offset):
    counts, fingerprints = [], {}
    for tag in tags:
        path = (
            root / "analyses" / arm / "technical/forecasts" / f"{tag}-offset{offset}.h5"
        )
        fingerprints[tag] = sha(path)
        with h5py.File(path) as f:
            if int(f.attrs["observation_frame"]) != offset:
                raise ValueError(f"Wrong starting observation for {path}")
            np.testing.assert_allclose(f["time"][:], 0.4 * np.arange(33))
            for raw in f["fields"]:
                draws, frames = raw.shape[:2]
                fields = connected_fields(raw.reshape(-1, 3, 8, 8, 8)).reshape(
                    draws, frames, 3, 512
                )
                mass = fields[:, :, 0].sum(-1).T
                continuity = grid_overlap(fields[:, :, 2].transpose(1, 0, 2))
                counts.append((first_passage(mass, continuity) >= 0).sum())
    return np.array(counts), draws, fingerprints


def report():
    cfg = load_config("configs/training/rmwm_lj3d_spectral_diffusion.yaml")
    root = resolve_path(cfg["output"])
    out = resolve_path(OUT)
    rows, parents, receipts = [], [], {}
    for tag in cfg["training"] + cfg["test"]:
        with h5py.File(root / "technical/encoded" / f"{tag}.h5") as f:
            receipts[tag] = dict(
                native_source=f.attrs["source"], native_sha256=f.attrs["source_sha256"]
            )
    for offset in (100, 200):
        _, keep_train, mass_train, target_train = observations(
            root, cfg["training"], offset
        )
        training = target_train[keep_train]
        keys, keep, mass, y = observations(root, cfg["test"], offset)
        mass, y, keys = mass[keep], y[keep], keys[keep]
        nearest = np.argsort(
            abs(mass[:, None] - mass_train[keep_train][None, :]), axis=1, kind="stable"
        )[:, :16]
        q_mass = training[nearest].mean(1)
        age_prob = training.mean()
        for arm in ("spectral128", "slow-field"):
            events, draws, hashes = forecasts(root, cfg["test"], arm, offset)
            receipts[f"{arm}-{offset}"] = hashes
            p = events[keep] / draws
            # Each row is an observed MD outcome, each column a forecast parent.
            mse = (y[:, None] - p[None, :]) ** 2
            fair = mse - (p * (1 - p) / (draws - 1))[None, :]
            stats = summarize([fair.T])
            rows.append(
                dict(
                    model=arm,
                    launch_tau=offset * 0.4,
                    horizon=12.8,
                    parents=len(p),
                    events=int(y.sum()),
                    train_parents=len(training),
                    train_events=int(training.sum()),
                    draws=draws,
                    ordinary_brier=np.diag(mse).mean(),
                    training_incidence=age_prob,
                    training_brier=((y - age_prob) ** 2).mean(),
                    mass_control_brier=((y - q_mass) ** 2).mean(),
                    **stats,
                )
            )
            parents.extend(
                dict(
                    model=arm,
                    launch_tau=offset * 0.4,
                    parent=k,
                    initial_mass=m,
                    observed=int(o),
                    predicted_probability=prob,
                    training_mass_control=q,
                )
                for k, m, o, prob, q in zip(keys, mass, y, p, q_mass)
            )
    for name, data in (("landmarks", rows), ("parent_predictions", parents)):
        write_metric_rows(data, out, family="lj_birth_landmark", name=name)
    save_json(out / "technical/forecast-sha256.json", receipts)


if __name__ == "__main__":
    report()
