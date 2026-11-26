"""Predeclared prospective practical margins and parent-stratified exchangeability tests."""

import numpy as np
from src.runtime.config import load_config


def check(arrays, paths, score_rows, forces, coordinate):
    plan = load_config("configs/analysis/lj_learned_atomistic_acceptance_20261126.yaml")
    parents = list(dict.fromkeys(r["parent"] for r in paths))
    ps = {x: i for i, x in enumerate(parents)}
    stats = []
    data = {}
    for role in ("MD", "learned"):
        a = arrays[role]
        shape = np.full((*a["event"].shape[:2], 4), np.nan)
        for x in paths:
            if x["method"] == role and x["event"]:
                shape[ps[x["parent"]], x["draw"]] = [
                    x[k]
                    for k in [
                        "pair_radius",
                        "pair_anisotropy",
                        "mean_q6",
                        "adjacent_ID_overlap",
                    ]
                ]
        change = a["core"][:, :, 20:] - a["core"][:, :, :-20]
        vals = np.stack(
            (
                a["event"][:, :, 199],
                a["event"][:, :, -1],
                (change >= 50).mean(2),
                (change <= -50).mean(2),
            ),
            -1,
        )
        data[role] = (vals, shape, a["event"])
    n, m, _ = data["MD"][0].shape
    metrics, shapes, cdf = [
        np.concatenate([data["MD"][j], data["learned"][j]], axis=1) for j in range(3)
    ]

    def contrasts(mask):
        # A mask encodes one complete arm assignment per parent; the other arm is its complement.
        signs = (2 * mask.astype("f8") - 1).reshape(mask.shape[0], -1) / (n * m)
        basic = signs @ metrics.reshape(-1, 4)
        gaps = (signs @ cdf.reshape(-1, cdf.shape[-1])).max(1)
        negative = (-signs @ cdf.reshape(-1, cdf.shape[-1])).max(1)
        group = np.where(mask[:, :, :, None], shapes[None], np.nan)
        other = np.where(~mask[:, :, :, None], shapes[None], np.nan)
        shape_diff = np.nanmedian(group, axis=(1, 2)) - np.nanmedian(other, axis=(1, 2))
        return np.column_stack((basic, np.maximum(gaps, negative), shape_diff))

    arm = np.arange(2 * m)[None, None, :] >= m
    observed = contrasts(np.broadcast_to(arm, (1, n, 2 * m)))[0]
    null = []
    rng = np.random.default_rng(plan["permutation_seed"])
    for i in range(0, 1999, 64):
        rounds = min(64, 1999 - i)
        ix = np.argsort(rng.random((rounds, n, 2 * m)), axis=2)
        null.append(contrasts(ix < m))
    null = np.concatenate(null)
    pval = (1 + (np.abs(null) >= np.abs(observed[None]) - 1e-12).sum(0)) / 2000
    radius_median = float(np.nanmedian(data["MD"][1][..., 0]))
    names = [
        "incidence_79.6",
        "incidence_119.6",
        "growth_8tau",
        "shrink_8tau",
        "CDF_sup",
        "onset_radius",
        "onset_anisotropy",
        "onset_q6",
        "onset_ID_overlap",
    ]
    limits = [0.15, 0.15, 0.10, 0.10, 0.20, 0.10 * radius_median, 0.05, 0.025, 0.05]
    base = np.r_[
        data["MD"][0].mean((0, 1)), np.nan, np.nanmedian(data["MD"][1], axis=(0, 1))
    ]
    for name, diff, limit, p, b in zip(names, observed, limits, pval, base):
        stats.append(
            dict(
                check=name,
                native=float(b) if np.isfinite(b) else None,
                learned=float(b + diff) if np.isfinite(b) else None,
                difference=diff,
                margin=limit,
                exchangeability_p=p,
                passed=bool(np.isfinite(diff) and abs(diff) <= limit and p >= 0.05 / 9),
            )
        )
    for row in score_rows:
        if row["period"] == "full":
            ref = row["native_noise_reference"]
            stats.append(
                dict(
                    check=row["score"] + "_integrated",
                    native=ref,
                    learned=row["learned"],
                    difference=row["difference"],
                    margin=0.15 * ref,
                    exchangeability_p=None,
                    passed=bool(row["difference"] <= 0.15 * ref),
                )
            )
    if not coordinate:
        stats.append(
            dict(
                check="relative_force_RMSE",
                native=0.0,
                learned=forces["relative_rmse"],
                difference=forces["relative_rmse"],
                margin=0.01,
                exchangeability_p=None,
                passed=bool(forces["relative_rmse"] <= 0.01),
            )
        )
    return stats
