"""Parent identity controls for confirmed crystallization forecasts from a liquid."""

import csv

import h5py
import numpy as np

from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from ..melt_transition import sha
from .melt_component_fields import first_passage

PERIODS = {"full": slice(None), "79.6": slice(199, 200), "119.6": slice(299, 300)}
N_BOOT = 5000
N_PERM = 9999
SEED = 261127401
COHORTS = {
    "2048-primary": ("", 32, 4),
    "2048-replication": ("replication", 32, 4),
    "4000-primary": ("transfer-4000", 16, 2),
    "4000-replication": ("replication-4000", 24, 4),
}
BUNDLE = "output/rate_memory_wm/lj-melt-launch-specificity-20261126/analyses/atomistic"


def cost_matrices(forecast, observed):
    """Fair binary forecast loss, rows are forecast parents, columns are outcome parents.

    Inputs are confirmed-event indicators [parents, draws, 300 frames].
    A singleton ensemble returns uncorrected one-draw Brier. The finite-draw
    correction cancels in the matched-vs-foreign population mean comparison.
    """
    p, q = forecast.mean(1), observed.mean(1)
    count = forecast.shape[1]
    # E[(p_hat-Y)^2] - sample variance / draw count.
    self_term = p**2
    if count > 1:
        self_term -= p * (1 - p) / (count - 1)
    return {
        period: self_term[:, ix].mean(1)[:, None]
        + q[:, ix].mean(1)[None, :]
        - 2 * p[:, ix] @ q[:, ix].T / p[:, ix].shape[1]
        for period, ix in PERIODS.items()
    }


def summarize(cost_sets):
    """Stratified, paired parent-cluster bootstrap and one-sided launch permutation."""
    rng_boot = np.random.default_rng(SEED)
    rng_perm = np.random.default_rng(SEED + 1)
    total = sum(len(c) for c in cost_sets)
    weighted = np.zeros(2)
    boot = np.zeros(N_BOOT)
    perm = np.zeros(N_PERM)
    for c in cost_sets:
        n = len(c)
        if c.shape != (n, n) or n < 2:
            raise ValueError(
                "A launch comparison requires at least two distinct matched parents"
            )
        diagonal = np.diag(c)
        other = c.copy()
        np.fill_diagonal(other, 0)
        same = diagonal.mean()
        foreign = other.sum() / (n * (n - 1))
        w = rng_boot.multinomial(n, np.full(n, 1 / n), size=N_BOOT)
        diagonal_sum = w @ diagonal
        all_pairs = np.einsum("ij,ij->i", w @ c, w)
        foreign_boot = (all_pairs - diagonal_sum) / (n * (n - 1))
        boot += n / total * (foreign_boot - diagonal_sum / n)
        ids = np.broadcast_to(np.arange(n), (N_PERM, n))
        shuffled = rng_perm.permuted(ids, axis=1)
        paired_sum = c[ids, shuffled].sum(1)
        perm += n / total * ((c.sum() - paired_sum) / (n * (n - 1)) - paired_sum / n)
        weighted += n / total * np.array([same, foreign])
    matched, foreign = weighted
    gain = foreign - matched
    low, high = np.quantile(boot, [0.025, 0.975])
    p = (1 + np.count_nonzero(perm >= gain - 1e-12)) / (N_PERM + 1)
    return dict(
        matched=matched,
        foreign=foreign,
        gain=gain,
        low95=low,
        high95=high,
        permutation_p=p,
    )


def load_events(path, parents, draws):
    with path.open() as source:
        rows = list(csv.DictReader(source))
    ids = sorted({r["parent"] for r in rows})
    index = {p: i for i, p in enumerate(ids)}
    ticks = {r: np.full((parents, draws), -1, dtype=int) for r in ["MD", "learned"]}
    if len(ids) != parents or len(rows) != 2 * parents * draws:
        raise ValueError(f"Parent/draw rectangularity failed for {path}")
    for r in rows:
        first = 300
        if int(r["event"]):
            first = round(float(r["confirmed_tau"]) / 0.4)
            if first != round(float(r["onset_tau"]) / 0.4) + 5:
                raise ValueError(f"Wrong confirmation time {r}")
        ticks[r["method"]][index[r["parent"]], int(r["draw"])] = first
    if any((v < 0).any() for v in ticks.values()):
        raise ValueError(f"Missing or duplicate draw in {path}")
    return ids, {r: np.arange(300) >= v[..., None] for r, v in ticks.items()}


def train_reference(root):
    cfg = load_config(
        "configs/training/lj3d_total_force_match_20261126.yaml", resolve_tokens=True
    )
    native = resolve_path(cfg["training_root"])
    fit = load_config(resolve_path(cfg["output"]) / "technical/fit.json")
    events, provenance, parents = [], {}, []
    for shard in cfg["train_shards"]:
        path = native / shard / "history.h5"
        digest = sha(path)
        if digest != fit["training_histories"][shard]:
            raise ValueError(f"Training ancestry changed for {shard}")
        provenance[str(path)] = digest
        with h5py.File(path) as h:
            np.testing.assert_allclose(
                h["step"][:] * h.attrs["dt_md"], np.arange(300) * 0.4
            )
            mask = h["largest_member"][:].astype(bool)
            both = (mask[1:] & mask[:-1]).sum(-1)
            den = np.minimum(mask[1:].sum(-1), mask[:-1].sum(-1))
            overlap = np.divide(
                both, den, out=np.zeros_like(den, dtype=float), where=den > 0
            )
            first = first_passage(h["n_core_pre"][:, :, 0], overlap)
        for i, t in enumerate(first):
            parents.append(
                dict(
                    parent=f"{shard}/{i}",
                    event=int(t >= 0),
                    confirmed_tau=(t + 5) * 0.4 if t >= 0 else None,
                )
            )
        events.append((first[:, None] >= 0) & (np.arange(300) >= first[:, None] + 5))
    curve = np.concatenate(events).mean(0)
    write_metric_rows(
        parents, root, family="lj_birth_launch_specificity", name="age-train-parents"
    )
    write_metric_rows(
        [dict(time_tau=t * 0.4, probability=p) for t, p in enumerate(curve)],
        root,
        family="lj_birth_launch_specificity",
        name="age-train-curve",
    )
    return curve, provenance


def age_scores(curve, forecast, target):
    p, q = forecast.mean(1), target.mean(1)
    results = {}
    for period, ix in PERIODS.items():
        fixed = (curve**2 + (1 - 2 * curve) * q)[:, ix].mean(1)
        raw = (p**2 + (1 - 2 * p) * q)[:, ix].mean(1)
        fair = raw - (p * (1 - p))[:, ix].mean(1) / (forecast.shape[1] - 1)
        results[period] = np.stack((fixed, fair, raw), axis=1)
    return results


def summarize_age(sets):
    rng = np.random.default_rng(SEED)
    means = np.concatenate(sets).mean(0)
    boot = np.zeros((N_BOOT, 2))
    for x in sets:
        n = len(x)
        w = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT)
        boot += w @ (x[:, :1] - x[:, 1:]) / sum(len(y) for y in sets)
    bounds = np.quantile(boot, [0.025, 0.975], axis=0)
    return dict(
        train_age=means[0],
        matched_fair=means[1],
        matched_finite=means[2],
        gain_fair=means[0] - means[1],
        fair_low95=bounds[0, 0],
        fair_high95=bounds[1, 0],
        gain_finite=means[0] - means[2],
        finite_low95=bounds[0, 1],
        finite_high95=bounds[1, 1],
    )


def report():
    root = resolve_path(BUNDLE)
    old = resolve_path("output/rate_memory_wm/lj-spatial-dynamics-20261126/analyses")
    arms = ("force-matched", "coordinate-matched")
    curve, source_sha = train_reference(root)
    costs, age, per_parent = {}, {}, []
    for cohort, (subdir, n, draws) in COHORTS.items():
        for arm in arms:
            folder = old / arm / subdir
            path = folder / "tables/birth-geometry.csv"
            digest = sha(path)
            if (
                digest
                != load_config(
                    folder / "technical/table-contracts/birth-geometry.json"
                )["sha256"]
            ):
                raise ValueError(f"Changed source table {path}")
            source_sha[str(path)] = digest
            ids, data = load_events(path, n, draws)
            target = data["MD"]
            if arm == arms[0]:
                native = target
                costs[(cohort, "MD-disjoint")] = cost_matrices(
                    target[:, : draws // 2], target[:, draws // 2 :]
                )
            else:
                np.testing.assert_array_equal(native, target)
            costs[(cohort, arm)] = cost_matrices(data["learned"], target)
            if cohort.startswith("2048"):
                age[(cohort, arm)] = age_scores(curve, data["learned"], target)
        for arm in (*arms, "MD-disjoint"):
            for period, c in costs[(cohort, arm)].items():
                for i, parent in enumerate(ids):
                    outside = (c[:, i].sum() - c[i, i]) / (n - 1)
                    per_parent.append(
                        dict(
                            cohort=cohort,
                            method=arm,
                            period=period,
                            parent=parent,
                            matched=c[i, i],
                            foreign=outside,
                            gain=outside - c[i, i],
                        )
                    )
    groups = {k: [k] for k in COHORTS}
    groups["2048-stratified"] = ["2048-primary", "2048-replication"]
    summary, age_rows = [], []
    for name, group in groups.items():
        for arm in (*arms, "MD-disjoint"):
            for period in PERIODS:
                b = COHORTS[group[0]][2]
                summary.append(
                    dict(
                        cohort=name,
                        method=arm,
                        period=period,
                        parents=sum(COHORTS[k][1] for k in group),
                        forecast_draws=b // 2 if arm == "MD-disjoint" else b,
                        native_draws=b // 2 if arm == "MD-disjoint" else b,
                        **summarize([costs[k, arm][period] for k in group]),
                    )
                )
                if arm in arms and name.startswith("2048"):
                    age_rows.append(
                        dict(
                            cohort=name,
                            method=arm,
                            period=period,
                            **summarize_age([age[k, arm][period] for k in group]),
                        )
                    )
    for name, rows in [
        ("specificity", summary),
        ("specificity-parents", per_parent),
        ("train-age-comparison", age_rows),
    ]:
        write_metric_rows(rows, root, family="lj_birth_launch_specificity", name=name)
    save_json(root / "technical/input-sha256.json", source_sha)


if __name__ == "__main__":
    report()
