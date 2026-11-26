"""Post-hoc liquid-threshold and complete lineage-loss checks in archived LJ nucleus branches."""

from pathlib import Path

import numpy as np

from src.runtime.config import load_config, save_json
from src.runtime.paths import REPO, resolve_path
from ..melt_transition import sha


def analyze():
    models = {"force": "total_force", "coordinate": "coordinate"}
    configs = {
        name: Path(f"configs/analysis/lj_{fate}_dissolution_20261126.yaml")
        for name, fate in models.items()
    }
    recipes = {m: load_config(p, resolve_tokens=True) for m, p in configs.items()}
    ref = resolve_path(recipes["force"]["reference_root"])
    recipe = ref / "test-00/recipe.json"
    threshold = load_config(recipe)["generator"]["melt_absorb_threshold"]
    if threshold != 3.0:
        raise ValueError(f"Unexpected native liquid-basin threshold {threshold}")
    root = resolve_path(recipes["force"]["output"]).parents[1]
    out = root / "descendant-dissolution"
    files = [
        recipe,
        ref / "manifest.json",
        *configs.values(),
        REPO / "src/training_methods/rate_memory_wm/eval/coordinate_fates.py",
        REPO / "src/training_methods/rate_memory_wm/envs/order_params.py",
        Path(__file__),
        *(
            resolve_path(c["simulation_output"]) / "manifest.json"
            for c in recipes.values()
        ),
    ]
    events = {}
    identities = {}
    for band in ("small", "medium"):
        events[band] = {}
        for arm, cfg in recipes.items():
            path = resolve_path(cfg["output"]) / "technical" / f"{band}-descendants.npz"
            files.append(path)
            with np.load(path) as d:
                ids = d["parents"]
                block = (d["MD_mass"], d["MD_retention"])
                if arm == "force":
                    native = block
                    identities[band] = ids
                else:
                    np.testing.assert_array_equal(ids, identities[band])
                    for a, b in zip(native, block):
                        np.testing.assert_array_equal(a, b)
                for label, (mass, keep) in (
                    (arm, (d["model_mass"], d["model_retention"])),
                    ("native", block),
                ):
                    np.testing.assert_equal(mass.shape, (len(ids), 8, 33))
                    np.testing.assert_array_equal(keep[:, :, 0], 1.0)
                    if (
                        not np.isfinite(mass).all()
                        or not np.isfinite(keep).all()
                        or (mass[:, :, 0] <= threshold).any()
                    ):
                        raise ValueError(f"Invalid descendant history {path}")
                    low = mass[:, :, 1:] < threshold
                    persistent = (
                        np.lib.stride_tricks.sliding_window_view(low, 6, axis=-1)
                        .all(-1)
                        .any(-1)
                    )
                    events[band][label] = dict(
                        one_frame=low.any(-1),
                        six_frames=persistent,
                        zero_ids=(keep[:, :, 1:] == 0).any(-1),
                    )
    strata = {k: [k] for k in events}
    strata["pooled"] = ["small", "medium"]
    rows = {}
    rng = np.random.default_rng(271129803)
    for cohort, bands in strata.items():
        anchors = np.concatenate([identities[b] for b in bands])
        parents, clusters = np.unique(anchors, return_inverse=True)
        weight = rng.multinomial(
            len(parents), np.ones(len(parents)) / len(parents), size=20000
        )
        den = weight @ np.bincount(clusters, minlength=len(parents)) * 8
        rows[cohort] = {}
        for metric in ("one_frame", "six_frames", "zero_ids"):
            summaries = {}
            draws = {}
            for arm in ("native", "force", "coordinate"):
                y = np.concatenate([events[b][arm][metric] for b in bands])
                per = np.bincount(clusters, weights=y.sum(1), minlength=len(parents))
                draws[arm] = weight @ per / den
                summaries[arm] = dict(
                    events=int(y.sum()),
                    branches=int(y.size),
                    freq=float(y.mean()),
                    event_anchors=int(y.any(1).sum()),
                    anchors=len(anchors),
                    event_parents=int((per > 0).sum()),
                    parents=len(parents),
                    ci95=np.quantile(draws[arm], [0.025, 0.975]).tolist()
                    if per.any()
                    else None,
                )
            for arm in models:
                delta = draws[arm] - draws["native"]
                summaries[arm].update(
                    difference_vs_native=summaries[arm]["freq"]
                    - summaries["native"]["freq"],
                    difference_ci95=np.quantile(delta, [0.025, 0.975]).tolist()
                    if np.ptp(delta) > 0
                    else None,
                )
            rows[cohort][metric] = summaries
    definitions = dict(
        native_liquid_threshold=threshold,
        frames="Future saved frames 1–32, 0.4 to 12.8 LJ units inclusive.",
        lineage="At each frame, descendant is the ordered component containing the most launch-member IDs. Ties use smallest component label; zero overlap implies zero core mass and retention.",
        one_frame="At least one future frame has descendant soft core mass strictly below 3.",
        six_frames="At least six consecutive future frames have descendant soft core mass strictly below 3 (first through sixth separated by 2.0 LJ units).",
        zero_ids="At least one future frame has no launch-member atom ID in any ordered component. This is equivalent to the maximum component overlap being zero. An atom is active when w_core+w_pre>0.50.",
        uncertainty="20,000 percentile bootstrap resamples of original liquid IDs, seed 271129803. Keep all eligible bands and all eight independent draws of all arms for each selected original parent. Intervals for paired differences resample the two ensembles together by parent. Pooled frequencies weight each eligible branch equally. No interval is reported for a frequency with zero observed events or a constant bootstrapped difference.",
        status="Post-hoc diagnostic, thresholds applied specifically to the launch-ID descendant; previous acceptance criteria unchanged.",
    )
    save_json(
        out / "technical/results.json",
        dict(
            definitions=definitions,
            counts=rows,
            sha256={
                str(p.relative_to(REPO) if p.is_relative_to(REPO) else p): sha(p)
                for p in files
            },
        ),
    )
    return out, rows


if __name__ == "__main__":
    location, rows = analyze()
    for cohort, metrics in rows.items():
        for metric, record in metrics.items():
            print(
                cohort,
                metric,
                [(k, r["events"], r["branches"]) for k, r in record.items()],
            )
