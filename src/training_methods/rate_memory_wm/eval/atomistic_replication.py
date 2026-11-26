"""Independent held-out replication with unchanged atomistic forces and pooled parent analysis."""

import argparse
from pathlib import Path

import numpy as np
import wandb
from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from src.experiment_runner.metric_docs import write_metric_rows
from ..envs.force_matched import rollout
from ..lj_force_match import audit
from ..melt_transition import sha
from .atomistic_acceptance import check
from .atomistic_example import render
from .lj_force_match import read_history, scores, bootstrap, plot


def settings(coordinate, large=False):
    cfg = load_config(
        "configs/training/lj3d_total_force_match_20261126.yaml", resolve_tokens=True
    )
    cfg["reference_draws"] = 4
    if coordinate:
        cfg.update(
            load_config(
                "configs/training/lj3d_coordinate_match_20261126.yaml",
                resolve_tokens=True,
            )
        )
    original = dict(cfg, evaluation_output=cfg["output"])
    stem = "lj_atomistic_replication_n4000" if large else "lj_atomistic_replication"
    study = load_config(f"configs/analysis/{stem}_20261126.yaml", resolve_tokens=True)
    arm = study["coordinate_matching" if coordinate else "force_matching"]
    if (
        sha(resolve_path(cfg["output"]) / "technical/learned-interaction.npz")
        != arm["checkpoint"]
    ):
        raise ValueError("Unexpected frozen atomistic model")
    cfg.update(
        reference_root=study["reference_root"],
        test_shards=study["test_shards"],
        **arm,
        evaluation_output=str(
            resolve_path(cfg["output"])
            / ("replication-4000" if large else "replication")
        ),
    )
    return original, cfg


def collect(cfg, cohort):
    native = resolve_path(cfg["reference_root"])
    sim = resolve_path(cfg["simulation_output"])
    arrays = {r: {"core": [], "event": []} for r in ("MD", "learned")}
    rows = []
    for s in cfg["test_shards"]:
        restart = native / s / "launch_state.npz"
        head = sha(restart)
        if head != load_config(native / s / "launch-replay.json")["sha256"]:
            raise ValueError(f"Unverified restart {s}")
        for role in arrays:
            obs = []
            for d in range(4):
                f = (
                    (
                        native / s
                        if d == 0
                        else native / "replicates" / s / f"draw-{d:02d}"
                    )
                    if role == "MD"
                    else sim / s / f"draw-{d:02d}"
                )
                if role == "learned" or d:
                    recipe = load_config(f / "recipe.json")
                    key = (
                        "restart_sha256"
                        if role == "learned"
                        else "source_restart_sha256"
                    )
                    if recipe[key] != head:
                        raise ValueError(f"Incorrect launch {f}")
                v = read_history(
                    f / "history.h5", restart, f"{cohort}/{s}", role, d, cfg["n_macros"]
                )
                for row in v["rows"]:
                    row["cohort"] = cohort
                obs.append(v)
                rows.extend(v["rows"])
            for key in ("core", "event"):
                arrays[role][key].append(np.stack([x[key] for x in obs], 1))
    arrays = {
        r: {k: np.concatenate(v) for k, v in a.items()} for r, a in arrays.items()
    }
    err = np.concatenate(
        [
            np.load(
                resolve_path(cfg["evaluation_output"])
                / "technical/force-audit"
                / f"{s}.npz"
            )["stats"]
            for s in cfg["test_shards"]
        ],
        axis=1,
    )
    return arrays, rows, err


def evaluate(sets, model, root, name, coordinate):
    a = {
        r: {k: np.concatenate([x[0][r][k] for x in sets]) for k in ("core", "event")}
        for r in ("MD", "learned")
    }
    rows = [row for x in sets for row in x[1]]
    parents = len(a["MD"]["core"])
    idx = np.random.default_rng(model["confidence_seed"]).integers(
        parents, size=(model["bootstrap_samples"], parents)
    )
    errs = np.concatenate([x[2] for x in sets], axis=1)
    f_mse = errs[..., 0].mean()
    f_msq = errs[..., 1].mean()
    forces = dict(
        relative_rmse=float(np.sqrt(f_mse / f_msq)),
        force_rmse=float(np.sqrt(f_mse)),
        reference_rms=float(np.sqrt(f_msq)),
        geometries=errs.shape[0] * errs.shape[1],
    )
    score_rows = []
    for calc, key in [("Brier", "event"), ("CRPS", "core")]:
        f, b = scores(a["learned"][key], a["MD"][key])
        for label, left, right in [
            ("full", f.mean(1), b.mean(1)),
            ("terminal", f[:, -1], b[:, -1]),
        ]:
            d, lo, hi = bootstrap(left - right, idx)
            score_rows.append(
                dict(
                    score=calc,
                    period=label,
                    learned=left.mean(),
                    native_noise_reference=right.mean(),
                    difference=d,
                    difference_low95=lo,
                    difference_high95=hi,
                )
            )
    tests = check(a, rows, score_rows, forces, coordinate)
    outcomes = []
    for r in a:
        selected = [v for v in rows if v["method"] == r and v["event"]]
        f, lo, hi = bootstrap(a[r]["event"][:, :, -1].mean(1), idx)
        out = dict(
            method=r,
            parents=parents,
            draws=4,
            events=len(selected),
            paths=4 * parents,
            fraction=f,
            low95=lo,
            high95=hi,
        )
        out.update(
            {
                f"median_{k}": float(np.median([v[k] for v in selected]))
                if selected
                else None
                for k in (
                    "onset_tau",
                    "core",
                    "precursor",
                    "members",
                    "pair_radius",
                    "pair_anisotropy",
                    "adjacent_ID_overlap",
                    "mean_q6",
                    "mean_q4",
                )
            }
        )
        outcomes.append(out)
    all_passed = all(v["passed"] for v in tests)
    for table, v in [
        ("events", outcomes),
        ("scores", score_rows),
        ("acceptance", tests),
        ("forces", [forces]),
        ("birth-geometry", rows),
    ]:
        write_metric_rows(v, root, family="lj_atomistic_replication", name=table)
    save_json(
        root / "technical/acceptance.json", dict(passed=all_passed, criteria=tests)
    )
    plot(root, np.arange(model["n_macros"] + 1) * 0.4, a, rows)
    b = wandb.Api().run("teshbek/PointCloudMaterials/" + model["run_id"])
    b.summary.update(
        {
            f"{name}/status": int(all_passed),
            f"{name}/fraction": outcomes[1]["fraction"],
            **{
                f"{name}/{s['score']}": s["learned"]
                for s in score_rows
                if s["period"] == "full"
            },
        }
    )
    b.summary.update()
    print(name, "complete", outcomes, all_passed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["rollout", "audit", "report"])
    p.add_argument("--coordinate", action="store_true")
    p.add_argument("--large", action="store_true")
    p.add_argument("--shard")
    p.add_argument("--draw", type=int)
    opts = p.parse_args()
    original, cfg = settings(opts.coordinate, opts.large)
    if opts.stage == "audit":
        audit(cfg, opts.shard)
    elif opts.stage == "rollout":
        rollout(cfg, opts.shard, opts.draw)
    else:
        fresh = collect(cfg, "replication")
        root = resolve_path(cfg["evaluation_output"])
        evaluate(
            [fresh],
            cfg,
            root,
            "replication4000" if opts.large else "replication2048",
            opts.coordinate,
        )
        render(cfg)
        if opts.large:
            raise SystemExit(0)
        first = collect(original, "primary")
        evaluate(
            [first, fresh],
            cfg,
            root.parent / "pooled-2048",
            "pooled2048",
            opts.coordinate,
        )
