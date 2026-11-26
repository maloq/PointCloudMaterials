"""Score frozen atomic interactions at new temperature setpoints from shared liquid launches."""

import argparse
from pathlib import Path
import warnings

import numpy as np
import torch
import wandb

from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from ..envs.learned_temperature import settings
from ..lj_force_match import load_force, source_frames, total_force_labels
from ..melt_transition import sha
from .atomistic_acceptance import check
from .lj_force_match import bootstrap, pair_shape, scores

FAMILY = "lj_atomistic_temperature"
PERIODS = {"full": slice(None), "79.6": slice(199, 200), "119.6": slice(299, 300)}


def paths(cfg, plan, temperature, arm):
    raw = Path(cfg["simulation_output"])
    native = raw.parent / plan["temperatures"][temperature]["native"]
    out = resolve_path(plan["output"]) / "analyses" / arm / temperature
    return raw, native, out


@torch.no_grad()
def force_audit(temperature):
    for arm in ("force-matched", "coordinate-matched"):
        plan, cfg = settings(arm, temperature)
        _, native, out = paths(cfg, plan, temperature, arm)
        kernel = load_force(cfg, False)
        for s in plan["test_shards"]:
            source = native / s / "draw-00"
            recipe = load_config(Path(cfg["reference_root"]) / s / "recipe.json")[
                "generator"
            ]
            data = []
            history = source / "history.h5"
            source_sha = sha(history)
            if source_sha != load_config(source / "complete.json")["history_sha256"]:
                raise ValueError(f"Corrupt native temperature reference {history}")
            for p, box in source_frames(history, cfg["heldout_force_frames"]):
                ix, ref = total_force_labels(
                    p, box, recipe["r_cut"], recipe["verlet_skin_k"]
                )
                pred, _ = kernel(p, ix, box, recipe["r_cut"])
                d = (pred - ref).double()
                data.append(
                    torch.stack(
                        (
                            d.square().mean((1, 2)),
                            ref.double().square().mean((1, 2)),
                            d.abs().amax((1, 2)),
                            d.abs().mean((1, 2)),
                        ),
                        -1,
                    )
                    .cpu()
                    .numpy()
                )
            audit = out / "technical/force-audit" / (s + ".npz")
            audit.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                audit,
                stats=np.stack(data),
                source_history_sha256=source_sha,
                frames=cfg["heldout_force_frames"],
            )


def read_compact(folder, restart, parent, method, draw):
    receipt = load_config(folder / "complete.json")
    if receipt["restart_sha256"] != sha(restart):
        raise ValueError(f"Unexpected initial phase state for {folder}")
    for k in ["summary.npz", "onset.npz"]:
        if sha(folder / k) != receipt["files"][k]:
            raise ValueError(f"Compact data checksum mismatch for {folder / k}")
    with np.load(folder / "summary.npz") as z, np.load(folder / "onset.npz") as birth:
        first = z["onset_frame"]
        np.testing.assert_array_equal(first, birth["onset_frame"])
        mass = z["n_core_pre"]
        last = z["confirmed_frame"]
        event = (last[:, None] >= 0) & (last[:, None] <= np.arange(300))
        np.testing.assert_array_equal(z["step"], np.arange(300) * 100)
        overlap = z["adjacent_overlap"]
        side = float(z["box_length"])
        geom = {
            key: birth[key]
            for key in ["largest_member", "smoothed_positions", "q4_bar", "q6_bar"]
        }
        rows = []
        for i, t in enumerate(first):
            row = dict(
                parent=f"{parent}/{i}",
                method=method,
                draw=draw,
                event=int(t >= 0),
                onset_tau=None,
                confirmed_tau=None,
                core=None,
                precursor=None,
                members=None,
                pair_radius=None,
                pair_anisotropy=None,
                adjacent_ID_overlap=None,
                mean_q6=None,
                mean_q4=None,
            )
            if t >= 0:
                ids = geom["largest_member"][i]
                xyz = geom["smoothed_positions"][i, ids].astype("f8")
                radius, anisotropy = pair_shape(xyz, side)
                row.update(
                    onset_tau=t * 0.4,
                    confirmed_tau=last[i] * 0.4,
                    core=mass[t, i, 0],
                    precursor=mass[t, i, 1],
                    members=ids.sum(),
                    pair_radius=radius,
                    pair_anisotropy=anisotropy,
                    adjacent_ID_overlap=overlap[t : t + 5, i].mean(),
                    mean_q6=geom["q6_bar"][i, ids].mean(),
                    mean_q4=geom["q4_bar"][i, ids].mean(),
                )
            rows.append(row)
    return (
        {"core": mass[..., 0].T, "precursor": mass[..., 1].T, "event": event},
        rows,
        receipt["source_history_sha256"],
    )


def report(arm, temperature):
    plan, cfg = settings(arm, temperature)
    raw, native, out = paths(cfg, plan, temperature, arm)
    arrays = {}
    rows = []
    hashes = {}
    for method, source in [("MD", native), ("learned", raw)]:
        cubes = {k: [] for k in ["core", "precursor", "event"]}
        for s in plan["test_shards"]:
            per_shard = {k: [] for k in cubes}
            restart = Path(cfg["reference_root"]) / s / "launch_state.npz"
            for d in range(plan["independent_draws"]):
                folder = source / "compact" / s / f"draw-{d:02d}"
                v, detail, digest = read_compact(folder, restart, s, method, d)
                rows.extend(detail)
                hashes[f"{method}/{s}/{d}"] = digest
                for k in per_shard:
                    per_shard[k].append(v[k])
            for k in cubes:
                cubes[k].append(np.stack(per_shard[k], axis=1))
        arrays[method] = {k: np.concatenate(v) for k, v in cubes.items()}
    parents, draws, frames = arrays["MD"]["event"].shape
    if (parents, draws, frames) != (32, 4, 300):
        raise ValueError("Incomplete fixed temperature cohort")
    boot_ix = np.random.default_rng(cfg["confidence_seed"]).integers(
        parents, size=(cfg["bootstrap_samples"], parents)
    )
    proper = []
    for score, field in [("Brier", "event"), ("CRPS", "core")]:
        val, ref = scores(arrays["learned"][field], arrays["MD"][field])
        for period, ix in PERIODS.items():
            f, b = val[:, ix].mean(1), ref[:, ix].mean(1)
            diff, lo, hi = bootstrap(f - b, boot_ix)
            proper.append(
                dict(
                    score=score,
                    period=period,
                    learned=f.mean(),
                    native_noise_reference=b.mean(),
                    difference=diff,
                    difference_low95=lo,
                    difference_high95=hi,
                )
            )
    stats = []
    for s in plan["test_shards"]:
        with np.load(out / "technical/force-audit" / (s + ".npz")) as z:
            if str(z["source_history_sha256"]) != hashes[f"MD/{s}/0"]:
                raise ValueError(
                    f"Force diagnostic has different parent/temperature source {s}"
                )
            stats.append(z["stats"])
    stats = np.concatenate(stats, axis=1)
    mse, norm = stats[..., 0].mean(), stats[..., 1].mean()
    forces = dict(
        relative_rmse=np.sqrt(mse / norm),
        force_rmse=np.sqrt(mse),
        reference_rms=np.sqrt(norm),
        geometries=stats.shape[0] * stats.shape[1],
        parents=parents,
    )
    event_rows = []
    kinetic = []
    for method, a in arrays.items():
        born = [r for r in rows if r["method"] == method and r["event"]]
        freq, lo, hi = bootstrap(a["event"][:, :, -1].mean(1), boot_ix)
        data = dict(
            method=method,
            parents=parents,
            draws=draws,
            events=len(born),
            censored=parents * draws - len(born),
            fraction=freq,
            low95=lo,
            high95=hi,
        )
        for k in [
            "onset_tau",
            "confirmed_tau",
            "core",
            "precursor",
            "members",
            "pair_radius",
            "pair_anisotropy",
            "adjacent_ID_overlap",
            "mean_q6",
            "mean_q4",
        ]:
            data[f"median_{k}"] = np.median([r[k] for r in born]) if born else None
        event_rows.append(data)
        per_parent = a["event"].mean(1)
        curves = per_parent[boot_ix].mean(1)
        limits = np.quantile(curves, [0.025, 0.975], axis=0)
        for t in range(frames):
            kinetic.append(
                dict(
                    method=method,
                    time_tau=0.4 * t,
                    confirmed_fraction=per_parent[:, t].mean(),
                    low95=limits[0, t],
                    high95=limits[1, t],
                    median_core=np.median(a["core"][:, :, t]),
                    core_p10=np.quantile(a["core"][:, :, t], 0.1),
                    core_p90=np.quantile(a["core"][:, :, t], 0.9),
                    median_precursor=np.median(a["precursor"][:, :, t]),
                )
            )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="All-NaN slice encountered", category=RuntimeWarning
        )
        checks = check(arrays, rows, proper, forces, arm == "coordinate-matched")
    for r in checks:
        if not np.isfinite(r["difference"]):
            r.update(difference=None, margin=None, exchangeability_p=None, passed=None)
    counts = {
        s: sum(r["passed"] is value for r in checks)
        for s, value in [("passed", True), ("failed", False), ("not_estimable", None)]
    }
    for name, values in [
        ("birth-geometry", rows),
        ("events", event_rows),
        ("scores", proper),
        ("kinetics", kinetic),
        ("acceptance", checks),
        ("forces", [forces]),
    ]:
        write_metric_rows(values, out, family=FAMILY, name=name)
    save_json(
        out / "technical/assessment.json",
        dict(
            **counts,
            test_temperature=cfg["production_temperature"],
            status="fail"
            if counts["failed"]
            else "incomplete"
            if counts["not_estimable"]
            else "pass",
            source_histories_sha256=hashes,
            checkpoint_sha256=plan["models"][arm]["sha256"],
        ),
    )
    run = wandb.Api().run("teshbek/PointCloudMaterials/" + cfg["run_id"])
    run.summary.update(
        {
            f"temperature_transfer/{temperature}/{key}": val
            for key, val in dict(
                birth_fraction=event_rows[1]["fraction"],
                md_birth_fraction=event_rows[0]["fraction"],
                checks_passed=counts["passed"],
                checks_failed=counts["failed"],
                Brier=proper[0]["learned"],
                CRPS=proper[3]["learned"],
            ).items()
        }
    )
    run.summary.update()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["audit", "report"])
    parser.add_argument("--temperature", choices=["t050", "t060"], required=True)
    parser.add_argument("--arm", choices=["force-matched", "coordinate-matched"])
    args = parser.parse_args()
    if args.stage == "audit":
        force_audit(args.temperature)
    else:
        report(args.arm, args.temperature)
