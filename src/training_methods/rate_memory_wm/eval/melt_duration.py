"""Compare paired continuation checkpoints and measure precursor forecasts from launch features."""

import argparse
import csv
import hashlib
import json

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from src.training_methods.core import build_method
from .melt_figures import write_figure
from .melt_layers import Readout, layers, pool, tensor


def arms(plan):
    original = load_config(plan["source"], resolve_tokens=True)
    yield "parent", resolve_path(original["output"]), plan["parent_beta"]
    for name, params in plan["arms"].items():
        yield name, resolve_path(plan["output"]) / name, params["beta"]


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def precursor(plan, name):
    _, root, beta = next(x for x in arms(plan) if x[0] == name)
    folder = root / f"beta-{beta:g}" / "technical"
    ckpt = folder / "last.pt"
    verified = json.loads((root / "technical/verified-fits.json").read_text())
    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    if digest != next(r["checkpoint_sha256"] for r in verified if r["beta"] == beta):
        raise ValueError(f"Unverified checkpoint {ckpt}")
    cfg = load_config(folder / "resolved_config.json")
    model = build_method(cfg).cuda().eval()
    model.load_state_dict(
        torch.load(ckpt, map_location="cuda", weights_only=False)["model"]
    )
    spec = load_config(plan["layers"], resolve_tokens=True)
    original = load_config(plan["source"])
    torch.manual_seed(spec["posterior_seed"])
    bins = (5, 11)
    rows = []
    with h5py.File(cfg["data"]["swarm_path"]) as f:
        split = f["split"][:]
        source = f["source_id"][:]
        train, test = np.flatnonzero(split == 0), np.flatnonzero(split != 0)
        np.testing.assert_array_equal(
            np.unique(source[train]), original["evaluation"]["source_ids_train"]
        )
        np.testing.assert_array_equal(
            np.unique(source[test]), original["evaluation"]["source_ids_test"]
        )
        # Producer axis order is launch, branch, horizon, (core, precursor).
        y = np.median(f["n_core_pre_fut"][:, :, :, 1], axis=1)
        initial = f["n_core_pre_curr"][:, 1]
        features = {s: [] for s in ("h", "mu", "draw")}
        for row in range(len(split)):
            batch = {
                k: tensor(f[k][row : row + 1])
                for k in (
                    "obs_bar_hist",
                    "cage_var_hist",
                    "jvp_compliance",
                    "box_length",
                )
            }
            xyz, aux, box = model._select_frame_inputs(batch)
            for s, node_features in layers(model, "m4", xyz, None, aux, box).items():
                features[s].append(pool(node_features))
        for k in bins:
            predictions = {
                "persistence": initial[test],
                "train_median": np.full(len(test), np.median(y[train, k])),
            }
            for s, data in features.items():
                x = np.stack(data)
                predictions[s] = Readout(x[train], y[train, k], spec["alpha"])(x[test])
            for method, pred in predictions.items():
                for i, row in enumerate(test):
                    rows.append(
                        dict(
                            arm=name,
                            method=method,
                            anchor=int(row),
                            source=int(source[row]),
                            horizon=round((k + 1) * model.dt_macro, 6),
                            md_median=float(y[row, k]),
                            prediction=float(pred[i]),
                            abs_error=float(abs(pred[i] - y[row, k])),
                        )
                    )
    target = resolve_path(plan["output"]) / "analyses" / "precursor-forecast" / name
    write_metric_rows(rows, target, family="lj_melt_duration", name="heldout")
    save_json(
        target / "technical/checkpoint.json",
        dict(checkpoint_sha256=digest, train=train.tolist(), test=test.tolist()),
    )


def report(plan):
    out = resolve_path(plan["output"]) / "analyses" / "duration"
    comparison, per_parent, future_mass = [], [], []
    for name, root, beta in arms(plan):
        tag = root / f"beta-{beta:g}"
        forecast = read_rows(tag / "analyses/forecast/tables/heldout.csv")
        layer = root / "analyses/prestructure-layers/tables"
        spatial = [
            r
            for r in read_rows(layer / "layer-scores.csv")
            if r["mode"] == "m4" and r["window"] == "early"
        ]
        tracked = [
            r
            for r in read_rows(layer / "lineage-localization.csv")
            if r["mode"] == "m4" and r["which"] == "linear"
        ]
        probe = read_rows(
            resolve_path(plan["output"])
            / "analyses/precursor-forecast"
            / name
            / "tables/heldout.csv"
        )
        for method in ("h", "mu", "draw", "persistence", "train_median"):
            for t in (2.4, 4.8):
                scores = [
                    float(r["abs_error"])
                    for r in probe
                    if r["method"] == method and float(r["horizon"]) == t
                ]
                future_mass.append(
                    dict(
                        arm=name,
                        method=method,
                        horizon=t,
                        precursor_median_mae=np.mean(scores),
                    )
                )
        tech = tag / "technical"
        ck = np.load(tech / "forecast.npz")
        row = dict(
            arm=name,
            beta=beta,
            epochs=plan["parent_epoch"] if name == "parent" else plan["epochs"],
            rate_bits=np.mean([float(r["rate_bits"]) for r in forecast]),
            field_es=np.mean([float(r["field_es"]) for r in forecast]),
            median_core_mae=np.mean([float(r["median_mass_mae"]) for r in forecast]),
            example_core_median=np.median(ck["wm_mass"][:, -1]),
            example_md_core_median=np.median(ck["md_mass"][:, -1]),
        )
        for stage in ("h", "mu", "draw"):
            row[f"{stage}_r"] = np.mean(
                [float(r["probe_r"]) for r in spatial if r["stage"] == stage]
            )
            row[f"{stage}_tracked_share"] = float(
                next(r["captured_mean"] for r in tracked if r["stage"] == stage)
            )
        for source in sorted({int(r["source"]) for r in forecast}):
            values = [
                float(r["field_es"]) for r in forecast if int(r["source"]) == source
            ]
            per_parent.append(dict(arm=name, source=source, field_es=np.mean(values)))
        comparison.append(row)
    for table, values in (
        ("checkpoints", comparison),
        ("forecast-parents", per_parent),
        ("future-precursor", future_mass),
    ):
        write_metric_rows(values, out, family="lj_melt_duration", name=table)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), layout="constrained")
    names = ["20 эпох", "60 · прежний шаг", "60 · шаг ×10", "60 · шаг ×10, β/10"]
    for i, r in enumerate(comparison):
        axes[0].scatter(r["field_es"], i, color="#1c5462", s=48, zorder=3)
        for point, c, marker, label in (
            ("h_r", "#087462", "o", "Энкодер h"),
            ("mu_r", "#a66513", "s", "Среднее μ"),
            ("draw_r", "#686678", "^", "Выборка z"),
        ):
            axes[1].scatter(
                r[point],
                i,
                color=c,
                s=53,
                marker=marker,
                label=label if i == 0 else None,
                zorder=3,
            )
    for ax in axes:
        ax.set_yticks(range(4), names)
        ax.set_ylim(3.45, -0.45)
        ax.grid(True, alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xlabel("Energy score, ниже лучше")
    axes[0].set_title("Прогноз восьми физических полей")
    axes[1].set_title("Предструктура в наблюдаемом кадре")
    axes[1].set_xlabel("Пространственная корреляция с MD")
    axes[1].set_yticks(range(4), [""] * 4)
    axes[1].legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        frameon=False,
        fontsize=9,
    )
    write_figure(fig, out / "plots/duration")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("precursor", "report"))
    parser.add_argument("--arm")
    parser.add_argument(
        "--config", default="configs/training/rmwm_lj3d_melt_continuation.yaml"
    )
    args = parser.parse_args()
    plan = load_config(args.config)
    if args.action == "precursor":
        precursor(plan, args.arm)
    else:
        report(plan)
