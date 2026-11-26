"""Descendant-mass and initial-identity forecasts for spontaneously observed melt nuclei."""

import argparse
import h5py
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from src.experiment_runner.metric_docs import write_metric_rows
from ..melt_transition import sha
from .lj_force_match import scores, bootstrap
from .melt_figures import write_figure


def extract(path, source):
    if sha(path) != load_config(path.parent / "complete.json")["history_sha256"]:
        raise ValueError(f"Changed history {path}")
    with np.load(source) as z, h5py.File(path) as f:
        initial = z["initial_member"]
        cells = z["source_cell"]
        np.testing.assert_array_equal(f["atom_id"][:], z["atom_id"])
        np.testing.assert_array_equal(f["source_cell"][:], cells)
        np.testing.assert_array_equal(f["step"][:], np.arange(33) * 100)
        np.testing.assert_array_equal(f["positions"][0], z["positions"].astype("f2"))
        np.testing.assert_array_equal(f["largest_member"][0], initial)
        if int(f.attrs["saved_frames"]) != 33:
            raise ValueError(f"Incomplete {path}")
        labels = f["component_id"][:]
        weights = f["w_core"][:].astype("f8")
        data = np.zeros((len(cells), 33, 2), dtype="f8")
        for i, orig in enumerate(initial):
            for t, ids in enumerate(labels[:, i]):
                counts = np.bincount(ids[orig], minlength=len(orig) + 1)
                counts[0] = 0
                label = np.argmax(counts)
                if label:
                    data[i, t] = [
                        weights[t, i, ids == label].sum(),
                        counts[label] / orig.sum(),
                    ]
        np.testing.assert_allclose(
            data[:, 0, 0], (z["w_core"].astype("f8") * initial).sum(1)
        )
        np.testing.assert_array_equal(data[:, 0, 1], 1.0)
    return data


def report(cfg):
    root = resolve_path(cfg["output"])
    nat = resolve_path(cfg["reference_root"])
    learned = resolve_path(cfg["simulation_output"])
    endpoints = []
    proper = []
    statuses = []
    gallery = {}
    for band in cfg["bands"]:
        stored = {k: [] for k in ("MD", "model")}
        named = []
        for shard in cfg["shards"]:
            source = nat / shard / "anchors" / f"{band}.npz"
            with np.load(source) as z:
                ids = z["source_cell"]
            if not len(ids):
                continue
            named.extend([f"{shard}/{j}" for j in ids])
            for role, base in [("MD", nat / "futures"), ("model", learned)]:
                curves = [
                    extract(
                        base / shard / band / f"draw-{d:02d}" / "history.h5", source
                    )
                    for d in range(cfg["draws"])
                ]
                stored[role].append(np.stack(curves, axis=1))
        if not named:
            statuses.append(dict(band=band, eligible=0, status="inconclusive"))
            continue
        p = len(named)
        indices = np.random.default_rng(cfg["bootstrap_seed"]).integers(
            p, size=(2000, p)
        )
        arms = {}
        for role, blocks in stored.items():
            both = np.concatenate(blocks)
            mass = both[..., 0]
            keep = both[..., 1]
            m0 = mass[:, :, :1]
            arms[role] = dict(
                shrink=mass < m0,
                deep_shrink=mass < 0.5 * m0,
                growth=mass > 1.5 * m0,
                retention=keep,
                mass=mass,
            )
        passed = []
        for key in arms["MD"]:
            md = arms["MD"][key].astype("f8")
            pred = arms["model"][key].astype("f8")
            score, native = scores(pred[:, :, 1:], md[:, :, 1:])
            avg = score.mean(1)
            ref = native.mean(1)
            delta, lo, hi = bootstrap(avg - ref, indices)
            ok = bool(avg.mean() <= 1.2 * ref.mean())
            proper.append(
                dict(
                    band=band,
                    outcome=key,
                    score="Brier"
                    if key in ("shrink", "deep_shrink", "growth")
                    else "CRPS",
                    model=avg.mean(),
                    native_noise=ref.mean(),
                    difference=delta,
                    low95=lo,
                    high95=hi,
                    margin=0.20 * ref.mean(),
                    passed=ok,
                )
            )
            passed.append(ok)
            for step in (12, 32):
                a = md[:, :, step].mean(1)
                b = pred[:, :, step].mean(1)
                diff, lo, hi = bootstrap(b - a, indices)
                margin = (
                    0.15
                    if key in ("shrink", "deep_shrink", "growth")
                    else (0.10 if key == "retention" else None)
                )
                passed_here = None if margin is None else bool(abs(diff) <= margin)
                endpoints.append(
                    dict(
                        band=band,
                        parents=p,
                        draws=cfg["draws"],
                        tau=0.4 * step,
                        outcome=key,
                        native=a.mean(),
                        model=b.mean(),
                        difference=diff,
                        low95=lo,
                        high95=hi,
                        native_low95=bootstrap(a, indices)[1],
                        native_high95=bootstrap(a, indices)[2],
                        margin=margin,
                        passed=passed_here,
                    )
                )
                if key == "mass":
                    a_up = (md[:, :, step] > md[:, :, 0]).mean(1)
                    b_up = (pred[:, :, step] > pred[:, :, 0]).mean(1)
                    d_up, lo_up, hi_up = bootstrap(b_up - a_up, indices)
                    endpoints.append(
                        dict(
                            band=band,
                            parents=p,
                            draws=cfg["draws"],
                            tau=0.4 * step,
                            outcome="any_net_growth",
                            native=a_up.mean(),
                            model=b_up.mean(),
                            difference=d_up,
                            low95=lo_up,
                            high95=hi_up,
                            native_low95=bootstrap(a_up, indices)[1],
                            native_high95=bootstrap(a_up, indices)[2],
                            margin=None,
                            passed=None,
                        )
                    )
                if passed_here is not None:
                    passed.append(passed_here)
        statuses.append(
            dict(
                band=band,
                eligible=p,
                status=(
                    "inconclusive"
                    if p < 12
                    else ("passed" if all(passed) else "failed")
                ),
                passing_checks=sum(passed),
                total_checks=len(passed),
            )
        )
        gallery[band] = arms
        np.savez_compressed(
            root / "technical" / f"{band}-descendants.npz",
            parents=named,
            **{
                f"{r}_{k}": v
                for r, ar in arms.items()
                for k, v in ar.items()
                if k in ("mass", "retention")
            },
        )
    write_metric_rows(endpoints, root, family="lj_coordinate_fate", name="outcomes")
    write_metric_rows(proper, root, family="lj_coordinate_fate", name="scores")
    write_metric_rows(statuses, root, family="lj_coordinate_fate", name="assessment")
    plot(root, gallery)
    save_json(root / "technical/assessment.json", statuses)
    import wandb

    model = load_config(cfg["model_config"])
    wrun = wandb.Api().run("teshbek/PointCloudMaterials/" + model["run_id"])
    wrun.summary.update(
        {
            f"fates/{r['band']}/{r['outcome']}/{r['tau']:.1f}/{k}": r[k]
            for r in endpoints
            for k in ("model", "native")
        }
    )
    wrun.summary.update()
    print(statuses, flush=True)


def plot(root, gal):
    t = 0.4 * np.arange(33)
    fig, axes = plt.subplots(
        2, 3, figsize=(12.6, 6.6), sharex=True, layout="constrained"
    )
    for i, (band, arms) in enumerate(gal.items()):
        for role, col, label in [
            ("MD", "#176a78", "МД"),
            ("model", "#b64b2c", "Модель"),
        ]:
            arm = arms[role]
            for j, (key, name) in enumerate(
                [
                    ("mass", "Масса исходного кластера и его потомка"),
                    ("deep_shrink", "Вероятность потерять > половины массы"),
                    ("retention", "Доля исходных атомов в потомке"),
                ]
            ):
                ax = axes[i, j]
                if key == "mass":
                    mats = arm[key][0]
                    lo, med, hi = np.quantile(mats, [0.1, 0.5, 0.9], axis=0)
                    ax.plot(t, med, color=col, label=label, lw=1.6)
                    ax.fill_between(t, lo, hi, color=col, alpha=0.14)
                else:
                    ax.plot(t, arm[key].mean((0, 1)), color=col, label=label, lw=1.8)
                    ax.set_ylim(-0.02, 1.02)
                if i == 0:
                    ax.set_title(name, fontsize=10)
                if j == 0:
                    ax.set_ylabel(
                        "12–35 экв. атомов" if band == "small" else "60–100 экв. атомов"
                    )
    for ax in axes.ravel():
        ax.set_xlabel("Время после старта, $\\tau_{LJ}$")
        ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].legend(frameon=False)
    write_figure(fig, root / "plots/descendant-fates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/analysis/lj_coordinate_dissolution_20261126.yaml"
    )
    a = parser.parse_args()
    report(load_config(a.config, resolve_tokens=True))
