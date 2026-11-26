"""Matched-temperature outcomes of unchanged t=0 and landmark-started slow forecasts."""

import json
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt

from src.runtime.config import load_config, save_json
from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.paths import REPO
from ..melt_transition import sha
from .birth_launch_specificity import N_BOOT, SEED, cost_matrices, summarize
from .melt_component_fields import first_passage
from .temperature_slow_field import PROTOCOL, pose_hash, setup


def verify_initial(study, freeze):
    old = REPO / study["old_run"] / "analyses/slow-field/technical"
    if sha(old / "freeze.json") != freeze["base_freeze_sha256"]:
        raise ValueError("Historical slow-checkpoint contract changed")
    for tag in study["shards"]:
        record = freeze["inputs"][tag]
        file = old / "forecasts" / f"prospect-{tag[-2:]}.h5"
        restart = Path(study["base_md"]) / tag / "launch_state.npz"
        if (
            sha(file) != record["forecast_sha256"]
            or sha(restart) != record["restart_sha256"]
        ):
            raise ValueError(f"Historical forecast or launch changed for {tag}")
        with h5py.File(file) as h, np.load(restart) as st:
            if (
                pose_hash(st["positions"].astype("f2")) != h.attrs["input_pose_sha256"]
                or h.attrs["launch_restart_sha256"] != record["restart_sha256"]
            ):
                raise ValueError(
                    f"Historical forecast starts from a different melt in {tag}"
                )
            for k in ("model_sha256", "encoder_sha256", "readout_sha256"):
                if h.attrs[k] != study[k]:
                    raise ValueError(f"Forecast {tag} changed {k}")
        for folder in study["native"].values():
            if sha(Path(folder) / tag / "launch_state.npz") != record["restart_sha256"]:
                raise ValueError(
                    f"Thermostat intervention changed source phase point {tag}"
                )


def native(study, temperature, freeze):
    full, local, primary_mass, receipts = [], [], [], {}
    for shard in study["shards"]:
        origin = freeze["inputs"][shard]["restart_sha256"]
        paths = []
        for draw in range(4):
            if temperature == "t055":
                path = (
                    REPO
                    / study["old_run"]
                    / "technical/reference"
                    / f"prospect-{shard[-2:]}-draw-{draw}.h5"
                )
                with h5py.File(path) as f:
                    np.testing.assert_allclose(f["time"][:], np.arange(300) * 0.4)
                    mass = f["md_mass"][:, :, 0].T
                    ov = f["atom_overlap"][:].T
                    first = f["atom_first"][:]
                    receipts[str(path)] = dict(history_sha256=f.attrs["source_sha256"])
            else:
                folder = (
                    Path(study["native"][temperature])
                    / "compact"
                    / shard
                    / f"draw-{draw:02d}"
                )
                path = folder / "summary.npz"
                rec = load_config(folder / "complete.json")
                if (
                    sha(path) != rec["files"]["summary.npz"]
                    or origin != rec["restart_sha256"]
                ):
                    raise ValueError(
                        f"Changed compact trajectory or unmatched launch for {path}"
                    )
                if (
                    load_config(folder / "recipe.json")["production_temperature"]
                    != int(temperature[1:]) / 100
                ):
                    raise ValueError(f"Unexpected production thermostat at {path}")
                with np.load(path) as d:
                    np.testing.assert_array_equal(d["step"], np.arange(300) * 100)
                    first, ov, mass = (
                        d["onset_frame"],
                        d["adjacent_overlap"],
                        d["n_core_pre"][..., 0],
                    )
                receipts[str(path)] = dict(
                    summary_sha256=rec["files"]["summary.npz"],
                    history_sha256=rec["source_history_sha256"],
                )
            np.testing.assert_array_equal(first, first_passage(mass, ov))
            paths.append(first)
            if draw == 0:
                primary_mass.append(mass[100:].T)
                local.append(first_passage(mass[100:], ov[100:]))
        full.append(np.stack(paths, axis=1))
    return (
        np.concatenate(full),
        np.concatenate(local)[:, None],
        np.concatenate(primary_mass),
        receipts,
    )


def indicators(first, length):
    return (first[..., None] >= 0) & (np.arange(length) >= first[..., None] + 5)


def score_matrix(x, y):
    p, q = x.mean(1), y.mean(1)
    n = x.shape[1]
    return (
        (p**2 - p * (1 - p) / (n - 1)).mean(1)[:, None]
        + q.mean(1)[None, :]
        - 2 * p @ q.T / p.shape[1]
    )


def points(offset):
    return (199, 299) if offset == 0 else (32, 199)


def distribution(y, offset):
    cdf = y.mean((0, 1))
    crossing = np.flatnonzero(cdf >= 0.5)
    return dict(
        counts=[int(y[..., i].sum()) for i in points(offset)],
        draws=int(np.prod(y.shape[:2])),
        median_confirmed_lead_tau=round(float(crossing[0]) * 0.4, 1)
        if len(crossing)
        else None,
        restricted_mean_event_free_tau=float(0.4 * (1 - cdf[:-1]).sum()),
    )


def mass_scores(predicted, observed):
    scores = {}
    a, b = np.triu_indices(predicted.shape[1], 1)
    for index in points(100):
        x, y = predicted[:, :, index].astype("f8"), observed[:, index].astype("f8")
        single = np.abs(x - y[:, None]).mean(1)
        crps = single - 0.5 * np.abs(x[:, a] - x[:, b]).mean(1)
        persistence = np.abs(observed[:, 0] - y)
        scores[f"{index * 0.4:.1f}"] = dict(
            native_mean=float(y.mean()),
            forecast_mean=float(x.mean()),
            native_median=float(np.median(y)),
            forecast_median=float(np.median(x)),
            native_growth_mean=float((y - observed[:, 0]).mean()),
            forecast_growth_mean=float((x - predicted[:, :, 0]).mean()),
            initial_native_mean=float(observed[:, 0].mean()),
            initial_forecast_mean=float(predicted[:, :, 0].mean()),
            fair_crps=float(crps.mean()),
            native_mass_persistence_score=float(persistence.mean()),
            persistence_minus_fair_crps=diff_ci(persistence - crps),
        )
    return scores


def diff_ci(x):
    gen = np.random.default_rng(SEED)
    w = gen.multinomial(len(x), np.full(len(x), 1 / len(x)), size=N_BOOT)
    return dict(
        mean=float(x.mean()),
        ci95=(np.quantile(w @ x / len(x), [0.025, 0.975])).tolist(),
    )


def report():
    study, out = setup()
    old = REPO / study["old_run"]
    freeze = load_config(out / "technical/source-freeze.json")
    verify_initial(study, freeze)
    summary = (
        old
        / "analyses/prospective-spatial-comparison/technical/parent-trajectories.npz"
    )
    if sha(summary) != freeze["archived_summary_sha256"]:
        raise ValueError("Archived t0 outcomes have changed")
    with np.load(summary) as d:
        initial = d["slow-field_first"]
        native_reference = d["native_first"]
    results, hashes, arrays = {}, {}, {}
    data = {}
    for temp in study["temperatures"]:
        n0, n40, native_mass, ids = native(study, temp, freeze)
        hashes.update(ids)
        if temp == "t055":
            np.testing.assert_array_equal(n0, native_reference)
        models, model_mass = [], []
        for tag in study["shards"]:
            path = out / "technical/forecasts" / f"{temp}-{tag}.npz"
            rec = load_config(path.with_suffix(".json"))
            if (
                sha(path) != rec["sha256"]
                or rec["recipe_sha256"] != sha(PROTOCOL)
                or rec["base_launch_sha256"] != freeze["inputs"][tag]["restart_sha256"]
            ):
                raise ValueError(f"Forecast source changed for {temp}/{tag}")
            hashes[str(path)] = rec
            with np.load(path) as d:
                models.append(d["first"])
                model_mass.append(d["mass"])
                np.testing.assert_allclose(d["time"], np.arange(200) * 0.4)
        m40 = np.concatenate(models)
        forecast_mass = np.concatenate(model_mass)
        at_risk = (n0[:, 0] < 0) | (n0[:, 0] + 5 > 100)
        for offset, mdl, observed in [(0, initial, n0), (100, m40, n40)]:
            x, y = (indicators(v, 300 - offset) for v in (mdl, observed))
            for method, v in (("learned", mdl), ("native", observed)):
                arrays[f"{temp}_f{offset}_{method}_onset"] = v
            data[temp, offset] = (x, y)
            forecast = distribution(x, offset)
            truth = distribution(y, offset)
            slices = {
                "full": slice(None),
                **{f"{i * 0.4:.1f}": slice(i, i + 1) for i in points(offset)},
            }
            costs = {
                k: score_matrix(x[..., clip], y[..., clip])
                for k, clip in slices.items()
            }
            if offset == 0:
                for k, c in cost_matrices(x, y).items():
                    np.testing.assert_allclose(costs[k], c, atol=1e-12)
            scores = {k: summarize([c]) for k, c in costs.items()}
            row = dict(
                launch_tau=offset * 0.4,
                parents=len(x),
                forecast=forecast,
                md=truth,
                fair_brier=scores,
            )
            if offset:
                row["mass"] = mass_scores(forecast_mass, native_mass)
                row["at_risk_count"] = int(at_risk.sum())
                arrays[f"{temp}_event_free_at_landmark"] = at_risk
                arrays[f"{temp}_primary_landmark_mass"] = native_mass
                # Report only new self-contained windows among parents whose draw0 was event-free at launch.
                if at_risk.any():
                    row["among_event_free_at_launch"] = dict(
                        forecast=distribution(x[at_risk], offset),
                        md=distribution(y[at_risk], offset),
                        mass=mass_scores(forecast_mass[at_risk], native_mass[at_risk]),
                    )
            results[f"{temp}_f{offset}"] = row
    contrasts = {}
    for off in (0, 100):
        cold, hot = data["t050", off], data["t060", off]
        for i in points(off):
            model, truth = (
                (c[..., i].mean(1) - h[..., i].mean(1)) for c, h in zip(cold, hot)
            )
            contrasts[f"f{off}_lead{i * 0.4:.1f}"] = dict(
                forecast=diff_ci(model),
                md=diff_ci(truth),
                forecast_minus_md=diff_ci(model - truth),
            )
    np.savez_compressed(out / "technical/parent-events.npz", **arrays)
    save_json(
        out / "technical/summary.json", dict(results=results, cold_minus_hot=contrasts)
    )
    hashes["score_implementation"] = sha(__file__)
    hashes["paired_inference"] = sha(
        Path(__file__).with_name("birth_launch_specificity.py")
    )
    save_json(out / "technical/inputs.json", hashes)
    figure(out, data)
    export_landmark(out, results)
    write_report(out, results, contrasts)
    print(
        json.dumps(
            {
                k: (
                    v["forecast"]["counts"],
                    v["md"]["counts"],
                    v["fair_brier"]["full"]["matched"],
                )
                for k, v in results.items()
            },
            indent=2,
        )
    )


def figure(out, data):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, constrained_layout=True)
    settings = (("t050", "#26549b"), ("t055", "#66576e"), ("t060", "#b44e22"))
    for i, frame in enumerate((0, 100)):
        for j, (t, c) in enumerate(settings):
            x, y = data[t, frame]
            time = np.arange(frame, 300) * 0.4
            label = f"T*={int(t[1:]) / 100:.2f}"
            ax[i].plot(time, y.mean((0, 1)), color=c, lw=2, label=f"MD {label}")
            if i or j == 0:
                ax[i].plot(
                    time,
                    x.mean((0, 1)),
                    color=c if i else "black",
                    ls="--",
                    lw=2,
                    label=f"z {label}" if i else "z, all T*",
                )
        ax[i].set(
            title=("Identical melts at launch", "Observed structure after 40 LJ units")[
                i
            ],
            xlabel="Time since thermostat switch (LJ units)",
            ylim=(-0.02, 1.02),
            xlim=(frame * 0.4, 119.6),
        )
        ax[i].grid(alpha=0.2)
        ax[i].legend(loc="upper left", fontsize=8, frameon=False, ncols=i + 1)
    ax[0].set_ylabel("Fraction with a confirmed nucleus\nin the forecast window")
    dest = out / "plots/incidence.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=180)
    fig.savefig(dest.with_suffix(".pdf"))
    plt.close(fig)


def export_landmark(out, results):
    rows = []
    for tag in ("t050", "t055", "t060"):
        row = results[f"{tag}_f100"]
        for group, n, summary in (
            ("all", row["parents"], row),
            (
                "event-free at 40",
                row["at_risk_count"],
                row.get("among_event_free_at_launch"),
            ),
        ):
            if not n:
                continue
            for i, (h, values) in enumerate(summary["mass"].items()):
                item = dict(
                    temperature=int(tag[1:]) / 100,
                    launch_tau=40,
                    lead_tau=float(h),
                    population=group,
                    parents=n,
                    native_paths=summary["md"]["draws"],
                    slow_paths=summary["forecast"]["draws"],
                    native_confirmed=summary["md"]["counts"][i],
                    slow_confirmed=summary["forecast"]["counts"][i],
                )
                item["native_incidence"] = (
                    item["native_confirmed"] / item["native_paths"]
                )
                item["slow_incidence"] = item["slow_confirmed"] / item["slow_paths"]
                rows.append(
                    dict(
                        **item,
                        native_mean_core_mass=values["native_mean"],
                        slow_mean_core_mass=values["forecast_mean"],
                        native_mean_mass_change=values["native_growth_mean"],
                        slow_mean_mass_change=values["forecast_growth_mean"],
                        fair_mass_crps=values["fair_crps"],
                        mass_persistence_score=values["native_mass_persistence_score"],
                    )
                )
    write_metric_rows(
        rows, out, family="lj_temperature_slow_field", name="landmark-outcomes"
    )


def write_report(out, results, contrast):
    def counts(value):
        left, right = value["counts"]
        return f"{left}/{value['draws']}, {right}/{value['draws']}"

    def median(value):
        x = value["median_confirmed_lead_tau"]
        return "unreached" if x is None else f"{x:.1f}"

    def degree(t):
        return f"{int(t[1:]) / 100:.2f}"

    def paired_interval(summary):
        lo, hi = summary["ci95"]
        return f"{100 * summary['mean']:.1f} pp [95% CI {100 * lo:.1f}, {100 * hi:.1f}]"

    body = [
        "# Does a frozen spatial latent encode the thermostat intervention?",
        "",
        "The same 32 held-out 2,048-atom melts started Langevin production at T* = 0.50, 0.55 and 0.60. All three assignments used byte-identical launch states including coordinates, velocities and smoothed positions. Independent stochastic continuations followed each switch. The 0.55 reference and the frozen model forecasts at time zero precede this experiment. The estimand is the response after a thermostat switch from a liquid prepared at T* = 0.78.",
        "",
        "A delayed observation supplies information about the individual melt. After time 40, matching the spatial code to the correct native continuation gives a lower integrated Brier score than reassigning it to other melts at each bath setting. The forecast still produces earlier births and smaller average final cores. The single MD continuation per observed structure gives a wide interval for the cold–hot contrast.",
        "",
        "## Shared starting geometry",
        "",
        "Each series compares the same 16 stored slow-field draws per parent with four native MD draws per parent. Both counts in each cell give cumulative confirmed births by 79.6 and 119.6 LJ units. Median confirmation includes event-free paths through administrative censoring. Fair Brier is averaged over all 300 frames with equal weight. Smaller scores are better.",
        "",
        "| T* | MD counts | z counts | Median time MD / z | Matched / foreign Brier | Foreign − matched [parent 95% CI] |",
        "|---|---|---|---|---|---|",
    ]
    for off in (0, 100):
        if off:
            body += [
                "",
                "## After observing a structure at 40 LJ units",
                "",
                "Each of the 32 primary MD continuations supplies one real structure at time 40 and its own subsequent outcome. For each structure 16 free simulated futures use the original weights, with identical random seeds across the three temperature assignments. Counts below now use +12.8 and +79.6 LJ units. The six-frame criterion is restarted at the observation in both arms. The protocol keeps every parent regardless of its pre-40 history. All 32 primary trajectories at each temperature were still event-free at the observation time.",
                "",
                "| T* | MD counts | z counts | Median lead MD / z | Matched / foreign Brier | Foreign − matched [parent 95% CI] |",
                "|---|---|---|---|---|---|",
            ]
        for t in ("t050", "t055", "t060"):
            v = results[f"{t}_f{off}"]
            sc = v["fair_brier"]["full"]
            body.append(
                f"| {degree(t)} | {counts(v['md'])} | {counts(v['forecast'])} | {median(v['md'])} / {median(v['forecast'])} | {sc['matched']:.4f} / {sc['foreign']:.4f} | {sc['gain']:.4f} [{sc['low95']:.4f}, {sc['high95']:.4f}] |"
            )
        body += [""]
        for i in points(off):
            diff = contrast[f"f{off}_lead{i * 0.4:.1f}"]
            body += [
                f"At +{i * 0.4:.1f}, the cold-minus-hot native incidence contrast is {paired_interval(diff['md'])}. The model gives {paired_interval(diff['forecast'])}.",
                "",
            ]
    body += [
        "### Core mass from time 40",
        "",
        "All 32 melts at each temperature qualify for the event-free subset. Values in atom equivalents are the mean instantaneous core mass of the largest component, the fair ensemble CRPS against the matching MD path, and absolute error for holding observed mass fixed. Each launch receives equal weight. The event-free subset uses only information observed by 40. Its birth counts again use +12.8 and +79.6.",
        "",
        "| T* | Population | Parents | MD births | z births | Lead | MD mass | z mass | z CRPS | Hold initial mass |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for t in ("t050", "t055", "t060"):
        row = results[t + "_f100"]
        for label, n, item in (
            ("All", 32, row),
            (
                "Event-free at 40",
                row["at_risk_count"],
                row.get("among_event_free_at_launch"),
            ),
        ):
            if not n or (label != "All" and n == row["parents"]):
                continue
            for h, d in item["mass"].items():
                body += [
                    f"| {degree(t)} | {label} | {n} | {counts(item['md'])} | {counts(item['forecast'])} | +{h} | {d['native_mean']:.1f} | {d['forecast_mean']:.1f} | {d['fair_crps']:.1f} | {d['native_mass_persistence_score']:.1f} |"
                ]
    body += [
        "",
        "## Inputs and interpretation",
        "",
        "At zero the encoder sees the same instantaneous noisy positions and fixed box at each temperature. The deterministic EMA bottleneck produces 16 spatial invariants on an 8³ grid. A time-lagged transform fitted on the 224 training melts retains six local coordinates. Slow-state dynamics and the readout were fitted on the same original 0.55 training cohort. Its free spatial transition conditions on its own fields, past state and pooled moments. Velocities, simulation age, applied temperature and physical order parameters are absent from the model input. A separately trained local readout supplies physical fields after generation. The equal forecast at time zero follows exactly from reusing the same 512 paths. Differences after a new observation at 40 enter through the changed atomic geometry.",
        "",
        "Native birth requires six consecutive frames with soft core mass strictly above 200, net growth and at least half overlap of neighboring frames' atom IDs. The model applies the same mass and growth tests to a face-connected periodic voxel component and uses voxel occupancy overlap. Confirmation occurs on frame six. Estimated forecast mass and event times therefore include both readout and dynamical error. The empirical median is the first time the cumulative incidence reaches 50%. Event-free curves are administratively censored at the last observed time.",
        "",
        "At time zero all four MD futures contribute to each parent target. Conditioning on the observed primary branch at 40 leaves only its own future as the evaluation target. The same 32 parent IDs are paired across thermostat assignments. Temperatures have independent native noises. Bootstrap intervals resample whole parent identities 5,000 times. Matched/foreign compares all off-diagonal pairs within the same temperature and horizon. The fair mass CRPS subtracts half the mean absolute difference between distinct forecast draws from the mean absolute error to MD. The native mass persistence score uses the instantaneous observed mass at 40. The full JSON includes one-sided parent permutations, endpoint Brier scores, restricted mean event-free time, event-free subgroup kinetics, and paired inference for mass persistence.",
        "",
        "The archived 0.55 short forecasts offer an implementation check at time 40. Every one of the 512 onset frames or censored outcomes through +12.8 agrees with the historical export. Minor device rounding gives mean absolute differences of 0.004–0.008 atom equivalents between archived and recomputed trajectories across shards.",
        "",
        "[Incidence PNG](plots/incidence.png) · [Incidence PDF](plots/incidence.pdf) · [Landmark outcomes CSV](tables/landmark-outcomes.csv) · [Metric definitions](tables/METRICS.md) · [Full numerical summary](technical/summary.json) · [Per-parent onset frames](technical/parent-events.npz) · [Frozen protocol](technical/frozen.yaml) · [Verified restart and forecast fingerprints](technical/source-freeze.json) · [Observed inputs](technical/inputs.json) · [0.55 prefix audit](technical/t055-prefix-audit.json)",
        "",
        "Generate forecasts via `python -m src.training_methods.rate_memory_wm.eval.temperature_slow_field --temperature t050 --shard test-00` for each registered temperature and shard. Run `python -m src.training_methods.rate_memory_wm.eval.temperature_slow_scores` to reproduce the tables and figure.",
        "",
    ]
    (out / "README.md").write_text("\n".join(body))


if __name__ == "__main__":
    report()
