"""Prospective ensemble scoring and atom-identity geometry for learned total forces."""

import itertools
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from ..melt_transition import sha
from .melt_component_fields import first_passage
from .melt_figures import write_figure


def pair_shape(coords, box):
    """Second-moment tensor of minimum-image pair displacements, divided by two."""
    total = np.zeros((3, 3))
    for left in np.array_split(coords, max(1, (len(coords) + 255) // 256)):
        disp = left[:, None] - coords
        disp -= box * np.round(disp / box)
        vectors = disp.reshape(-1, 3)
        total += vectors.T @ vectors
    tensor = total / (2 * len(coords) ** 2)
    ev = np.linalg.eigvalsh(tensor)
    return np.sqrt(ev.sum()), 1.5 * np.sum(ev**2) / ev.sum() ** 2 - 0.5


def read_history(path, restart, source_id, role, draw, n_macros):
    rec = load_config(path.parent / "complete.json")
    if sha(path) != rec["history_sha256"]:
        raise ValueError(f"Corrupt history {path}")
    with h5py.File(path) as h, np.load(restart) as initial:
        n = int(h.attrs["saved_frames"])
        if n != n_macros + 1:
            raise ValueError(f"Incomplete trajectory {path}: {n} frames")
        t = h["step"][:n] * h.attrs["dt_md"]
        np.testing.assert_allclose(t, np.arange(n) * 0.4)
        np.testing.assert_array_equal(h["atom_id"][:], initial["atom_id"])
        for key in ["positions", "smoothed_positions"]:
            np.testing.assert_array_equal(h[key][0], initial[key].astype("f2"))
        mass = h["n_core_pre"][:n]
        mask = h["largest_member"][:n]
        den = np.minimum(mask[1:].sum(-1), mask[:-1].sum(-1))
        inter = (mask[1:] & mask[:-1]).sum(-1)
        overlap = np.divide(
            inter, den, out=np.zeros_like(den, dtype=float), where=den > 0
        )
        first = first_passage(mass[..., 0], overlap)
        events = []
        for i, s in enumerate(first):
            row = dict(
                parent=f"{source_id}/{i}",
                method=role,
                draw=draw,
                event=int(s >= 0),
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
            if s >= 0:
                ids = mask[s, i]
                pos = h["smoothed_positions"][s, i][ids].astype("f8")
                radius, anisotropy = pair_shape(pos, float(h["box_length"][()]))
                row.update(
                    onset_tau=t[s],
                    confirmed_tau=t[s + 5],
                    core=mass[s, i, 0],
                    precursor=mass[s, i, 1],
                    members=int(ids.sum()),
                    pair_radius=radius,
                    pair_anisotropy=anisotropy,
                    adjacent_ID_overlap=overlap[s : s + 5, i].mean(),
                    mean_q6=h["q6_bar"][s, i][ids].mean(),
                    mean_q4=h["q4_bar"][s, i][ids].mean(),
                )
            events.append(row)
    cumulative = (first[:, None] >= 0) & (first[:, None] + 5 <= np.arange(n))
    return dict(
        core=mass[..., 0].T, event=cumulative, rows=events, sha256=rec["history_sha256"]
    )


def sample_dist(a):
    return np.mean(
        [
            np.abs(a[:, i] - a[:, j])
            for i, j in itertools.combinations(range(a.shape[1]), 2)
        ],
        0,
    )


def scores(model, native):
    """Distributional score against independent native draws, plus native sampling risk."""
    model = model.astype("f8")
    native = native.astype("f8")
    cross = np.abs(model[:, :, None] - native[:, None]).mean((1, 2))
    return cross - 0.5 * sample_dist(model), 0.5 * sample_dist(native)


def bootstrap(values, indices):
    draw = values[indices].mean(1)
    return [float(values.mean()), *np.quantile(draw, [0.025, 0.975]).tolist()]


def report(cfg):
    root = resolve_path(cfg["evaluation_output"])
    sim = resolve_path(cfg["simulation_output"])
    native = resolve_path(cfg["reference_root"])
    nc = cfg["reference_draws"]
    shards = cfg["test_shards"]
    roles = ("MD", "learned")
    arrays = {r: {k: [] for k in ["core", "event"]} for r in roles}
    paths = []
    hashes = {}
    for s in shards:
        template = native / s
        restart = template / "launch_state.npz"
        replay = load_config(template / "launch-replay.json")
        start_sha = sha(restart)
        if start_sha != replay["sha256"] or not replay["final_state_bitwise"]:
            raise ValueError(f"Unverified native launch {s}")
        for role in roles:
            ds = nc if role == "MD" else cfg["draws_per_parent"]
            values = []
            for k in range(ds):
                if role == "learned":
                    folder = sim / s / f"draw-{k:02d}"
                    origin = load_config(folder / "recipe.json")
                    if origin["restart_sha256"] != start_sha:
                        raise ValueError(f"Wrong learned restart {s}/{k}")
                elif k == 0:
                    folder = template
                else:
                    folder = native / "replicates" / s / f"draw-{k:02d}"
                    origin = load_config(folder / "recipe.json")
                    if origin["source_restart_sha256"] != start_sha:
                        raise ValueError(f"Wrong native replicate restart {s}/{k}")
                v = read_history(
                    folder / "history.h5", restart, s, role, k, cfg["n_macros"]
                )
                values.append(v)
                paths.extend(v["rows"])
                hashes[str(folder / "history.h5")] = v["sha256"]
            for field in ("core", "event"):
                arrays[role][field].append(np.stack([x[field] for x in values], 1))
        print("Scored checked histories", s, flush=True)
    for r in roles:
        arrays[r] = {k: np.concatenate(v) for k, v in arrays[r].items()}
    parents, n_draws, tmax = arrays["MD"]["core"].shape
    indices = np.random.default_rng(cfg["confidence_seed"]).integers(
        0, parents, (cfg["bootstrap_samples"], parents)
    )
    times = 0.4 * np.arange(tmax)
    score_rows = []
    for name, key in [("Brier", "event"), ("CRPS", "core")]:
        score, ref = scores(arrays["learned"][key], arrays["MD"][key])
        for period, v, baseline in [
            ("full", score.mean(1), ref.mean(1)),
            ("terminal", score[:, -1], ref[:, -1]),
        ]:
            diff, lo, hi = bootstrap(v - baseline, indices)
            score_rows.append(
                dict(
                    score=name,
                    period=period,
                    learned=v.mean(),
                    native_noise_reference=baseline.mean(),
                    difference=diff,
                    difference_low95=lo,
                    difference_high95=hi,
                )
            )
    summary = []
    for r in roles:
        rows = [v for v in paths if v["method"] == r and v["event"]]
        freq, lo, hi = bootstrap(arrays[r]["event"][:, :, -1].mean(1), indices)
        vals = dict(
            method=r,
            parents=parents,
            branches=arrays[r]["core"].shape[1],
            n_paths=sum(v["method"] == r for v in paths),
            events=len(rows),
            fraction=freq,
            fraction_low95=lo,
            fraction_high95=hi,
        )
        vals.update(
            {
                f"median_{k}": float(np.median([x[k] for x in rows])) if rows else None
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
        summary.append(vals)
    rates = bootstrap(
        arrays["learned"]["event"][:, :, -1].mean(1)
        - arrays["MD"]["event"][:, :, -1].mean(1),
        indices,
    )
    audits = [
        np.load(root / "technical/force-audit" / f"{s}.npz")["stats"] for s in shards
    ]
    stats = np.concatenate(audits, axis=1)
    mse, msq = stats[..., 0].mean(), stats[..., 1].mean()
    forces = dict(
        force_rmse=float(np.sqrt(mse)),
        native_force_rms=float(np.sqrt(msq)),
        relative_rmse=float(np.sqrt(mse / msq)),
        max_component_error=float(stats[..., 2].max()),
        component_mae=float(stats[..., 3].mean()),
        force_geometries=stats.shape[0] * stats.shape[1],
    )
    from .atomistic_acceptance import check

    acceptance = check(arrays, paths, score_rows, forces, "microtrajectory_root" in cfg)
    write_metric_rows(
        acceptance, root, family="lj_total_force_match", name="acceptance"
    )
    save_json(
        root / "technical/acceptance.json",
        dict(passed=all(x["passed"] for x in acceptance), criteria=acceptance),
    )
    write_metric_rows(summary, root, family="lj_total_force_match", name="events")
    write_metric_rows(score_rows, root, family="lj_total_force_match", name="scores")
    write_metric_rows(paths, root, family="lj_total_force_match", name="birth-geometry")
    write_metric_rows([forces], root, family="lj_total_force_match", name="forces")
    save_json(
        root / "technical/evaluation.json",
        dict(
            forces=forces,
            event_difference=rates,
            incidence=summary,
            scores=score_rows,
            source_histories_sha256=hashes,
        ),
    )
    plot(root, times, arrays, paths)
    import wandb

    run = wandb.Api().run("teshbek/PointCloudMaterials/" + cfg["run_id"])
    prefix = f"test_{len(np.load(native / shards[0] / 'launch_state.npz')['atom_id'])}"
    run.summary.update(
        {
            f"{prefix}/force_relative_rmse": forces["relative_rmse"],
            f"{prefix}/md_birth_fraction": summary[0]["fraction"],
            f"{prefix}/learned_birth_fraction": summary[1]["fraction"],
            **{
                f"{prefix}/{x['score']}_{x['period']}": x["learned"] for x in score_rows
            },
        }
    )
    run.summary.update()
    print(forces, summary, score_rows, flush=True)


def plot(root, t, arrays, rows):
    fig, axs = plt.subplots(2, 2, figsize=(11.3, 7.2), layout="constrained")
    for method, title, color in (
        ("MD", "МД", "#176a78"),
        ("learned", "Выученные силы", "#bc562a"),
    ):
        y = arrays[method]["event"].mean((0, 1))
        axs[0, 0].step(t, y, where="post", color=color, label=title, lw=2)
        paths = arrays[method]["core"][0]
        for i, line in enumerate(paths):
            axs[0, 1].plot(
                t,
                line,
                lw=0.9,
                alpha=0.65,
                color=color,
                label=title if i == 0 else None,
            )
        observed = [r for r in rows if r["method"] == method and r["event"]]
        for ax, k in [(axs[1, 0], "pair_radius"), (axs[1, 1], "mean_q6")]:
            v = np.sort([r[k] for r in observed])
            ax.step(
                v,
                np.arange(1, len(v) + 1) / max(1, len(v)),
                where="post",
                lw=1.8,
                color=color,
                label=title,
            )
    axs[0, 0].set(
        xlabel="Время, $\\tau_{LJ}$",
        ylabel="Доля с подтверждённым ядром",
        title="Рождение ядра по непрерывности атомов",
    )
    axs[0, 1].axhline(200, ls="--", color="#999", lw=0.8)
    axs[0, 1].set(
        xlabel="Время, $\\tau_{LJ}$",
        ylabel="Масса ядра",
        title="Первый тестовый расплав · независимые ветви",
    )
    axs[1, 0].set(
        xlabel="Периодический парный радиус, $\\sigma$",
        ylabel="Доля возникших ядер",
        title="Размер зародыша при первом переходе",
    )
    axs[1, 1].set(
        xlabel="Средний $\\bar q_6$ по кластеру",
        ylabel="Доля возникших ядер",
        title="Внутренний порядок при переходе",
    )
    for ax in axs.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    write_figure(fig, root / "plots/force-matched-birth")
