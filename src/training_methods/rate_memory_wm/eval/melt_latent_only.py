"""Readout, autonomous first-passage frequency, and comparison to native LJ histories."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.config import save_json
from ..melt_latent_only import true_mass
from .melt_figures import write_figure


def confirmed_at(mass):
    w = np.lib.stride_tricks.sliding_window_view(mass, 6, axis=-1)
    positive = (w.min(-1) >= 200) & (w[..., -1] > w[..., 0])
    return np.where(positive.any(-1), positive.argmax(-1) + 5, -1)


def cumulative(mass):
    first = confirmed_at(mass)
    return (first[..., None] >= 0) & (first[..., None] <= np.arange(mass.shape[-1]))


def scatter(ax, x, y):
    ax.hexbin(x.ravel(), y.ravel(), bins="log", cmap="viridis", gridsize=34, mincnt=1)
    largest = max(x.max(), y.max())
    ax.plot([0, largest], [0, largest], "--", color="#7f7f7f", lw=1)
    ax.axvline(200, color="#a76029", lw=0.8)
    ax.axhline(200, color="#a76029", lw=0.8)
    ax.set(
        xlabel="Масса ядра в МД",
        ylabel="Масса, считанная из $z$",
        title="Содержит ли $z$ информацию о массе?",
    )


def figure(root, t, ref, enc, generated, pc, fake_pc, curves):
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.4), layout="constrained")
    md_color = "#252c3a"
    projected_color = "#147a75"
    pred_color = "#bb522c"

    def trajectory(ax, trials, label):
        low, mid, hi = np.quantile(trials, [0.1, 0.5, 0.9], axis=0)
        ax.fill_between(
            t, low, hi, color=pred_color, alpha=0.17, label="Автономно, 10–90%"
        )
        ax.plot(t, mid, color=pred_color, lw=1.8, label=label)

    parent = 0
    ax = axes[0, 0]
    trajectory(ax, fake_pc[parent], "Автономно, медиана")
    ax.plot(t, pc[parent], color=projected_color, lw=1.2, label="Боттлнек на кадрах МД")
    ax.set(
        xlabel="Время, $\\tau_{LJ}$",
        ylabel="Первая компонента $z$, обучающая шкала",
        title="Проекция боттлнека · первый тестовый старт",
    )
    ax.legend(frameon=False, fontsize=8)
    ax = axes[0, 1]
    trajectory(ax, generated[parent], "Автономно, медиана")
    ax.plot(t, ref[parent], color=md_color, lw=1.5, label="МД")
    ax.plot(
        t, enc[parent], color=projected_color, lw=1.1, label="Считывание на кадрах МД"
    )
    ax.axhline(200, ls="--", lw=1, color="#777")
    ax.set(
        xlabel="Время, $\\tau_{LJ}$",
        ylabel="Масса ядра, экв. атомов",
        title="Динамика массы · тот же старт",
    )
    ax.legend(frameon=False, fontsize=8)
    scatter(axes[1, 0], ref, enc)
    ax = axes[1, 1]
    for y, label, color in zip(
        curves,
        ["МД", "Считывание на кадрах МД", "Автономная симуляция", "Частота в обучении"],
        [md_color, projected_color, pred_color, "#8190a1"],
    ):
        ax.plot(
            t,
            y,
            color=color,
            lw=1.8,
            drawstyle="steps-post",
            ls="--" if label == "Частота в обучении" else "-",
            label=label,
        )
    ax.set(
        xlabel="Время, $\\tau_{LJ}$",
        ylabel="Доля с подтверждённым превышением",
        ylim=(-0.015, 1.03),
        title="Событие по массе · 16 независимых стартов",
    )
    ax.legend(frameon=False, fontsize=8)
    for ax in axes.ravel():
        ax.spines[["right", "top"]].set_visible(False)
    write_figure(fig, root / "plots/autonomous-bottleneck")


def report(cfg, tech):
    import wandb

    root = tech.parent
    rows = []
    parents = []
    train = np.concatenate([true_mass(cfg, s, 300) for s in cfg["train_shards"]])
    for role, shards in (
        ("confirmation", cfg["confirm_shards"]),
        ("historical", ["historical"]),
    ):
        data = []
        for shard in shards:
            with np.load(tech / "forecasts" / f"{shard}.npz") as f:
                data.append({k: f[k] for k in f.files})
        t = data[0]["time"]
        for d in data:
            np.testing.assert_array_equal(d["time"], t)
        ref, enc, pred, pc, pc_pred = [
            np.concatenate([d[k] for d in data])
            for k in ["measured", "encoded", "forecast", "pc1", "forecast_pc1"]
        ]
        actual, diagnostic, prob, baseline = (
            cumulative(ref),
            cumulative(enc),
            cumulative(pred).mean(1),
            cumulative(train[:, : len(t)]).mean(0),
        )
        fu, eu = actual[:, -1], diagnostic[:, -1]
        false_pos = (~fu) & eu
        false_neg = fu & (~eu)
        # The frozen inclusive threshold agrees with the native strict threshold whenever no samples equal 200.
        exact = sum(
            np.count_nonzero(a == 200) for a in [ref, enc, pred, train[:, : len(t)]]
        )
        pred_abs_error = np.abs(np.median(pred, axis=1) - ref)
        rows.append(
            dict(
                cohort=role,
                parents=len(ref),
                members=pred.shape[1],
                last_tau=float(t[-1]),
                md_events=int(fu.sum()),
                encoded_events=int(eu.sum()),
                autonomous_events=int((confirmed_at(pred) >= 0).sum()),
                autonomous_paths=int(np.prod(pred.shape[:2])),
                autonomous_probability=float(np.mean(prob[:, -1])),
                readout_false_pos=int(false_pos.sum()),
                readout_false_neg=int(false_neg.sum()),
                readout_event_fpr=float(false_pos.sum() / (~fu).sum())
                if (~fu).any()
                else None,
                readout_mae=float(np.abs(ref - enc).mean()),
                readout_pearson=float(np.corrcoef(ref.ravel(), enc.ravel())[0, 1]),
                readout_frame_false_pos=int(((enc >= 200) & (ref < 200)).sum()),
                md_frames_below=int((ref < 200).sum()),
                brier_final=float(((fu - prob[:, -1]) ** 2).mean()),
                train_frequency=float(baseline[-1]),
                train_brier_final=float(((fu - baseline[-1]) ** 2).mean()),
                brier_all_times=float(((actual - prob) ** 2).mean()),
                train_brier_all_times=float(((actual - baseline[None]) ** 2).mean()),
                median_mass_mae=float(pred_abs_error.mean()),
                exact_threshold_values=int(exact),
            )
        )
        all_names = [
            f"{s}/{i}" for s, d in zip(shards, data) for i in range(len(d["measured"]))
        ]
        for i, p in enumerate(all_names):
            parents.append(
                dict(
                    cohort=role,
                    parent=p,
                    md_event=int(fu[i]),
                    encoded_event=int(eu[i]),
                    forecast_probability=float(prob[i, -1]),
                    readout_mae=float(np.abs(ref[i] - enc[i]).mean()),
                    median_mass_mae=float(pred_abs_error[i].mean()),
                )
            )
        if role == "confirmation":
            figure(
                root,
                t,
                ref,
                enc,
                pred,
                pc,
                pc_pred,
                [actual.mean(0), diagnostic.mean(0), prob.mean(0), baseline],
            )
    write_metric_rows(rows, root, family="lj_latent_only", name="cohorts")
    write_metric_rows(parents, root, family="lj_latent_only", name="parents")
    record = {
        f"{r['cohort']}/{k}": r[k]
        for r in rows
        for k in (
            "autonomous_probability",
            "readout_mae",
            "readout_pearson",
            "brier_final",
            "brier_all_times",
        )
    }
    run = wandb.Api().run("teshbek/PointCloudMaterials/" + cfg["run_id"])
    run.summary.update(record)
    run.summary.update()
    save_json(tech / "evaluation.json", rows)
    print(rows, flush=True)
