"""Matched test-ensemble scores, frozen scalar readout, and train-scaled spatial slices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.paths import resolve_path
from src.training_methods.core import build_method
from ..losses.swarm_energy import trajectory_swarm_energy_loss
from .melt_figures import write_figure


def pooled(z):
    return torch.cat((z.mean(dim=-2), z.amax(dim=-2)), dim=-1)


def ridge_train(x, y):
    center = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-6)
    a = (x - center) / scale
    b = y.mean()
    w = torch.linalg.solve(
        a.T @ a + torch.eye(a.shape[1], device=x.device), a.T @ (y - b)
    )
    return center, scale, w, b


def mass_readout(z, ridge):
    center, scale, w, b = ridge
    return ((pooled(z) - center) / scale) @ w + b


def tensor(x, device):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


def launch_state(model, f, row, device):
    obs = {
        k: tensor(f[k][row : row + 1], device)
        for k in (
            "obs_hist",
            "obs_bar_hist",
            "box_length",
            "cage_var_hist",
            "jvp_compliance",
        )
    }
    history = []
    for frame in range(obs["obs_hist"].shape[1]):
        coords, aux, box = model._select_frame_inputs(obs, frame)
        enc = model.encode(coords, atom_aux=aux, box_length=box, deterministic=True)
        history.append(enc.mu_s)
    return enc, history[:-1]


def target_states(model, xyz, box, device):
    # Same future-frame convention, EMA weights, packing, and chunk size as the fitted latent loss.
    x = tensor(xyz, device)[None]
    z = model.encode_ema_targets(x, box_length=tensor([box], device))[0]
    return z[..., : model.num_nodes * model.d_s].reshape(
        *z.shape[:2], model.num_nodes, model.d_s
    )


@torch.no_grad()
def evaluate(study, beta):
    root = resolve_path(study["output"])
    tag = f"beta-{beta:g}"
    cfg = load_config(root / "technical" / f"{tag}.json")
    out = Path(cfg["output_dir"])
    spec = study["evaluation"]
    device = torch.device("cuda")
    model = build_method(cfg).to(device).eval()
    ckpt = torch.load(
        out / "technical" / "last.pt", map_location=device, weights_only=False
    )
    if ckpt["epoch"] + 1 != cfg["epochs"]:
        raise ValueError("Incomplete training budget")
    model.load_state_dict(ckpt["model"])
    with h5py.File(cfg["data"]["swarm_path"]) as f:
        ids, roles = f["source_id"][:], f["split"][:]
        train, test = np.flatnonzero(roles == 0), np.flatnonzero(roles != 0)
        for rows, expected in (
            (train, spec["source_ids_train"]),
            (test, spec["source_ids_test"]),
        ):
            np.testing.assert_array_equal(np.unique(ids[rows]), expected)
        anchor = spec["anchor"]
        if anchor not in test:
            raise ValueError("Requested demonstration anchor is outside test")
        history = f["fields_curr"][train].astype(np.float64)
        mean = tensor(history.mean((0, 1)), device)
        std = tensor(history.std((0, 1)).clip(1e-5), device)
        physical_limits = np.quantile(history[:, :, 0], [0.01, 0.99])
        training_z, features, masses = [], [], []
        for row in train:
            launch, _ = launch_state(model, f, row, device)
            training_z.append(launch.mu_s[0])
            z = target_states(
                model, f["obs_swarm_fut"][row, :2], f["box_length"][row], device
            )
            features.append(pooled(z).flatten(0, 1))
            masses.append(tensor(f["n_core_pre_fut"][row, :2, :, 0], device).flatten())
        ridge = ridge_train(torch.cat(features), torch.cat(masses))
        tr_z = torch.stack(training_z)
        channel = int(tr_z.var(1).mean(0).argmax())
        clim = (
            torch.quantile(tr_z[..., channel].flatten(), tensor([0.01, 0.99], device))
            .cpu()
            .numpy()
        )
        if clim[1] <= clim[0]:
            raise ValueError("Train latent slice has zero dynamic range")
        rows = []
        for row in test:
            torch.manual_seed(spec["seed"] + int(row))
            launch, past = launch_state(model, f, row, device)
            model_fields, model_z = [], []
            for _ in range(spec["branches"] // 4):
                _, fields, z = model.rollout(
                    launch.mu_s, launch.mu_eq, past_zs=past, steps=12, swarm_size=4
                )
                model_fields.append(fields[0])
                model_z.append(z[0])
            fields, z = torch.cat(model_fields), torch.cat(model_z)
            md_fields = (tensor(f["fields_swarm_fut"][row], device) - mean) / std
            score, _ = trajectory_swarm_energy_loss(
                fields[None],
                md_fields[None],
                alpha=model.energy_alpha,
                joint_weight=model.joint_weight,
                marginal_weight=model.marginal_weight,
            )
            pred_mass = mass_readout(z, ridge).cpu().numpy()
            md_mass = f["n_core_pre_fut"][row, :, :, 0]
            pq = np.quantile(pred_mass, [0.1, 0.5, 0.9], axis=0)
            mq = np.quantile(md_mass, [0.1, 0.5, 0.9], axis=0)
            rows.append(
                dict(
                    anchor=int(row),
                    source=int(ids[row]),
                    field_es=float(score),
                    rate_bits=float(launch.rate_bits_per_node),
                    median_mass_mae=float(np.mean(np.abs(pq[1] - mq[1]))),
                    md_width=float(np.mean(mq[2] - mq[0])),
                    wm_width=float(np.mean(pq[2] - pq[0])),
                    md_coverage=float(((md_mass >= pq[0]) & (md_mass <= pq[2])).mean()),
                )
            )
            if row == anchor:
                k = np.array(spec["macros"]) - 1
                md_z = target_states(
                    model, f["obs_swarm_fut"][row], f["box_length"][row], device
                )

                def plane(x):
                    return x.reshape(
                        -1, model.grid_size, model.grid_size, model.grid_size
                    )[:, :, :, spec["iz"]].transpose(1, 2)

                md_maps = plane(md_z[spec["md_branch"], k, :, channel])
                wm_maps = plane(z[spec["model_branch"], k, :, channel])
                density = plane(
                    (fields[:, -1, :, 0].quantile(0.5, dim=0) * std[0] + mean[0])[None]
                )[0]
                np.savez_compressed(
                    out / "technical" / "forecast.npz",
                    md_maps=md_maps.cpu(),
                    wm_maps=wm_maps.cpu(),
                    md_mass=md_mass,
                    wm_mass=pred_mass,
                    initial=float(f["n_core_pre_curr"][row, 0]),
                    md_readout=mass_readout(md_z, ridge).cpu(),
                    density=density.cpu(),
                    density_limits=physical_limits,
                    channel=channel,
                    clim=clim,
                    train_rows=train,
                    test_rows=test,
                )
        aggregate = {
            key: float(np.mean([r[key] for r in rows]))
            for key in rows[0]
            if key not in ("anchor", "source")
        }
        aggregate.update(
            beta=beta, n_test=len(test), n_sources=len(np.unique(ids[test]))
        )
        if not all(np.isfinite(list(aggregate.values()))):
            raise FloatingPointError(aggregate)
        write_metric_rows(
            rows,
            out / "analyses" / "forecast",
            family="lj_melt_forecast",
            name="heldout",
        )
        save_json(out / "technical" / "forecast.json", aggregate)
    if len(study["beta"]) == 1 or beta == study["beta"][1]:
        forecast_figure(out, root, spec)
    import wandb

    project = next(item for item in cfg["tracking"] if item["kind"] == "wandb")
    run = wandb.Api().run(f"{project['entity']}/{project['project']}/{cfg['run_id']}")
    run.summary.update(
        {f"melt_test/{k}": v for k, v in aggregate.items() if k != "beta"}
    )
    run.summary.update()
    print(json.dumps(aggregate), flush=True)


def forecast_figure(out, root, spec):
    with np.load(out / "technical" / "forecast.npz") as a:
        fig = plt.figure(figsize=(13, 5.8), layout="constrained")
        gs = fig.add_gridspec(2, 5, width_ratios=(1, 1, 1, 0.08, 2.9))
        for r, key in enumerate(("md_maps", "wm_maps")):
            for j, macro in enumerate(spec["macros"]):
                ax = fig.add_subplot(gs[r, j])
                im = ax.imshow(
                    a[key][j],
                    origin="lower",
                    cmap="RdBu_r",
                    vmin=a["clim"][0],
                    vmax=a["clim"][1],
                    interpolation="nearest",
                )
                if r == 0:
                    ax.set_title(f"{macro * 0.4:.1f} τ")
                if j == 0:
                    ax.set_ylabel(("MD", "Прогноз")[r])
                ax.set(xticks=[], yticks=[])
        fig.colorbar(
            im,
            cax=fig.add_subplot(gs[:, 3]),
            label=f"Латентная координата {a['channel']}",
        )
        ax = fig.add_subplot(gs[:, 4])
        t = np.arange(13) * 0.4
        for key, name, color in (
            ("md_mass", "MD", "#176577"),
            ("wm_mass", "Прогноз", "#bd6437"),
        ):
            q = np.quantile(a[key], [0.1, 0.5, 0.9], axis=0)
            q = np.column_stack((np.full(3, a["initial"]), q))
            ax.fill_between(t, q[0], q[2], color=color, alpha=0.2)
            ax.plot(t, q[1], color=color, lw=2, label=name)
        ax.set(xlabel=r"Время от старта, $\tau_{LJ}$", ylabel=r"Масса ядра $n_{core}$")
        ax.legend(frameon=False)
        fig.suptitle(
            f"Отложенный старт {spec['anchor']} · ансамбль MD и прогноз из общего старта",
            weight="bold",
            fontsize=17,
        )
        fig.supxlabel(
            "Слева — по одной независимой ветви, слой z = 4. Справа — медиана и 10–90% по 32 ветвям; масса прогноза считана из z.",
            fontsize=10,
        )
        write_figure(fig, root / "plots" / "forecast")


def compare(study):
    root = resolve_path(study["output"])
    entries = []
    for beta in study["beta"]:
        out = root / f"beta-{beta:g}"
        row = json.loads((out / "technical" / "forecast.json").read_text())
        with np.load(out / "technical" / "forecast.npz") as a:
            entries.append(
                (
                    row,
                    a["density"].copy(),
                    a["density_limits"].copy(),
                    a["test_rows"].copy(),
                )
            )
    for _, _, lim, idx in entries:
        np.testing.assert_array_equal(idx, entries[0][3])
        np.testing.assert_array_equal(lim, entries[0][2])
    entries.sort(key=lambda x: x[0]["rate_bits"])
    fig = plt.figure(figsize=(10, 7.3), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=(1.25, 1), width_ratios=(1, 1, 1, 0.075))
    ax = fig.add_subplot(gs[0, :3])
    rr, ee = zip(*[(x["rate_bits"], x["field_es"]) for x, *_ in entries])
    ax.plot(rr, ee, color="#7c9096", lw=1)
    for j, (row, density, lim, _) in enumerate(entries):
        label = f"β = {row['beta']:g}"
        ax.scatter(row["rate_bits"], row["field_es"], s=60, color="#175d73")
        ax.annotate(
            label,
            (row["rate_bits"], row["field_es"]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
        )
        sub = fig.add_subplot(gs[1, j])
        im = sub.imshow(
            density,
            origin="lower",
            cmap="viridis",
            vmin=lim[0],
            vmax=lim[1],
            interpolation="nearest",
        )
        sub.set(
            xticks=[], yticks=[], title=f"{label}    ·    {row['rate_bits']:.2f} бит"
        )
    ax.margins(x=0.22, y=0.25)
    ax.set(
        xlabel="Измеренный KL к prior, бит на узел",
        ylabel="Energy score по полям (меньше лучше)",
    )
    fig.colorbar(im, cax=fig.add_subplot(gs[1, 3]), label=r"Плотность $\rho^*$")
    fig.suptitle("Сколько стоит сжатие в ошибке прогноза", fontsize=18, weight="bold")
    fig.supxlabel(
        "Внизу — медианный прогноз плотности при 4,8 τ. Один старт, один слой, общая шкала по train.",
        fontsize=10,
    )
    write_figure(fig, root / "plots" / "rates")
    write_metric_rows(
        [e[0] for e in entries], root, family="lj_melt_forecast", name="rates"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("evaluate", "compare"))
    p.add_argument("--config", required=True)
    p.add_argument("--beta", type=float)
    args = p.parse_args()
    study = load_config(args.config, resolve_tokens=True)
    if args.stage == "evaluate":
        evaluate(study, args.beta)
    else:
        compare(study)
