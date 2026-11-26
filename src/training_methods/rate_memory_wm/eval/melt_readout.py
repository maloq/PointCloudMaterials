"""Check the native RMWM core probe on the frozen melt forecast and corresponding encoded MD."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from src.training_methods.core import build_method
from ..envs.schema import build_swarm_dataloaders
from ..probes.info_probes import (
    GridAttentionPoolProbe,
    _node_invariant_features,
    fit_and_evaluate_probes,
)
from .melt_forecast import launch_state, tensor
from .melt_figures import write_figure
import matplotlib.pyplot as plt


def evaluate(study):
    root = resolve_path(study["output"])
    spec = study["evaluation"]
    out = root / f"beta-{study['beta'][1]:g}"
    cfg = load_config(out / "technical/resolved_config.json")
    dev = torch.device("cuda")
    model = build_method(cfg).to(dev).eval()
    ckpt = torch.load(out / "technical/last.pt", map_location=dev, weights_only=False)
    if ckpt["epoch"] + 1 != cfg["epochs"]:
        raise ValueError("Core readout requires the final checkpoint")
    model.load_state_dict(ckpt["model"])
    with h5py.File(cfg["data"]["swarm_path"]) as f:
        keys = (
            "obs_hist",
            "obs_bar_hist",
            "box_length",
            "cage_var_hist",
            "jvp_compliance",
            "n_core_pre_curr",
            "split",
            "source_id",
        )
        obs = {k: f[k][:] for k in keys}
        tr, te, info = build_swarm_dataloaders(dict(batch_size=1), arrays=obs)
        torch.manual_seed(42)
        metrics = fit_and_evaluate_probes(
            model, tr, te, dev, probe_epochs=200, lr=0.003, run_latent_shooting=False
        )
        state = metrics.pop("_ncp_probe_state")
        head = (
            GridAttentionPoolProbe(state["d_inv"], out_dim=2, hidden=64).to(dev).eval()
        )
        head.load_state_dict(state["state_dict"])
        mean, std = state["y_mean"].to(dev), state["y_std"].to(dev)
        dims = tuple(2 * l + 1 for l in model.l_degrees)

        def read_mass(flat):
            s = flat[..., : model.num_nodes * model.d_s].reshape(
                -1, model.num_nodes, model.d_s
            )
            eq = flat[..., model.num_nodes * model.d_s :].reshape(
                -1, model.num_nodes, model.d_v, sum(dims)
            )
            return (head(_node_invariant_features(s, eq, dims)) * std + mean)[
                :, 0
            ].reshape(flat.shape[:2])

        results = []
        with torch.no_grad():
            for row in info["test_indices"]:
                torch.manual_seed(spec["seed"] + int(row))
                launch, past = launch_state(model, f, row, dev)
                pred = []
                for _ in range(spec["branches"] // 4):
                    path, _, _ = model.rollout(
                        launch.mu_s, launch.mu_eq, past_zs=past, steps=12, swarm_size=4
                    )
                    pred.append(read_mass(path[0]))
                pred = torch.cat(pred).cpu().numpy()
                xyz = tensor(f["obs_swarm_fut"][row], dev)
                box = tensor(f["box_length"][row : row + 1], dev)
                encoded = model.encode_ema_targets(xyz[None], box_length=box)[0]
                rec = read_mass(encoded).cpu().numpy()
                actual = f["n_core_pre_fut"][row, :, :, 0]
                results.append((actual, pred, rec))
        md, wm, rec = (np.stack(v) for v in zip(*results))
        if not all(np.isfinite(v).all() for v in (wm, rec)):
            raise FloatingPointError("Nonfinite native core readout")
        ix = list(info["test_indices"]).index(spec["anchor"])
        np.savez_compressed(
            out / "technical/native-readout.npz",
            test=info["test_indices"],
            md=md,
            wm=wm,
            encoded=rec,
        )
        metrics.update(
            test_future_md_readout_mae=float(np.abs(rec - md).mean()),
            heldout_median_mass_mae=float(
                np.abs(np.median(wm, 1) - np.median(md, 1)).mean()
            ),
            anchor_end_md=np.quantile(md[ix, :, -1], [0.1, 0.5, 0.9]).tolist(),
            anchor_end_wm=np.quantile(wm[ix, :, -1], [0.1, 0.5, 0.9]).tolist(),
            anchor_end_encoded_md=np.quantile(rec[ix, :, -1], [0.1, 0.5, 0.9]).tolist(),
        )
        save_json(out / "technical/native-readout.json", metrics)
    render(study)
    print(metrics, flush=True)


def render(study):
    root = resolve_path(study["output"])
    spec = study["evaluation"]
    out = root / f"beta-{study['beta'][1]:g}"
    with np.load(out / "technical/native-readout.npz") as native:
        ix = list(native["test"]).index(spec["anchor"])
        md, wm, rec = [native[key] for key in ("md", "wm", "encoded")]
    with np.load(out / "technical/forecast.npz") as a:
        fig = plt.figure(figsize=(14.2, 6.1), layout="constrained")
        gs = fig.add_gridspec(2, 6, width_ratios=(1, 1, 1, 0.08, 0.12, 2.9))
        for r, key in enumerate(("md_maps", "wm_maps")):
            for j, macro in enumerate(spec["macros"]):
                ax = fig.add_subplot(gs[r, j])
                im = ax.imshow(
                    a[key][j],
                    cmap="RdBu_r",
                    vmin=a["clim"][0],
                    vmax=a["clim"][1],
                    origin="lower",
                    interpolation="nearest",
                )
                ax.set(xticks=[], yticks=[])
                if not r:
                    ax.set_title(f"{macro * 0.4:.1f} τ")
                if not j:
                    ax.set_ylabel(("MD", "Прогноз")[r])
        fig.colorbar(
            im, cax=fig.add_subplot(gs[:, 3]), label=f"Координата z · {a['channel']}"
        )
        right = gs[:, 5].subgridspec(2, 1, height_ratios=(2, 1))
        ax = fig.add_subplot(right[0])
        t = np.arange(13) * 0.4
        for paths, name, color in (
            (md[ix], "Масса по MD", "#175e71"),
            (wm[ix], "Прогноз через штатное считывание", "#bd6437"),
        ):
            q = np.column_stack(
                (np.full(3, a["initial"]), np.quantile(paths, [0.1, 0.5, 0.9], axis=0))
            )
            ax.fill_between(t, q[0], q[2], color=color, alpha=0.18)
            ax.plot(t, q[1], color=color, lw=2, label=name)
        ax.plot(
            t[1:],
            np.median(rec[ix], axis=0),
            color="#738797",
            ls="--",
            label="Считывание на MD, медиана",
        )
        ax.axhline(2048, color="#595959", lw=0.8, ls=":", label="Число атомов в ячейке")
        ax.legend(frameon=False, fontsize=8)
        ax.set_ylabel(r"Масса ядра $n_{core}$")
        ax.tick_params(labelbottom=False)
        ax = fig.add_subplot(right[1], sharex=ax)
        q = np.column_stack(
            (np.full(3, a["initial"]), np.quantile(md[ix], [0.1, 0.5, 0.9], axis=0))
        )
        ax.fill_between(t, q[0], q[2], color="#175e71", alpha=0.18)
        ax.plot(t, q[1], color="#175e71", lw=2)
        ax.set_title("Измеренный разброс MD, увеличенный масштаб", fontsize=9)
        ax.set(
            xlabel=r"Время после старта, $\tau_{LJ}$", ylabel=r"Масса ядра $n_{core}$"
        )
        fig.suptitle(
            f"Что предсказывает z из старта {spec['anchor']}",
            fontsize=18,
            weight="bold",
        )
        fig.supxlabel(
            "Слой z = 4, по одной независимой ветви. Справа — медианы и 10–90% по 32 ветвям. Считывание обучено на восьми тренировочных расплавах.",
            fontsize=10,
        )
        write_figure(fig, root / "plots" / "forecast-native-readout")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    (render if args.plot_only else evaluate)(
        load_config(args.config, resolve_tokens=True)
    )
