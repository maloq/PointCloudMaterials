"""Paired before/after-VIB localization of local LJ precursor weight on measured frames."""

import argparse
import hashlib
import json

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from src.experiment_runner.metric_docs import write_metric_rows
from src.training_methods.core import build_method
from ..envs.order_params import compute_steinhardt_lechner_dellago
from ..models.grid_encoder import make_periodic_grid_centers, _knn_periodic
from ..models.harmonics import cosine_cutoff
from ..probes.info_probes import _node_invariant_features
from .melt_figures import write_figure


def node_reference(model, smooth, w, box):
    enc = model.encoder
    nodes = make_periodic_grid_centers(
        model.grid_size, box, smooth.device, smooth.dtype
    )[None]
    idx, _, dist = _knn_periodic(nodes, smooth, box, enc.max_grid_atoms, enc.r_grid)
    weights = cosine_cutoff(dist, enc.r_grid)
    return ((w[:, idx[0]] * weights).sum(-1) / weights.sum(-1)).cpu().numpy()[0]


def corr(x, y):
    a = (x - x.mean(axis=-1, keepdims=True)).astype(float)
    b = (y - y.mean(axis=-1, keepdims=True)).astype(float)
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    return np.divide(
        (a * b).sum(-1), den, out=np.full(den.shape, np.nan), where=den > 0
    )


class Readout:
    def __init__(self, x, y, alpha):
        self.center = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), 1e-10)
        a = (x - self.center) / self.scale
        self.bias = y.mean()
        self.weight = np.linalg.solve(
            a.T @ a + alpha * np.eye(a.shape[1]), a.T @ (y - self.bias)
        )

    def __call__(self, x):
        return (x - self.center) / self.scale @ self.weight + self.bias


def pool(x):
    return np.concatenate((x.mean(-2), x.max(-2)), axis=-1)


def tensor(x):
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).cuda()


def layers(model, mode, smooth, raw, aux, box):
    encoder, gate = (
        (model.encoder, model.bottleneck)
        if mode == "m4"
        else (model.ema_encoder, model.ema_bottleneck)
    )
    xyz, aux = (smooth, aux) if mode == "m4" else (raw, None)
    hs, he = encoder(xyz, atom_aux=aux, box_length=box)
    # Request a posterior draw from the implemented sampler. Child normalizers stay frozen in eval.
    gate.training = True
    try:
        bn = gate(hs, he)
    finally:
        gate.training = False
    return {
        key: _node_invariant_features(s, e, gate.degree_dims)[0]
        .cpu()
        .numpy()
        .astype(np.float64)
        for key, s, e in (
            ("h", hs, he),
            ("mu", bn.mu_s, bn.mu_eq),
            ("draw", bn.z_s, bn.z_eq),
        )
    }


class LayerProbe:
    def __init__(self, x, field, mass, scalars, alpha):
        # Orient a single native scalar using average within-frame training spatial correlation.
        coeff = corr(x.transpose(0, 2, 1), field[:, None, :]).mean(0)
        self.ch = int(np.nanargmax(np.abs(coeff[:scalars])))
        self.sign = float(np.sign(coeff[self.ch]))
        # Also allow the rotation-invariant magnitude of a single orientational channel.
        self.inv = int(np.nanargmax(np.abs(coeff)))
        self.inv_sign = float(np.sign(coeff[self.inv]))
        self.limits = np.quantile(self.inv_sign * x[..., self.inv], [0.01, 0.99])
        self.field = Readout(x.reshape(-1, x.shape[-1]), field.ravel(), alpha)
        self.mass = Readout(pool(x), mass, alpha)

    def apply(self, x):
        return (
            self.sign * x[..., self.ch],
            self.inv_sign * x[..., self.inv],
            self.field(x),
            self.mass(pool(x)),
        )


@torch.no_grad()
def analyze(cfg, mode):
    root = resolve_path(cfg["study"])
    out = root / "analyses" / cfg["analysis"]
    arm = root / f"beta-{cfg['beta']:g}" / "technical"
    model = build_method(load_config(arm / "resolved_config.json")).cuda().eval()
    checkpoint = arm / "last.pt"
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert sha == next(
        x["checkpoint_sha256"]
        for x in json.loads((root / "technical/verified-fits.json").read_text())
        if x["beta"] == cfg["beta"]
    )
    model.load_state_dict(
        torch.load(checkpoint, map_location="cuda", weights_only=False)["model"]
    )
    torch.manual_seed(cfg["posterior_seed"])
    with h5py.File(resolve_path(cfg["observations"])) as f:
        train = np.flatnonzero(f["split"][:] == 0)
        np.testing.assert_array_equal(np.unique(f["source_id"][train]), np.arange(8))
        rep = {s: [] for s in ("h", "mu", "draw")}
        ref = []
        mass = f["n_core_pre_curr"][train, 1].astype(float)
        for row in train:
            box = float(f["box_length"][row])
            smooth = tensor(f["obs_bar_hist"][row, -1])[None]
            raw = tensor(f["obs_hist"][row, -1].astype(np.float16))[None]
            aux = tensor(
                np.concatenate(
                    (f["cage_var_hist"][row, -1], f["jvp_compliance"][row]), axis=-1
                )
            )[None]
            w = compute_steinhardt_lechner_dellago(smooth, box)["w_pre"]
            ref.append(node_reference(model, smooth, w, box))
            for stage, x in layers(model, mode, smooth, raw, aux, box).items():
                rep[stage].append(x)
        ref = np.stack(ref)
        probes = {
            s: LayerProbe(
                np.stack(v),
                ref,
                mass,
                model.encoder.hidden_s if s == "h" else model.d_s,
                cfg["alpha"],
            )
            for s, v in rep.items()
        }
        raw_limits = np.array([p.limits for p in probes.values()])
        field_limits = np.quantile(ref, [0.01, 0.99])
    with (
        h5py.File(resolve_path(cfg["history"])) as f,
        h5py.File(resolve_path(cfg["replay"])) as replay,
    ):
        n = int(f.attrs["saved_frames"])
        box = float(f["box_length"][()])
        times = f["step"][:n] * float(f.attrs["dt_md"])
        np.testing.assert_array_equal(f["step"][:n], 100 * np.arange(n))
        assert int(replay.attrs["verified_frames"]) == n
        if mode == "m4":
            assert replay.attrs["compliance_seed"] == 20261127
        cells = f["n_core_pre"].shape[1]
        truth = f["n_core_pre"][:n, :, 1]
        stage_names = list(probes)
        map_shape = (n, cells, model.num_nodes)
        physical = np.empty(map_shape, np.float32)
        single = np.empty((len(probes), *map_shape), np.float32)
        invariant = np.empty_like(single)
        decoded = np.empty_like(single)
        mass_hat = np.empty((len(probes), n, cells))
        with np.load(root / "technical/birth-lineage.npz") as saved:
            lineage = saved["tracked"]
            np.testing.assert_array_equal(saved["frame"], times)
        tracked = np.empty((n, model.num_nodes), np.float32)
        for i in range(n):
            for cell in range(cells):
                smooth = tensor(replay["smooth"][i, cell])[None]
                raw = tensor(f["positions"][i, cell])[None]
                aux = (
                    tensor(
                        np.concatenate(
                            (replay["cage"][i, cell], replay["compliance"][i, cell]),
                            axis=-1,
                        )
                    )[None]
                    if mode == "m4"
                    else None
                )
                weight = tensor(f["w_pre"][i, cell])[None]
                physical[i, cell] = node_reference(model, smooth, weight, box)
                if cell == cfg["cell"]:
                    tracked[i] = node_reference(
                        model, smooth, weight * tensor(lineage[i])[None], box
                    )
                for j, (stage, x) in enumerate(
                    layers(model, mode, smooth, raw, aux, box).items()
                ):
                    (
                        single[j, i, cell],
                        invariant[j, i, cell],
                        decoded[j, i, cell],
                        mass_hat[j, i, cell],
                    ) = probes[stage].apply(x)
        if not all(
            np.isfinite(x).all()
            for x in (physical, single, invariant, decoded, mass_hat)
        ):
            raise FloatingPointError(f"Nonfinite {mode} output")
        event_cell = cfg["cell"]
        atom = json.loads((root / "technical/birth.json").read_text())["reference_atom"]
        iz = (
            int(
                np.floor(
                    replay["smooth"][cfg["early_last_macro"] + 1, event_cell, atom, 2]
                    / box
                    * model.grid_size
                )
            )
            % model.grid_size
        )
        metrics = []
        end = cfg["early_last_macro"] + 1
        for j, stage in enumerate(stage_names):
            for cell in range(cells):
                for window, sl in (("early", slice(0, end)), ("full", slice(None))):
                    y = physical[sl, cell]
                    z = single[j, sl, cell]
                    pred = decoded[j, sl, cell]
                    m = truth[sl, cell]
                    pm = mass_hat[j, sl, cell]
                    shifted = np.roll(pred.reshape(-1, 8, 8, 8), 4, axis=1).reshape(
                        pred.shape
                    )
                    metrics.append(
                        dict(
                            mode=mode,
                            stage=stage,
                            cell=cell,
                            window=window,
                            scalar_r=float(corr(z, y).mean()),
                            invariant_r=float(corr(invariant[j, sl, cell], y).mean()),
                            probe_r=float(corr(pred, y).mean()),
                            shifted_r=float(corr(shifted, y).mean()),
                            field_increment_r=float(
                                corr(np.diff(pred, axis=0), np.diff(y, axis=0)).mean()
                            ),
                            field_mae=float(np.abs(pred - y).mean()),
                            field_mean_baseline_mae=float(
                                np.abs(ref.mean() - y).mean()
                            ),
                            mass_r=float(corr(pm, m)),
                            mass_increment_r=float(corr(np.diff(pm), np.diff(m))),
                            mass_mae=float(np.abs(pm - m).mean()),
                            constant_mass_mae=float(np.abs(mass.mean() - m).mean()),
                        )
                    )
        localization = []
        for j, stage in enumerate(stage_names):
            for which, grid in (
                ("scalar", single),
                ("invariant", invariant),
                ("linear", decoded),
            ):
                scores = grid[j, :, event_cell]
                top_n = int(np.ceil(0.1 * model.num_nodes))
                top = np.argpartition(scores, -top_n, axis=-1)[:, -top_n:]
                amount = tracked.sum(-1)
                captured = np.divide(
                    np.take_along_axis(tracked, top, axis=1).sum(-1),
                    amount,
                    out=np.full(amount.shape, np.nan),
                    where=amount > 0,
                )
                ok = (np.arange(n) < end) & (amount > 0)
                localization.append(
                    dict(
                        stage=stage,
                        which=which,
                        early_frames=int(ok.sum()),
                        captured_mean=float(captured[ok].mean()),
                        area=top_n / model.num_nodes,
                        first_tracked_frame=int(np.flatnonzero(amount > 0)[0]),
                        at_23_2=float(captured[end - 1]),
                        at_23_6=float(captured[end]),
                    )
                )
    tech = out / "technical"
    tech.mkdir(parents=True, exist_ok=True)
    plot_points = np.asarray(cfg["display_macros"])
    np.savez_compressed(
        tech / f"{mode}.npz",
        time=times,
        observed_mass=truth,
        mass=mass_hat,
        display=plot_points,
        reference=physical[plot_points, event_cell],
        tracked=tracked[plot_points],
        single=single[:, plot_points, event_cell],
        invariant=invariant[:, plot_points, event_cell],
        decoded=decoded[:, plot_points, event_cell],
        raw_limits=raw_limits,
        field_limits=field_limits,
        iz=iz,
        grid=model.grid_size,
        channel=[p.ch for p in probes.values()],
        sign=[p.sign for p in probes.values()],
    )
    save_json(
        tech / f"{mode}.json",
        dict(
            checkpoint_sha256=sha,
            train_rows=train.tolist(),
            train_sources=list(range(8)),
            metrics=metrics,
            localization=localization,
            fields="kernel-weighted per-atom w_pre, all atoms; mass sums w_pre in the largest joint component",
            raw_channel={
                s: {
                    "channel": p.ch,
                    "sign": p.sign,
                    "invariant": p.inv,
                    "invariant_sign": p.inv_sign,
                    "n_scalar": model.encoder.hidden_s if s == "h" else model.d_s,
                }
                for s, p in probes.items()
            },
        ),
    )
    print(mode, "done", flush=True)


def plot_slices(out, data, channels, *, direct):
    grid = int(data["grid"])
    iz = int(data["iz"])
    snapshots = data["display"]
    n = len(snapshots)
    maps = [data["reference"], *data["invariant" if direct else "decoded"]]
    limits = [
        data["field_limits"],
        *(data["raw_limits"] if direct else [data["field_limits"]] * 3),
    ]
    names = [
        "Молекулярная динамика\n" + r"$w_{\rm pre}$",
        "Энкодер  $h$",
        "Боттлнек  $\\mu$",
        "Одна выборка  $z$",
    ]
    for k, s in enumerate(("h", "mu", "draw"), 1):
        channel = channels[s]
        idx = channel["invariant"]
        if direct:
            names[k] += "\n" + (
                f"модуль канала ℓ = {4 if idx - channel['n_scalar'] < 2 else 6}"
                if idx >= channel["n_scalar"]
                else f"скалярный канал {idx}"
            )
        else:
            names[k] += "\nлинейное считывание"
    fig = plt.figure(figsize=(12, 8.0))
    gs = fig.add_gridspec(
        4,
        n + 1,
        left=0.205,
        right=0.94,
        bottom=0.103,
        top=0.84,
        width_ratios=[1] * n + [0.095],
        wspace=0.17,
        hspace=0.18,
    )
    fig.text(
        0.03,
        0.96,
        "Предструктура расплава Леннарда — Джонса",
        fontsize=21,
        weight="semibold",
    )
    subtitle = (
        "Один канал каждого слоя, выбранный на обучающих кадрах"
        if direct
        else "Карта локального порядка, восстановленная из всех инвариантных каналов"
    )
    fig.text(0.03, 0.913, subtitle, fontsize=14)
    for row, (name, values, lim) in enumerate(zip(names, maps, limits)):
        for col, t in enumerate(data["time"][snapshots]):
            ax = fig.add_subplot(gs[row, col])
            field = values[col].reshape(grid, grid, grid)[:, :, iz].T
            im = ax.imshow(
                field,
                cmap="viridis",
                vmin=lim[0],
                vmax=lim[1],
                origin="lower",
                interpolation="nearest",
            )
            track = data["tracked"][col].reshape(grid, grid, grid)[:, :, iz].T
            if track.min() < 0.12 < track.max():
                ax.contour(track, levels=[0.12], colors="white", linewidths=1.4)
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(
                    f"{t:g}".replace(".", ",") + r" $\tau_{\rm LJ}$", fontsize=12, pad=8
                )
            if col == 0:
                ax.text(
                    -0.12,
                    0.5,
                    name,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=12,
                )
        cb = fig.colorbar(
            im,
            cax=fig.add_subplot(gs[row, -1]),
            format="%.2g",
            ticks=np.linspace(*lim, 3),
        )
        cb.ax.tick_params(length=2, labelsize=9)
    fig.text(
        0.03,
        0.053,
        f"Один срез XY, слой {iz + 1} из {grid}. Белый контур выделяет область прослеженного по атомам кластера.",
        fontsize=11,
    )
    scale = (
        "Цветовые шкалы свои для каждой строки, пределы заданы на обучающих данных."
        if direct
        else "Цвет обозначает локальный вес предструктуры. Шкала едина для всех строк и моментов."
    )
    fig.text(0.03, 0.025, scale, fontsize=11)
    write_figure(fig, out / "plots" / ("channels" if direct else "readouts"))


def report(cfg):
    out = resolve_path(cfg["study"]) / "analyses" / cfg["analysis"]
    scores, localization = [], []
    for mode in ("m4", "ema"):
        receipt = json.loads((out / "technical" / f"{mode}.json").read_text())
        scores.extend(receipt["metrics"])
        localization.extend(dict(mode=mode, **r) for r in receipt["localization"])
        if mode == "m4":
            with np.load(out / "technical/m4.npz") as data:
                for direct in (True, False):
                    plot_slices(out, data, receipt["raw_channel"], direct=direct)
    for name, rows in (
        ("layer-scores", scores),
        ("lineage-localization", localization),
    ):
        write_metric_rows(rows, out, family="lj_prestructure_layers", name=name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["m4", "ema", "report"])
    parser.add_argument(
        "--config", default="configs/analysis/lj_melt_prestructure_layers.yaml"
    )
    args = parser.parse_args()
    cfg = load_config(args.config, resolve_tokens=True)
    if args.mode == "report":
        report(cfg)
    else:
        analyze(cfg, args.mode)
