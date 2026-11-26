"""Prospective process evaluation against atom-resolved independent native continuations."""

import itertools
from contextlib import ExitStack

import h5py
import numpy as np
import matplotlib.pyplot as plt

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from src.experiment_runner.metric_docs import write_metric_rows
from .melt_component_fields import first_passage, grid_overlap
from .melt_component_audit import birth_geometry
from .melt_voxel_component import connected_fields
from .melt_figures import write_figure

MORPH = [
    "effective_core_voxels",
    "peak_cube_fraction",
    "connected_core_fraction",
    "churn",
    "core_r",
]
CHANGE = ["growth_2tau", "shrinkage_2tau", "fraction_shrinking"]
TOLS = dict(
    effective_core_voxels=0.25,
    peak_cube_fraction=0.25,
    connected_core_fraction=0.25,
    churn=0.25,
    core_r=0.08,
    growth_2tau=0.30,
    shrinkage_2tau=0.30,
    fraction_shrinking=0.10,
)
ABSOLUTE = {"core_r", "fraction_shrinking"}


def finite_median(x):
    x = np.asarray(x)
    return float(np.median(x[np.isfinite(x)])) if np.isfinite(x).any() else float("nan")


def frame_geometry(fields, on):
    win = fields[on : on + 6]
    ds = np.moveaxis(win, 1, -1)[:, None]
    geom = birth_geometry(ds, np.array([0]))[0]
    core = win[:, 0]
    above = core * (core > 0.5)
    # Select a connected group by supra-threshold CORE weight; selected voxel counts are a binary mask here.
    components = connected_fields(
        np.stack((above, np.zeros_like(above), (above > 0).astype("f4")), axis=1)
    )[:, 0]
    fraction = components.sum((1, 2, 3)) / above.sum((1, 2, 3)).clip(min=1e-6)
    members = win[:, 2].reshape(6, -1)
    churn = np.abs(np.diff(members, axis=0)).sum(1) / (members[1:] + members[:-1]).sum(
        1
    ).clip(min=1)
    return {
        **{
            k: geom[k]
            for k in ("effective_core_voxels", "peak_cube_fraction", "core_r")
        },
        "connected_core_fraction": fraction.mean(),
        "churn": churn.mean(),
    }


def path_summary(raw, first=None, md=None):
    fields = raw.astype("f4") if first is not None else connected_fields(raw)
    mass = fields[:, 0].sum((1, 2, 3)) if md is None else md
    if first is None:
        first = int(
            first_passage(
                mass[:, None], grid_overlap(fields[:, 2].reshape(-1, 1, 512))
            )[0]
        )
    morph = (
        frame_geometry(fields, first) if first >= 0 else dict.fromkeys(MORPH, np.nan)
    )
    valid = (mass[:-5] >= 30) & (mass[:-5] <= 200)
    change = (mass[5:] - mass[:-5])[valid]
    values = dict(
        **morph,
        growth_2tau=finite_median(change[change > 0]),
        shrinkage_2tau=finite_median(-change[change < 0]),
        fraction_shrinking=np.mean(change < 0) if len(change) else np.nan,
    )
    return mass, first, values


def es(pred, truth):
    """Fair energy score, ensemble path against one or more reference realizations."""
    pred = pred.reshape(len(pred), -1).astype("f8")
    truth = truth.reshape(len(truth), -1).astype("f8")
    from scipy.spatial.distance import cdist, pdist

    # RMS spatial distance makes scalar calls identical to fair CRPS.
    return (
        cdist(pred, truth).mean() - (pdist(pred).mean() / 2 if len(pred) > 1 else 0)
    ) / np.sqrt(pred.shape[-1])


def gather(root, cfg):
    obs = {}
    examples = {}
    train_data = []
    for k in cfg["training"]:
        with h5py.File(root / "technical/encoded" / (k + ".h5")) as h:
            train_data.append(h["atom_first"][:])
    train = np.concatenate(train_data)
    for group in ["native", *cfg["arms"]]:
        masses = []
        times = []
        features = []
        for shard_idx, shard in enumerate(cfg["test"]):
            with ExitStack() as ctx:
                if group == "native":
                    handles = [
                        ctx.enter_context(
                            h5py.File(
                                root / "technical/reference" / f"{shard}-draw-{i}.h5"
                            )
                        )
                        for i in range(4)
                    ]
                    parents = len(handles[0]["atom_first"])
                else:
                    f = ctx.enter_context(
                        h5py.File(
                            root
                            / "analyses"
                            / group
                            / "technical/forecasts"
                            / (shard + ".h5")
                        )
                    )
                    parents = len(f["fields"])
                for p in range(parents):
                    paths = []
                    onsets = []
                    stats = []
                    if group == "native":
                        entries = [
                            (
                                h["target"][p],
                                int(h["atom_first"][p]),
                                h["md_mass"][p, :, 0],
                            )
                            for h in handles
                        ]
                    else:
                        entries = [(raw, None, None) for raw in f["fields"][p]]
                    for draw, (field, on, md) in enumerate(entries):
                        m, first, v = path_summary(field, on, md)
                        paths.append(m)
                        onsets.append(first)
                        stats.append([v[k] for k in MORPH + CHANGE])
                        if shard_idx == 0 and p == 0 and draw == 0:
                            examples[group] = (
                                field.astype("f4")
                                if group == "native"
                                else connected_fields(field)
                            )
                    masses.append(paths)
                    times.append(onsets)
                    features.append(stats)
        obs[group] = dict(
            mass=np.array(masses), first=np.array(times), values=np.array(features)
        )
    return obs, examples, train


def events(first):
    return (first[..., None] >= 0) & (first[..., None] + 5 <= np.arange(300))


def describe_native(d, regen):
    n, b = d["first"].shape
    parent = np.arange(n)[:, None]
    ref = events(d["first"])
    feats = d["values"]
    keys = ["event79", "event119", *MORPH, *CHANGE]
    perm = list(itertools.combinations(np.arange(b), 2))

    def index_sample(arr):
        return np.array(
            [
                finite_median([finite_median(by_parent) for by_parent in arr[:, :, i]])
                for i in range(arr.shape[-1])
            ]
        )

    delta = []
    for _ in range(regen):
        a = np.array(perm)[np.random.default_rng(112641 + _).integers(0, len(perm), n)]
        c = np.broadcast_to(np.arange(b), (n, b))
        mask = np.ones((n, b), bool)
        mask[parent, a] = False
        c = c[mask].reshape(n, 2)
        output = []
        for subset in (a, c):
            p = ref[parent, subset].mean((0, 1))
            v = index_sample(feats[parent, subset])
            output.append(np.r_[p[199], p[299], v])
        delta.append(abs(output[0] - output[1]))
    return dict(zip(keys, np.nanquantile(delta, 0.95, axis=0)))


def hierarchical_medians(x):
    return [
        finite_median([finite_median(row) for row in x[:, :, i]])
        for i in range(x.shape[-1])
    ]


def report(cfg, destination="spatial-comparison"):
    root = resolve_path(cfg["output"])
    out = root / "analyses" / destination
    obs, examples, train = gather(root, cfg)
    base = obs["native"]
    y = events(base["first"])
    tr = events(train).mean(0)
    envelope = describe_native(base, 512)
    native_means = hierarchical_medians(base["values"])
    score_rows = []
    criteria = []
    trees = {}
    for name, obj in obs.items():
        p = events(obj["first"]).mean(1)
        scores = (p[:, None] - y) ** 2
        ref = (tr - y) ** 2
        ib = scores.mean()
        raw = p.mean(0)
        trees[name] = raw
        if name == "native":
            ib = np.nan
        final = dict(
            group=name,
            parents=len(p),
            draws=obj["first"].shape[1],
            event79=raw[199],
            event119=raw[299],
            integrated_brier=ib,
            train_incidence_integrated_brier=ref.mean(),
        )
        score_rows.append(final)
        if name != "native":
            for k, ind in (("event79", 199), ("event119", 299)):
                val = y[:, :, ind].mean()
                tol = max(0.12, envelope[k])
                criteria.append(
                    dict(
                        group=name,
                        criterion=k,
                        pred=raw[ind],
                        native=val,
                        tolerance=tol,
                        passed=abs(raw[ind] - val) <= tol,
                    )
                )
            criteria.append(
                dict(
                    group=name,
                    criterion="integrated_brier",
                    pred=ib,
                    native=ref.mean(),
                    tolerance=0.015,
                    passed=ib - ref.mean() <= 0.015,
                )
            )
        for k, val, native in zip(
            MORPH + CHANGE, hierarchical_medians(obj["values"]), native_means
        ):
            if name != "native":
                tol = max(TOLS[k] * (1 if k in ABSOLUTE else abs(native)), envelope[k])
                criteria.append(
                    dict(
                        group=name,
                        criterion=k,
                        pred=val,
                        native=native,
                        tolerance=tol,
                        passed=bool(np.isfinite(val) and abs(val - native) <= tol),
                    )
                )
    for name, rows in (("cohorts", score_rows), ("process_checks", criteria)):
        write_metric_rows(rows, out, name=name, family="lj_spatial_generation")
    compact = {}
    for name, item in obs.items():
        for key, v in item.items():
            compact[name + "_" + key] = v
    np.savez_compressed(out / "technical/parent-trajectories.npz", **compact)
    save_json(
        out / "technical/decision.json",
        {
            arm: bool(all(r["passed"] for r in criteria if r["group"] == arm))
            for arm in cfg["arms"]
        },
    )
    figure(out, trees, examples, obs, tr)
    return obs


def figure(out, curves, example, obs, tr):
    ticks = np.arange(300) * 0.4
    fig, axes = plt.subplots(2, 1, figsize=(8.1, 6.4), layout="constrained")
    labels = {
        "native": "Молекулярная динамика",
        "spectral128": "Спектральная модель z",
        "slow-field": "Медленные пространственные моды",
        "macro64": "Пространственный z, шаг 25,6 τ",
        "macro256": "Пространственный z, шаг 102,4 τ",
    }
    for name, col in zip(curves, ("#123e53", "#ca652a", "#748739")):
        axes[0].plot(ticks, curves[name], label=labels[name], color=col, lw=2)
        m = obs[name]["mass"][0]
        lo, mid, hi = np.quantile(m, [0.1, 0.5, 0.9], axis=0)
        axes[1].fill_between(ticks, lo, hi, color=col, alpha=0.10)
        axes[1].plot(ticks, mid, color=col, lw=1.6)
    axes[0].plot(ticks, tr, "--", color="gray", label="Частота в обучающих MD")
    axes[0].set(ylabel="Доля с устойчивым ядром", ylim=(-0.02, 1.02))
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(ylabel="Масса ядра", title="Первый тестовый расплав, медиана и 10–90%")
    axes[1].axhline(200, color="#999", ls=":", lw=1)
    for a in axes:
        a.set_xlabel("Время от старта, τ LJ")
        a.grid(alpha=0.2)
        a.spines[["top", "right"]].set_visible(False)
    write_figure(fig, out / "plots/ensemble")
    fig, axs = plt.subplots(3, 4, figsize=(8.3, 6.7), layout="constrained")
    # Absolute dates and path indices declared independently of success.
    vmin = 0
    vmax = 18
    for i, (name, f) in enumerate(example.items()):
        for j, t in enumerate((0, 100, 199, 299)):
            img = axs[i, j].imshow(
                f[t, 0].sum(-1).T, origin="lower", vmin=vmin, vmax=vmax, cmap="magma"
            )
            axs[i, j].set_xticks([])
            axs[i, j].set_yticks([])
            if i == 0:
                axs[i, j].set_title(f"{t * 0.4:g} τ")
            if j == 0:
                axs[i, j].set_ylabel(
                    {
                        "native": "MD",
                        "macro64": "z, 64 шага",
                        "macro256": "z, 256 шагов",
                        "slow-field": "Медленные моды",
                        "spectral128": "Спектральный z",
                    }[name]
                )
    fig.colorbar(
        img, ax=axs.ravel().tolist(), shrink=0.7, label="Масса ядра в столбце сетки"
    )
    write_figure(fig, out / "plots/first-parent")


if __name__ == "__main__":
    report(
        load_config(
            "configs/training/rmwm_lj3d_spatial_diffusion.yaml", resolve_tokens=True
        )
    )
