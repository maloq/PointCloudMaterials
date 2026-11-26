"""Propagate measured precursor order and cluster masses together with a frozen latent simulation."""

import argparse
import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json, save_torch
from src.runtime.paths import resolve_path
from src.runtime.tracking import make_tracker
from src.experiment_runner.metric_docs import write_metric_rows
from .melt_transition import Moments, load_parent, neighbors, observe, sha, simulate
from .eval.melt_transition import channel, gpu, score, width


def spatial(a, a0, pre, pre0):
    # All leading dimensions index independent samples; the last indexes periodic nodes.
    x = torch.stack(torch.broadcast_tensors(a, a0, pre, pre0), -1)
    return torch.cat((x, neighbors(x)), -1)


def global_features(p, p0, a, a0, m, m0):
    maps = torch.stack(torch.broadcast_tensors(p, p0, a, a0), -1)
    m0 = m0.expand_as(m)
    return torch.cat((m, m0, maps.mean(-2), maps.amax(-2)), -1)


def pairs(f, train, i):
    z = gpu(train["latent"][i])
    a = channel(z)
    a0 = channel(gpu(train["latent0"][i]))
    pre = gpu(train["pre"][i])
    p0 = gpu(train["pre0"][i])
    row = int(train["row"][i])
    mass = gpu(f["n_core_pre_fut"][row, : z.shape[0], : z.shape[1]]).sqrt()
    m0 = gpu(f["n_core_pre_curr"][row]).sqrt()
    prev = lambda start, y: torch.cat(
        (start.expand(len(y), 1, *start.shape), y[:, :-1]), 1
    )
    p, m = prev(p0, pre), prev(m0, mass)
    return (
        spatial(a, a0, p, p0),
        global_features(p, p0, a, a0, m, m0),
        pre - p,
        mass - m,
    )


def fit(spec, cfg):
    root = resolve_path(spec["output"])
    tech = root / "technical"
    tech.mkdir(parents=True, exist_ok=True)
    tracker = make_tracker(spec, output_dir=tech, run_id=spec["run_id"])
    sp, gl = Moments(), Moments()
    with (
        h5py.File(resolve_path(cfg["dataset"])) as f,
        h5py.File(resolve_path(cfg["cache"]) / "train.h5") as train,
    ):
        for i in range(len(train["row"])):
            sx, gx, dp, dm = pairs(f, train, i)
            sp.add(sx, dp[..., None])
            gl.add(gx, dm)
        ws, bs = sp.solve(cfg["ridge"], True)
        wg, bg = gl.solve(cfg["ridge"], True)
        field_noise, mass_noise = [], []
        for i in range(len(train["row"])):
            sx, gx, dp, dm = pairs(f, train, i)
            field_noise.append((dp - (sx @ ws + bs).squeeze(-1)).flatten(0, 1))
            mass_noise.append((dm - (gx @ wg + bg)).flatten(0, 1))
        ep, em = torch.cat(field_noise), torch.cat(mass_noise)
        params = dict(ws=ws, bs=bs, wg=wg, bg=bg, ep=ep - ep.mean(), em=em - em.mean(0))
        save_torch(tech / "physical.pt", {k: v.cpu() for k, v in params.items()})
        stats = dict(
            train_field_increment_rmse=ep.square().mean().sqrt().item(),
            train_transitions=len(ep),
        )
        tracker.log(
            {"train/field_increment_rmse": stats["train_field_increment_rmse"]}, step=1
        )
        tracker.summary(stats)
        tracker.close()
        save_json(
            tech / "fit.json",
            dict(
                **stats,
                sha256=sha(tech / "physical.pt"),
                train_rows=train["row"][:].tolist(),
            ),
        )


def propagate(params, z0, p0, m0, latents, seed):
    n, steps = latents.shape[:2]
    a0 = channel(z0)
    p = p0.expand(n, -1)
    m0 = m0.sqrt()
    m = m0.expand(n, -1)
    fields, masses = [], []
    gen = torch.Generator(device="cuda").manual_seed(seed)
    coord = torch.arange(p.shape[-1], device=p.device)
    for j in range(steps):
        a = channel(latents[:, j])
        sx = spatial(a, a0, p, p0)
        gx = global_features(p, p0, a, a0, m, m0)
        idx = torch.randint(len(params["em"]), (n,), device=p.device, generator=gen)
        shifts = torch.randint(8, (n, 3), device=p.device, generator=gen)
        perm = (
            ((coord // 64 + shifts[:, 0, None]) % 8) * 64
            + ((coord // 8 % 8 + shifts[:, 1, None]) % 8) * 8
            + (coord % 8 + shifts[:, 2, None]) % 8
        )
        p = (
            p
            + (sx @ params["ws"] + params["bs"]).squeeze(-1)
            + params["ep"][idx[:, None], perm]
        ).clamp(0, 1)
        m = (m + gx @ params["wg"] + params["bg"] + params["em"][idx]).clamp(
            0, 2048**0.5
        )
        fields.append(p)
        masses.append(m.square())
    return torch.stack(fields, 1), torch.stack(masses, 1)


def metrics(scope, parent, anchor, z0, p0, m0, ref_p, ref_m, latent, physical, cfg):
    seed = cfg["seed"] + int(anchor)
    n, steps = cfg["test_branches"], cfg["test_steps"]
    z = simulate(latent, z0, steps, n, torch.Generator(device="cuda").manual_seed(seed))
    preds = propagate(physical, z0, p0, m0, z, seed + 730173)
    rows = []
    for name, (p, m) in (
        ("augmented", preds),
        ("persistence", (p0.expand_as(preds[0]), m0.expand_as(preds[1]))),
    ):
        for t in (0, 5, 11):
            pred, pref = p[:, t], ref_p[:, t]
            med = m[:, t].quantile(0.5, dim=0)
            truth = ref_m[:, t].quantile(0.5, dim=0)
            r = torch.corrcoef(torch.stack((pred.mean(0), pref.mean(0))))[0, 1]
            q = m[:, t].quantile(gpu([0.1, 0.9]), dim=0)
            rows.append(
                dict(
                    cohort=scope,
                    source=int(parent),
                    anchor=int(anchor),
                    method=name,
                    time=round(0.4 * (t + 1), 1),
                    pre_es=score(pred, pref),
                    pre_r=r.item(),
                    pre_width=width(pred),
                    md_pre_width=width(pref) if len(pref) > 1 else None,
                    core_median_mae=float(abs(med[0] - truth[0])),
                    pre_mass_median_mae=float(abs(med[1] - truth[1])),
                    core_crps=float(score1(m[:, t, 0], ref_m[:, t, 0])),
                    pre_mass_crps=float(score1(m[:, t, 1], ref_m[:, t, 1])),
                    core_coverage=float(
                        ((ref_m[:, t, 0] >= q[0, 0]) & (ref_m[:, t, 0] <= q[1, 0]))
                        .float()
                        .mean()
                    ),
                    pre_mass_coverage=float(
                        ((ref_m[:, t, 1] >= q[0, 1]) & (ref_m[:, t, 1] <= q[1, 1]))
                        .float()
                        .mean()
                    ),
                )
            )
    return rows


def score1(x, y):
    return (x[:, None] - y).abs().mean() - (x[:, None] - x).abs().sum() / (
        2 * len(x) * (len(x) - 1)
    )


@torch.no_grad()
def evaluate(spec, cfg):
    root = resolve_path(spec["output"])
    tech = root / "technical"
    lp = resolve_path(cfg["output"]) / "technical/transition.pt"
    pp = tech / "physical.pt"
    for p in (lp, pp):
        if sha(p) != load_config(p.parent / "fit.json")["sha256"]:
            raise ValueError(f"Invalid fit {p}")
    latent, physical = [
        torch.load(p, map_location="cuda", weights_only=False) for p in (lp, pp)
    ]
    rows = []
    with (
        h5py.File(resolve_path(cfg["dataset"])) as f,
        h5py.File(resolve_path(cfg["cache"]) / "test.h5") as test,
    ):
        for i, row in enumerate(test["row"][:]):
            vals = [
                gpu(x)
                for x in (
                    test["latent0"][i],
                    test["pre0"][i],
                    f["n_core_pre_curr"][row],
                    test["pre"][i],
                    f["n_core_pre_fut"][row],
                )
            ]
            rows += metrics(
                "shooting", test["source"][i], row, *vals, latent, physical, cfg
            )
    history = resolve_path(spec["long_history"])
    if sha(history) != spec["long_sha256"]:
        raise ValueError("Long MD release mismatch")
    model = load_parent(cfg)
    with h5py.File(history) as f:
        n = int(f.attrs["saved_frames"])
        box = float(f["box_length"][()])
        np.testing.assert_array_equal(f["step"][:n], 100 * np.arange(n))
        np.testing.assert_allclose(float(f.attrs["dt_md"]) * 100, 0.4)
        for cell in range(f["positions"].shape[1]):
            xyz = gpu(f["positions"][:n, cell])
            mass = gpu(f["n_core_pre"][:n, cell])
            observed = [observe(model, chunk, box) for chunk in xyz.split(4)]
            zs, ps = [torch.cat(a) for a in zip(*observed)]
            for i in range(0, n - cfg["test_steps"], spec["stride"]):
                sl = slice(i + 1, i + cfg["test_steps"] + 1)
                rows += metrics(
                    "long",
                    cell,
                    cell * n + i,
                    zs[i],
                    ps[i],
                    mass[i],
                    ps[sl][None],
                    mass[sl][None],
                    latent,
                    physical,
                    cfg,
                )
    write_metric_rows(rows, root, family="lj_observed_transition", name="windows")
    summary = []
    for scope in ("long", "shooting"):
        for name in ("augmented", "persistence"):
            for t in (0.4, 2.4, 4.8):
                group = [
                    r
                    for r in rows
                    if r["cohort"] == scope and r["method"] == name and r["time"] == t
                ]
                vals = {
                    k: float(np.mean([r[k] for r in group]))
                    for k in group[0]
                    if k not in ("cohort", "method", "time", "source", "anchor")
                    and group[0][k] is not None
                }
                if not all(np.isfinite(list(vals.values()))):
                    raise ValueError(f"Nonfinite result {scope}, {name}, {t}")
                summary.append(
                    dict(
                        cohort=scope,
                        method=name,
                        time=t,
                        windows=len(group),
                        parents=len(set(r["source"] for r in group)),
                        **vals,
                    )
                )
    write_metric_rows(summary, root, family="lj_observed_transition", name="summary")
    import wandb

    run = wandb.Api().run("teshbek/PointCloudMaterials/" + spec["run_id"])
    run.summary.update(
        {
            f"test/{r['cohort']}/{r['time']:g}/{k}": r[k]
            for r in summary
            if r["method"] == "augmented"
            for k in ("pre_es", "pre_r", "core_crps", "pre_mass_crps")
        }
    )
    run.summary.update()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "evaluate"])
    p.add_argument(
        "--config", default="configs/training/rmwm_lj3d_physical_transition.yaml"
    )
    args = p.parse_args()
    spec = load_config(args.config, resolve_tokens=True)
    cfg = load_config(spec["latent_plan"], resolve_tokens=True)
    (fit if args.stage == "fit" else evaluate)(spec, cfg)
