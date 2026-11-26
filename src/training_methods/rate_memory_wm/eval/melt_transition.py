"""Evaluate the original GLE, a noise-only ablation and the fitted latent transition on disjoint melts."""

import argparse
import json
import h5py
import numpy as np
import torch
from torch.nn import functional as F

from src.runtime.config import load_config, save_json
from src.runtime.paths import resolve_path
from src.experiment_runner.metric_docs import write_metric_rows
from ..losses.swarm_energy import swarm_energy_score
from ..melt_transition import (
    Moments,
    blocks,
    invariants,
    load_parent,
    sha,
    simulate,
    unpack,
)
from .melt_forecast import launch_state
from .melt_movie import render


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def mass_features(z):
    u = invariants(z)
    return torch.cat((u.mean(-2), u.amax(-2)), -1)


def channel(z):
    return z[..., -13:].square().sum(-1).add(1e-8).sqrt()


def diagnostics(cfg, f, train, model):
    num = den = 0.0
    masses = Moments()
    limits = []
    for i, row in enumerate(train["row"][:]):
        z = gpu(train["latent"][i])
        masses.add(
            mass_features(z), gpu(f["n_core_pre_fut"][row, : z.shape[0], : z.shape[1]])
        )
        limits.append(channel(z).flatten().cpu().numpy())
        init, _ = launch_state(model, f, row, torch.device("cuda"))
        mobility = (F.softplus(model.dynamics.mob_eq(init.mu_s)) + 1e-4).unflatten(
            -1, (2, 2)
        )[0, :, 1, 1]
        num += float(z[:, 0, :, -13:].var(0, unbiased=True).mean())
        den += float((2 * model.dt_macro * mobility).mean())
    return (
        (num / den) ** 0.5,
        masses.solve(cfg["ridge"], True),
        np.quantile(np.concatenate(limits), [0.01, 0.99]),
    )


def old_rollout(model, f, row, scale, n, steps, seed):
    init, hist = launch_state(model, f, row, torch.device("cuda"))
    torch.manual_seed(seed)
    saved = model.dynamics.noise_scale
    paths = []
    try:
        model.dynamics.noise_scale = scale
        for _ in range(n // 4):
            packed, _, _ = model.rollout(
                init.mu_s, init.mu_eq, past_zs=hist, steps=steps, swarm_size=4
            )
            flat = packed[0]
            ns = model.num_nodes * model.d_s
            s = flat[..., :ns].reshape(4, steps, model.num_nodes, model.d_s)
            e = flat[..., ns:].reshape(4, steps, model.num_nodes, model.d_v, -1)
            paths.append(unpack(s, e, model.bottleneck.degree_dims))
    finally:
        model.dynamics.noise_scale = saved
    return torch.cat(paths)


def score(estimate, reference):
    return swarm_energy_score(estimate[None], reference[None], alpha=0.85)[0].item()


def spatial_r(x, y):
    return torch.corrcoef(torch.stack((x.mean(0), y.mean(0))))[0, 1].item()


def width(x):
    return (x.quantile(0.9, dim=0) - x.quantile(0.1, dim=0)).mean().item()


def assess(cfg):
    root = resolve_path(cfg["output"])
    tech = root / "technical"
    ck = tech / "transition.pt"
    if sha(ck) != load_config(tech / "fit.json")["sha256"]:
        raise ValueError("Unverified fit")
    learned = torch.load(ck, map_location="cuda", weights_only=False)
    original = load_config(cfg["original_study"], resolve_tokens=True)
    parent = load_parent(cfg)
    rows = []
    n, steps = cfg["test_branches"], cfg["test_steps"]
    with (
        h5py.File(resolve_path(cfg["dataset"])) as f,
        h5py.File(resolve_path(cfg["cache"]) / "train.h5") as train,
        h5py.File(resolve_path(cfg["cache"]) / "test.h5") as test,
    ):
        np.testing.assert_array_equal(train["row"][:], learned["train_rows"])
        if any(
            x.attrs["checkpoint"] != cfg["parent_sha256"]
            or x.attrs["dataset"] != cfg["dataset_sha256"]
            for x in (train, test)
        ):
            raise ValueError("Cached feature ancestry mismatch")
        with torch.no_grad():
            noise_scale, mass_decoder, limits = diagnostics(cfg, f, train, parent)
            save_json(
                tech / "noise.json",
                dict(
                    scale=noise_scale,
                    formula="sqrt(train branch variance of the l=6 channel per component at step 1 / mean native 2*M*dt)",
                    train_rows=learned["train_rows"],
                ),
            )
            w, b = learned["readout"]
            wm, bm = mass_decoder
            for i, row in enumerate(test["row"][:]):
                row = int(row)
                z0 = gpu(test["latent0"][i])
                truth = gpu(test["latent"][i])
                md_pre = gpu(test["pre"][i])
                md_mass = gpu(f["n_core_pre_fut"][row])
                gen = torch.Generator(device="cuda").manual_seed(cfg["seed"] + row)
                new = simulate(learned, z0, steps, n, gen)
                for name in (
                    "native_gle",
                    "scaled_noise",
                    "persistence",
                    "autoregression",
                    "encoded_md",
                ):
                    if name in ("native_gle", "scaled_noise"):
                        z = old_rollout(
                            parent,
                            f,
                            row,
                            1.0 if name == "native_gle" else noise_scale,
                            n,
                            steps,
                            cfg["seed"] + row,
                        )
                    elif name == "autoregression":
                        z = new
                    elif name == "persistence":
                        z = z0.expand_as(truth)
                    else:
                        z = truth
                    amp = channel(z)
                    target = channel(truth)
                    pre = (invariants(z) @ w + b).squeeze(-1)
                    mass = mass_features(z) @ wm + bm
                    if name == "persistence":
                        pre = gpu(test["pre0"][i]).expand_as(md_pre)
                        mass = gpu(f["n_core_pre_curr"][row]).expand_as(md_mass)
                    for t in range(steps):
                        a, y = amp[:, t], target[:, t]
                        p, q = pre[:, t], md_pre[:, t]
                        # Encoded MD is a readout benchmark. Split into disjoint branch groups for its scores.
                        if name == "encoded_md":
                            a, p = a[:16], p[:16]
                            y, q = y[16:], q[16:]
                        pred_med = mass[:, t].quantile(0.5, dim=0)
                        actual_med = md_mass[:, t].quantile(0.5, dim=0)
                        rows.append(
                            dict(
                                method=name,
                                anchor=row,
                                source=int(test["source"][i]),
                                time=round((t + 1) * parent.dt_macro, 6),
                                amplitude=float(a.mean()),
                                md_amplitude=float(y.mean()),
                                amplitude_ratio=float(a.mean() / y.mean()),
                                amplitude_es=score(a, y),
                                amplitude_r=spatial_r(a, y),
                                spread_ratio=width(a) / width(y),
                                pre_es=score(p, q),
                                pre_r=spatial_r(p, q),
                                core_median_mae=float(abs(pred_med[0] - actual_med[0])),
                                pre_mass_median_mae=float(
                                    abs(pred_med[1] - actual_med[1])
                                ),
                                pre_mass_mae_persist=float(
                                    abs(
                                        f["n_core_pre_curr"][row, 1]
                                        - actual_med[1].item()
                                    )
                                ),
                            )
                        )
                if row == original["evaluation"]["anchor"]:
                    old = (
                        resolve_path(cfg["parent"]).parents[1]
                        / "analyses/paired-trajectory/technical/paths.npz"
                    )
                    with np.load(old) as src:
                        data = {k: src[k] for k in src.files}
                    iz = int(data["iz"])

                    def path(z):
                        amps = channel(torch.cat([z0[None], z[0]]))
                        return (
                            amps.reshape(steps + 1, 8, 8, 8)[:, :, :, iz]
                            .transpose(-1, -2)
                            .cpu()
                            .numpy()
                        )

                    data.update(md=path(truth), wm=path(new), limits=limits)
                    np.savez_compressed(tech / "paths.npz", **data)
                    save_json(
                        tech / "provenance.json",
                        dict(
                            anchor=row,
                            source=int(test["source"][i]),
                            md_branch=0,
                            model_branch=0,
                            slice_z_index=iz,
                            seed=cfg["seed"] + row,
                            limits=limits,
                            checkpoint_sha256=cfg["parent_sha256"],
                            frame_encoding="one EMA evaluation per instantaneous geometry including launch",
                            train_rollout_steps=cfg["train_steps"],
                        ),
                    )
    for row in rows:
        if not all(np.isfinite(v) for k, v in row.items() if k != "method"):
            raise ValueError(f"Nonfinite metric {row}")
    write_metric_rows(rows, root, family="lj_frozen_transition", name="by-start")
    aggregate = []
    for method in dict.fromkeys(r["method"] for r in rows):
        for t in sorted({r["time"] for r in rows}):
            subset = [r for r in rows if r["method"] == method and r["time"] == t]
            aggregate.append(
                dict(
                    method=method,
                    time=t,
                    **{
                        k: float(np.mean([r[k] for r in subset]))
                        for k in rows[0]
                        if k not in ("method", "anchor", "source", "time")
                    },
                )
            )
    write_metric_rows(aggregate, root, family="lj_frozen_transition", name="by-horizon")
    render(root)
    return aggregate


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", default="configs/training/rmwm_lj3d_frozen_transition.yaml"
    )
    args = p.parse_args()
    cfg = load_config(args.config, resolve_tokens=True)
    scores = assess(cfg)
    import wandb

    run = wandb.Api().run("teshbek/PointCloudMaterials/" + cfg["run_id"])
    run.summary.update(
        {
            f"test/{r['time']:g}/{k}": r[k]
            for r in scores
            if r["method"] == "autoregression" and r["time"] in (0.4, 2.4, 4.8)
            for k in (
                "amplitude_ratio",
                "amplitude_es",
                "pre_es",
                "pre_r",
                "pre_mass_median_mae",
            )
        }
    )
    run.summary.update()
