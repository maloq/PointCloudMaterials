"""Autonomous block dynamics and a separate core-mass readout in a frozen LJ bottleneck."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json, save_torch
from src.runtime.paths import resolve_path
from src.runtime.tracking import make_tracker

from .melt_transition import invariants, load_parent, observe, sha, unpack


def history_source(cfg, shard):
    if shard == "historical":
        path = resolve_path(cfg["historical"])
        receipt = load_config(path.parent / "complete.json")
        return path, receipt["history_sha256"]
    release = "fixed" if shard in cfg["train_shards"] else "confirm"
    root = resolve_path(cfg[release])
    manifest = root / "manifest.json"
    if sha(manifest) != cfg[release + "_manifest_sha256"]:
        raise ValueError(f"Changed {release} manifest")
    rec = next(s for s in load_config(manifest)["shards"] if s["shard"] == shard)
    return root / rec["history"], rec["sha256"]


def posterior(model, coords, box):
    scalars, multiplets = model.ema_encoder(coords, atom_aux=None, box_length=box)

    def one(s, e):
        gate = model.ema_bottleneck(s[None], e[None], deterministic=True)
        return unpack(gate.mu_s[0], gate.mu_eq[0], model.bottleneck.degree_dims)

    return torch.vmap(one)(scalars, multiplets)


@torch.no_grad()
def encode(cfg, shard, tech):
    path, source_hash = history_source(cfg, shard)
    if sha(path) != source_hash:
        raise ValueError(f"Unexpected history fingerprint {path}")
    parent = load_config(cfg["encoder_recipe"], resolve_tokens=True)
    encoder = load_parent(parent)
    with h5py.File(path) as history:
        xyz = history["positions"]
        n = int(history.attrs["saved_frames"])
        cells = xyz.shape[1]
        box = float(history["box_length"][()])
        time = history["step"][:n] * history.attrs["dt_md"]
        np.testing.assert_allclose(time, np.arange(n) * cfg["cadence"], atol=1e-6)
        observations = []
        for i in range(n):
            rows = torch.as_tensor(xyz[i], device="cuda").float()
            summaries = []
            for batch in rows.split(cfg["encode_batch"]):
                code = posterior(encoder, batch, box)
                if i == 0:
                    reference, _ = observe(encoder, batch[:1], box)
                    torch.testing.assert_close(
                        code[:1], reference, rtol=3e-4, atol=1.2e-4
                    )
                inv = invariants(code)
                summaries.append(
                    torch.cat(
                        (
                            inv.mean(1),
                            inv.std(1, unbiased=False),
                            inv.topk(cfg["top_voxels"], dim=1).values.mean(1),
                        ),
                        -1,
                    )
                    .cpu()
                    .numpy()
                )
            observations.append(np.concatenate(summaries))
            if i % 50 == 0:
                print(shard, i + 1, "/", n, flush=True)
    target = tech / "encoded" / f"{shard}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".partial.npz")
    np.savez_compressed(
        tmp,
        summary=np.stack(observations, axis=1),
        time=time,
        source_sha256=source_hash,
        encoder_sha256=parent["parent_sha256"],
    )
    tmp.replace(target)
    print("Encoded", cells, shard, flush=True)


def read_cache(cfg, tech, shard):
    _, source_hash = history_source(cfg, shard)
    with np.load(tech / "encoded" / f"{shard}.npz") as data:
        if str(data["source_sha256"]) != source_hash:
            raise ValueError(f"Unexpected encoded source for {shard}")
        return data["summary"], data["time"]


def true_mass(cfg, shard, frames):
    path, _ = history_source(cfg, shard)
    with h5py.File(path) as history:
        return history["n_core_pre"][:frames, :, 0].T


def project(x, transform):
    stand = (x - transform["mean"]) / transform["scale"]
    return ((stand @ transform["axes"].T) / transform["pc_scale"]).float()


def fit_dynamics(pc, block):
    t = torch.arange(pc.shape[1] - block)
    x = pc[:, t]
    velocity = x - pc[:, (t - block).clamp_min(0)]
    query = torch.cat((x, velocity), dim=-1)
    center = query.mean((0, 1))
    scale = query.std((0, 1)).clamp_min(1e-8)
    delta = pc[:, t[:, None] + torch.arange(1, block + 1)] - x[:, :, None]
    return dict(
        start=x,
        delta=delta,
        query=(query - center) / scale,
        query_mean=center,
        query_scale=scale,
    )


def fit(cfg, tech):
    arrays = [read_cache(cfg, tech, s)[0] for s in cfg["train_shards"]]
    x = torch.from_numpy(np.concatenate(arrays)).double()
    features = x.flatten(0, 1)
    with make_tracker(cfg, output_dir=tech, run_id=cfg["run_id"]) as tracker:
        transform = dict(mean=features.mean(0), scale=features.std(0).clamp_min(1e-10))
        u = (features - transform["mean"]) / transform["scale"]
        _, singular, vt = torch.linalg.svd(u, full_matrices=False)
        k = cfg["components"]
        transform.update(axes=vt[:k], pc_scale=singular[:k] / np.sqrt(len(u) - 1))
        pc = project(x, transform)
        dynamics = fit_dynamics(pc, cfg["period"])
        train_mass = np.concatenate(
            [true_mass(cfg, s, x.shape[1]) for s in cfg["train_shards"]]
        )
        checkpoint = dict(
            projection=transform,
            dynamics=dynamics,
            readout=dict(pc=pc, mass=torch.from_numpy(train_mass).float()),
        )
        save_torch(tech / "latent-only.pt", checkpoint)
        metrics = dict(
            train_parents=len(x),
            train_frames=len(u),
            train_windows=int(np.prod(dynamics["start"].shape[:2])),
            pca_fraction=float(singular[:k].square().sum() / singular.square().sum()),
        )
        tracker.log({"train/pca_variance_fraction": metrics["pca_fraction"]}, step=1)
        tracker.summary(metrics)
    save_json(tech / "fit.json", dict(**metrics, sha256=sha(tech / "latent-only.pt")))
    print(metrics, flush=True)


def local_kernel(query, library, cfg):
    """Balance highly overlapping windows by capping each train parent's contributions."""
    parents, windows, width = library.shape
    d = torch.cdist(query, library.view(-1, width)).view(len(query), parents, windows)
    dist, ix = d.topk(cfg["per_parent_neighbors"], largest=False)
    smallest, selected = dist.flatten(1).topk(cfg["neighbors"], largest=False)
    origin = torch.arange(parents, device=query.device) * windows
    ids = (ix + origin[None, :, None]).flatten(1).gather(1, selected)
    weight = (-2 * (smallest / smallest[:, -1:].clamp_min(1e-8)).square()).softmax(1)
    return ids, weight


def generate(x0, length, model, cfg, generator):
    """Only the launch latent is supplied. The mass readout runs after simulation."""
    block = cfg["period"]
    earlier = current = x0.expand(cfg["members"], -1)
    path = [current[:, None]]
    ramp = torch.arange(1, block + 1, device=x0.device)[None, :, None] / block
    for i in range(1, length, block):
        q = torch.cat((current, current - earlier), -1)
        ids, w = local_kernel(
            (q - model["query_mean"]) / model["query_scale"], model["query"], cfg
        )
        diffs = model["delta"].flatten(0, 1)[ids]
        center = (model["start"].flatten(0, 1)[ids] * w[..., None]).sum(1)
        w = w[:, :, None, None]
        mean = (diffs * w).sum(1, keepdim=True)
        noise = torch.randn(w.shape, device=x0.device, generator=generator)
        err = ((diffs - mean) * w.sqrt() * noise).sum(1) / (
            1 - w.square().sum(1)
        ).sqrt()
        segment = (
            current[:, None]
            + mean[:, 0]
            + err
            + 0.25 * ramp * (center - current)[:, None]
        )
        path.append(segment[:, : min(block, length - i)])
        earlier, current = current, segment[:, -1]
    return torch.cat(path, dim=1)


def readout(pc, probe, cfg):
    flat = pc.reshape(-1, pc.shape[-1])
    mass = []
    for chunk in flat.split(256):
        ids, w = local_kernel(chunk, probe["pc"], cfg)
        mass.append((probe["mass"].reshape(-1)[ids] * w).sum(1))
    return torch.cat(mass).reshape(pc.shape[:-1])


@torch.no_grad()
def forecast(cfg, shard, tech):
    checkpoint = tech / "latent-only.pt"
    if sha(checkpoint) != load_config(tech / "fit.json")["sha256"]:
        raise ValueError("Unexpected trained dynamics checkpoint")
    model = torch.load(checkpoint, map_location="cuda", weights_only=False)
    summary, t = read_cache(cfg, tech, shard)
    # Forecast first, then decode the rest of MD for the teacher-forced diagnostic.
    launch = project(torch.from_numpy(summary[:, 0]).cuda(), model["projection"])
    generator_seed = cfg["seed"] + 10000 * (
        cfg["confirm_shards"] + ["historical"]
    ).index(shard)
    draws = []
    pc_first = []
    for parent, x0 in enumerate(launch):
        rng = torch.Generator(device="cuda").manual_seed(generator_seed + parent)
        simulated = generate(x0, len(t), model["dynamics"], cfg, rng)
        if not torch.isfinite(simulated).all():
            raise ValueError(f"Nonfinite autonomous state in {shard}/{parent}")
        draws.append(readout(simulated, model["readout"], cfg).cpu().numpy())
        pc_first.append(simulated[:, :, 0].cpu().numpy())
    pc = project(torch.from_numpy(summary).cuda(), model["projection"])
    encoded = readout(pc, model["readout"], cfg)
    mass = true_mass(cfg, shard, len(t))
    out = tech / "forecasts" / f"{shard}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        forecast=np.stack(draws),
        measured=mass,
        encoded=encoded.cpu().numpy(),
        time=t,
        pc1=pc[:, :, 0].cpu().numpy(),
        forecast_pc1=np.stack(pc_first),
    )
    print("Autonomous forecasts complete", shard, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("encode", "fit", "forecast", "report"))
    parser.add_argument("--shard")
    parser.add_argument(
        "--config", default="configs/training/rmwm_lj3d_latent_only.yaml"
    )
    args = parser.parse_args()
    cfg = load_config(args.config, resolve_tokens=True)
    tech = resolve_path(cfg["output"]) / "technical"
    if args.stage == "encode":
        encode(cfg, args.shard, tech)
    elif args.stage == "fit":
        fit(cfg, tech)
    elif args.stage == "forecast":
        forecast(cfg, args.shard, tech)
    else:
        from .eval.melt_latent_only import report

        report(cfg, tech)


if __name__ == "__main__":
    main()
