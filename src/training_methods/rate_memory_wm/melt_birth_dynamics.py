"""Stochastic coarse component dynamics learned from full, uncensored unseeded LJ histories."""

import argparse
from pathlib import Path
import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json, save_torch
from src.runtime.paths import resolve_path
from src.runtime.tracking import make_tracker
from .melt_transition import load_parent, observe, sha


def neighbors(x):
    grid = x.unflatten(-2, (8, 8, 8))
    return (sum(grid.roll(s, d) for s in (-1, 1) for d in (-4, -3, -2)) / 6).flatten(
        -4, -2
    )


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def load_shard(root, name, encoder):
    prefix = root / "technical/fields" / name
    meta = load_config(prefix.with_suffix(".json"))
    with np.load(prefix.with_suffix(".npz")) as f:
        fields = f["fields"].reshape(*f["mass"].shape[:2], 512, 3)
        state = np.concatenate(
            (f["mass"], f["total_order"], fields[..., 2].sum(-1, keepdims=True)),
            axis=-1,
        )
        data = dict(
            state=np.swapaxes(state, 0, 1),
            fields=np.swapaxes(fields, 0, 1),
            first=f["atom_first"],
            grid_first=f["grid_first"],
            time=f["time"],
        )
    with h5py.File(meta["source"]) as history, torch.no_grad():
        z, _ = observe(
            encoder, gpu(history["positions"][0]), float(history["box_length"][()])
        )
        data["launch"] = z[..., -13:].norm(dim=-1, keepdim=True).cpu().numpy()
    data["identity"] = dict(
        source=meta["source"], sha256=meta["source_sha256"], seed=meta["generator_seed"]
    )
    return data


def local_features(field, launch):
    current = field.clamp_min(0).log1p()
    nbr = neighbors(current)
    # Local surroundings at two length scales permit expansion and dissolution.
    return torch.cat(
        (current, nbr, neighbors(nbr), launch.expand(*current.shape[:-1], 1)), -1
    )


def size_features(y, prev):
    return torch.cat((y, y - prev), -1)


def fit(cfg):
    root = resolve_path(cfg["output"])
    tech = root / "technical"
    encoder = load_parent(load_config(cfg["encoder_recipe"], resolve_tokens=True))
    parts = [load_shard(root, n, encoder) for n in cfg["train_shards"]]
    rows = lambda key: gpu(np.concatenate([p[key] for p in parts], axis=0))
    glob = rows("state").clamp_min(0).sqrt()
    field = rows("fields")
    launch = rows("launch")
    block = cfg["period"]
    # All 8-step windows. No birth labels, absolute time or future information in conditioning features.
    starts = torch.arange(glob.shape[1] - block, device="cuda")
    start = glob[:, starts]
    raw = size_features(start, glob[:, (starts - block).clamp_min(0)])
    mean = raw.mean((0, 1))
    std = raw.std((0, 1)).clamp_min(1e-6)
    library = (raw - mean) / std
    diff = (
        glob[:, starts[:, None] + torch.arange(1, block + 1, device="cuda")]
        - start[:, :, None]
    )
    loc_mean = launch.mean()
    loc_std = launch.std().clamp_min(1e-6)
    feat = local_features(
        field[:, :-1], ((launch - loc_mean) / loc_std)[:, None]
    ).flatten(0, 1)
    truth = field[:, 1:].flatten(0, 1)
    # The member-count model learns a categorical distribution over voxels.
    # The other two logits give fractions of the occupied sites that are core/precursor.
    weights = torch.nn.Parameter(torch.zeros(feat.shape[-1], 3, device="cuda"))
    bias = torch.nn.Parameter(torch.zeros(2, device="cuda"))
    opt = torch.optim.Adam([weights, bias], lr=cfg["lr"])
    tracker = make_tracker(cfg, output_dir=tech, run_id=cfg["run_id"])
    rng = torch.Generator(device="cuda").manual_seed(cfg["seed"])
    for ep in range(cfg["spatial_epochs"]):
        val = 0.0
        for ix in torch.randperm(len(feat), device="cuda", generator=rng).split(
            cfg["spatial_batch"]
        ):
            f = feat[ix]
            target = truth[ix]
            core, pre, members = target.unbind(-1)
            logit = f @ weights
            loc = -(
                members * logit[..., 0].log_softmax(-1)
            ).sum() / members.sum().clamp_min(1)
            # Per-member ordered mass and its split between core and precursor.
            total = core + pre

            def bern(pos, nt, logodds):
                return (
                    nt * torch.nn.functional.softplus(logodds) - pos * logodds
                ).sum() / nt.sum().clamp_min(1)

            loss = (
                loc
                + bern(total, members, logit[..., 1] + bias[0])
                + bern(core, total, logit[..., 2] + bias[1])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            val += loss.item() * len(ix)
        tracker.log({"train/component_nll": val / len(feat)}, step=ep + 1)
        save_torch(
            tech / "spatial-last.pt",
            dict(
                epoch=ep + 1, weights=weights.detach().cpu(), bias=bias.detach().cpu()
            ),
        )
    params = dict(
        library=library,
        delta=diff,
        global_mean=mean,
        global_std=std,
        launch_mean=loc_mean,
        launch_std=loc_std,
        weights=weights.detach(),
        bias=bias.detach(),
    )
    save_torch(tech / "birth-model.pt", {k: v.cpu() for k, v in params.items()})
    receipt = dict(
        training_parents=len(glob),
        windows=int(diff.shape[0] * diff.shape[1]),
        spatial_transitions=len(feat),
        train_births=int(sum((p["first"] >= 0).sum() for p in parts)),
        train_identities=[p["identity"] for p in parts],
        sha256=sha(tech / "birth-model.pt"),
    )
    save_json(tech / "fit.json", receipt)
    tracker.summary(
        {"train/component_nll": val / len(feat), "training_parents": len(glob)}
    )
    tracker.close()


def size_path(params, y, past, cfg, rng, length):
    query = (size_features(y, past) - params["global_mean"]) / params["global_std"]
    reference = params["library"]
    parents, windows, d = reference.shape
    dist = torch.cdist(query, reference.reshape(-1, d)).reshape(
        len(y), parents, windows
    )
    # Limit dependence on any single train history when windows overlap.
    small, idx = dist.topk(cfg["per_parent_neighbors"], dim=-1, largest=False)
    kdist, selection = small.flatten(1).topk(cfg["neighbors"], dim=1, largest=False)
    ids = (
        (idx + torch.arange(parents, device=y.device)[None, :, None] * windows)
        .flatten(1)
        .gather(1, selection)
    )
    change = params["delta"].flatten(0, 1)[ids, :, :][:, :, :length]
    weight = (-2 * (kdist / kdist[:, -1:].clamp_min(1e-6)).square()).softmax(1)[
        :, :, None, None
    ]
    mu = (change * weight).sum(1, keepdim=True)
    noise = torch.randn((len(y), len(ids[0]), 1, 1), device=y.device, generator=rng)
    residual = ((change - mu) * weight.sqrt() * noise).sum(1) / (
        1 - weight.square().sum(1)
    ).sqrt().clamp_min(0.01)
    value = (y[:, None] + mu[:, 0] + residual).clamp(0, 2048**0.5).square()
    # Project only onto particle/mass conservation and positivity, never onto an event state.
    totals = value[..., 2:4]
    totals = totals * (2048 / totals.sum(-1, keepdims=True).clamp_min(2048))
    comp = torch.minimum(value[..., :2], totals)
    k = torch.maximum(value[..., 4].round(), comp.sum(-1).ceil()).clamp_max(2048)
    return torch.cat((comp, totals, k[..., None]), -1)


def allocate(logit, capacity, total):
    # A common logit offset enforces total mass while bounding every voxel by its capacity.
    lo = torch.full_like(total, -26.0)
    hi = -lo
    for _ in range(15):
        mid = (lo + hi) * 0.5
        low = (capacity * (logit + mid).sigmoid()).sum(-1, keepdim=True) < total
        lo = torch.where(low, mid, lo)
        hi = torch.where(low, hi, mid)
    return capacity * (logit + 0.5 * (lo + hi)).sigmoid()


def component_step(params, field, launch, state, rng):
    logits = local_features(field, launch) @ params["weights"]
    prob = logits[..., 0].softmax(-1)
    sample = torch.multinomial(prob, 2048, replacement=True, generator=rng)
    active = (torch.arange(2048, device=field.device)[None, :] < state[:, 4:5]).float()
    count = torch.zeros_like(prob).scatter_add_(1, sample, active)
    ordered = allocate(
        logits[..., 1] + params["bias"][0], count, state[:, :2].sum(1, keepdim=True)
    )
    core = allocate(logits[..., 2] + params["bias"][1], ordered, state[:, :1])
    return torch.stack((core, ordered - core, count), -1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/training/rmwm_lj3d_birth_dynamics.yaml")
    args = p.parse_args()
    fit(load_config(args.config, resolve_tokens=True))
