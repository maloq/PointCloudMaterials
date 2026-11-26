"""Forecast from a single liquid using persistent, finite-capacity spatial sites."""

import argparse

import numpy as np
import torch

from src.runtime.config import load_config
from src.runtime.paths import resolve_path
from ..melt_birth_dynamics import gpu, load_shard, size_path
from ..melt_birth_sites import launch_sites, site_step
from ..melt_transition import load_parent, sha
from .melt_birth_dynamics import correlation
from .melt_component_fields import first_passage


def same_members(previous, following):
    sizes = torch.minimum(previous.sum(-1), following.sum(-1))
    return (previous & following).sum(-1) / sizes.clamp_min(1)


def parent_forecast(data, parent, model, head, cfg):
    n = cfg["forecast_branches"]
    steps = len(data["time"])
    block = cfg["period"]
    seed = cfg["seed"] + 10 * data["identity"]["seed"] + parent
    size_rng = torch.Generator(device="cuda").manual_seed(seed)
    field_rng = torch.Generator(device="cuda").manual_seed(seed + 1000000007)
    voxel, member = launch_sites(data["identity"]["source"], parent)
    capacity = torch.bincount(voxel, minlength=512)
    member = member.expand(n, -1)
    field = gpu(data["fields"][parent, 0]).expand(n, -1, -1)
    launch = (gpu(data["launch"][parent]) - model["launch_mean"]) / model["launch_std"]
    states = [gpu(data["state"][parent, 0]).expand(n, -1)]
    fields = [field]
    same = []
    index = voxel.expand_as(member)
    site_count_error = torch.zeros((), device="cuda")
    while len(states) < steps:
        i = len(states) - 1
        future = size_path(
            model,
            states[-1].sqrt(),
            states[max(i - block, 0)].sqrt(),
            cfg,
            size_rng,
            min(block, steps - len(states)),
        )
        for state in future.unbind(1):
            previous = member
            field, member = site_step(
                model, head, field, launch, state, voxel, member, field_rng
            )
            count = field[..., 2]
            counted = torch.zeros_like(count).scatter_add_(1, index, member.float())
            site_count_error = torch.maximum(
                site_count_error, (count - counted).abs().max()
            )
            same.append(same_members(previous, member))
            states.append(state)
            fields.append(field)
    fields = torch.stack(fields)
    core = fields[..., 0]
    occupancy = fields[..., 2]
    mass = core.sum(-1)
    error = (mass[1:] - torch.stack(states)[1:, :, 0]).abs().max().item()
    excess = (occupancy - capacity).clamp_min(0).max().item()
    if (
        not fields.isfinite().all().item()
        or error > 0.7
        or excess != 0
        or site_count_error.item() != 0
    ):
        raise ValueError(
            f"Invalid site rollout for {data['identity']['source']}/{parent}, mass error {error}, capacity excess {excess}, count discrepancy {site_count_error.item()}"
        )

    slot_overlap = torch.stack(same).cpu().numpy()
    mass = mass.cpu().numpy()
    grid_overlap = (
        (
            torch.minimum(occupancy[:-1], occupancy[1:]).sum(-1)
            / torch.minimum(occupancy[:-1].sum(-1), occupancy[1:].sum(-1)).clamp_min(1)
        )
        .cpu()
        .numpy()
    )
    first = first_passage(mass, slot_overlap)
    hit = np.flatnonzero(first >= 0)
    idx = int(hit[0]) if len(hit) else 0
    geometry = {
        k: np.full(n, np.nan)
        for k in (
            "onset_r",
            "shift_r",
            "support",
            "duration_frames",
            "peak_members",
            "churn",
        )
    }
    if len(hit):
        # Collect only the first confirmed six-frame window for each positive draw.
        start = torch.as_tensor(first[hit], device=core.device)
        paths = torch.as_tensor(hit, device=core.device)
        frame = start[:, None] + torch.arange(6, device=core.device)
        c = core[frame, paths[:, None]]
        members = occupancy[frame, paths[:, None]]
        previous, following = c[:, :-1], c[:, 1:]
        shifted = following.unflatten(-1, (8, 8, 8)).roll(4, -3).flatten(-3)
        geom = dict(
            onset_r=correlation(previous, following).mean(-1),
            shift_r=correlation(previous, shifted).mean(-1),
            support=c[:, 0].sum(-1).square() / c[:, 0].square().sum(-1),
            peak_members=members.amax(-1).mean(-1),
            churn=(
                (members[:, 1:] - members[:, :-1]).abs().sum(-1)
                / (members[:, 1:] + members[:, :-1]).sum(-1)
            ).mean(-1),
        )
        for key, values in geom.items():
            geometry[key][hit] = values.cpu().numpy()
        for path in hit:
            tail = mass[first[path] :, path]
            below = np.flatnonzero(tail <= 200)
            geometry["duration_frames"][path] = below[0] if len(below) else len(tail)
    return dict(
        first=first,
        grid_first=first_passage(mass, grid_overlap),
        mass_first=first_passage(mass, np.ones_like(grid_overlap)),
        mass=mass,
        sample_fields=fields[:, idx].reshape(steps, 8, 8, 8, 3).cpu().numpy(),
        sample_first=first[idx],
        sample_index=idx,
        sample_slot_overlap=slot_overlap[:, idx],
        capacity_excess_max=excess,
        mass_error_max=error,
        field_count_error_max=site_count_error.item(),
        size_seed=seed,
        site_seed=seed + 1000000007,
        **geometry,
    )


@torch.no_grad()
def evaluate(site_cfg, shard):
    cfg = load_config(site_cfg["base"], resolve_tokens=True)
    root = resolve_path(cfg["output"])
    tech = root / "technical"
    out = tech / "forecasts"
    out.mkdir(parents=True, exist_ok=True)
    fit = load_config(tech / "fit.json")
    site_fit = load_config(tech / "site-fit/fit.json")
    if (
        site_fit["base_sha256"] != fit["sha256"]
        or site_fit["epoch"] != site_cfg["epochs"]
    ):
        raise ValueError("The site fit and the frozen base model or final epoch differ")

    def checkpoint(filename, receipt):
        path = tech / filename
        if sha(path) != receipt["sha256"]:
            raise ValueError(f"Fit checksum mismatch for {path}")
        return torch.load(path, map_location="cuda", weights_only=True)

    model = checkpoint("birth-model.pt", fit)
    head = checkpoint("site-model.pt", site_fit)
    encoder = load_parent(load_config(cfg["encoder_recipe"], resolve_tokens=True))
    data = load_shard(root, shard, encoder)
    train_seeds = {
        item["seed"] for item in fit["train_identities"] + site_fit["train_sources"]
    }
    if data["identity"]["seed"] in train_seeds:
        raise ValueError("Train/test MD seed collision")
    np.testing.assert_allclose(np.diff(data["time"]), 0.4)
    forecasts = []
    for parent in range(len(data["state"])):
        path = parent_forecast(data, parent, model, head, cfg)
        forecasts.append(path)
        print(shard, parent, "complete", flush=True)
    temporal = {"sample_fields", "mass", "sample_slot_overlap"}
    result = {
        "mdl_" + k: np.stack(
            [item[k] for item in forecasts], axis=1 if k in temporal else 0
        )
        for k in forecasts[0]
    }
    pending = out / f"{shard}-capped.partial.npz"
    np.savez_compressed(
        pending,
        **result,
        time=data["time"],
        md_first=data["first"],
        md_grid_first=data["grid_first"],
        md_mass=data["state"][:, :, 0],
    )
    pending.replace(out / f"{shard}-capped.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/training/rmwm_lj3d_birth_sites.yaml")
    p.add_argument("--shard", required=True)
    args = p.parse_args()
    evaluate(load_config(args.config, resolve_tokens=True), args.shard)
