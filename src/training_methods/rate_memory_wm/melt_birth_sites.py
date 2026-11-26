"""Learn finite-site recruitment and survival from consecutive memberships of individual atoms."""

import argparse
import h5py
import numpy as np
import torch
import torch.nn.functional as F

from src.runtime.config import load_config, save_json, save_torch
from src.runtime.paths import resolve_path
from src.runtime.tracking import make_tracker
from .melt_transition import load_parent, sha
from .melt_birth_dynamics import gpu, load_shard, local_features, allocate


def bin_sites(xyz, side):
    ix, iy, iz = (np.floor(xyz.astype(np.float32) * (8 / side)).astype(np.int64) % 8).T
    return ((ix * 8 + iy) * 8 + iz).T


def launch_sites(source, parent):
    with h5py.File(source) as h:
        vox = bin_sites(h["smoothed_positions"][0, parent], float(h["box_length"][()]))
        members = h["largest_member"][0, parent]
    return (
        torch.as_tensor(vox, device="cuda"),
        torch.as_tensor(members, device="cuda", dtype=torch.bool),
    )


def grouped_labels(source):
    groups = []
    with h5py.File(source) as h:
        side = float(h["box_length"][()])
        for i in range(h["largest_member"].shape[1]):
            member = h["largest_member"][:, i].astype(bool)
            vox = bin_sites(h["smoothed_positions"][:-1, i], side)
            key = (vox + 512 * np.arange(len(vox))[:, None]).ravel()

            def deposit(weight=None):
                return np.bincount(
                    key, weights=weight, minlength=len(vox) * 512
                ).reshape(-1, 512)

            prev, nxt = member[:-1].ravel(), member[1:].ravel()
            groups.append(
                np.stack(
                    (
                        deposit(),
                        deposit(prev),
                        deposit(prev & nxt),
                        deposit(~prev & nxt),
                    ),
                    -1,
                )
            )
    return np.array(groups, dtype=np.float32)


def fit(cfg):
    base = load_config(cfg["base"], resolve_tokens=True)
    tech = resolve_path(base["output"]) / "technical"
    dst = tech / "site-fit"
    dst.mkdir(exist_ok=True)
    base_checkpoint = tech / "birth-model.pt"
    base_hash = sha(base_checkpoint)
    if base_hash != load_config(tech / "fit.json")["sha256"]:
        raise ValueError("Base checkpoint checksum mismatch")
    model = torch.load(base_checkpoint, map_location="cuda", weights_only=True)
    encoder = load_parent(load_config(base["encoder_recipe"], resolve_tokens=True))
    features, labels, sources = [], [], []
    for name in cfg["fit_shards"]:
        d = load_shard(tech.parent, name, encoder)
        g = gpu(grouped_labels(d["identity"]["source"]))
        field = gpu(d["fields"][:, :-1])
        torch.testing.assert_close(g[..., 1], field[..., 2])
        z0 = (gpu(d["launch"]) - model["launch_mean"]) / model["launch_std"]
        x = local_features(field, z0[:, None])
        features.append(torch.cat((x, g[..., :1].log1p()), -1).flatten(0, 1))
        labels.append(g.flatten(0, 1))
        sources.append(d["identity"])
    x, target = torch.cat(features), torch.cat(labels)
    weights = torch.nn.Parameter(torch.zeros(x.size(-1), 2, device="cuda"))
    bias = torch.nn.Parameter(torch.zeros(2, device="cuda"))
    opt = torch.optim.Adam([weights, bias], lr=cfg["learning_rate"])
    rng = torch.Generator(device="cuda").manual_seed(cfg["seed"])
    with make_tracker(cfg, output_dir=dst, run_id=cfg["run_id"]) as tracker:
        for ep in range(1, cfg["epochs"] + 1):
            total = 0.0
            for ix in torch.randperm(len(x), device="cuda", generator=rng).split(
                cfg["batch"]
            ):
                capacity, old, stay, recruit = target[ix].unbind(-1)
                keep, join = (x[ix] @ weights + bias).unbind(-1)
                loss = (
                    old * F.softplus(keep)
                    - stay * keep
                    + (capacity - old) * F.softplus(join)
                    - recruit * join
                ).sum() / capacity.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(ix)
            loss_value = total / len(x)
            tracker.log({"train/membership_nll": loss_value}, step=ep)
            save_torch(
                dst / "last.pt",
                dict(
                    weights=weights.detach().cpu(), bias=bias.detach().cpu(), epoch=ep
                ),
            )
        ck = tech / "site-model.pt"
        save_torch(ck, dict(weights=weights.detach().cpu(), bias=bias.detach().cpu()))
        save_json(
            dst / "fit.json",
            dict(
                epoch=ep,
                transitions=len(x),
                sha256=sha(ck),
                base_sha256=base_hash,
                train_sources=sources,
                membership_nll=loss_value,
            ),
        )
        tracker.summary({"train/membership_nll": loss_value})


def site_step(model, head, field, launch, state, voxel, member, rng):
    # Rank persistent sites conditional on the sampled component size. Each site occurs once.
    base = local_features(field, launch)
    capacity = torch.bincount(voxel, minlength=512).to(field.dtype)
    x = torch.cat(
        (base, capacity.log1p()[None, :, None].expand(len(field), -1, -1)), -1
    )
    keep, join = (x @ head["weights"] + head["bias"]).unbind(-1)
    logits = torch.where(member, keep[:, voxel], join[:, voxel])
    u = torch.rand(logits.shape, device=field.device, generator=rng)
    order = (logits + u.clamp(1e-7, 1 - 1e-7).logit()).argsort(dim=1, descending=True)
    active = torch.arange(len(voxel), device=field.device)[None, :] < state[:, 4:5]
    nxt = torch.empty_like(member).scatter_(1, order, active)
    count = torch.zeros_like(join).scatter_add_(
        1, voxel.expand(len(field), -1), nxt.float()
    )
    soft = base @ model["weights"][:, 1:] + model["bias"]
    ordered = allocate(soft[..., 0], count, state[:, :2].sum(1, keepdim=True))
    core = allocate(soft[..., 1], ordered, state[:, :1])
    return torch.stack((core, ordered - core, count), -1), nxt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/training/rmwm_lj3d_birth_sites.yaml"
    )
    fit(load_config(parser.parse_args().config, resolve_tokens=True))
