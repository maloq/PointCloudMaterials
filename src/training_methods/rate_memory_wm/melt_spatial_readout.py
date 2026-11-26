"""A train-only readout from frozen LJ posterior fields to component mass and occupancy."""

import argparse

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.runtime.config import load_config, save_json, save_torch
from .melt_spatial_cache import TECH
from .melt_transition import sha


RECIPE = "configs/analysis/lj_spatial_melt_readout.yaml"


class SpatialReadout(nn.Module):
    def __init__(self, width, channels=16):
        super().__init__()
        self.register_buffer("mean", torch.zeros((1, channels, 1, 1, 1)))
        self.register_buffer("scale", torch.ones_like(self.mean))
        self.input = nn.Conv3d(channels, width, 1)
        self.local = nn.ModuleList(
            nn.Conv3d(width, width, 3, padding=1, padding_mode="circular")
            for _ in range(3)
        )
        self.context = nn.Sequential(
            nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.out = nn.Conv3d(width, 3, 1)

    def forward(self, z):
        x = F.silu(self.input((z.float() - self.mean) / self.scale))
        for kernel in self.local:
            x = x + F.silu(kernel(x))
        avg = x.mean((2, 3, 4))
        spread = x.std((2, 3, 4), unbiased=False)
        x = x + self.context(torch.cat((avg, spread), 1))[:, :, None, None, None]
        count, order, fraction = self.out(F.silu(x)).split(1, dim=1)
        count = F.softplus(count)
        ordered = order.sigmoid() * count
        core = fraction.sigmoid() * ordered
        return torch.cat((core, ordered - core, count), dim=1)


def load_readout(tech=TECH, device="cuda"):
    root = tech / "readout"
    ck = root / "readout.pt"
    receipt = load_config(root / "fit.json")
    if sha(ck) != receipt["sha256"]:
        raise ValueError("Spatial readout checksum mismatch")
    model = SpatialReadout(receipt["width"]).to(device)
    model.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
    return model.eval()


def fit_probe_arrays(z, target, cfg):
    model = SpatialReadout(cfg["width"], z.shape[1]).cuda()
    zfull = z.float()
    scale, mean = torch.std_mean(zfull, dim=(0, 2, 3, 4), keepdim=True, unbiased=False)
    del zfull
    model.mean.copy_(mean)
    model.scale.copy_(scale.clamp_min(1e-8))
    targets = target.float()
    voxel_scale = targets.std((0, 2, 3, 4), unbiased=False).clamp_min(1e-6)[
        None, :, None, None, None
    ]
    totals_scale = (
        targets.mean((2, 3, 4)).std(0, unbiased=False).clamp_min(1e-6)[None, :]
    )
    del targets
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    rng = torch.Generator(device="cuda").manual_seed(cfg["seed"])
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        sums = torch.zeros(2, device="cuda")
        for idx in torch.randperm(len(z), device="cuda", generator=rng).split(
            cfg["batch"]
        ):
            out = model(z[idx])
            err = out - target[idx].float()
            mse = (err / voxel_scale).square().mean()
            mass_mse = (err.mean((2, 3, 4)) / totals_scale).square().mean()
            opt.zero_grad()
            (mse + mass_mse).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sums += torch.stack((mse.detach(), mass_mse.detach())) * len(idx)
        local, global_mean = (sums / len(z)).tolist()
        history.append(dict(epoch=epoch, voxel_mse=local, whole_cell_mse=global_mean))
        print(epoch, local, global_mean, flush=True)
    return model, history


def fit(cfg):
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    output = TECH / "readout"
    output.mkdir(parents=True, exist_ok=True)
    src, z, target = [], [], []
    recipe = load_config(cfg["encoder_recipe"])
    total_parents = 0
    for name in cfg["train"]:
        with h5py.File(TECH / "encoded" / f"{name}.h5") as f:
            if f.attrs["encoder_sha256"] != recipe["parent_sha256"]:
                raise ValueError(f"Frozen encoder mismatch for {name}")
            src.append(
                dict(
                    shard=name,
                    source=f.attrs["source"],
                    sha256=f.attrs["source_sha256"],
                )
            )
            z.append(torch.from_numpy(f["z"][:]).flatten(0, 1).cuda())
            target.append(torch.from_numpy(f["target"][:]).flatten(0, 1).cuda())
            total_parents += f["z"].shape[0]
    if len({s["sha256"] for s in src}) != len(src):
        raise ValueError("Duplicate MD training source in probe")
    z, target = torch.cat(z), torch.cat(target)
    model, history = fit_probe_arrays(z, target, cfg)
    save_torch(output / "readout.pt", model.state_dict())
    save_json(
        output / "fit.json",
        dict(
            sha256=sha(output / "readout.pt"),
            width=cfg["width"],
            epochs=cfg["epochs"],
            frames=len(z),
            parents=total_parents,
            train_sources=src,
            encoder_sha256=recipe["parent_sha256"],
            history=history,
            recipe=cfg,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=RECIPE)
    fit(load_config(p.parse_args().config))
