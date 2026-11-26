"""Fit a stochastic, spatial autoregression to a frozen LJ latent space."""

import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np
import torch

from src.runtime.config import load_config, save_json, save_torch
from src.runtime.paths import resolve_path
from src.runtime.tracking import make_tracker
from src.training_methods.core import build_method
from .envs.order_params import compute_steinhardt_lechner_dellago
from .models.grid_encoder import _knn_periodic, make_periodic_grid_centers
from .models.harmonics import cosine_cutoff


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_parent(cfg):
    arm = resolve_path(cfg["parent"])
    if sha(arm / "last.pt") != cfg["parent_sha256"]:
        raise ValueError("Unexpected encoder checkpoint")
    model = build_method(load_config(arm / "resolved_config.json")).cuda().eval()
    model.load_state_dict(
        torch.load(arm / "last.pt", weights_only=False, map_location="cuda")["model"]
    )
    return model


def unpack(s, e, degrees):
    parts = [s]
    for block in e.split(degrees, dim=-1):
        parts.append(block.flatten(-2))
    return torch.cat(parts, -1)


@torch.no_grad()
def observe(model, xyz, box):
    s, e = model.ema_encoder(xyz, atom_aux=None, box_length=box)

    # The equivariant RMS normalization reduces over nodes and batch. Evaluate it
    # independently for each frame so another branch or a future frame cannot enter.
    def one(a, b):
        gate = model.ema_bottleneck(a[None], b[None], deterministic=True)
        return unpack(gate.mu_s[0], gate.mu_eq[0], model.bottleneck.degree_dims)

    code = torch.vmap(one)(s, e)
    weight = compute_steinhardt_lechner_dellago(xyz, box)["w_pre"]
    grid = make_periodic_grid_centers(model.grid_size, box, xyz.device, xyz.dtype)[
        None
    ].expand(len(xyz), -1, -1)
    idx, _, dist = _knn_periodic(
        grid, xyz, box, model.encoder.max_grid_atoms, model.encoder.r_grid
    )
    w = cosine_cutoff(dist, model.encoder.r_grid)
    batch = torch.arange(len(xyz), device=xyz.device)[:, None, None]
    return code, (w * weight[batch, idx]).sum(-1) / w.sum(-1)


def cache_data(cfg, role):
    out = resolve_path(cfg["cache"])
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{role}.h5"
    src = resolve_path(cfg["dataset"])
    if sha(src) != cfg["dataset_sha256"]:
        raise ValueError(f"Unexpected shooting data {src}")
    model = load_parent(cfg)
    branches, steps = cfg[f"{role}_branches"], cfg[f"{role}_steps"]
    with h5py.File(src) as f, h5py.File(path.with_suffix(".partial"), "w") as d:
        rows = (
            np.flatnonzero(f["split"][:] == 0)
            if role == "train"
            else np.flatnonzero(f["split"][:] != 0)
        )
        np.testing.assert_array_equal(
            np.unique(f["source_id"][rows]), cfg[f"{role}_sources"]
        )
        d["row"] = rows
        d["source"] = f["source_id"][rows]
        d.attrs.update(checkpoint=cfg["parent_sha256"], dataset=cfg["dataset_sha256"])
        for i, row in enumerate(rows):
            box = float(f["box_length"][row])
            raw = np.concatenate(
                [
                    f["obs_hist"][row, -1:].astype("f2"),
                    f["obs_swarm_fut"][row, :branches, :steps].reshape(-1, 2048, 3),
                ]
            )
            codes, pre = [], []
            for xyz in torch.as_tensor(raw, device="cuda").float().split(4):
                z, y = observe(model, xyz, box)
                codes.append(z.cpu())
                pre.append(y.cpu())
            z, y = torch.cat(codes).numpy(), torch.cat(pre).numpy()
            if i == 0:
                for k, a in (("latent", z), ("pre", y)):
                    tail = a.shape[1:]
                    d.create_dataset(k + "0", (len(rows), *tail), dtype="f4")
                    d.create_dataset(k, (len(rows), branches, steps, *tail), dtype="f4")
                # Check the batched implementation against independently encoded frames.
                for j in (0, 1):
                    single, _ = observe(
                        model,
                        torch.as_tensor(raw[j : j + 1], device="cuda").float(),
                        box,
                    )
                    np.testing.assert_allclose(
                        z[j], single[0].cpu().numpy(), rtol=0.0003, atol=0.00012
                    )
            for k, a in (("latent", z), ("pre", y)):
                d[k + "0"][i] = a[0]
                d[k][i] = a[1:].reshape(branches, steps, *a.shape[1:])
    path.with_suffix(".partial").replace(path)
    print(role, "encoded", len(rows), "launches", flush=True)


# Scalar channels followed by the two l=4 and two l=6 multiplets.
blocks = ((12, 1), (2, 9), (2, 13))


def neighbors(x):
    g = x.unflatten(-2, (8, 8, 8))
    return (sum(g.roll(s, d) for s in (-1, 1) for d in (-4, -3, -2)) / 6).flatten(
        -4, -2
    )


def partition(x):
    return [
        b.unflatten(-1, (c, m)).transpose(-1, -2)
        for b, (c, m) in zip(x.split([c * m for c, m in blocks], -1), blocks)
    ]


def invariants(x):
    s, a, b = partition(x)
    return torch.cat([s.squeeze(-2), a.norm(dim=-2), b.norm(dim=-2)], -1)


def design(z, start):
    start = start.expand_as(z)
    return [
        torch.cat(a, -1)
        for a in zip(
            partition(z),
            partition(neighbors(z)),
            partition(start),
            partition(neighbors(start)),
        )
    ]


class Moments:
    """Train-only standardized ridge from additive sufficient statistics."""

    def __init__(self):
        self.count = 0

    def add(self, x, y):
        x = x.reshape(-1, x.shape[-1]).double()
        y = y.reshape(-1, y.shape[-1]).double()
        stats = [x.sum(0), y.sum(0), x.T @ x, x.T @ y]
        self.sums = (
            stats if self.count == 0 else [a + b for a, b in zip(self.sums, stats)]
        )
        self.count += len(x)

    def solve(self, ridge, intercept):
        x, y, xx, xy = [a / self.count for a in self.sums]
        if not intercept:
            x, y = torch.zeros_like(x), torch.zeros_like(y)
        cov = xx - x[:, None] * x
        cross = xy - x[:, None] * y
        scale = cov.diag().clamp_min(1e-16).sqrt()
        mat = cov / scale[:, None] / scale
        w = (
            torch.linalg.solve(
                mat + ridge * torch.eye(len(x), device=x.device, dtype=x.dtype),
                cross / scale[:, None],
            )
            / scale[:, None]
        )
        return (w.float(), (y - x @ w).float())


def advance(z, start, params):
    out = []
    for x, (w, b) in zip(design(z, start), params):
        out.append((x @ w + b).transpose(-1, -2).flatten(-2))
    return torch.cat(out, -1)


def training_pair(f, i):
    start = torch.from_numpy(f["latent0"][i]).cuda()
    target = torch.from_numpy(f["latent"][i]).cuda()
    current = torch.cat([start.expand(len(target), 1, *start.shape), target[:, :-1]], 1)
    return start, current, target


def fit(cfg):
    root = resolve_path(cfg["output"])
    tech = root / "technical"
    tech.mkdir(parents=True, exist_ok=True)
    tracker = make_tracker(cfg, output_dir=tech, run_id=cfg["run_id"])
    with h5py.File(resolve_path(cfg["cache"]) / "train.h5") as f:
        tr = [Moments() for _ in blocks]
        obs = Moments()
        for i in range(len(f["row"])):
            start, x, y = training_pair(f, i)
            for moment, feat, tgt in zip(tr, design(x, start), partition(y)):
                moment.add(feat, tgt)
            ref = torch.from_numpy(f["pre"][i]).cuda()
            obs.add(invariants(y), ref[..., None])
        params = [m.solve(cfg["ridge"], i == 0) for i, m in enumerate(tr)]
        readout = obs.solve(cfg["ridge"], True)
        bank = []
        sq = 0.0
        num = 0
        for i in range(len(f["row"])):
            start, x, y = training_pair(f, i)
            err = y - advance(x, start, params)
            sq += err.square().sum().item()
            num += err.numel()
            bank.append(err.flatten(0, 1).cpu())
        errors = torch.cat(bank)
        # Remove a scalar mean and treat rotated multiplets as zero-mean noise.
        errors[..., :12] -= errors[..., :12].mean((0, 1))
        save_torch(
            tech / "transition.pt",
            dict(
                params=[(w.cpu(), b.cpu()) for w, b in params],
                readout=tuple(t.cpu() for t in readout),
                residuals=errors,
                train_rows=f["row"][:].tolist(),
                checkpoint=cfg["parent_sha256"],
                dataset=cfg["dataset_sha256"],
            ),
        )
        tracker.log({"train/one_step_component_rmse": (sq / num) ** 0.5}, step=1)
        tracker.summary(
            {
                "train_transitions": len(errors),
                "train/one_step_component_rmse": (sq / num) ** 0.5,
            }
        )
    tracker.close()
    save_json(
        tech / "fit.json",
        dict(
            train_transitions=len(errors),
            rmse=(sq / num) ** 0.5,
            sha256=sha(tech / "transition.pt"),
        ),
    )
    print("Fitted", len(errors), "train transitions", flush=True)


def simulate(check, start, steps, n, generator):
    z = start.expand(n, *start.shape)
    bank = check["residuals"]
    frames = []
    for _ in range(steps):
        idx = torch.randint(len(bank), (n,), device=z.device, generator=generator)
        shifts = torch.randint(8, (n, 3), device=z.device, generator=generator)
        # Each draw translates an entire train residual field; preserve spatial and channel covariance.
        coord = torch.arange(512, device=z.device)
        x, y, k = (coord // 64, coord // 8 % 8, coord % 8)
        perm = (
            ((x + shifts[:, 0, None]) % 8) * 64
            + ((y + shifts[:, 1, None]) % 8) * 8
            + (k + shifts[:, 2, None]) % 8
        )
        z = advance(z, start, check["params"]) + bank[idx[:, None], perm]
        frames.append(z)
    return torch.stack(frames, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train-cache", "test-cache", "fit"])
    p.add_argument(
        "--config", default="configs/training/rmwm_lj3d_frozen_transition.yaml"
    )
    a = p.parse_args()
    cfg = load_config(a.config, resolve_tokens=True)
    if a.action == "fit":
        fit(cfg)
    else:
        cache_data(cfg, a.action.split("-")[0])
