"""Train a slow readout on complete MD paths. The same readout measures generated paths."""

import argparse
from pathlib import Path

import torch

from . import HISTORY, HORIZON, STEP_PS, timing
from .data import load, records
from .model import center
from .neighbors import CUTOFF, gather, image, radius_graph, spacing
from .train import sha, publish

BINS = 16
LAG = 16
NAME = "atom.slow.tica.1"


@torch.no_grad()
def fields(xyz, velocity, cell):
    """Continuous pair-distance histogram, log density and kinetic variance, no labels."""
    n = xyz.size(-2)
    chunk = 256 if xyz.is_cuda else 32
    result, overflow = [], []
    for x, v, length in zip(
        xyz.reshape(-1, n, 3).split(chunk),
        velocity.reshape(-1, n, 3).split(chunk),
        cell.reshape(-1, 3).split(chunk),
        strict=True,
    ):
        q = x / length[:, None]
        idx, over = radius_graph(q)
        overflow.append(over)
        r = image(gather(q, idx) - q[:, :, None]).norm(dim=-1) / (spacing(n) * CUTOFF)
        valid = idx != torch.arange(n, device=q.device)[None, :, None]
        # Linear binning. Fade the last bin to zero at the same graph radius.
        z = (r * BINS).clamp(0, BINS).flatten(1)
        low = z.long()
        w = (z - low) * valid.flatten(1)
        counts = q.new_zeros(len(q), BINS + 2)
        counts.scatter_add_(1, low, valid.flatten(1).float() - w)
        counts.scatter_add_(1, low + 1, w)
        kin = center(v).square().mean((1, 2))
        density = (n / length.prod(-1)).log()
        result.append(torch.cat((counts[:, :BINS] / n, density[:, None], kin[:, None]), -1))
    out = torch.cat(result).reshape(*xyz.shape[:-2], -1)
    if torch.stack(overflow).any() or not out.isfinite().all():
        raise FloatingPointError("Invalid slow observations")
    return out.double()


def lag_pairs(x, lag):
    # Remove static between-melt offsets, including a constant bath temperature.
    # No time pair crosses a parent boundary. Centering is for fitting/correlation only.
    if x.ndim != 3 or x.size(1) <= lag or lag < 1:
        raise ValueError("Lag must fit inside each path")
    y = x - x.mean(1, keepdim=True)
    return y[:, :-lag].flatten(0, 1), y[:, lag:].flatten(0, 1)


def fit(x, lag=LAG):
    a, b = lag_pairs(x.double(), lag)
    norm = 2 * len(a)
    c = (a.T @ a + b.T @ b) / norm
    d = (a.T @ b + b.T @ a) / norm
    active = c.diag() > 0
    if not active.any():
        raise ValueError("No motion to resolve")
    scale = (
        torch.eye(c.size(0), dtype=c.dtype, device=c.device)[:, active] / c.diag()[active].sqrt()
    )
    val, vec = torch.linalg.eigh(scale.T @ c @ scale)
    keep = val > val.max() * len(val) * torch.finfo(val.dtype).eps
    white = scale @ (vec[:, keep] / val[keep].sqrt())
    rates, directions = torch.linalg.eigh(white.T @ d @ white)
    projection = white @ directions.flip(1)
    # Choose the sign of the largest coefficient for reproducible reporting.
    sign = projection.gather(0, projection.abs().argmax(0, keepdim=True)).sign()
    return projection * sign, rates.flip(0)


def correlation(x, lag=LAG):
    a, b = lag_pairs(x, lag)
    return (2 * a * b).sum(0) / (a.square() + b.square()).sum(0)


def observed(x):
    return fields(x[..., :-1, :3], x[..., :-1, 3:], x[..., -1, :3])


def fit_material(folder, out, material, device="cuda"):
    rows = records(folder, "train", material)

    def paths(items):
        return torch.stack(
            [observed(torch.tensor(load(folder, r)[HISTORY:], device=device)) for r in items]
        )

    basis, rates = fit(paths(rows))
    trained = dict(
        name=NAME,
        basis=basis.cpu(),
        train_corr=rates.cpu(),
        material=material,
        manifest=sha(folder / "manifest.json"),
        parents=[r["parent"] for r in rows],
        lag_steps=LAG,
        lag_ps=LAG * STEP_PS,
        **timing(HISTORY, HORIZON),
    )
    out.mkdir(exist_ok=True, parents=True)
    publish(trained, out / f"{material}.pt")
    test = records(folder, "test", material)
    # Freeze the basis before reading any test path. No rates are interpreted as equilibrium times.
    y = paths(test) @ basis
    print(
        "SLOW_FIT",
        material,
        len(rows),
        len(test),
        "train",
        rates[:3].tolist(),
        "test",
        correlation(y)[:3].tolist(),
        "test_8ps",
        correlation(y, 80)[:3].tolist(),
        flush=True,
    )


def read(path, ck, device):
    learned = torch.load(path, map_location="cpu", weights_only=True)
    if (
        learned["name"] != NAME
        or learned["manifest"] != ck["manifest_sha256"]
        or learned["material"] != ck["material"]
        or learned["parents"] != ck["train_parents"]
        or learned["lag_steps"] != LAG
        or learned["step_ps"] != STEP_PS
        or any(learned[k] != v for k, v in timing(HISTORY, HORIZON).items())
    ):
        raise ValueError("Unrelated slow projection")
    return learned["basis"].to(device)


def diagnostics(basis, x, xyz, vel, cell):
    # Online projection of exactly the state advanced by the simulator. No fitted future offset.
    truth = observed(x[HISTORY:]) @ basis
    generated = fields(xyz, vel, cell) @ basis
    paths = torch.cat((truth[:1].expand(len(xyz), 1, -1), generated), 1)
    out = {}
    for step in sorted({i for i in [LAG, 80, 240, xyz.size(1)] if i <= xyz.size(1)}):
        # Use every valid lag pair, including the final frame.
        real = truth[step:] - truth[:-step]
        pred = paths[:, step:] - paths[:, :-step]
        for j in range(min(3, basis.size(1))):
            key = f"slow{j + 1}_lag{step}"
            out[key + "_md_rms"] = real[:, j].square().mean().sqrt().item()
            out[key + "_rms"] = pred[:, :, j].square().mean().sqrt().item()
            out[key + "_rmse"] = (pred[:, :, j].mean(0) - real[:, j]).square().mean().sqrt().item()
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path, default=Path("r20"))
    cli.add_argument("--out", type=Path, default=Path("slow"))
    cli.add_argument("--material", choices=("Ni", "Al"), required=True)
    fit_material(**vars(cli.parse_args()))
