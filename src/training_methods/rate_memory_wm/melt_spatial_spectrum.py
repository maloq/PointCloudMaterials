"""Gaussianize and whiten the local bottleneck spectrum for spatial diffusion."""

import argparse
import torch
from torch.nn import functional as F

from src.runtime.config import load_config
from .melt_spatial_diffusion import centered_noise, decode, encode, fit, train_transform


def interp(x, abscissa, ordinate):
    idx = torch.searchsorted(abscissa, x.contiguous()).clamp(1, len(abscissa) - 1)
    x0, x1 = abscissa[idx - 1], abscissa[idx]
    return ordinate[idx - 1] + (x - x0) * (ordinate[idx] - ordinate[idx - 1]) / (
        x1 - x0
    )


def map_channels(x, knots, inverse=False):
    curves = []
    for c, (raw, gauss) in enumerate(knots):
        curves.append(
            interp(x[:, c].float(), gauss, raw)
            if inverse
            else interp(x[:, c].float(), raw, gauss)
        )
    return torch.stack(curves, 1)


def prepare(flat):
    # Approximately one million train samples per channel, evenly spaced by frame and voxel.
    sample = flat[::4].flatten(2)[:, :, ::8].float()
    prob = torch.arange(1, 1025, device=flat.device, dtype=torch.float32) / 1025
    knots = []
    for c in range(16):
        val = torch.quantile(sample[:, c].flatten(), prob)
        unique, idx = torch.unique_consecutive(val, return_inverse=True)
        p = torch.zeros_like(unique).scatter_add_(0, idx, prob) / torch.bincount(idx)
        knots.append((unique, torch.special.ndtri(p)))
    mapped = torch.empty_like(flat)
    for i in range(0, len(flat), 128):
        mapped[i : i + 128] = map_channels(flat[i : i + 128], knots).half()
    base = train_transform(mapped)
    power = torch.zeros(16, 8, 8, 5, device=flat.device, dtype=torch.float64)
    for block in mapped.split(128):
        l, _ = encode(block, base)
        freq = torch.fft.rfftn(l, dim=(-3, -2, -1), norm="ortho")
        power += freq.abs().square().sum(0, dtype=torch.float64)
    scale = (power / len(flat)).sqrt().float().clamp_min(0.12)
    scale[:, 0, 0, 0] = 1
    return dict(base=base, knots=knots, spectrum=scale)


def filter_grid(x, scale):
    freq = torch.fft.rfftn(x.float(), dim=(-3, -2, -1), norm="ortho")
    return torch.fft.irfftn(freq * scale, dim=(-3, -2, -1), s=(8, 8, 8), norm="ortho")


def project(x, tr):
    l, g = encode(map_channels(x, tr["knots"]), tr["base"])
    return filter_grid(l, tr["spectrum"].reciprocal()), g


def restore(l, g, tr):
    raw = decode(filter_grid(l, tr["spectrum"]), g, tr["base"])
    return map_channels(raw, tr["knots"], True)


@torch.no_grad()
def heun(net, a, b, op, steps):
    schedule = F.pad(
        torch.linspace(60 ** (1 / 7), 0.008 ** (1 / 7), steps, device=a[0].device) ** 7,
        (0, 1),
    )
    state = (centered_noise(a[0]) * schedule[0], torch.randn_like(a[1]) * schedule[0])

    def slope(x, s):
        inv = (1 + s * s).rsqrt()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = net(x[0] * inv, x[1] * inv, *a, *b, (s.log() / 4).expand(len(x[0])), op)
        return tuple(z * (s * inv.square()) - vhat * inv for z, vhat in zip(x, v))

    for j, (s, sn) in enumerate(zip(schedule[:-1], schedule[1:])):
        dt = sn - s
        d = slope(state, s)
        prediction = tuple(x + dt * v for x, v in zip(state, d))
        if j < steps - 1:
            d2 = slope(prediction, sn)
            state = tuple(x + dt * 0.5 * (v + w) for x, v, w in zip(state, d, d2))
        else:
            state = prediction
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "forecast"))
    p.add_argument("--shard")
    p.add_argument("--offset", type=int, choices=(0, 100, 200), default=0)
    p.add_argument(
        "--config", default="configs/training/rmwm_lj3d_spectral_diffusion.yaml"
    )
    args = p.parse_args()
    cfg = load_config(args.config, resolve_tokens=True)
    if args.stage == "fit":
        fit(cfg, "spectral128", prepare, project)
    else:
        from .eval.melt_spatial_forecast import forecast

        forecast(cfg, "spectral128", args.shard, args.offset, project, restore, heun)
