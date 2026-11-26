"""Spatial bottleneck dynamics with a stochastic macro transition and sampled temporal bridges."""

import argparse
import copy
import math

import h5py
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.runtime.config import load_config, save_json, save_torch
from src.runtime.paths import resolve_path
from src.runtime.tracking import make_tracker
from .melt_transition import sha


def covariance_transform(vals):
    """Training second moments, accumulated without materializing a float64 trajectory."""
    count = 0
    sum_x = torch.zeros(16, device=vals.device, dtype=torch.float64)
    sum_xx = torch.zeros(16, 16, device=vals.device, dtype=torch.float64)
    for batch in vals.split(128):
        x = batch.movedim(1, -1).reshape(-1, 16).float()
        sum_x += x.sum(0, dtype=torch.float64)
        sum_xx += (x.T @ x).double()
        count += len(x)
    mean = sum_x / count
    eig, vec = torch.linalg.eigh(sum_xx / count - torch.outer(mean, mean))
    scale = eig.clamp_min(eig[-1] * 1e-6).sqrt()
    return dict(
        mean=mean.float(), whiten=(vec / scale).float(), restore=(vec * scale).T.float()
    )


def linear_channels(x, w):
    return (x.movedim(1, -1) @ w).movedim(-1, 1)


def train_transform(flat):
    means = flat.float().mean((2, 3, 4))
    # Center in chunks to retain precision near small channel scales.
    local = torch.empty_like(flat)
    for i in range(0, len(flat), 128):
        local[i : i + 128] = (
            flat[i : i + 128].float() - means[i : i + 128, :, None, None, None]
        ).to(local.dtype)
    return dict(local=covariance_transform(local), global_=covariance_transform(means))


def encode(x, transform):
    x = x.float()
    g = x.mean((2, 3, 4))
    l = x - g[:, :, None, None, None]
    loc = transform["local"]
    glb = transform["global_"]
    return linear_channels(l, loc["whiten"]), (g - glb["mean"]) @ glb["whiten"]


def decode(l, g, transform):
    original_mean = g @ transform["global_"]["restore"] + transform["global_"]["mean"]
    return (
        linear_channels(l, transform["local"]["restore"])
        + original_mean[:, :, None, None, None]
    )


def train_data(cfg, tech, prepare=train_transform, forward=encode):
    parts = []
    identities = []
    for s in cfg["training"]:
        with h5py.File(tech / "encoded" / (s + ".h5")) as h:
            np.testing.assert_allclose(h["time"][:], np.arange(300) * 0.4)
            identities.append(
                (s, str(h.attrs["source_sha256"]), str(h.attrs["encoder_sha256"]))
            )
            parts.append(torch.from_numpy(h["z"][:]).cuda())
    if (
        len(set(a[1] for a in identities)) != len(parts)
        or len(set(a[2] for a in identities)) != 1
    ):
        raise ValueError("Repeated training shard or mixed bottleneck fingerprints")
    raw = torch.cat(parts)
    del parts
    flat = raw.flatten(0, 1)
    transform = prepare(flat)
    gs = []
    for chunk in flat.split(128):
        l, g = forward(chunk, transform)
        chunk.copy_(l)
        gs.append(g)
    return raw, torch.cat(gs).reshape(*raw.shape[:2], 16), transform, identities


def conv(a, b, k=3):
    return nn.Conv3d(a, b, k, padding=k // 2, padding_mode="circular")


class Residual(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.one = conv(w, w)
        self.two = conv(w, w)
        self.norm = nn.GroupNorm(8, w)
        self.film = nn.Linear(w, 2 * w)

    def forward(self, x, context):
        scale, bias = self.film(context).unflatten(-1, (2, -1)).unbind(1)
        h = (
            self.norm(x) * (1 + scale[:, :, None, None, None])
            + bias[:, :, None, None, None]
        )
        return x + self.two(F.silu(self.one(F.silu(h)))) * 0.5


class Denoiser(nn.Module):
    def __init__(self, width, levels):
        super().__init__()
        self.operation = nn.Embedding(levels + 1, width)
        self.context = nn.Sequential(
            nn.Linear(16 * 5 + 1, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.input = conv(16 * 3, width, 1)
        self.blocks = nn.ModuleList(Residual(width) for _ in range(4))
        self.local = conv(width, 16, 1)
        self.global_head = nn.Sequential(
            nn.Linear(width * 3, width), nn.SiLU(), nn.Linear(width, 16)
        )

    def forward(self, x, g, a, ga, b, gb, noise, op):
        features = torch.cat(
            (
                g,
                ga,
                gb,
                a.square().mean((2, 3, 4)).sqrt(),
                b.square().mean((2, 3, 4)).sqrt(),
                noise[:, None],
            ),
            1,
        )
        ctx = self.context(features) + self.operation.weight[op]
        h = self.blocks[0](self.input(torch.cat((x, a, b), 1)), ctx)
        low = F.avg_pool3d(h, 2)
        low = self.blocks[2](self.blocks[1](low, ctx), ctx)
        h = self.blocks[3](h + F.interpolate(low, scale_factor=2, mode="nearest"), ctx)
        pooled = torch.cat(
            (ctx, h.mean((2, 3, 4)), h.square().mean((2, 3, 4)).clamp_min(1e-7).sqrt()),
            1,
        )
        raw = self.local(h).float()
        return raw - raw.mean((2, 3, 4), keepdim=True), self.global_head(pooled).float()


def centered_noise(x):
    n = torch.randn_like(x)
    return n - n.mean((2, 3, 4), keepdim=True)


def indexed(arrays, parents, steps):
    return tuple(d[parents, steps].float() for d in arrays)


def sample_examples(arrays, op, levels, cfg):
    batch = cfg["batch"]
    cells, t = arrays[0].shape[:2]
    dev = arrays[0].device
    ix = torch.randint(cells, (batch,), device=dev)
    lag = 2 ** (levels if op == 0 else op - 1)
    if op == 0:
        t0 = torch.randint(t - lag, (batch,), device=dev)
        # Sample the launch distribution as well as transitions inside longer paths.
        t0[: int(batch * cfg["train_start_fraction"])] = 0
        a, b, target = t0, (t0 - lag).clamp_min(0), t0 + lag
    else:
        a = torch.randint(t - 2 * lag, (batch,), device=dev)
        b, target = a + 2 * lag, a + lag
    return indexed(arrays, ix, a), indexed(arrays, ix, b), indexed(arrays, ix, target)


def expand(s, dim):
    return s.reshape(-1, *([1] * (dim - 1)))


def train_loss(net, a, b, target, op):
    l, g = target
    sigma = (
        (torch.randn(len(l), device=l.device) * 1.35 - 0.45).exp().clamp(0.012, 65.0)
    )
    noise = (centered_noise(l), torch.randn_like(g))
    noised = tuple(v + expand(sigma, v.ndim) * n for v, n in zip(target, noise))
    inv = (1 + sigma.square()).rsqrt()
    inp = tuple(x * expand(inv, x.ndim) for x in noised)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        estimates = net(*inp, *a, *b, sigma.log() / 4, op)
    terms = []
    for v, eta, p in zip(target, noise, estimates):
        # Stable algebra for the EDM velocity target across all noise scales.
        velocity = expand(sigma * inv, v.ndim) * v - expand(inv, v.ndim) * eta
        terms.append(F.mse_loss(p, velocity))
    return terms[0] + terms[1]


def model_config(cfg, arm):
    spec = cfg["arms"][arm]
    root = resolve_path(cfg["output"])
    directory = root / "analyses" / arm / "technical"
    levels = int(math.log2(spec["stride"]))
    return spec, root, directory, levels


def fit(cfg, arm, prepare=train_transform, forward=encode):
    spec, root, directory, levels = model_config(cfg, arm)
    directory.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(spec["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    arrays_l, arrays_g, transform, sources = train_data(
        cfg, root / "technical", prepare, forward
    )
    torch.set_float32_matmul_precision("high")
    net = Denoiser(cfg["width"], levels).cuda().to(memory_format=torch.channels_last_3d)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    start = 0
    last = directory / "recovery.pt"
    if last.is_file():
        ck = torch.load(last, map_location="cuda", weights_only=False)
        if ck["sources"] != sources:
            raise ValueError("Recovery ancestry mismatch")
        net.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        torch.cuda.set_rng_state(ck["rng"].cpu())
        start = ck["step"]
    rid = "lj-spatial-diffusion-20261126-" + arm
    with make_tracker(cfg, output_dir=directory, run_id=rid, name=rid) as tracker:
        accum = 0.0
        for step in range(start + 1, cfg["steps"] + 1):
            # Half of training updates target the freely iterated endpoint.
            op = 0 if step % 2 else 1 + (step // 2 - 1) % levels
            a, b, y = sample_examples((arrays_l, arrays_g), op, levels, cfg)
            for group in opt.param_groups:
                group["lr"] = (
                    cfg["lr"]
                    * min(step / 180, 1)
                    * (0.16 + 0.84 * (1 + math.cos(math.pi * step / cfg["steps"])) / 2)
                )
            loss = train_loss(net, a, b, y, op)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.5, error_if_nonfinite=True
            )
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()),
                    list(net.parameters()),
                    max(1 - cfg["ema"], 1 / (step + 1)),
                )
            accum += loss.item()
            if step % 50 == 0:
                tracker.log({"train/denoising_loss": accum / 50}, step=step)
                print(arm, step, accum / 50, flush=True)
                accum = 0.0
            if step % cfg["checkpoint_every"] == 0:
                save_torch(
                    last,
                    dict(
                        step=step,
                        model=net.state_dict(),
                        ema=ema.state_dict(),
                        opt=opt.state_dict(),
                        rng=torch.cuda.get_rng_state(),
                        sources=sources,
                    ),
                )
        ck = directory / "final.pt"
        save_torch(
            ck,
            dict(
                step=cfg["steps"],
                ema=ema.state_dict(),
                transform=transform,
                sources=sources,
            ),
        )
        save_json(
            directory / "fit.json",
            dict(
                sha256=sha(ck),
                steps=cfg["steps"],
                arm=arm,
                parents=len(arrays_l),
                sources=sources,
                seed=spec["seed"],
                state="local and global transforms of the frozen spatial z only",
            ),
        )
        tracker.summary(
            {"training_parents": len(arrays_l), "train_steps": cfg["steps"]}
        )


@torch.no_grad()
def draw(net, a, b, op, steps):
    schedule = (
        torch.linspace(60 ** (1 / 7), 0.008 ** (1 / 7), steps, device=a[0].device) ** 7
    )
    schedule = F.pad(schedule, (0, 1))
    values = [centered_noise(a[0]) * schedule[0], torch.randn_like(a[1]) * schedule[0]]
    for s, sn in zip(schedule[:-1], schedule[1:]):
        inv = (1 + s * s).rsqrt()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = net(
                values[0] * inv,
                values[1] * inv,
                *a,
                *b,
                (s.log() / 4).expand(len(a[0])),
                op,
            )
        # DDIM rotation of signal and noise, including the final denoised state.
        values = [
            x * ((1 + s * sn) * inv.square()) + target * ((s - sn) * inv)
            for x, target in zip(values, v)
        ]
    return tuple(values)


def generate(net, initial, levels, length, steps, sampler=draw):
    stride = 2**levels
    prev = current = initial
    path = [current]
    while len(path) < length:
        end = sampler(net, current, prev, 0, steps)
        anchors = [current, end]
        for level in range(levels, 0, -1):
            links = len(anchors) - 1
            batch = len(current[0])
            left = tuple(torch.cat([a[k] for a in anchors[:-1]]) for k in range(2))
            right = tuple(torch.cat([a[k] for a in anchors[1:]]) for k in range(2))
            # Bound memory on the final fine scales.
            middle = [
                sampler(
                    net,
                    (left[0][i : i + 64], left[1][i : i + 64]),
                    (right[0][i : i + 64], right[1][i : i + 64]),
                    level,
                    steps,
                )
                for i in range(0, len(left[0]), 64)
            ]
            mid = tuple(
                torch.cat([m[k] for m in middle]).split(batch) for k in range(2)
            )
            interleaved = []
            for i in range(links):
                interleaved.extend((anchors[i], (mid[0][i], mid[1][i])))
            anchors = interleaved + [anchors[-1]]
        prev, current = current, end
        path.extend(anchors[1 : 1 + min(stride, length - len(path))])
    return tuple(torch.stack([a[k] for a in path], dim=1) for k in range(2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument(
        "--config", default="configs/training/rmwm_lj3d_spatial_diffusion.yaml"
    )
    args = ap.parse_args()
    fit(load_config(args.config, resolve_tokens=True), args.arm)
