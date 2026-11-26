"""Stochastic evolution of train-only, time-lagged spatial coordinates of the LJ bottleneck."""

import argparse
import copy
import math
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.runtime.config import load_config, save_json, save_torch
from src.runtime.paths import resolve_path
from src.runtime.tracking import make_tracker
from .melt_spatial_readout import fit_probe_arrays
from .melt_transition import sha


RECIPE = "configs/training/rmwm_lj3d_slow_field.yaml"


def paths(cfg):
    root = resolve_path(cfg["output"])
    return root / "technical", root / "analyses/slow-field/technical"


def adjacent(x):
    return sum(x.roll(i, dim) for i in (-1, 1) for dim in (-1, -2, -3)) / 6


def features(z, center, scale):
    x = (z.float() - center) / scale
    avg = adjacent(x)
    return torch.cat((x, avg, adjacent(avg), x.square(), x * avg, avg.square()), 1)


def slow(z, rep):
    x = features(z, rep["center"], rep["scale"]).movedim(1, -1)
    return ((x - rep["mean"]) @ rep["axes"]).movedim(-1, 1)


def learn_slow(raw, cfg):
    channels = raw.shape[2]
    x = raw.flatten(0, 1)
    sums = torch.zeros(2, channels, device=x.device, dtype=torch.float64)
    for chunk in x.split(128):
        z = chunk.float()
        sums[0] += z.sum((0, 2, 3, 4), dtype=torch.float64)
        sums[1] += z.square().sum((0, 2, 3, 4), dtype=torch.float64)
    mean, square = sums / (len(x) * 512)
    center = mean.float()[None, :, None, None, None]
    scale = (square - mean.square()).sqrt().float()[None, :, None, None, None]
    l = cfg["tica_lag"]
    dim = channels * 6
    moments = torch.zeros(2, dim, dim, device=x.device, dtype=torch.float64)
    mean = torch.zeros(dim, device=x.device, dtype=torch.float64)
    # Fixed every fourth origin; every parent contributes equally.
    times = torch.arange(0, raw.shape[1] - l, 4, device=x.device)
    for source in raw:
        a = features(source[times], center, scale).movedim(1, -1).reshape(-1, dim)
        b = features(source[times + l], center, scale).movedim(1, -1).reshape(-1, dim)
        moments[0] += (a.T @ a + b.T @ b).double()
        moments[1] += (a.T @ b + b.T @ a).double()
        mean += a.sum(0, dtype=torch.float64) + b.sum(0, dtype=torch.float64)
    count = 2 * len(raw) * len(times) * 512
    mean /= count
    cov, cross = moments / count - torch.outer(mean, mean)
    eig, vec = torch.linalg.eigh(cov)
    whitening = vec * (eig.clamp_min(0) + cfg["tica_ridge"] * eig.max()).rsqrt()
    lam, direction = torch.linalg.eigh(whitening.T @ cross @ whitening)
    values = lam.flip(0)[: cfg["channels"]]
    axes = (whitening @ direction.flip(1)[:, : cfg["channels"]]).float()
    sign = axes.gather(0, axes.abs().argmax(0)[None]).sign()
    return dict(
        center=center,
        scale=scale,
        mean=mean.float(),
        axes=axes * sign,
        eigenvalues=values.float(),
    )


def normalize_field(x):
    std, mean = torch.std_mean(x.float(), (2, 3, 4), unbiased=False, keepdim=True)
    s = std.clamp_min(1.0e-5)
    return (x.float() - mean) / s, torch.cat((mean.flatten(1), s.log().flatten(1)), 1)


def restore_field(l, g, stats):
    mean, log_s = (g * stats["g_scale"] + stats["g_mean"]).chunk(2, 1)
    return l * log_s.exp()[:, :, None, None, None] + mean[:, :, None, None, None]


def pool_summary(x):
    # Skewness and nearest-neighbor correlation carry shape information into the global law.
    return torch.cat((x.pow(3).mean((2, 3, 4)), (x * adjacent(x)).mean((2, 3, 4))), 1)


def conv(a, b, k):
    return nn.Conv3d(a, b, k, padding=k // 2, padding_mode="circular")


class SlowKinetics(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg["channels"]
        w = cfg["width"]
        self.c = c
        self.k = cfg["mixtures"]
        self.r = cfg["rank"]
        self.d = len(cfg["knots"]) * 2 * c
        self.macro = nn.Sequential(
            nn.Linear(6 * c, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, self.k * (1 + self.d * (2 + self.r))),
        )
        self.inp = conv(3 * c, w, 1)
        self.one = conv(w, w, 3)
        self.two = conv(w, w, 3)
        self.film = nn.Linear(4 * c, 2 * w)
        self.local = conv(w, c, 1)
        self.sigma = nn.Sequential(
            nn.Linear(6 * c, 48), nn.SiLU(), nn.Linear(48, c * 9)
        )
        grid = torch.stack(
            torch.meshgrid(*[torch.fft.fftfreq(8) * 8] * 3, indexing="ij")
        )
        self.register_buffer(
            "band", grid.square().sum(0).sqrt().round().long().clamp(max=8)
        )
        self.register_buffer(
            "multiplicity", torch.bincount(self.band.flatten(), minlength=9).float()
        )

    def mixture(self, g, prev, l):
        inp = torch.cat((g, g - prev, pool_summary(l)), 1)
        params = self.macro(inp).unflatten(1, (self.k, -1))
        logits = params[:, :, 0]
        means, logsd, factor = params[:, :, 1:].split(
            (self.d, self.d, self.d * self.r), 2
        )
        sd = F.softplus(logsd) + 0.035
        factors = factor.unflatten(-1, (self.d, self.r)) / self.r**0.5
        return logits, torch.distributions.LowRankMultivariateNormal(
            means, factors, sd.square()
        )

    def drift(self, x, prev, g, next_g):
        inp = torch.cat((x, x - prev, adjacent(x)), 1)
        a, b = self.film(torch.cat((g, next_g - g), 1)).chunk(2, 1)
        h = F.silu(self.inp(inp))
        h = h + F.silu(
            self.one(h) * (1 + a[:, :, None, None, None]) + b[:, :, None, None, None]
        )
        h = h + F.silu(self.two(h))
        mu = x + self.local(h)
        # Per-channel spectral innovation standard deviations estimated conditionally from train.
        sig = (
            F.softplus(
                self.sigma(torch.cat((g, next_g - g, pool_summary(x)), 1)).reshape(
                    -1, self.c, 9
                )
            )
            + 0.01
        )
        return mu, sig

    def draw(self, x, prev, g, next_g):
        mu, sig = self.drift(x, prev, g, next_g)
        eps = torch.fft.fftn(torch.randn_like(mu), dim=(2, 3, 4), norm="ortho")
        noise = torch.fft.ifftn(
            eps * sig[:, :, self.band], dim=(2, 3, 4), norm="ortho"
        ).real
        return normalize_field(mu + noise)[0]


def load_data(cfg):
    tech, out = paths(cfg)
    out.mkdir(parents=True, exist_ok=True)
    arrays = []
    sources = []
    for s in cfg["training"]:
        with h5py.File(tech / "encoded" / f"{s}.h5") as f:
            np.testing.assert_allclose(f["time"][:], np.arange(300) * 0.4)
            sources.append((s, f.attrs["source_sha256"], f.attrs["encoder_sha256"]))
            arrays.append(torch.from_numpy(f["z"][:]).cuda())
    if (
        len(set(row[1] for row in sources)) != len(sources)
        or len(set(row[2] for row in sources)) != 1
    ):
        raise ValueError("Slow-state training identity error")
    raw = torch.cat(arrays)
    del arrays
    rep = learn_slow(raw, cfg)
    vals = []
    for piece in raw.flatten(0, 1).split(128):
        vals.append(slow(piece, rep).half())
    vals = torch.cat(vals).reshape(*raw.shape[:2], cfg["channels"], 8, 8, 8)
    del raw
    glob = []
    for chunk in vals.flatten(0, 1).split(128):
        l, g = normalize_field(chunk)
        glob.append(g)
        chunk.copy_(l)
    g = torch.cat(glob).reshape(*vals.shape[:2], -1)
    scale, mean = torch.std_mean(g, (0, 1))
    g = (g - mean) / scale
    starts = torch.arange(g.shape[1] - cfg["macro"], device=g.device)
    deltas = (
        g[:, starts[:, None] + torch.tensor(cfg["knots"], device=g.device)]
        - g[:, starts, None]
    ).flatten(2)
    std, avg = torch.std_mean(deltas, (0, 1))
    stats = dict(
        g_scale=scale,
        g_mean=mean,
        inc_scale=std.clamp_min(0.001),
        inc_mean=avg,
        lo=g.amin((0, 1)) - 0.5,
        hi=g.amax((0, 1)) + 0.5,
    )
    return vals, g, rep, stats, sources


def spectral_loss(net, prediction, sd, target):
    residual = torch.fft.fftn(target - prediction, dim=(2, 3, 4), norm="ortho")
    sig = sd[:, :, net.band]
    return (residual.abs().square() / (2 * sig.square()) + sig.log()).mean()


def train_step(net, l, g, stats, cfg, step):
    batch = cfg["batch"]
    size = cfg["macro"]
    p = torch.randint(len(g), (batch,), device=g.device)
    t = torch.randint(g.shape[1] - size, (batch,), device=g.device)
    t[: batch // 8] = 0
    a = g[p, t]
    old = (t - size).clamp_min(0)
    old = torch.where(torch.rand(batch, device=g.device) < 0.2, t, old)
    x = l[p, t].float()
    logits, dist = net.mixture(a, g[p, old], x)
    diff = (
        g[p[:, None], t[:, None] + torch.tensor(cfg["knots"], device=g.device)]
        - a[:, None]
    ).flatten(1)
    target = (diff - stats["inc_mean"]) / stats["inc_scale"]
    glob = (
        -torch.logsumexp(
            logits.log_softmax(-1) + dist.log_prob(target[:, None]), -1
        ).mean()
        / target.shape[-1]
    )
    prev = l[p, torch.where(old == t, t, (t - 1).clamp_min(0))].float()
    # Optimize one-step spectral likelihood (including low-k coherences) and a sampled four-transition energy score.
    nxt = g[p, t + 1]
    loc = spectral_loss(net, *net.drift(x, prev, a, nxt), l[p, t + 1].float())
    path = 0.0
    if step % 4 == 0:
        p, t = p[: batch // 2], t[: batch // 2]
        n = len(p)
        first = x[:n].repeat(2, 1, 1, 1, 1)
        past = prev[:n].repeat(2, 1, 1, 1, 1)
        for j in range(4):
            ga = g[p, t + j].repeat(2, 1)
            gb = g[p, t + j + 1].repeat(2, 1)
            future = net.draw(first, past, ga, gb)
            past, first = first, future
        v, w = first.chunk(2)
        truth = l[p, t + 4].float()

        def distance(left, right):
            point = (left - right).square().mean((1, 2, 3, 4)).clamp_min(1e-9).sqrt()
            coarse = (
                (adjacent(left) - adjacent(right))
                .square()
                .mean((1, 2, 3, 4))
                .clamp_min(1e-9)
                .sqrt()
            )
            return point + coarse

        path = (0.5 * (distance(v, truth) + distance(w, truth) - distance(v, w))).mean()
    return glob + loc + 0.5 * path, glob, loc


@torch.no_grad()
def simulate(net, x0, length, stats, cfg):
    """Free evolution from one local field per draw. No future or empirical state is queried."""
    local, unscaled = normalize_field(x0)
    g = (unscaled - stats["g_mean"]) / stats["g_scale"]
    prev = local
    past = g
    result = [x0.float()]
    while len(result) < length:
        logits, dist = net.mixture(g, past, local)
        choice = torch.multinomial(logits.softmax(-1), 1)
        sample = dist.sample()[torch.arange(len(g), device=g.device), choice[:, 0]]
        delta = (sample * stats["inc_scale"] + stats["inc_mean"]).reshape(
            len(g), len(cfg["knots"]), -1
        )
        origin = g
        anchors = (origin[:, None] + delta).clamp(min=stats["lo"], max=stats["hi"])
        left = g
        for j, right in enumerate(anchors.unbind(1)):
            first = 0 if j == 0 else cfg["knots"][j - 1]
            width = cfg["knots"][j] - first
            for step in range(1, width + 1):
                target = left + (right - left) * (step / width)
                new = net.draw(local, prev, g, target)
                result.append(restore_field(new, target, stats))
                prev, local = local, new
                g = target
                if len(result) == length:
                    return torch.stack(result, 1)
            left = right
        past = origin
    return torch.stack(result, 1)


@torch.no_grad()
def train_check(model, l, g, stats, cfg):
    # Predeclared thin training-only census in the latent coordinates. No physical labels.
    ids = torch.arange(0, len(g), 13, device=g.device)
    out = {}
    for offset, horizon in ((0, 300), (100, 33), (200, 33)):
        launch = restore_field(l[ids, offset].float(), g[ids, offset], stats)
        forecast = simulate(model, launch.repeat_interleave(4, 0), horizon, stats, cfg)
        truth = restore_field(
            l[ids, offset + horizon - 1].float(), g[ids, offset + horizon - 1], stats
        )
        end = forecast[:, -1].reshape(len(ids), 4, *truth.shape[1:])
        mean = end.mean(1)
        out[str(offset)] = dict(
            field_mse=(mean - truth).square().mean().item(),
            persistence_mse=(launch - truth).square().mean().item(),
            final_global_mean_bias=(mean - truth).mean((0, 2, 3, 4)).tolist(),
            final_global_variance_ratio=(
                end.mean((-1, -2, -3)).flatten(0, 1).var(0)
                / truth.mean((-1, -2, -3)).var(0).clamp_min(0.00001)
            ).tolist(),
            truth_local_r=F.cosine_similarity(
                (mean - mean.mean((2, 3, 4), keepdim=True)).flatten(2),
                (truth - truth.mean((2, 3, 4), keepdim=True)).flatten(2),
                dim=2,
            )
            .mean(0)
            .tolist(),
        )
    return out


def fit(cfg):
    tech, out = paths(cfg)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("highest")
    l, g, rep, stats, sources = load_data(cfg)
    net = SlowKinetics(cfg).cuda()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    start_step = 0
    recovery = out / "last.pt"
    if recovery.exists():
        old = torch.load(recovery, map_location="cuda", weights_only=False)
        if old["sources"] != sources or old["config_sha256"] != sha(Path(RECIPE)):
            raise ValueError("Slow-state recovery belongs to another cohort or recipe")
        net.load_state_dict(old["weights"])
        ema.load_state_dict(old["ema"])
        opt.load_state_dict(old["optimizer"])
        torch.cuda.set_rng_state(old["rng"].cpu())
        start_step = old["step"]
    with make_tracker(cfg, output_dir=out, run_id=cfg["run_id"]) as tracker:
        step = start_step
        for step in range(start_step + 1, cfg["steps"] + 1):
            loss, glob, loc = train_step(net, l, g, stats, cfg, step)
            if not loss.isfinite():
                raise ValueError(f"Nonfinite slow-field training at {step}")
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            torch._foreach_lerp_(
                list(ema.parameters()),
                [p.detach() for p in net.parameters()],
                max(1 - cfg["ema"], 1 / step),
            )
            if step % 50 == 0:
                tracker.log(
                    dict(
                        slow_global_nll=float(glob.detach()),
                        slow_local_spectral_nll=float(loc.detach()),
                    ),
                    step=step,
                )
            if step % 500 == 0:
                print(step, float(loss.detach()), flush=True)
                save_torch(
                    recovery,
                    dict(
                        step=step,
                        ema=ema.state_dict(),
                        weights=net.state_dict(),
                        optimizer=opt.state_dict(),
                        rng=torch.cuda.get_rng_state(),
                        sources=sources,
                        config_sha256=sha(Path(RECIPE)),
                    ),
                )
        ck = out / "final.pt"
        save_torch(
            ck,
            dict(
                ema=ema.state_dict(),
                representation=rep,
                stats=stats,
                sources=sources,
                steps=step,
            ),
        )
        save_json(
            out / "fit.json",
            dict(
                sha256=sha(ck),
                steps=step,
                sources=sources,
                parents=len(l),
                tica_eigenvalues=rep["eigenvalues"].tolist(),
                config_sha256=sha(Path(RECIPE)),
            ),
        )
        save_json(out / "train-rollout.json", train_check(ema, l, g, stats, cfg))
        tracker.summary(dict(train_parents=len(l), steps=step))


def load_fit(cfg):
    _, out = paths(cfg)
    receipt = load_config(out / "fit.json")
    if sha(out / "final.pt") != receipt["sha256"]:
        raise ValueError("Slow-state checkpoint changed")
    return torch.load(out / "final.pt", map_location="cuda", weights_only=True), receipt


def probe(cfg):
    tech, out = paths(cfg)
    ck, fit = load_fit(cfg)
    directory = out / "readout"
    directory.mkdir(parents=True, exist_ok=True)
    values = []
    targets = []
    sources = []
    for tag, mdsha, encsha in ck["sources"]:
        with h5py.File(tech / "encoded" / f"{tag}.h5") as f:
            if (f.attrs["source_sha256"], f.attrs["encoder_sha256"]) != (mdsha, encsha):
                raise ValueError(f"Slow readout source changed: {tag}")
            raw = torch.from_numpy(f["z"][:]).flatten(0, 1).cuda()
            values.extend(
                slow(chunk, ck["representation"]).half() for chunk in raw.split(128)
            )
            targets.append(torch.from_numpy(f["target"][:]).flatten(0, 1).cuda())
            sources.append(dict(shard=tag, sha256=mdsha))
    torch.manual_seed(cfg["seed"] + 1)
    x = torch.cat(values)
    y = torch.cat(targets)
    fitcfg = dict(
        width=cfg["width"],
        epochs=cfg["readout_epochs"],
        batch=cfg["readout_batch"],
        lr=0.001,
        seed=cfg["seed"] + 1,
    )
    head, history = fit_probe_arrays(x, y, fitcfg)
    save_torch(directory / "readout.pt", head.state_dict())
    with torch.no_grad():
        pred = torch.cat([head(v) for v in x[::17].split(128)])
        truth = y[::17].float()
        a = pred[:, 0].flatten(1)
        b = truth[:, 0].flatten(1)
        nonempty = b.sum(-1) > 0
        r = F.cosine_similarity(
            (a - a.mean(-1, keepdim=True))[nonempty],
            (b - b.mean(-1, keepdim=True))[nonempty],
        ).mean()
    # Distance between and accuracy of train-encoded frames, a descriptive in-sample check only.
    save_json(
        directory / "fit.json",
        dict(
            sha256=sha(directory / "readout.pt"),
            width=cfg["width"],
            encoder_sha256=encsha,
            train_sources=sources,
            parents=fit["parents"],
            history=history,
            train_decimated_spatial_r=r.item(),
            train_decimated_mass_mae=(a.sum(1) - b.sum(1)).abs().mean().item(),
            representation_sha256=fit["sha256"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=RECIPE)
    p.add_argument("stage", choices=("fit", "probe"))
    args = p.parse_args()
    (fit if args.stage == "fit" else probe)(
        load_config(args.config, resolve_tokens=True)
    )
