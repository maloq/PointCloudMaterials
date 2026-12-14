"""Spectra, conditional ensemble spread, local relaxation and residual predictability."""

import sys
import time
import numpy as np
import pandas as pd
import torch
from fibwm import timing
from fibwm.data import check_clock
from fibwm.collective import measure
from tools.fate.atoms import save
from tools.information.fit import ROOT, SEEDS, pair
from tools.information.simulate import fields, codes
from tools.information import native


OBS = ("q6", "motion", "density")
DRAWS = 4
CHECK = ROOT / "noise"
KEYS = ("material", "parent", "temperature", "blind")
ORIGINS = tuple(range(16, 80, 8))


def scalar(x):
    return torch.stack([x[..., 1, 28:41].norm(dim=-1), x[..., 1, 2], x[..., 0, 1]], -1)


def center(x):
    return x - x.mean(-2, keepdim=True)


def cor(a, b):
    # [parent,draw,time,site,channel], spatial centering per frame.
    a, b = center(a), center(b)
    dims = (2, 3)
    return (
        (a * b).mean(dims)
        / (a.square().mean(dims) * b.square().mean(dims)).clamp_min(1.0e-20).sqrt()
    ).mean(1)


def spectrum(value):
    # First 80 strictly future frames. Internal increments exclude the initialization jump.
    x = center(value)
    delta = x[:, :, 1:] - x[:, :, :-1]
    result = dict(
        rms=x.square().mean((1, 2, 3)).sqrt(),
        increment=delta.square().mean((1, 2, 3)).sqrt(),
        d1=cor(delta[:, :, 1:], delta[:, :, :-1]),
    )
    for lag in (1, 4, 16, 40):
        result[f"acf{lag}"] = cor(x[:, :, lag:], x[:, :, :-lag])
    a = torch.fft.fft(delta, dim=2).abs().square()
    f = torch.fft.fftfreq(len(delta[0, 0]), d=0.1, device=x.device).abs()
    band = a[:, :, (f >= 2.5)].sum((1, 2, 3))
    result["time_high"] = band / a.sum((1, 2, 3)).clamp_min(1.0e-12)
    z = delta.unflatten(-2, (8, 8, 8))
    power = torch.fft.fftn(z, dim=(3, 4, 5)).abs().square().mean((1, 2))
    k = torch.fft.fftfreq(8, device=x.device) * 8
    q = (k[:, None, None].square() + k[None, :, None].square() + k[None, None, :].square()).sqrt()
    high = power[:, q >= 3].sum(1)
    result["space_high"] = high / power.sum((1, 2, 3)).clamp_min(1.0e-12)
    for i in range(5):
        result[f"omega{i}"] = a[:, :, (f >= i) & (f < i + 1)].sum((1, 2, 3)) / a.sum(
            (1, 2, 3)
        ).clamp_min(1.0e-12)
    for i in range(7):
        result[f"wave{i}"] = power[:, (q >= i) & (q < i + 1)].sum(1) / power.sum(
            (1, 2, 3)
        ).clamp_min(1.0e-12)
    return result


def summarize(tensors, attrs, **meta):
    a = torch.stack(list(tensors.values()), -1).cpu().numpy()
    assert np.isfinite(a).all()
    return [
        dict(**h, **meta, channel=key, **dict(zip(tensors, row)))
        for h, m in zip(attrs, a)
        for key, row in zip(OBS, m)
    ]


def initial(model, state, phase):
    op = model.operator
    s, e, m, *_ = state.z.split(model.cfg.layout, -1)
    a, b, near, *_ = state.geometry.neighbors(state.z).split(model.cfg.layout, -1)
    features = torch.cat(
        [s, a, op.invariants((e, b, m, near)), state.env[:, None].expand(-1, len(s[0]), -1)], -1
    )
    speed = op.controls(features).split(op.outputs, -1)[2]
    base = model.cfg.rate_ps * torch.exp(2 * speed[..., model.cfg.scalars + 4].tanh())
    mult = op.log_tempo(state.z)[..., 0].exp()
    extra = torch.broadcast_to(
        torch.as_tensor(op.memory_time(features), device=s.device), (*s.shape[:-1], 6)
    )[..., 4]
    # Before feedback and KL projection. These are commanded relaxation times.
    times = torch.stack([mult, extra, 1 / (base * mult), (1 / base + extra) / mult], -1)
    return (phase.transpose(1, 2) @ times), phase.sum(1)


def rollout(model, slow, x, pitch, labels, seed, *, feedback=True):
    torch.manual_seed(seed)
    b = len(x)
    obs = x[:, :16]
    state, _, _ = model.initialize(obs, pitch)
    durations = None if model.cfg.unified else initial(model, state, labels)
    drive = None
    if slow is not None:
        modes, _, _ = slow.initialize(measure(obs))
        drive = slow.drive(slow.advance(modes, 80)[0]).repeat_interleave(DRAWS, 0)
    # Replicas have identical paid samples and collective forcing. Only local noises vary.
    repeat = lambda t: t.repeat_interleave(DRAWS, 0)
    g = state.geometry
    geo = g._replace(radial=repeat(g.radial), color=repeat(g.color), inner=repeat(g.inner))
    state = state._replace(z=repeat(state.z), env=repeat(state.env), geometry=geo)
    if model.cfg.forcing_share:
        state = state._replace(driver=torch.randn_like(state.z))
    history = []
    for i in range(80):
        state, r = model.step(
            state, driving=drive[:, i] if feedback and drive is not None else None
        )
        history.append(state.z)
    y = model.decode(state._replace(z=torch.stack(history, 1)))
    pred = scalar(y).unflatten(0, (b, DRAWS))
    real = scalar(x[:, 16:])[:, None]
    result = spectrum(pred)
    reference = spectrum(real)
    for lag in (1, 4, 16, 80):
        v = pred[:, :, lag - 1]
        truth = real[:, :, lag - 1]
        spread = v.var(1, unbiased=True).mean(1)
        result[f"spread{lag}"] = spread.sqrt()
        result[f"rmse{lag}"] = (v.mean(1, keepdim=True) - truth).square().mean((1, 2)).sqrt()
        result[f"copy{lag}"] = (scalar(obs[:, -1]) - truth[:, 0]).square().mean(1).sqrt()
    return result, reference, durations


def residual(model, slow, x, pitch, seed):
    # Causal one-step forecasts, always with a fresh history of exactly 16 fields.
    torch.manual_seed(seed + 1)
    b = len(x)
    t = torch.tensor(ORIGINS, device=x.device) + 15
    history = x[:, t[:, None] - torch.arange(15, -1, -1, device=x.device)]
    h = history.flatten(0, 1).repeat_interleave(DRAWS, 0)
    state, _, _ = model.initialize(h, pitch.repeat_interleave(len(t) * DRAWS))
    drive = None
    if slow is not None:
        slow0, _, _ = slow.initialize(measure(h))
        drive = slow.drive(slow.advance(slow0, 1)[0])[:, 0]
    z, _ = model.step(state, driving=drive)

    def avg(v):
        return v.unflatten(0, (b, len(t), DRAWS)).mean(2)

    pred = avg(scalar(model.decode(z)))
    y = scalar(x[:, t + 1])
    now = scalar(x[:, t])
    earlier = scalar(x)
    # Strong current control, including all rotational invariants and paid local features.
    current = torch.cat([fields(x[:, t], model), avg(codes(state.z, model)), pred], -1)
    recent = torch.cat([earlier[:, t - k] for k in (1, 4, 8, 15)] + [scalar(history).mean(2)], -1)
    old = torch.cat(
        [earlier[:, t - k] for k in (16, 24, 31)]
        + [earlier[:, t[:, None] - torch.arange(16, 32, device=x.device)].mean(2)],
        -1,
    )
    # Center every feature within a frame, suppress temperature and global drift.
    design = center(torch.cat([current, recent, old, y - pred, y - now], -1)).flatten(1, 2).double()
    return (design.transpose(1, 2) @ design) / design.shape[1], (
        current.shape[-1],
        recent.shape[-1],
        old.shape[-1],
    )


def batch(files, dev="cuda"):
    rows, fields_list, pitch, weights = [], [], [], []
    for p in files:
        with np.load(p) as z, np.load("fate/phase0/" + p.name) as a:
            assert z["parent"] == a["parent"]
            fields_list.append(z["x"])
            assert z["x"].shape == (96, 512, 2, 44) and len(z["ticks"]) == 97
            if z["material"] == "LJ":
                np.testing.assert_array_equal(z["ticks"], 3100 + 25 * np.arange(97))
                assert z["step_tau"] == 0.1
            else:
                check_clock(z["ticks"], z["md_step_ps"])
            rows.append({k: z[k].item() for k in KEYS})
            pitch.append(float(z["pitch"]))
            weights.append(a["phase"])

    def tensor(v):
        return torch.as_tensor(np.asarray(v), device=dev, dtype=torch.float32)

    return tensor(fields_list), tensor(pitch), tensor(weights), rows


@torch.inference_mode()
def run(lj, tag, fit, files):
    key = ("lj" if lj else "metals") + f"_{tag}_{fit}"
    dest = CHECK / f"{key}.npz"
    if dest.exists():
        return
    if tag.startswith("native"):
        for _ in range(500):
            if native.local_paths(tag, fit)[1].exists():
                break
            time.sleep(5)
        model, ck, slow, sc = native.get(tag, fit)
    else:
        model, ck, slow, sc = pair(tag, fit)
    forbidden = {a["seed"] for a in ck["sources"] + sc["sources"]}
    assert not {int(p.stem) for p in files} & forbidden
    parents, grams, results, times = [], [], [], []
    for j in range(0, len(files), 8):
        x, pitch, w, attrs = batch(files[j : j + 8])
        parents.extend(a["parent"] for a in attrs)
        seed = 218009 + j + fit
        pred, ref, durations = rollout(model, slow, x, pitch, w, seed)
        gram, layout = residual(model, slow, x, pitch, seed)
        grams.append(gram.cpu().numpy())
        meta = dict(
            fit=fit,
            model=tag,
            unit="tau" if lj else "ps",
            step=0.1,
            history=1.6,
            history_fields=16,
            steps=80,
            horizon=8.0,
        )
        results.extend(summarize(pred, attrs, **meta, kind="sim"))
        results.extend(summarize(ref, attrs, **meta, kind="md"))
        mass, counts = (v.cpu().numpy() for v in durations)
        for h, row, n in zip(attrs, mass, counts):
            for i, phase in enumerate(("liquid", "pre", "crystal")):
                if n[i] >= 3:
                    times.append(
                        dict(
                            **meta,
                            **h,
                            phase=phase,
                            atoms=n[i],
                            **dict(zip(["clock", "extra", "fast", "memory"], row[i] / n[i])),
                        )
                    )
    pd.DataFrame(results).to_csv(CHECK / f"{key}_noise.csv", index=False)
    pd.DataFrame(times).to_csv(CHECK / f"{key}_time.csv", index=False)
    matrix = np.concatenate(grams)
    assert np.isfinite(matrix).all()
    save(
        dest,
        gram=matrix,
        parent=parents,
        layout=layout,
        fit=fit,
        model=tag,
        origins=ORIGINS,
        **timing(16, 1, unit="tau" if lj else "ps"),
    )
    print("NOISE", key, len(parents), flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    CHECK.mkdir(parents=True, exist_ok=True)
    lj = sys.argv[1] == "lj"
    files = []
    for p in sorted((ROOT / "check").glob("*.npz")):
        with np.load(p) as z:
            if (str(z["material"]) == "LJ") == lj:
                files.append(p)
    assert len(files) == (64 if lj else 132)
    for name in sys.argv[2:]:
        for seed in SEEDS:
            run(lj, name, seed, files)
    print("END", flush=True)
