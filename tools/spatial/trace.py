"""Audit existing trajectories at every saved step. No feedback from audit targets."""

from pathlib import Path
import numpy as np
import torch
from fibwm import timing, STEP_PS
from fibwm.data import check_clock
from tools.spatial.replay import load_fit, DRAWS, SEED, ROOT, output
from tools.spatial.retention import (
    TRACE,
    OBS,
    blocks,
    statistics,
    trajectory,
    relative_error,
    batch_tensors,
)
from tools.kinetics.simulate import histories

MAPS = ("fast", "memory", "decoded", "meter", "latent_probe", "decoded_probe")
CHANNELS = ("latent_vector", "latent_order", "decoded_vector", "decoded_order")
GROW = ROOT / "growing"


class MeanControl:
    """Intervene on z only. Always consume the original draws to keep paired paths aligned."""

    def __init__(self, model, condition):
        if condition not in ("full", "local", "mean_start", "mean_steps"):
            raise ValueError(condition)
        self.condition = condition
        self.model = model
        self.cfg = model.cfg
        self.decode = model.decode

    def initialize(self, x, pitch, *, sample=True):
        state, r, c = self.model.initialize(x, pitch, sample=sample)
        if sample and self.condition == "mean_start":
            deterministic, _, _ = self.model.initialize(x, pitch, sample=False)
            state = state._replace(z=deterministic.z)
        return state, r, c

    def step(self, state, *, sample=True, driving=None):
        nxt, r = self.model.step(state, sample=sample, driving=driving)
        if sample and self.condition == "mean_steps":
            nxt, _ = self.model.step(state, sample=False, driving=driving)
        return nxt, r


def fraction(scores, mass):
    """Top 51 out of 512, with fractional weight at the cutoff."""
    count = round(scores.shape[-1] * 0.1)
    threshold = scores.topk(count, dim=-1, sorted=True).values[..., -1:]
    high = scores > threshold
    eq = scores == threshold
    frac = (count - high.sum(-1, keepdim=True)) / eq.sum(-1, keepdim=True).clamp_min(1)
    return ((high + frac * eq) * mass).sum(-1)


def observed(batch):
    result = []
    for _, a, t in batch:
        with np.load(GROW / "md" / f"{a['seed']}.npz") as r:
            assert r["source"] == a["source"] and r["seed"] == a["seed"]
            at = int(r["event30"])
            v = r["map30"] if at > 0 else np.zeros(512, dtype=np.float32)
            result.append(v / max(v.sum(), 1.0))
    return torch.tensor(np.stack(result), device="cuda")


def read_checkpoints(fit):
    model, ck, slow, sc, meter, _ = load_fit(fit)
    with np.load(TRACE / "probes" / f"{fit}.npz") as r:
        assert set(r["parents"]) == {a["seed"] for a in sc["sources"]}
        assert r["fit"] == fit and r["history_fields"] == 16
        np.testing.assert_allclose(np.diff(r["time_ps"]), STEP_PS, atol=1.0e-10)
        weights = torch.tensor(r["weights"], device="cuda")
        center = torch.tensor(r["center"], device="cuda")
    return model, ck, slow, sc, meter, weights, center


def score(pair, y, meter, w, q, truth, draws):
    grams = statistics(pair, q.repeat_interleave(draws, 0))
    ratio = relative_error(grams.double(), w).flatten(-2)
    coef = w.float()
    if coef.ndim == 3:
        coef = coef[None]
    # Scalar probe predictions use the same trained linear weights as the
    # centered reconstruction test. A site-independent offset cannot affect ranks.
    rms = [v.norm(dim=-1) for v in pair]
    fitted = [(rms[i] * coef[None, :, i, 1, :, None]).sum(2) for i in range(2)]
    phase = meter(y, 2048)[..., 2]
    predictions = torch.stack(
        (rms[0][:, :, 0], rms[0][:, :, 1], rms[1][:, :, 1], phase, *fitted), dim=-2
    )
    count = len(q)
    maps = predictions.unflatten(0, (count, draws))
    typical = fraction(maps, truth[:, None, None, None, :]).mean(1)
    return maps.mean(1), typical, ratio.unflatten(0, (count, draws)).mean(1)


def windows(test, ck):
    if test == "free":
        for mat, n in (("Ni", 1984), ("Al", 984)):
            for group in ("blind", "dev"):
                yield SEED, histories(mat, ck, group), n, n, 16, 32
        return
    lead = int(test)
    cases = []
    for path in sorted((GROW / "histories").glob("*.npz")):
        with np.load(path) as h, np.load(GROW / "md" / path.name) as a:
            if f"x{lead}" not in h:
                continue
            assert h["source"] == a["source"] and h["seed"] == a["seed"]
            k = int(a["event30"]) - lead
            assert k >= 0
            ticks = h[f"ticks{lead}"]
            np.testing.assert_array_equal(ticks, a["ticks"][k : k + 17])
            check_clock(a["ticks"][k : k + 17 + lead], float(a["md_step_ps"]))
            attrs = {key: a[key].item() for key in ("seed", "pitch_r0", "source", "md_step_ps")}
            cases.append((h[f"x{lead}"], attrs, ticks))
    # Preserve the RNG sequence of the original near-event run including its
    # extra five ps. Only the observations through the onset are scored.
    yield SEED + lead, cases, lead + 50, lead, 12, 16


def verify(meta, ticks, fit, test, maps):
    key = meta["seed"]
    with np.load(GROW / "md" / f"{key}.npz") as md:
        check_clock(md["ticks"], meta["md_step_ps"])
        if test == "free":
            np.testing.assert_array_equal(md["ticks"][:17], ticks)
            assert len(md["ticks"]) == maps.shape[0] + 15
            with np.load(ROOT / "free" / str(fit) / f"{key}.npz") as r:
                np.testing.assert_array_equal(r["history_ticks"], ticks)
                np.testing.assert_allclose(
                    maps[2:, 3], r["fields"][..., 1], rtol=3.0e-5, atol=3.0e-6
                )
        else:
            with np.load(GROW / "near" / str(fit) / test / f"{key}.npz") as r:
                np.testing.assert_array_equal(r["history_ticks"], ticks)
                np.testing.assert_allclose(
                    maps[-1, 3], r["fields"][0, :, 1], rtol=3.0e-5, atol=3.0e-6
                )


@torch.inference_mode()
def run(fit, test, condition):
    model, ck, slow, sc, meter, weights, center = read_checkpoints(fit)
    runner = MeanControl(model, condition)
    seen = set()
    sources = {s["seed"] for s in ck["sources"] + sc["sources"]}
    for rng, cases, horizon, stop, bs, chunk in windows(test, ck):
        torch.manual_seed(rng)
        for start in range(0, len(cases), bs):
            batch = cases[start : start + bs]
            assert not ({a["seed"] for _, a, _ in batch} & sources)
            x, pitch = batch_tensors(batch)
            q = x[..., 1, OBS].mean(1)
            truth = observed(batch)
            state, _, _ = model.initialize(x, pitch, sample=False)
            state = state._replace(z=state.z[:, None])
            y = model.decode(state)
            measurements = [score(blocks(model, state, y), y, meter, center, q, truth, 1)]
            k = 0
            rate = []
            for st, y, r, e in trajectory(
                runner,
                slow if condition != "local" else None,
                x,
                pitch,
                horizon,
                chunk,
                (rng ^ 0x5854) + start,
            ):
                if k <= stop:
                    j = k + y.shape[1]
                    metrics = score(blocks(model, st, y), y, meter, weights[k:j], q, truth, DRAWS)
                    measurements.append(metrics)
                    rate.append(r.mean(1))
                k += y.shape[1]
            assert k == horizon + 1
            maps, individual, error = [
                torch.cat(items, 1)[:, : stop + 2].cpu().numpy() for items in zip(*measurements)
            ]
            rates = torch.cat(rate, 1)[:, : stop + 1].cpu().numpy()
            rc = e.mean(1).cpu().numpy()
            baseline = (
                torch.stack(
                    (
                        q.norm(dim=-1),
                        x[:, -1, :, 1, OBS].norm(dim=-1),
                        meter(x, 2048)[..., 2].mean(1),
                    ),
                    -2,
                )
                .cpu()
                .numpy()
            )
            assert all(np.isfinite(v).all() for v in (maps, individual, error, rates, rc, baseline))
            for i, (_, a, ticks) in enumerate(batch):
                key = a["seed"]
                assert key not in seen
                seen.add(key)
                if condition == "full":
                    verify(a, ticks, fit, test, maps[i])
                output(
                    TRACE / "raw" / condition / test / str(fit) / f"{key}.npz",
                    **timing(16, stop),
                    parent=key,
                    source=a["source"],
                    fit=fit,
                    draws=DRAWS,
                    draw_seed=rng,
                    maps=maps[i],
                    per_draw=individual[i],
                    errors=error[i],
                    rates=rates[i],
                    env_bits=rc[i],
                    baseline=baseline[i],
                    headers=MAPS,
                    channels=CHANNELS,
                    history_ticks=ticks,
                    step_index=np.arange(-1, stop + 1),
                    time_ps=STEP_PS * np.maximum(0, np.arange(-1, stop + 1)),
                )
            print(condition, fit, test, len(seen), flush=True)
    assert len(seen) == {"free": 58, "16": 39, "80": 37}[test]


if __name__ == "__main__":
    import sys

    torch.cuda.set_per_process_memory_fraction(0.29)
    for entry in sys.argv[1:]:
        fit, condition, test = entry.split("-")
        run(int(fit), test, condition)
