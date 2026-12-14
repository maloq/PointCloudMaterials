"""Paired Monte Carlo repeats on the same weights and same 37 eight-ps windows."""

import sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from fibwm import timing
from tools.spatial.score import FITS
from tools.spatial.retention import TRACE, OBS, batch_tensors, blocks, trajectory
from tools.spatial.trace import (
    DRAWS,
    SEED,
    MAPS,
    MeanControl,
    windows,
    read_checkpoints,
    observed,
    score,
    fraction,
)

N = 80
# The original seed is used only to validate the replay, never to estimate uncertainty.
REPLAY = SEED + N
SEEDS = tuple(range(73101, 73111))
OUT = TRACE / "report"


@torch.inference_mode()
def repeat(mode):
    rows = []
    parents = None
    for fit in FITS:
        model, ck, slow, sc, meter, weights, _ = read_checkpoints(fit)
        operator = MeanControl(model, mode)
        _, cases, horizon, stop, bs, chunk = next(windows(str(N), ck))
        assert stop == N and len(cases) == 37
        current = [a["seed"] for _, a, _ in cases]
        if parents is None:
            parents = current
        assert parents == current
        sources = {r["seed"] for r in ck["sources"] + sc["sources"]}
        assert not {r["seed"] for _, r, _ in cases} & sources
        batches = []
        for start in range(0, len(cases), bs):
            batch = cases[start : start + bs]
            x, pitch = batch_tensors(batch)
            batches.append((start, x, pitch, observed(batch)))
        for seed in (REPLAY, *SEEDS):
            torch.manual_seed(seed)
            for start, x, pitch, truth in batches:
                q = x[..., 1, OBS].mean(1)
                maps = []
                errors = []
                k = 0
                for state, y, _, _ in trajectory(
                    operator, slow, x, pitch, horizon, chunk, (seed ^ 0x5854) + start
                ):
                    j = k + y.shape[1]
                    if k == 0 or k <= N < j:
                        at = 0 if k == 0 else N
                        ix = slice(at - k, at - k + 1)
                        selected = state._replace(z=state.z[:, ix])
                        m, _, e = score(
                            blocks(model, selected, y[:, ix]),
                            y[:, ix],
                            meter,
                            weights[at : at + 1],
                            q,
                            truth,
                            DRAWS,
                        )
                        maps.append(m[:, 0])
                        errors.append(e[:, 0])
                    k = j
                assert len(maps) == 2 and k == horizon + 1
                rows.append((seed, fit, start, maps, errors))
            print(mode, fit, seed, flush=True)
    records = []
    for seed in (REPLAY, *SEEDS):
        for start, x, _, truth in batches:
            part = [r for r in rows if r[0] == seed and r[2] == start]
            assert tuple(r[1] for r in part) == FITS
            m = torch.stack([torch.stack(r[3], 1) for r in part]).mean(0)
            r2 = 1 - torch.stack([torch.stack(r[4], 1) for r in part]).mean(0)
            cap = fraction(m, truth[:, None, None, :])
            history = fraction(x[..., 1, OBS].mean(1).norm(dim=-1), truth)
            for i, (_, attrs, _) in enumerate(cases[start : start + bs]):
                records.append(
                    dict(
                        seed=seed,
                        mode=mode,
                        parent=attrs["seed"],
                        fits=len(FITS),
                        draws=DRAWS,
                        **timing(16, N),
                        input_order=history[i].item(),
                        initial=cap[i, 0, MAPS.index("latent_probe")].item(),
                        latent=cap[i, 1, MAPS.index("latent_probe")].item(),
                        decoded=cap[i, 1, MAPS.index("decoded_probe")].item(),
                        meter=cap[i, 1, MAPS.index("meter")].item(),
                        r2_latent=r2[i, 1, 1].item(),
                        r2_decoded=r2[i, 1, 3].item(),
                    )
                )
    OUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(records).to_csv(OUT / f"repeat_{mode}.csv", index=False, float_format="%.9g")


def summarize():
    stages = pd.read_csv(OUT / "stages.csv")
    stages = stages[(stages.window == str(N)) & (stages.stage == "onset")]
    data = {}
    for mode in ("full", "mean_steps"):
        d = pd.read_csv(OUT / f"repeat_{mode}.csv")
        ref = stages[stages.condition == mode].set_index("parent").sort_index()
        replay = d[d.seed == REPLAY].set_index("parent").sort_index()
        assert replay.index.equals(ref.index) and len(ref) == 37
        for col, field in (
            ("latent", "cap_latent_probe"),
            ("decoded", "cap_decoded_probe"),
            ("meter", "cap_meter"),
            ("input_order", "input_order"),
            ("r2_latent", "r2_latent_order"),
            ("r2_decoded", "r2_decoded_order"),
        ):
            np.testing.assert_allclose(replay[col], ref[field], atol=2.0e-6)
        runs = d[d.seed != REPLAY].set_index(["seed", "parent"]).sort_index()
        target = pd.MultiIndex.from_product([SEEDS, ref.index], names=["seed", "parent"])
        assert runs.index.equals(target)
        data[mode] = runs
    full = data["full"]
    steps = data["mean_steps"]
    np.testing.assert_allclose(full.initial, steps.initial, atol=1e-6)
    differences = dict(
        propagation=full.latent - full.initial,
        decoder=full.decoded - full.latent,
        readout=full.meter - full.decoded,
        mean_steps=steps.meter - full.meter,
        vs_history=steps.meter - full.input_order,
        delta_r2=steps.r2_decoded - full.r2_decoded,
    )
    paired = pd.DataFrame(differences)
    scores = paired.groupby("seed").mean()
    melts = paired.groupby("parent").mean()
    rng = np.random.default_rng(815)
    idx = rng.integers(len(SEEDS), size=(5000, len(SEEDS)))
    melt_idx = rng.integers(len(melts), size=(10000, len(melts)))
    result = []
    for col in scores:
        v = scores[col].to_numpy()
        lo, hi = np.quantile(v[idx].mean(1), [0.025, 0.975])
        a, b = np.quantile(melts[col].to_numpy()[melt_idx].mean(1), [0.025, 0.975])
        result.append(
            dict(
                metric=col,
                delta=v.mean(),
                lo=lo,
                hi=hi,
                positive=(v > 0).sum(),
                negative=(v < 0).sum(),
                n=len(v),
                p_w=wilcoxon(v).pvalue,
                n_melts=len(melts),
                melt_lo=a,
                melt_hi=b,
            )
        )
    scores.to_csv(OUT / "by_seed.csv", float_format="%.9g")
    pd.DataFrame(result).to_csv(OUT / "seed_stats.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    if sys.argv[1] == "summarize":
        summarize()
    else:
        torch.cuda.set_per_process_memory_fraction(0.29)
        repeat(sys.argv[1])
