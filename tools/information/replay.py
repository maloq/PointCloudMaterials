"""Audit only: bypass the step, re-encode genuine rolling histories and measure the resulting spectrum."""

import torch
import pandas as pd
import numpy as np
from tools.information.noise import (
    batch,
    scalar,
    spectrum,
    summarize,
    CHECK,
    ROOT,
    SEEDS,
    pair,
    native,
)


@torch.inference_mode()
def replay(model, x, pitch, seed):
    torch.manual_seed(seed)
    # One new real observation each step, with 15 fields retained in the input history.
    frames = x.unfold(1, 16, 1).movedim(-1, 2)[:, 1:]
    assert frames.shape[1:3] == (80, 16)
    common = torch.randn(len(x), 1, 512, sum(model.cfg.layout), device=x.device)
    runs = []
    for block in frames.split(8, dim=1):
        history = block.flatten(0, 1)
        p = pitch.repeat_interleave(block.shape[1])
        rng = torch.cuda.get_rng_state(x.device)
        mean = model.initialize(history, p, sample=False)[0]
        sample = model.initialize(history, p, sample=True)[0]
        end = torch.cuda.get_rng_state(x.device)
        # Reconstruct the two draws using the same ordering as HistoryEncoder.forward.
        torch.cuda.set_rng_state(rng, x.device)
        torch.randn_like(sample.env)
        eps = torch.randn_like(sample.z)
        torch.cuda.set_rng_state(end, x.device)
        # Rebuild sigma with the encoder hook instead of division by a noisy component.
        x0 = model.normalize(history)
        enc = model.encoder
        short, wide = x0[..., 4:].unbind(-2)
        obs = torch.cat([x0[..., :4].flatten(-2), enc.invariants((short, wide))], -1)
        stats = enc.initial(torch.cat([obs[:, -1], obs.mean(1), obs[:, -1] - obs[:, 0]], -1))
        d = model.cfg.scalars
        ls, le = stats[..., d : 2 * d], stats[..., 2 * d :]
        sigma = (
            -2.0
            + 3.0 * torch.cat([ls, enc.expand(le.unflatten(-1, (-1, 6))).flatten(-2)], -1).tanh()
        ).exp()
        torch.testing.assert_close(mean.z + eps * sigma, sample.z, atol=2.0e-5, rtol=2.0e-5)
        shared = mean.z + common.expand(-1, block.shape[1], -1, -1).flatten(0, 1) * sigma
        y = model.decode(mean._replace(z=torch.stack([mean.z, sample.z, shared], 1)))
        runs.append(scalar(y).unflatten(0, (len(x), block.shape[1])))
    return torch.cat(runs, 1)


@torch.inference_mode()
def run():
    files = {}
    for p in sorted((ROOT / "check").glob("*.npz")):
        with np.load(p) as z:
            if z["blind"]:
                files.setdefault(str(z["material"]) == "LJ", []).append(p)
    assert len(files[True]) == 32 and len(files[False]) == 52
    for tag in ("native", "hard_all", "all"):
        dest = CHECK / f"replay_{tag}.csv"
        if dest.exists():
            continue
        results = []
        for seed in SEEDS:
            lj = tag == "native"
            model = (native.get(tag, seed) if lj else pair(tag, seed))[0]
            paths = files[lj]
            for j in range(0, len(paths), 6):
                x, pitch, _, attrs = batch(paths[j : j + 6])
                y = replay(model, x, pitch, seed + j)
                for k, kind in enumerate(("mean", "iid", "common")):
                    s = spectrum(y[:, :, k][:, None])
                    results.extend(
                        summarize(
                            s,
                            attrs,
                            model=tag,
                            fit=seed,
                            kind=kind,
                            history=1.6,
                            history_fields=16,
                            step=0.1,
                            steps=80,
                            horizon=8.0,
                            unit="tau" if lj else "ps",
                        )
                    )
            print("REPLAY", tag, seed, flush=True)
        pd.DataFrame(results).to_csv(dest, index=False)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.18)
    run()
