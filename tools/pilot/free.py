"""Stress test full holds on all 12 small test melts. No future inputs or PTM."""

import sys
from pathlib import Path
import numpy as np
import torch
from fibwm import timing, STEP_PS
from fibwm.data import load
from fibwm.train import restore
from fibwm.simulate import simulate, validate_test
from ttt.evaluate import angular, table
from ttt.meter import restore_meter

DEVICE = "cuda"
DRAWS = 8


def histories(mat, ck):
    paths = sorted(Path("panel", mat, "test").glob("*/fields.npz"))
    h = ck["history_fields"]
    x, metadata = [], []
    for p in paths:
        obs, a, _ = load(p)
        if a["n_atoms"] != 2048:
            continue
        validate_test(a, ck)
        x.append(obs[0, :h])
        metadata.append(a)
    assert len(x) == 6
    return (
        torch.tensor(np.stack(x), device=DEVICE).float(),
        torch.tensor([a["pitch_r0"] for a in metadata], device=DEVICE),
        metadata,
    )


@torch.inference_mode()
def run(tag):
    root = Path("study") / tag
    if not (root / "finished").exists():
        raise ValueError(f"Unfinished run {tag}")
    model, ck = restore(root / "weights.pt", DEVICE)
    split = tag if tag in ("Ni", "Al") else "joint"
    meter = restore_meter(f"study/meter-{split}.pt", ck["sources"], DEVICE)
    mats = ("Ni", "Al")
    batches = [histories(mat, ck) for mat in mats]
    for mat, (x, p, metadata) in zip(mats, batches):
        dest = root / (mat + "-free.npz")
        if dest.exists():
            continue
        torch.manual_seed(2681)
        n = metadata[0]["n_atoms"]
        steps = (2000 if mat == "Ni" else 1000) - x.shape[1]
        phases, amps, ops = [], [], []
        for y, rs, env, r in simulate(model, x, p, steps, draws=DRAWS):
            phases.append((meter(y, n)[..., 1].sum(-1) / n).cpu())
            amps.append(angular(y).norm(dim=-1).mean(-1).cpu())
            ops.append(r.cpu())
        f, amp, rate = (torch.cat(arr, dim=2).numpy() for arr in (phases, amps, ops))
        assert all(np.isfinite(a).all() for a in (f, amp, rate))
        np.savez(
            dest,
            **timing(x.shape[1], steps),
            time_ps=np.arange(1, steps + 1) * STEP_PS,
            parents=[a["seed"] for a in metadata],
            draws=DRAWS,
            seed=2681,
            generated=f,
            amp=amp,
            op_bpc_step=rate,
            state_bpc=rs.cpu().numpy(),
            env_bits=env.cpu().numpy(),
        )
        print(tag, mat, f.shape, "max", f.max(), "amplitude", amp.min(), amp.max(), flush=True)
    outfile = root / "matched.csv"
    if outfile.exists():
        return
    x = torch.cat([v[0] for v in batches])
    p = torch.cat([v[1] for v in batches])
    meta = sum((v[2] for v in batches), [])
    torch.manual_seed(189)
    state, _, _ = model.initialize(x.repeat_interleave(DRAWS, 0), p.repeat_interleave(DRAWS))
    # Encode the other melt with the SAME random draws in Env-IB so
    # swapping its posterior cannot be confused with resampling noise.
    torch.manual_seed(189)
    other, _, _ = model.initialize(
        x.roll(6, 0).repeat_interleave(DRAWS, 0), p.repeat_interleave(DRAWS)
    )
    variants = {"full": state, "swap_env": state._replace(env=other.env)}
    if model.cfg.memory:
        z = state.z.clone()
        z[..., -model.cfg.layout[-1] :] = 0.0
        variants["reset_memory"] = state._replace(z=z)
    rng = torch.cuda.get_rng_state()
    values = {}
    rows = []
    for mode, s in variants.items():
        torch.cuda.set_rng_state(rng)
        for k, (st, _) in enumerate(model.rollout(s, 160), 1):
            if k not in (1, 8, 16, 80, 160):
                continue
            y = model.decode(st).unflatten(0, (len(meta), DRAWS))
            if mode == "full":
                values[k] = y
            else:
                q = angular(y)
                ref = angular(values[k])

                def rms(t):
                    return t.square().flatten(1).mean(1).sqrt()

                delta = rms(q - ref) / rms(ref).clamp_min(1e-8)
                ens = rms(q.mean(1) - ref.mean(1)) / rms(ref.mean(1)).clamp_min(1e-8)
                change = (
                    (model.normalize(y) - model.normalize(values[k]))
                    .square()
                    .flatten(1)
                    .mean(1)
                    .sqrt()
                )
                for a, d, e, c in zip(meta, delta.tolist(), ens.tolist(), change.tolist()):
                    rows.append(
                        dict(
                            mode=mode,
                            parent=a["seed"],
                            **timing(x.shape[1], k),
                            relative_q6=d,
                            relative_mean_q6=e,
                            scaled_rms=c,
                        )
                    )
        if mode == "full":
            end = torch.cuda.get_rng_state()
        else:
            assert torch.equal(end, torch.cuda.get_rng_state())
    table(outfile, rows)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    for name in sys.argv[1:]:
        run(name)
