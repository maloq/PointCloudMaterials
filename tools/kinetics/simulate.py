"""Free holds. The only model inputs are the initial history and the spatial scale."""

import argparse
from pathlib import Path
import numpy as np
import torch
from fibwm import timing, STEP_PS
from fibwm.data import load
from fibwm.train import restore
from fibwm.simulate import simulate, validate_test
from fibwm.collective import restore_collective
from ttt.evaluate import angular
from ttt.meter import restore_meter


def histories(mat, ck, group):
    h = ck["history_fields"]
    parents = {a["seed"]: a for a in ck["sources"]}
    if group == "alltrain":
        paths = sorted(Path("prefix", "train", mat).glob("*/fields.npz"))
    elif group in ("train", "pilot"):
        split = "train" if group == "train" else "test"
        paths = sorted(Path("panel", mat, split).glob("*/fields.npz"))
    else:
        paths = sorted(Path("continuous", group, mat).glob("*/fields.npz"))
    batch = []
    for p in paths:
        obs, a, t = load(p)
        if a["n_atoms"] != 2048:
            continue
        if group == "alltrain":
            assert a["split"] == "train" and a["history_fields"] == h
        elif group == "train":
            if a["seed"] not in parents:
                continue
            assert a["split"] == "train" and all(
                a[k] == parents[a["seed"]][k] for k in ("source", "pitch_r0", "history_fields")
            )
        else:
            validate_test(a, ck)
        batch.append((obs[0, :h], a, t[0, : h + 1]))
    assert len(batch) > 0 and len(set(a["seed"] for _, a, _ in batch)) == len(batch)
    return batch


@torch.inference_mode()
def run(path, group, draws, seed, slow_path=None):
    model, ck = restore(path / "weights.pt", "cuda")
    sources = ck["sources"]
    meter = restore_meter("study/meter-joint.pt", sources, "cuda")
    dest = path / "holds" / group
    slow = None
    if slow_path is not None:
        slow, sc = restore_collective(slow_path / "weights.pt", "cuda", path / "weights.pt")
        assert sc["history_fields"] == ck["history_fields"]
        dest = slow_path / ("local-" + path.name) / "holds" / group
    dest.mkdir(exist_ok=True, parents=True)
    for mat in ("Ni", "Al"):
        output = dest / (mat + ".npz")
        if output.exists():
            with np.load(output) as old:
                assert old["draws"] == draws and old["draw_seed"] == seed
            continue
        cases = histories(mat, ck, group)
        if slow is not None:
            slow_parents = {a["seed"] for a in sc["sources"]}
            assert all(
                (a["seed"] in slow_parents) == (group in ("train", "alltrain")) for _, a, _ in cases
            )
        if group == "alltrain" and slow is None:
            raise ValueError("alltrain is the larger collective training set")
        h = ck["history_fields"]
        steps = (2000 if mat == "Ni" else 1000) - h
        torch.manual_seed(seed)
        values = []
        for start in range(0, len(cases), max(1, 128 // draws)):
            chunk = cases[start : start + max(1, 128 // draws)]
            x = torch.tensor(np.stack([v for v, a, t in chunk]), device="cuda").float()
            pitch = torch.tensor([a["pitch_r0"] for v, a, t in chunk], device="cuda")
            assert len({a["side"] for v, a, t in chunk}) == 1
            phases, amps, ops = [], [], []
            rates = {}
            for y, rs, env, r in simulate(
                model,
                x,
                pitch,
                steps,
                draws=draws,
                chunk=32,
                collective=slow,
                collective_rates=rates,
                collective_seed=(seed ^ 0x5854) + start,
            ):
                phases.append((meter(y, 2048)[..., 1].sum(-1) / 2048).cpu())
                amps.append(angular(y).norm(dim=-1).mean(-1).cpu())
                ops.append(r.cpu())
            values.append(
                [torch.cat(arr, dim=2).numpy() for arr in (phases, amps, ops)]
                + [rs.cpu().numpy(), env.cpu().numpy()]
                + [v.cpu().numpy() for v in rates.values()]
            )
        f, amp, rate, initial, context, *global_rates = [np.concatenate(g) for g in zip(*values)]
        assert all(np.isfinite(a).all() for a in (f, amp, rate, initial, context))
        with output.with_suffix(".tmp").open("wb") as stream:
            np.savez(
                stream,
                **timing(h, steps),
                time_ps=np.arange(1, steps + 1) * STEP_PS,
                collective=str(slow_path or ""),
                **dict(zip(rates, global_rates)),
                parents=[a["seed"] for v, a, t in cases],
                source=[a["source"] for v, a, t in cases],
                md_step_ps=[a["md_step_ps"] for v, a, t in cases],
                history_ticks=np.stack([t for v, a, t in cases]),
                draws=draws,
                draw_seed=seed,
                group=group,
                generated=f,
                amp=amp,
                op_bpc_step=rate,
                state_bpc=initial,
                env_bits=context,
            )
        output.with_suffix(".tmp").replace(output)
        print(path, group, mat, f.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument(
        "--group",
        nargs="+",
        choices=["train", "alltrain", "pilot", "dev", "blind"],
        default=["train", "pilot"],
    )
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--slow", type=Path)
    p.add_argument("--seed", type=int, default=2681)
    args = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.29)
    for path in args.models:
        for group in args.group:
            run(path, group, args.draws, args.seed, args.slow)
