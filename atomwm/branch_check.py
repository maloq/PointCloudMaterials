"""Evaluate short-time conditional spread on unmodified phase states, separately from TTT."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import HISTORY, HORIZON, STEP_PS, timing
from .data import load, records
from .forks import FastEAMBatchedGPU, run, verify
from .model import State, center
from .neighbors import image
from .train import restore, sha


def observables(origin, frames):
    box = frames[..., -1:, :1]
    ref = origin[:, None, -1:, :1]
    dq = center(image(frames[..., :-1, :3] / box - origin[:, None, :-1, :3] / ref))
    return dq * box, center(frames[..., :-1, 3:]), (box / ref).log()


def statistics(md, predictions, archived):
    """Mean squared quantities so the same denominator is used for model and MD."""
    result = {}
    for key, raw, sim, reference in zip(("dx", "v", "dl"), md, predictions, archived, strict=True):
        target = raw.mean(1)
        estimate = sim.mean(1)
        errors = {
            "signal": raw.square().mean(1),
            "md_var": raw.var(1),
            "pred_var": sim.var(1),
            "md_archive": (target - reference.squeeze(1)).square(),
            "pred_archive": (estimate - reference.squeeze(1)).square(),
            "mean_mse": (estimate - target).square(),
        }
        for label, obs in errors.items():
            result[key + "_" + label] = obs.flatten(1).mean(1)
    return result


@torch.no_grad()
def check(weights, folder, out, raw_root=Path("."), split="test", draws=8, seed=777):
    if draws < 2:
        raise ValueError("Variance needs multiple replicas")
    model, ck = restore(weights, device="cuda")
    material = ck["material"]
    rows = records(folder, split, material)
    if ck["manifest_sha256"] != sha(folder / "manifest.json") or set(ck["train_parents"]) != {
        r["parent"] for r in records(folder, "train", material)
    }:
        raise ValueError("Different parents or changed split")
    verify(rows, raw_root, split)
    info = dict(
        material=material,
        version=ck["version"],
        update=ck["update"],
        weights=sha(weights),
        split=split,
        replicas=draws,
        seed=seed,
        **timing(HISTORY, 1),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    data = []
    with FastEAMBatchedGPU(material, rows[0]["n"], batches=2 * draws) as md:
        for row in rows:
            # One origin at the start of the hold history and one at a reproducible later time.
            rng = np.random.default_rng([seed, row["parent"]])
            offsets = [0, int(rng.integers(1, HORIZON))]
            key = int(rng.bit_generator.random_raw())
            x = load(folder, row)
            batch = torch.tensor(np.stack([x[o : o + HISTORY + 2] for o in offsets]), device="cuda")
            origin = batch[:, HISTORY]
            alternatives = run(md, origin, row["T"], key, replicas=draws)
            target = observables(origin, alternatives[:, :, -1])
            archive = observables(origin, batch[:, -1:])
            species = batch.new_full((2,), int(material == "Ni"))
            state = model.initialize(batch[:, : HISTORY + 1], species)
            s = State(*(z.repeat_interleave(draws, dim=0) for z in state))
            gen = torch.Generator(device=batch.device).manual_seed(key)
            eps = torch.randn(
                2 * draws, origin.size(1), model.noise_width, generator=gen, device=batch.device
            )
            z, bad = model.step(s, eps)
            simulated = tuple(
                t.unflatten(0, (2, draws)) for t in (z.dx * z.rms * STEP_PS, z.v * z.rms, z.dl)
            )
            measures = statistics(target, simulated, archive)
            values = torch.stack(list(measures.values()), 1)
            if bad or not torch.isfinite(values).all():
                raise FloatingPointError(row["parent"])
            for j, sample in enumerate(values.tolist()):
                data.append(
                    dict(
                        **info,
                        parent=row["parent"],
                        temperature=row["T"],
                        offset=offsets[j],
                        offset_ps=offsets[j] * STEP_PS,
                        fork_seed=key,
                        **dict(zip(measures, sample, strict=True)),
                    )
                )
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(out)
    print("BRANCH_CHECK", material, ck["version"], ck["update"], "parents", len(rows), flush=True)
    for channel in ("dx", "v", "dl"):

        def avg(metric):
            return np.mean([r[channel + "_" + metric] for r in data])

        print(
            channel,
            "relative RMS widths MD / prediction, mean error, MD versus archive",
            *(
                round(np.sqrt(avg(k) / avg("signal")), 6)
                for k in ("md_var", "pred_var", "mean_mse", "md_archive")
            ),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--folder", type=Path, default=Path("r20"))
    cli.add_argument("--raw-root", type=Path, default=Path("."))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--split", choices=("train", "test"), default="test")
    cli.add_argument("--draws", type=int, default=8)
    check(**vars(cli.parse_args()))
