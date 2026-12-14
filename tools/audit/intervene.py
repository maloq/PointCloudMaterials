"""Matched-noise perturbations of frozen v3 states. Never edit weights or MD."""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

from fibwm import timing
from fibwm.train import restore
from tools.growth.readout import descriptors
from tools.liquid import v3_suite as v3

from .panel import panel
from .roll import Replay, atomic, load_cases, readers

ARMS = (
    "base",
    "swap_env",
    "mean_env",
    "rotate",
    "no_motion",
    "reverse",
    "tiles",
    "no_l4",
    "no_l6",
    "patch",
)


def rotate(z, angles):
    # Independent proper rotations around z, in the real (sin,cos) basis.
    out = z.clone()
    for start in (8, 48):
        for l in (1, 2, 3, 4, 6, 1):
            for m in range(1, l + 1):
                i, j = start + l - m, start + l + m
                c, s = (angles * m).cos(), (angles * m).sin()
                out[..., i] = z[..., i] * c + z[..., j] * s
                out[..., j] = z[..., j] * c - z[..., i] * s
            start += 2 * l + 1
    return out


def perturb(state, arm, env, angles, perm, mask):
    z, e, g = state
    if arm == "swap_env":
        e = env.roll(1, 0)
    if arm == "mean_env":
        e = env.mean(0, keepdim=True).expand_as(e)
    if arm == "rotate":
        z = rotate(z, angles)
    if arm == "tiles":
        z = z[:, perm]
    if arm == "patch":
        z = torch.where(mask, z.roll(1, 0), z)
    if arm in ("no_l4", "no_l6"):
        z = z.clone()
        for start in (8, 48):
            a, b = (15, 24) if arm == "no_l4" else (24, 37)
            z[..., start + a : start + b] = 0
    return type(state)(z, e, g)


@torch.inference_mode()
def run(tag, stage, steps=240, reps=8):
    device = "cuda"
    ck = Path("liquid/long") / tag / (f"stage-{stage}.pt" if stage else "weights.pt")
    model, meta = restore(ck, device)
    groups = {}
    rows = panel()
    if {r["parent"] for r in rows} & {s["seed"] for s in meta["sources"]}:
        raise ValueError("Overlap")
    growth, _ = readers(rows, device)
    for r in rows:
        groups.setdefault((r["material"], r.get("cooling_ps", 20), r["T"]), []).append(r)
    dest = Path("interventions") / (tag + f"-s{stage}")
    dest.mkdir(parents=True, exist_ok=True)
    replays = {}
    start = time.monotonic()
    shard, nshards = map(int, sys.argv[3:5]) if len(sys.argv) > 4 else (0, 1)
    for key, group in list(groups.items())[shard::nshards]:
        path = dest / ("-".join(map(str, key)) + ".npz")
        if path.exists() or not all(v3.field(r).exists() for r in group):
            continue
        n = len(group)
        if n < 2:
            continue
        replay = replays.setdefault(n, Replay(model))
        x, pitch = load_cases(group, device)
        seed = group[0]["parent"]
        torch.manual_seed(seed)
        # Permute intact 2x2x2 tiles. Preserve each within-tile neighborhood.
        tile = (
            torch.arange(512, device=device)
            .view(4, 2, 4, 2, 4, 2)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(64, 8)
        )
        perm = torch.arange(512, device=device)
        perm[tile] = tile[torch.randperm(64, device=device)]
        angles = torch.rand((n, 512), device=device) * 6.28318530718
        # Max Q6 from the last observed compact field, never the future location.
        peak = x[:, -1, :, 0, 28:41].norm(dim=-1).argmax(1)
        grid = torch.stack(
            torch.meshgrid(*[torch.arange(8, device=device)] * 3, indexing="ij"), -1
        ).view(512, 3)
        mask = ((grid[None] - grid[peak, None] + 4) % 8 - 4).abs().amax(-1, keepdim=True) <= 1
        trajectories = []
        for arm in ARMS:
            raw = x
            if arm == "reverse":
                raw = x.flip(1)
            if arm == "no_motion":
                raw = x.clone()
                raw[..., 2] = model.center[:, 2]
                raw[..., 41:] = 0
            torch.manual_seed(seed)
            h = raw.repeat(reps, 1, 1, 1, 1)
            s, _, _ = model.initialize(h, pitch.repeat(reps))
            env = s.env.unflatten(0, (reps, n))
            # Roll donors within each replica, never across melt groups.
            donor = env.roll(1, 1).flatten(0, 1)
            mean = env.mean(1, keepdim=True).expand_as(env).flatten(0, 1)
            s = perturb(s, arm, s.env, angles.repeat(reps, 1), perm, mask.repeat(reps, 1, 1))
            if arm == "swap_env":
                s = s._replace(env=donor)
            if arm == "mean_env":
                s = s._replace(env=mean)
            # Warm the graph before resetting the paired transition stream.
            if replay.graph is None:
                replay(s)
            torch.manual_seed(seed + 1)
            past = x[:, -4:].repeat(reps, 1, 1, 1, 1)
            out = []
            for k in range(0, steps, 16):
                states = []
                for _ in range(4):
                    zz, _ = replay(s)
                    states.append(zz)
                    s = s._replace(z=zz[:, -1])
                y = (
                    model.decode_latent(torch.cat(states, 1), s.geometry) * model.scale
                    + model.center
                )
                y = torch.cat((past, y), 1)
                out.append(growth(descriptors(y, s.geometry)))
                past = y[:, -4:].clone()
            trajectories.append(
                torch.cat(out, 1).unflatten(0, (reps, n)).transpose(0, 1).cpu().numpy()
            )
        if not np.isfinite(trajectories).all():
            raise ValueError("Bad intervention")
        atomic(
            path,
            **timing(16, steps),
            tag=tag,
            sha=hashlib.sha256(ck.read_bytes()).hexdigest(),
            counts=np.array(trajectories),
            arms=ARMS,
            parents=[r["parent"] for r in group],
            material=key[0],
            cool=key[1],
            T=key[2],
        )
        print(key, n, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
