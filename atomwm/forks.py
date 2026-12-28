"""Online short, conditionally independent NPT continuations of archived training states."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from fibwm.data import check_clock
from tools.md.fast_eam_gpu import FastEAMBatchedGPU, MODE_NPT_ISO, POTENTIALS
from tools.md.generate import MATERIALS, KERNEL_SHA256
from . import HISTORY, HORIZON, STEP_PS, timing
from .data import load, records
from .flow import KNOTS
from .model import State, center, physical
from .neighbors import gather, image, radius_graph, spacing

MD_PS = 0.001
SUB_PS = STEP_PS / KNOTS
STRIDE = round(SUB_PS / MD_PS)
STARTS = 4
DRAWS = 4


def protocol(material):
    return dict(
        md_ps=MD_PS,
        md_steps=KNOTS * STRIDE,
        knot_ps=SUB_PS,
        knots=KNOTS,
        starts=STARTS,
        replicas=DRAWS,
        ensemble="NPT",
        potential=POTENTIALS[material][1],
        kernel=KERNEL_SHA256,
        beta=MATERIALS[material]["beta"],
        tau_t=0.1,
        tau_p=1.0,
        pressure_bar=0,
        initial_jitter=False,
    )


def verify(rows, root=Path("."), split="train"):
    """Read only the small raw metadata and integration clocks, never other parents."""
    if (
        not rows
        or len({r["material"] for r in rows}) != 1
        or any(r["split"] != split for r in rows)
    ):
        raise ValueError("A single material and a single split are required for MD forks")
    for r in rows:
        with np.load(root / r["path"], allow_pickle=False) as raw:
            m = json.loads(str(raw["metadata"]))
            expected = dict(
                seed=r["parent"],
                material=r["material"],
                T=r["T"],
                n=r["n"],
                md_step_ps=MD_PS,
                potential_sha256=POTENTIALS[r["material"]][1],
                ensemble="isotropic NPT",
                pressure_bar=0,
                thermostat_ps=0.1,
                barostat_ps=1.0,
            )
            if any(m.get(k) != v for k, v in expected.items()):
                raise ValueError(
                    f"Different parent, potential, clock or NPT parameters: {r['parent']}"
                )
            check_clock(raw["md_step"], MD_PS)


def run(md, origin, temperature, seed, replicas=DRAWS):
    """The first stored frame is the supplied origin. Never read a subsequent MD frame."""
    b, nodes, _ = origin.shape
    x = origin.detach().cpu().numpy()
    z = x.repeat(replicas, axis=0)
    md.set_state(z[:, :-1, :3], z[:, :-1, 3:], z[:, -1, :3], seed=seed)
    initial = md.get_state()
    np.testing.assert_allclose(initial["box"], z[:, -1, :3], atol=1e-6)
    # A float32 archive may round the right face to exactly L. FastEAM wraps it to zero.
    diff = initial["q"] - z[:, :-1, :3]
    cell = initial["box"][:, None, :]
    np.testing.assert_allclose(diff - np.rint(diff / cell) * cell, 0, atol=1e-5)
    v = z[:, :-1, 3:].astype(np.float64)
    np.testing.assert_allclose(initial["v"], v - v.mean(1, keepdims=True), atol=1e-5)
    steps = [md.elapsed_steps]
    data = np.zeros((len(z), KNOTS + 1, nodes, 6), dtype=np.float32)
    data[:, 0] = z
    for i in range(1, KNOTS + 1):
        md.step_block(
            STRIDE,
            mode=MODE_NPT_ISO,
            dt=MD_PS,
            temp_start=float(temperature),
            tau_t=0.1,
            tau_p=1.0,
            compressibility=MATERIALS[md.material]["beta"],
        )
        st = md.get_state()
        steps.append(md.elapsed_steps)
        data[:, i, :-1, :3] = st["q"]
        data[:, i, :-1, 3:] = st["v"]
        data[:, i, -1, :3] = st["box"]
    check_clock(steps, MD_PS, SUB_PS)
    check_clock([steps[0], steps[-1]], MD_PS, STEP_PS)
    if (
        steps[0] != 0
        or not np.isfinite(data).all()
        or np.any(data[:, :, -1, :3] <= 0)
        or not np.allclose(data[:, :, -1, :3], data[:, :, -1, :1])
    ):
        raise FloatingPointError("Invalid NPT continuation")
    return torch.as_tensor(data, device=origin.device).view(b, replicas, KNOTS + 1, nodes, 6)


def draws_for(rows, seed, update):
    # All replicas in one FastEAM call have the same temperature. Sample temperatures
    # in proportion to parent count. Use a fresh RNG stream for each batch, also on resume.
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["T"]].append(i)
    rng = np.random.default_rng([seed, update])
    temp = rows[rng.integers(len(rows))]["T"]
    pool = groups[temp]
    ids = rng.choice(pool, size=STARTS, replace=len(pool) < STARTS)
    offsets = rng.integers(HORIZON, size=STARTS)
    restart = int(rng.bit_generator.random_raw())
    return temp, ids.tolist(), offsets.tolist(), restart


def spread(path):
    """RMS stochastic width divided by RMS signal, separately for each observable."""
    p = path[:, :, -1]
    box = p[:, :, -1:, :1]
    origin = path[:, :, 0]
    dq = center(image(p[:, :, :-1, :3] / box - origin[:, :, :-1, :3] / origin[:, :, -1:, :1]))
    obs = (dq * box, center(p[:, :, :-1, 3:]), (box / origin[:, :, -1:, :1]).log())
    return torch.stack([x.var(1).mean().sqrt() / x.square().mean().sqrt() for x in obs])


def local_update(model, md, opt, rows, storage, index, seed, update, amp, motion_only=False):
    """One local flow update, paired with a separate free-path update in train.py."""
    device = model.units.device
    temp, ids, offsets, restart = draws_for(rows, seed, update)
    if any(rows[i]["split"] != "train" or rows[i]["material"] != md.material for i in ids):
        raise ValueError("Invalid training branch")
    history = torch.stack(
        [storage[index[i], o : o + HISTORY + 1] for i, o in zip(ids, offsets)]
    ).to(device)
    path = run(md, history[:, -1], temp, restart)
    width = spread(path)
    # Keep CUDA graph gradient-buffer addresses fixed and isolate the two objectives.
    opt.zero_grad(set_to_none=False)
    sp = history.new_full((STARTS,), int(md.material == "Ni"))
    s = model.initialize(history, sp)
    s = State(*(z.repeat_interleave(DRAWS, dim=0) for z in s))
    count = STARTS * DRAWS
    eps = torch.randn(count, history.size(2), model.noise_width, device=device)
    t = torch.rand(count, 1, 1, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        loss, bands, bad = model.match(
            s, path.flatten(0, 1), eps, t, motion_only=motion_only, replicas=DRAWS
        )
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    vals = torch.cat((torch.stack((loss.detach(), grad, bad)), bands, width)).tolist()
    if not np.isfinite(vals).all() or vals[2]:
        raise FloatingPointError(f"Bad MD fork at update {update}: {vals}")
    # AdamW with a zero gradient would still update momentum and decay. Exclude the
    # volume-only weights completely, then restore the CUDA graph's static buffers.
    skip = [(p, p.grad) for p in model.volume.parameters()] if motion_only else []
    try:
        for p, _ in skip:
            p.grad = None
        opt.step()
    finally:
        for p, grad_buffer in skip:
            p.grad = grad_buffer
    return dict(
        flow_loss=vals[0],
        flow_grad=vals[1],
        band_mse=vals[3 : 3 + KNOTS],
        motion_only=motion_only,
        md_width_dx_v_dl=vals[3 + KNOTS :],
        temperature=temp,
        restart_seed=restart,
        parents=[rows[i]["parent"] for i in ids],
        offsets=offsets,
        md_ticks=list(range(0, KNOTS * STRIDE + 1, STRIDE)),
        md_step_ps=MD_PS,
        **timing(HISTORY, 1),
    )


@torch.no_grad()
def _safe_rollout(s, fast):
    """Reject the entire pair if either continuation is unsafe for the MD teacher."""
    xyz, velocity, box = physical(s)
    if not all(torch.isfinite(x).all() for x in (xyz, velocity, box, s.l0)):
        return False
    if (s.v.square().sum(-1) > 144.0).any():
        return False
    if not ((s.length > 0) & (s.length >= 0.75 * s.l0) & (s.length <= 1.35 * s.l0)).all():
        return False
    n = s.q.size(1)
    idx, over = radius_graph(s.q, fast)
    # All pairs within the safety floor lie in the radius graph unless it overflowed.
    valid = idx != torch.arange(n, device=s.q.device)[None, :, None]
    r2 = image(gather(s.q, idx) - s.q[:, :, None]).square().sum(-1)
    return not (over | (valid & (r2 <= (0.55 * spacing(n)) ** 2)).any())


def hybrid_fork_loss(model, md, rows, storage, index, seed, update, amp, onpolicy_pool=None):
    """Return a differentiable fork loss and diagnostics, leaving AdamW to the caller."""
    rng = np.random.default_rng([seed, update])
    policy = None
    if onpolicy_pool is not None and onpolicy_pool[1]:
        batch_ids, states = onpolicy_pool
        j = int(rng.integers(len(batch_ids)))
        parent = batch_ids[j]
        temp = rows[parent]["T"]
        if rows[parent]["split"] != "train" or rows[parent]["material"] != md.material:
            raise ValueError("Invalid rollout parent")
        if len(states) == 1:
            checkpoint = int(rng.integers(len(states)))
            candidates = (checkpoint,)
        else:
            candidates = rng.permutation(len(states))
        for cand in candidates:
            pair = State(*(z[j :: len(batch_ids)].detach() for z in states[cand]))
            if len(pair.q) == 2 and _safe_rollout(pair, model.fast):
                checkpoint = int(cand)
                policy = pair
                break
    else:
        temp = rows[int(rng.integers(len(rows)))]["T"]

    pool = [i for i in index if rows[i]["T"] == temp]
    device = model.units.device

    def archive_starts(count):
        ids = rng.choice(pool, size=count, replace=len(pool) < count).tolist()
        if any(rows[i]["split"] != "train" or rows[i]["material"] != md.material for i in ids):
            raise ValueError("Invalid training branch")
        offsets = rng.integers(storage.size(1) - HISTORY, size=count).tolist()
        history = torch.stack(
            [storage[index[i], o : o + HISTORY + 1] for i, o in zip(ids, offsets, strict=True)]
        ).to(device)
        sp = history.new_full((count,), int(md.material == "Ni"))
        return ids, offsets, model.initialize(history, sp), history[:, -1]

    fallback = False
    used = 2 if policy is not None else 0
    ids, offsets, s, origin = archive_starts(STARTS - used)
    restart = int(rng.bit_generator.random_raw())
    if policy is not None:
        xyz, vel, box = physical(policy)
        cell = torch.cat((box, torch.zeros_like(box)), -1)[:, None]
        frame = torch.cat((torch.cat((xyz, vel), -1), cell), 1)
        origin = torch.cat((origin, frame))
        s = State(*(torch.cat((a, b)) for a, b in zip(s, policy, strict=True)))
        try:
            path = run(md, origin, temp, restart)
        except (RuntimeError, FloatingPointError, ValueError, AssertionError):
            # Pair checks cannot rule out a many-body embedding-table overflow.
            policy = None
            used = 0
            fallback = True
            ids, offsets, s, origin = archive_starts(STARTS)
    if policy is None:
        # A failed archive batch must propagate, including on the single retry.
        path = run(md, origin, temp, restart)
    s = State(*(z.repeat_interleave(DRAWS, dim=0) for z in s))
    eps = torch.randn(STARTS * DRAWS, origin.size(1), model.noise_width, device=device)
    t = torch.rand(STARTS * DRAWS, 1, 1, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and eps.is_cuda):
        loss, bands, bad = model.match(
            s, path.flatten(0, 1), eps, t, motion_only=True, replicas=DRAWS
        )
    if bad or not torch.isfinite(loss):
        raise FloatingPointError(f"Bad hybrid MD fork at update {update}")
    info = dict(
        flow_loss=loss.detach().item(),
        band_mse=bands.tolist(),
        motion_only=True,
        md_width_dx_v_dl=spread(path).nan_to_num().tolist(),
        temperature=temp,
        restart_seed=restart,
        onpolicy_used=used,
        onpolicy_fallback=fallback,
        parents=[rows[i]["parent"] for i in ids],
        offsets=offsets,
        md_ticks=list(range(0, KNOTS * STRIDE + 1, STRIDE)),
        md_step_ps=MD_PS,
        **timing(HISTORY, 1),
    )
    if policy is not None:
        info.update(onpolicy_parent=rows[parent]["parent"], rollout_checkpoint=checkpoint)
    return loss, info


def probe(folder, material):
    rows = records(folder, "train", material)
    verify(rows)
    temp, ids, offsets, restart = draws_for(rows, 777, 1)
    origin = torch.tensor(
        np.stack([load(folder, rows[i])[HISTORY + o] for i, o in zip(ids, offsets)])
    )
    start = time.monotonic()
    with FastEAMBatchedGPU(material, origin.size(1) - 1, batches=STARTS * DRAWS) as md:
        ready = time.monotonic()
        first = run(md, origin, temp, restart)
        again = run(md, origin, temp, restart)
        second = run(md, origin, temp, restart + 1)
        torch.testing.assert_close(first, again, rtol=2e-5, atol=2e-5)
        if torch.equal(first, second) or not (spread(first) > 0).all():
            raise ValueError("Inactive stochastic forcing")
        result = dict(
            **protocol(material),
            **timing(HISTORY, 1),
            material=material,
            T=temp,
            parents=[rows[i]["parent"] for i in ids],
            offsets=offsets,
            init_seconds=ready - start,
            fork_seconds=(time.monotonic() - ready) / 3,
            relative_width_dx_v_dl=spread(first).tolist(),
        )
        print("FORK_OK", json.dumps(result), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path, default=Path("r20"))
    cli.add_argument("--material", choices=("Ni", "Al"), required=True)
    probe(**vars(cli.parse_args()))
