"""Atom, single-GPU training on train-only holds, including short displacement warmup."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import NAME, VERSION, CLOCK, HISTORY, HORIZON, timing
from .balanced import BalancedAtom
from .data import load, records
from .engine import Engine
from .loss import METRICS
from .model import Atom
from .equivariant import EquivariantAtom, StableAtom, SelectiveAtom
from .flow import FlowAtom, CenteredFlow, FLOW_STEPS, KNOTS
from .coupled import CoupledAtom, RK2_STEPS
from .ib import IBOrderAtom
from .multiscale import MemoryAtom, scales, METRICS as MEMORY_METRICS
from .neighbors import MAX_NEIGHBORS
from .order import UniversalOrderAtom
from .tensor import TensorAtom
from .topological import TopologicalAtom
from .trajectory import ScaleAtom, TrajectoryAtom, METRICS as PATH_METRICS
from .universal import UniversalAtom

MODELS = {
    m.version: m
    for m in (
        Atom,
        TrajectoryAtom,
        ScaleAtom,
        MemoryAtom,
        EquivariantAtom,
        StableAtom,
        SelectiveAtom,
        FlowAtom,
        CenteredFlow,
        CoupledAtom,
        UniversalAtom,
        TopologicalAtom,
        BalancedAtom,
        TensorAtom,
        UniversalOrderAtom,
        IBOrderAtom,
    )
}

# Number of free steps, updates, independent melts, learning rate, gradient length.
# The seven longer horizons mirror the 2600-update Field curriculum.
PLAN = (
    (1, 900, 8, 0.002, 1),
    (4, 600, 4, 0.0015, 4),
    (16, 587, 2, 0.001, 16),
    (32, 494, 2, 0.0007, 16),
    (64, 416, 2, 0.0005, 16),
    (128, 350, 2, 0.00035, 16),
    (256, 294, 2, 0.00025, 16),
    (512, 247, 2, 0.00016, 16),
    (960, 212, 2, 0.0001, 16),
)
SMOKE = (
    (1, 6, 2, 0.001, 1),
    (16, 5, 2, 0.001, 16),
    (32, 5, 2, 0.0005, 16),
    (960, 1, 2, 0.0001, 16),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def restore(weights, device="cpu", *, fast=True):
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    cls = MODELS.get(ck["version"])
    if (
        cls is None
        or ck["name"] != NAME
        or ck.get("transition") != cls.transition
        or (
            issubclass(cls, FlowAtom)
            and (ck.get("flow_steps"), ck.get("knots")) != (FLOW_STEPS, KNOTS)
        )
        or (
            issubclass(cls, CoupledAtom)
            and (ck.get("flow_steps"), ck.get("knots")) != (RK2_STEPS, KNOTS)
        )
        or any(ck[k] != v for k, v in timing(HISTORY, ck["forecast_steps"]).items())
    ):
        raise ValueError("Incompatible checkpoint version or clock")
    kwargs = {"ib_beta": ck.get("ib_beta", 0.0)} if issubclass(cls, IBOrderAtom) else {}
    model = cls(ck["width"], fast=fast, sweeps=ck.get("sweeps", 2), floor=ck.get("floor"), **kwargs)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def schedule(rows, seed, plan):
    # Interleave materials and draw training parents without replacement per pass.
    rng = np.random.default_rng(seed)
    materials = sorted({r["material"] for r in rows})
    if not materials or any(r["split"] != "train" for r in rows):
        raise ValueError("Training requires training parents only")
    groups = [np.array([i for i, r in enumerate(rows) if r["material"] == m]) for m in materials]
    pools = [[] for _ in groups]
    for stage, (steps, count, batch, lr, block) in enumerate(plan):
        for j in range(count):
            ids = []
            for k in range(batch):
                mat = (k + j) % len(groups)
                if not pools[mat]:
                    pools[mat] = rng.permutation(groups[mat]).tolist()
                ids.append(pools[mat].pop())
            # Short dynamics also trains away from the quench. Keep half the starts at origin.
            offsets = rng.integers(0, HORIZON - steps + 1, size=batch)
            offsets[rng.random(batch) < 0.5] = 0
            yield stage, j, ids, offsets.tolist()


def bank(folder, rows, device, smoke):
    subset = (
        sorted({i for _, _, ids, _ in schedule(rows, 777, SMOKE) for i in ids})
        if smoke
        else range(len(rows))
    )
    count = len(subset)
    shape = load(folder, rows[0]).shape
    gpu = (
        device.type == "cuda"
        and torch.cuda.mem_get_info()[0] > count * np.prod(shape) * 4 + 9 * 2**30
    )
    dest = torch.empty((count, *shape), dtype=torch.float32, device=device if gpu else "cpu")
    # Read in parallel, cap in-flight copies, avoid persistent large pinned allocations.
    index = {}

    def read(i):
        return torch.from_numpy(load(folder, rows[i]).copy())

    with ThreadPoolExecutor(max_workers=4) as pool:
        for j in range(0, count, 8):
            ids = subset[j : j + 8]
            for k, (i, src) in enumerate(zip(ids, pool.map(read, ids))):
                dest[j + k].copy_(src)
                index[i] = j + k
    print("Bank", dest.shape, dest.device, "parents", count, flush=True)
    return dest, index


def hybrid_gradients(engine, md, rows, storage, index, seed, update, amp, ids):
    """Combine the clipped archive gradient with an independently clipped MD gradient."""
    from .forks import hybrid_fork_loss

    model = engine.model
    archive = [g.detach().clone() for g in engine.grads]
    torch._foreach_zero_(engine.grads)
    loss, info = hybrid_fork_loss(
        model,
        md,
        rows,
        storage,
        index,
        seed,
        update,
        amp,
        onpolicy_pool=(ids, engine.last_rollout_states),
    )
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(engine.params, 1.0, foreach=True, error_if_nonfinite=True)
    info["flow_grad"] = norm.item()
    box = {model.box_ar, *model.box_head.parameters()}
    flow = set(model.residual_parameters())
    if isinstance(model, BalancedAtom):
        alpha = 0.45
    elif isinstance(model, TopologicalAtom):
        alpha = 0.65
    else:
        alpha = 0.35
    for p, g in zip(engine.params, archive, strict=True):
        if p in box:
            p.grad.copy_(g)
        elif p not in flow:
            p.grad.add_(g, alpha=alpha)
    return info


def train(
    folder,
    out,
    *,
    device="cuda",
    seed=777,
    smoke=False,
    eager=False,
    fp32=False,
    resume=False,
    version=VERSION,
    material=None,
    weight_decay=1.0e-4,
    ib_beta=0.0,
    fork_md=None,
    motion_only=False,
    raw_root=Path("."),
    stop_at=None,
):
    if smoke and seed != 777:
        raise ValueError("Smoke uses seed 777")
    tic = time.perf_counter()
    dev = torch.device(device)
    torch.manual_seed(seed)
    rows = records(folder, "train", material)
    plan = SMOKE if smoke else PLAN
    if stop_at is not None and stop_at not in {t for t, *_ in plan}:
        raise ValueError("stop-at must name a curriculum horizon in frames")
    out.mkdir(parents=True, exist_ok=True)
    ckpath = out / "latest.pt"
    log = out / "metrics.jsonl"
    if not resume and (ckpath.exists() or log.exists()):
        raise FileExistsError("Select a fresh output directory or use --resume")
    cls = MODELS[version]
    coupled = issubclass(cls, CoupledAtom)
    flow = issubclass(cls, FlowAtom) or coupled
    if fork_md is None:
        fork_md = flow
    if cls is CenteredFlow or coupled:
        motion_only = True
    if fork_md and (not flow or dev.type != "cuda" or material is None):
        raise ValueError("MD forks require an Atom flow model, CUDA and a single material")
    if motion_only and not fork_md and not coupled:
        raise ValueError("Motion-only matching requires MD forks")
    if weight_decay < 0 or not np.isfinite(weight_decay):
        raise ValueError("Invalid weight decay")
    metrics = PATH_METRICS if issubclass(cls, TrajectoryAtom) else METRICS
    memory = issubclass(cls, MemoryAtom)
    if memory:
        metrics = MEMORY_METRICS
    config = dict(
        name=NAME,
        version=version,
        transition=cls.transition,
        sweeps=0 if issubclass(cls, EquivariantAtom) else 2,
        floor=None if issubclass(cls, EquivariantAtom) else 0.67,
        seed=seed,
        width=64,
        plan=plan,
        manifest_sha256=sha(folder / "manifest.json"),
        smoke=smoke,
        train_parents=[r["parent"] for r in rows],
        draws=2,
        precision="fp32" if fp32 or dev.type != "cuda" else "bf16-matmul",
        graphs=not eager and dev.type == "cuda",
    )
    model_kwargs = {}
    if issubclass(cls, IBOrderAtom):
        if ib_beta < 0 or not np.isfinite(ib_beta):
            raise ValueError("Invalid IB beta")
        model_kwargs["ib_beta"] = float(ib_beta)
        config.update(model_kwargs)
    if material is not None:
        config["material"] = material
    if issubclass(cls, EquivariantAtom) or weight_decay != 1.0e-4:
        config["weight_decay"] = weight_decay
    if issubclass(cls, StableAtom):
        config["physical_grad_steps"] = 1
        config["physical_grad_ps"] = timing(HISTORY, 1)["forecast_ps"]
    if flow:
        config.update(
            flow_steps=RK2_STEPS if coupled else FLOW_STEPS,
            knots=KNOTS,
            fork_md=fork_md,
            knot_ps=timing(HISTORY, 1)["forecast_ps"] / KNOTS,
        )
    if coupled:
        config.update(motion_only=True, flow_integrator="midpoint", field_calls=2 * RK2_STEPS)
    if fork_md:
        from . import forks

        config["md_teacher"] = forks.protocol(material)
        if motion_only:
            config["motion_only"] = True
    if memory:
        config["memory_through_blocks"] = True
        config["score_intervals"] = {steps: scales(steps) for steps, *_ in plan}
    if not resume:
        (out / "config.json").write_text(json.dumps({**config, **CLOCK}, indent=2))
    print("Training", NAME, version, dev, seed, "steps", sum(t[1] for t in plan), flush=True)
    storage, index = bank(folder, rows, dev, smoke and not fork_md)
    if fork_md:
        forks.verify([rows[i] for i in index], raw_root)
    model = cls(config["width"], **model_kwargs).to(dev)
    if coupled:
        model.lock_noise = fork_md
    if issubclass(cls, TrajectoryAtom) and not resume:
        model.calibrate(storage)
        print("Train-only units", model.units.tolist(), flush=True)
    opt = torch.optim.AdamW(
        model.parameters(), lr=plan[0][3], weight_decay=weight_decay, fused=dev.type == "cuda"
    )
    completed = 0
    if resume:
        ck = torch.load(ckpath, map_location="cpu", weights_only=True)
        if (
            any(ck.get(k) != v for k, v in config.items())
            or ck.get("motion_only", False) != motion_only
            or ck.get("weight_decay", 1.0e-4) != weight_decay
            or ck.get("material") != material
        ):
            raise ValueError("Cannot change experiment on resume")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        if dev.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        completed = ck["update"]
        if (
            stop_at is not None
            and ck["forecast_steps"] >= stop_at
            and (out / f"step_{stop_at:03d}.pt").exists()
        ):
            return
        lines = log.read_text().splitlines()[:completed]
        if len(lines) != completed or json.loads(lines[-1])["update"] != completed:
            raise ValueError("Checkpoint is ahead of the log")
        if len(log.read_text().splitlines()) != completed:
            tmp_log = log.with_suffix(".resume.tmp")
            tmp_log.write_text("\n".join(lines) + "\n")
            tmp_log.replace(log)
    previous = None
    engine = None
    step_time = time.perf_counter()
    teacher = (
        forks.FastEAMBatchedGPU(
            material,
            storage.size(2) - 1,
            batches=forks.STARTS * forks.DRAWS,
            seed=seed,
            device=dev.index or 0,
        )
        if fork_md
        else nullcontext()
    )
    with teacher as md, log.open("a", buffering=1) as stream:
        for u, (stage, j, ids, offsets) in enumerate(schedule(rows, seed, plan), 1):
            if u <= completed:
                continue
            t, count, batch, lr, block = plan[stage]
            if previous != (block, batch):
                del engine
                engine = Engine(
                    model, batch, storage.size(2) - 1, block, graphs=not eager, amp=not fp32
                )
                previous = block, batch
            opt.param_groups[0]["lr"] = lr
            if fork_md and not coupled:
                # The teacher only sees training prefixes. Match first, then clear the gradients
                # inside Engine and score unassisted trajectories on independent archived windows.
                local = forks.local_update(
                    model, md, opt, rows, storage, index, seed, u, not fp32, motion_only
                )
            x = torch.stack(
                [storage[index[i], o : o + HISTORY + 1 + t] for i, o in zip(ids, offsets)]
            )
            species = torch.tensor(
                [int(rows[i]["material"] == "Ni") for i in ids], dtype=torch.float32, device=dev
            )
            stats, _ = engine(x.to(dev, non_blocking=True), species)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
            values = torch.cat((stats, norm[None])).tolist()
            if not np.isfinite(values).all() or values[-2] != 0:
                raise FloatingPointError(
                    f"Bad step or graph overflow at {u}: {values}, {ids}, {offsets}"
                )
            if coupled and fork_md:
                local = hybrid_gradients(engine, md, rows, storage, index, seed, u, not fp32, ids)
            opt.step()
            now = time.perf_counter()
            record = dict(
                name=NAME,
                version=version,
                update=u,
                material=material,
                **timing(HISTORY, t),
                stage=stage,
                lr=lr,
                batch=batch,
                draws=2,
                grad_steps=config.get("physical_grad_steps", block),
                graph_capacity=MAX_NEIGHBORS,
                grad_ps=timing(HISTORY, config.get("physical_grad_steps", block))["forecast_ps"],
                replay_block_steps=block,
                parents=[rows[i]["parent"] for i in ids],
                offsets=offsets,
                **dict(zip((*metrics, "grad"), values, strict=True)),
                elapsed=now - tic,
                seconds=now - step_time,
                graphs=engine.summary(),
            )
            if fork_md:
                record["local"] = local
            if coupled or fork_md:
                record["optimizer_steps"] = u if coupled else 2 * u
            if memory:
                record.update(
                    memory_grad_steps=t,
                    memory_grad_ps=record["forecast_ps"],
                    score_steps=scales(t),
                    score_ps=[timing(HISTORY, k)["forecast_ps"] for k in scales(t)],
                )
            step_time = now
            stream.write(json.dumps(record) + "\n")
            if j < 2 or u % 25 == 0 or j + 1 == count:
                print(
                    f"{u:4} h={t} loss={values[0]:.4f} grad={values[-1]:.3g} "
                    f"dt={record['seconds']:.3f}s elapsed={now - tic:.1f} graphs={engine.summary()}",
                    flush=True,
                )
            if u % 100 == 0 or j + 1 == count or u == 5:
                ck = dict(
                    **config,
                    **timing(HISTORY, t),
                    update=u,
                    grad_steps=record["grad_steps"],
                    replay_block_steps=block,
                    graph_capacity=MAX_NEIGHBORS,
                    grad_ps=timing(HISTORY, block)["forecast_ps"],
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if dev.type == "cuda" else None,
                )
                if memory:
                    ck.update(memory_grad_steps=t, memory_grad_ps=record["forecast_ps"])
                if coupled:
                    ck.update(optimizer_steps=u, grad_ps=record["grad_ps"])
                publish(ck, ckpath)
                if j + 1 == count:
                    publish(ck, out / f"step_{t:03d}.pt")
                    if stop_at == t and t != HORIZON:
                        print("STAGE_DONE", u, t, record["forecast_ps"], "ps", flush=True)
                        return
    model, ck = restore(ckpath, device)
    if ck["forecast_steps"] != HORIZON:
        raise ValueError("Incomplete curriculum")
    print(
        "TRAIN_DONE", ck["update"], ck["forecast_ps"], "ps", time.perf_counter() - tic, flush=True
    )
    (out / "done.json").write_text(
        json.dumps(dict(**CLOCK, material=material, update=ck["update"], sha256=sha(ckpath)))
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path, default=Path("r20"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--version", choices=tuple(MODELS), default=VERSION)
    cli.add_argument("--material", choices=("Al", "Ni"))
    cli.add_argument("--seed", type=int, default=777)
    cli.add_argument("--weight-decay", type=float, default=1e-4)
    cli.add_argument("--ib-beta", type=float, default=0.0)
    cli.add_argument("--raw-root", type=Path, default=Path("."))
    cli.add_argument("--fork-md", action=argparse.BooleanOptionalAction, default=None)
    cli.add_argument("--motion-only", action="store_true")
    cli.add_argument(
        "--stop-at", type=int, help="Pause at this completed horizon, then use --resume"
    )
    for name in ("smoke", "eager", "fp32", "resume"):
        cli.add_argument("--" + name, action="store_true")
    args = cli.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()) if args.device == "cuda" else nullcontext():
        train(**vars(args))
