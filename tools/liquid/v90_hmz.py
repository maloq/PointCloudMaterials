"""HMZ-PhaseWM v9.2. Train and evaluate periodic fields and conditional atomic paths."""
import argparse
from contextlib import closing, nullcontext
from dataclasses import asdict
import datetime
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils import _pytree as pytree

from phasewm import (STEP_PS, PhaseConfig, ProtocolControl, HMZPhaseWM, HierarchicalSimulator,
                     multiscale_kernel_score, physical_path, state_path)
from phasewm import FastEAMOracle, calibrate_scales, phase_loss
from phasewm.graph import image
from phasewm.hierarchy import FieldRecord, block_kin, stack_records, MESO, MACRO
from phasewm.simulate import checkpoint_config, load_model
from . import v83_experiment as ex
from . import v83_hypotheses as hyp


def batch_context(model, data, rows, device):
    """Use only the observed prefix and externally supplied protocol controls."""
    prefix = ex.frames(data, rows, slice(0, ex.HISTORY), device)
    if "protocols" in data:
        controls = [ProtocolControl(**data["protocols"][i]) for i in rows]
    elif "temp_K" in data:
        controls = [ProtocolControl(temp_start=float(data["temp_K"][i])) for i in rows]
    else:
        controls = [ProtocolControl()]*len(rows)
    p = torch.cat([c.features(1) for c in controls]).to(prefix[0])
    z = model.e0.encode_law(*prefix, p) if model.cfg.multi_law else None
    return prefix, p, z


def _block(data, rows, start, size, device):
    return ex.frames(data, rows, slice(start, start+size), device)


@torch.no_grad()
def project_bank(model, data, device):
    """Cache completed blocks once after freezing the first projection."""
    count = min(ex.verify_split(data), ex.HORIZON)//MESO
    rows = np.arange(len(data["q"]))
    records = []
    for j in range(count+1):
        block = _block(data, rows, j*MESO, MESO+1, device)
        records.append(model.pi1(physical_path(*block)))
    return stack_records(records)


@torch.no_grad()
def macro_path(model, meso, shift=0, *, data=None):
    """An observed prefix followed by complete, nonoverlapping blocks."""
    n = meso.A.size(1)
    records = [model.init_macro_from_prefix(meso.select((slice(None), shift)))]
    for j in range(shift+1, n-3, 4):
        kin = None
        if data is not None:
            block = _block(data, slice(None), j*MESO, MACRO+1, meso.A.device)
            kin = block_kin(physical_path(*block))
        records.append(model.pi2(_at(meso, slice(j, j+4)), kin=kin))
    return stack_records(records)


def _at(path, i):
    return path.select((slice(None), i))


def _history(op, path, end, z):
    m = None
    for i in range(end):
        m = op.observe(_at(path, i), m, z)
    return m


def temporal_draw(model, level, target, p, z, *, memory=None, conditioning=None):
    """Autonomous after frame zero. No rollout can access a future target value."""
    op = model.e1 if level == 1 else model.e2
    path = [_at(target, 0)]
    for _ in range(1, target.A.size(1)):
        current = path[-1]
        memory = op.observe(current, memory, z)
        guide = None if conditioning is None else model.b1(current, *conditioning)
        path.append(op(current, memory, p, z, guidance=guide))
    return stack_records(path)


def _twice(*args):
    """Draw-major batching of conditioning tensors, preserving optional inputs."""
    return pytree.tree_map_only(torch.Tensor, lambda t: torch.cat((t, t)), args)


def _pair_score(model, draws, truth, scales=None):
    b = len(truth[0])
    return multiscale_kernel_score(draws.select(slice(None, b)), draws.select(slice(b, None)),
                                   truth, cfg=model.cfg, scales=scales)


def _projection_loss(model, stage, data, rows, meso, rng, device, *, update=1):
    # The disposable decoder predicts all subsequent observations, including
    # every 0.1 ps frame for the first projection. It is never a rollout input.
    if stage == "B1":
        start = int(rng.integers(data["q"].size(1)-2*MESO))
        path = physical_path(*_block(data, rows, start, 2*MESO+1, device))
        state = model.pi1(_at(path, slice(0, MESO+1)))
        target = model.pi1.observations(_at(path, slice(MESO, None)))
    else:
        # Reserve one in every four updates for short histories, including
        # update one. All other updates can draw from the full set of origins.
        count = meso.A.size(1)-4
        start = int(rng.integers(min(3, count) if update % 4 == 1 else count))
        path = meso.select(rows)
        state = (model.pi2(_at(path, slice(start-3, start+1))) if start >= 3
                 else model.init_macro_from_prefix(_at(path, start)))
        future = _at(path, slice(start+1, start+5))
        target = torch.cat((future.shells, future.kin), -1)
    target = target.movedim(1, -2).flatten(-2)
    loc, raw = model.predictor(state.A).chunk(2, -1)
    noise = loc.new_empty(2, *loc.shape).normal_()
    a, b = loc+F.softplus(raw)*noise
    return multiscale_kernel_score(a, b, target, cfg=model.cfg)


def _atomic_window(model, data, rows, rng, device, horizon):
    prefix, p, z = batch_context(model, data, rows, device)
    span = ex.HISTORY+horizon
    starts = rng.integers(data["q"].size(1)-span+1, size=len(rows))
    block = ex.frames(data, rows[:, None], starts[:, None]+np.arange(span), device)
    state = model.e0.initialize(*(x[:, :ex.HISTORY] for x in block), protocol=p, l_ref=prefix[2][:, 0])
    target = physical_path(*(x[:, MESO:] for x in block)) if horizon else None
    return state, p, z, target


def _live_forks(model, data, rows, paths, rng, device, oracle, bucket, args, update):
    """Keep the material/protocol dispatch in the oracle, never in the learned inputs."""
    group, ddp, rank, world = ex._ddp_info()
    md = None
    if len(rows):
        state, p, z, _ = _atomic_window(model, data, rows, rng, device, 0)
        specs = [paths["fork_specs"][i] for i in rows]
        seed = args.seed+1_000_000*update+10_000*rank
        with torch.no_grad():
            md = ex._fork_pairs(oracle, state, specs, False, seed, args.probe_substeps, model.cfg.substeps)
    local, total, keep, _ = ex._fork_stats(md, data["q"][:0].to(device), False, group if ddp else None, rank, world)
    if local:
        if local != len(rows):
            state, p, z = state.select(keep), p[keep], None if z is None else z[keep]
        a, b = ex._replicas(md.path, keep)
        probe_a, probe_b = ex._replicas(md.probe_path, keep)
        with ex._eager_for_partial_batch(model.e0, local != len(rows)):
            live, observed = phase_loss(model.e0, state, a, paths["scales"], p, z, paired=b,
                                        probe_substeps=args.probe_substeps, probe_target=probe_a,
                                        probe_paired=probe_b, defer_ema=True)
            weight = local/total
            bucket.record("live", live, weight)
            bucket.observed.add_(observed, alpha=weight)
            bucket.backward(weight*live)
    return total


def _loss(model, stage, data, rows, paths, update, rng, device, *, bridge_steps=2):
    if stage.startswith("B"):
        return _projection_loss(model, stage, data, rows, paths.get("meso"), rng, device, update=update)
    if stage == "A":
        h = min(model.cfg.max_h, data["q"].size(1)-ex.HISTORY)
        s, p, z, target = _atomic_window(model, data, rows, rng, device, h)
        return phase_loss(model.e0, s, target, paths["scales"], p, z)

    # E0 is frozen throughout C, D and E. Encode each 17-frame prefix once.
    if "context" not in paths:
        with torch.no_grad():
            prefix, controls, codes = batch_context(model, data, np.arange(len(data["q"])), device)
            paths["context"] = prefix[2][:, 0], controls, codes
    l_ref, controls, codes = paths["context"]
    p, z = controls[rows], None if codes is None else codes[rows]

    if stage == "D":
        # Alternate full 96 ps paths and phase-shifted origins using only complete blocks.
        max_shift = min(3, paths["meso"].A.size(1)-5)
        shift = int(rng.integers(1, max_shift+1)) if max_shift and update % 2 == 0 else 0
        if shift not in paths:
            paths[shift] = macro_path(model, paths["meso"], shift, data=data)
        target = paths[shift].select(rows)
        draws = temporal_draw(model, 2, *_twice(target, p, z))
        return _pair_score(model, draws, target, model.e2.scales)

    meso = paths["meso"].select(rows)
    if stage == "C":
        h = min(4, meso.A.size(1)-1)
        j = int(rng.integers(meso.A.size(1)-h))
        target = _at(meso, slice(j, j+h+1))
        m = _history(model.e1, meso, j, z)
        both, p, z, m = _twice(target, p, z, m)
        draws = temporal_draw(model, 1, both, p, z, memory=m)
        return _pair_score(model, draws, target, model.e1.scales)

    # Alternate generated and observed plans. Each stochastic forecast gets
    # its own plans, but the two bridges within a draw share the macro plan.
    generated = update % 2 == 1
    macro = paths[0].select(rows)
    k = int(rng.integers(macro.A.size(1)-1))
    c = _at(macro, k)
    m2 = _history(model.e2, macro, k+1, z)
    j = 4*k
    target = _at(meso, slice(j, j+5))
    m = _history(model.e1, meso, j, z)
    offset = int(rng.integers(4))
    m1 = m
    for t in range(offset+1):
        m1 = model.e1.observe(_at(target, t), m1, z)
    sub_offset = int(rng.integers(MESO-bridge_steps+1))
    block = _block(data, rows, (j+offset)*MESO+sub_offset, ex.HISTORY+bridge_steps, device)
    s = model.e0.initialize(*(x[:, :ex.HISTORY] for x in block), protocol=p, l_ref=l_ref[rows])
    observed = physical_path(*(x[:, ex.HISTORY-1:] for x in block))

    # Duplicate conditioning only. Each half draws independent field and atomic noise.
    s, p, z, c, m2, m, m1, both = _twice(s, p, z, c, m2, m, m1, target)
    plan2 = model.e2(c, m2, p, z) if generated else _twice(_at(macro, k+1))[0]
    fields = temporal_draw(model, 1, both, p, z, memory=m, conditioning=(plan2, m2))
    w = _at(both, offset)
    plan1 = (model.e1(w, m1, p, z, guidance=model.b1(w, plan2, m2)) if generated
             else _at(both, offset+1))
    states, cost = model.atomic_block(s, p, z, w, plan1, m1, c, plan2, m2,
                                      steps=bridge_steps, return_trust=True)

    bridge1 = _pair_score(model, fields, target, model.e1.scales)
    bridge0 = _pair_score(model, state_path(states), observed)
    return bridge1+bridge0+.02*cost


def _broadcast(module):
    if dist.is_initialized():
        for tensor in module.state_dict().values():
            dist.broadcast(tensor, src=0)


@torch.no_grad()
def _diagnose(model, data, macro, device):
    rows = np.arange(min(12, len(data["q"])))
    prefix, p, z = batch_context(model, data, rows, device)
    target = macro.select(rows)
    memory = model.e2.observe(_at(target, 0), z_law=z)
    draws = tuple(temporal_draw(model, 2, target, p, z) for _ in range(2))
    return mz_decomposition(model, target, draws, memory, physical_path(*prefix))


def _clocks(duration):
    return {mode: dict(step_ps=stride*STEP_PS, forecast_frames=duration//stride,
                       forecast_ps=duration//stride*stride*STEP_PS)
            for mode, stride in HierarchicalSimulator.strides.items()}


def train(model, data, device, args):
    _, ddp, rank, world = ex._ddp_info()
    device = torch.device(device)
    duration = ex.verify_split(data)
    if duration < MACRO and args.stages != "A":
        raise ValueError("Stages B–E need at least 64 consecutive forecast frames (6.4 ps)")
    batch_long = getattr(args, "batch_long", None) or args.batch
    micro_batch_long = getattr(args, "micro_batch_long", None) or args.micro_batch
    proj_updates = getattr(args, "proj_updates", None) or args.updates
    field_updates = args.field_updates or args.updates
    budgets = dict(A=args.updates, B1=proj_updates, B2=proj_updates, C=field_updates,
                   D=field_updates, E=args.bridge_updates)
    if min(args.batch, batch_long) < world:
        raise ValueError("Both --batch and --batch-long must cover all ranks")
    data = ex._training_bank(data, device)
    model.train()
    if rank == 0:
        prefix = physical_path(*_block(data, slice(None), 0, ex.HISTORY, device))
        calibrate = calibrate_scales if args.ckpt or args.e0_ckpt else model.e0.calibrate_
        scales = torch.stack(calibrate(prefix))
    else:
        scales = data["q"].new_empty(3, device=device)
    if ddp:
        dist.broadcast(scales, src=0)
    _broadcast(model)
    torch.manual_seed(args.seed+100003*rank)
    sampler = np.random.default_rng(args.seed)
    rng = np.random.default_rng(args.seed+100003*rank)
    horizon = min(duration, ex.HORIZON)
    summary = dict(version=model.version, config=asdict(model.cfg), timing=model.cfg.timing(horizon),
                   modes=_clocks(horizon), parents=len(data["q"]), updates={},
                   stages=args.stages, seed=args.seed, batch=args.batch, micro_batch=args.micro_batch,
                   batch_long=batch_long, micro_batch_long=micro_batch_long,
                   bridge_steps=args.bridge_steps, bridge_ps=args.bridge_steps*STEP_PS)
    paths = {"scales": scales.unbind()}
    live = "A" in args.stages and device.type == "cuda" and not args.no_live
    summary["live"] = live
    if live:
        probe, k = args.probe_substeps, model.cfg.substeps
        if not 0 < probe <= k or 100*probe % k:
            raise ValueError("The live probe must land on an MD tick within the first 0.1 ps")
        materials, protocols, _ = ex.conditions(data)
        paths["fork_specs"] = list(zip(materials, protocols, strict=True))
        summary.update(fork_every=args.fork_every, fork_batch=args.fork_batch, fork_frames=1,
                       fork_ps=STEP_PS, probe_substeps=probe, probe_ps=STEP_PS*probe/k)
    groups = {"A": [model.e0], "B1": [model.pi1], "B2": [model.pi2], "C": [model.e1],
              "D": [model.e2], "E": [model.b1, model.b0]}
    if rank == 0:
        ex.atomic(args.out/"metrics.jsonl", "")
    for stage in (s for s in groups if s[0] in args.stages):
        updates = budgets[stage]
        batch, micro_batch = ((batch_long, micro_batch_long) if stage in ("D", "E")
                              else (args.batch, args.micro_batch))
        model.requires_grad_(False)
        if stage in ("B2", "C", "D", "E") and "meso" not in paths:
            paths["meso"] = project_bank(model, data, device)
        if stage in ("D", "E") and 0 not in paths:
            paths[0] = macro_path(model, paths["meso"], data=data)
        if stage == "C":
            model.e1.calibrate_(paths["meso"])
        if stage == "D":
            model.e2.calibrate_(paths[0])
        if stage.startswith("B"):
            width = 21*(MESO if stage == "B1" else 4)
            model.predictor = torch.nn.Linear(16, 2*width).to(device)
        for part in groups[stage]:
            part.requires_grad_(True)
        _broadcast(model)
        bucket = ex._StepBuffer(model)
        opt = torch.optim.AdamW(bucket.params, lr=args.lr)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates)
        pool = closing(FastEAMOracle(gpu=device.index)) if stage == "A" and live else nullcontext()
        with pool as oracle:
            for update in range(1, updates+1):
                opt.zero_grad(set_to_none=True)
                bucket.flat.zero_()
                indices = sampler.integers(len(data["q"]), size=batch)
                shard = np.array_split(indices, world)[rank]
                for i in range(0, len(shard), micro_batch):
                    rows = shard[i:i+micro_batch]
                    loss = _loss(model, stage, data, rows, paths, update, rng, device, bridge_steps=args.bridge_steps)
                    weight = len(rows)/batch
                    bucket.record("archive", loss, weight)
                    bucket.backward(loss*weight)
                valid = None
                if oracle is not None and (update-1) % args.fork_every == 0:
                    parents = sampler.integers(len(data["q"]), size=args.fork_batch)
                    rows = np.array_split(parents, world)[rank]
                    valid = _live_forks(model, data, rows, paths, rng, device, oracle, bucket, args, update)
                accepted, metrics = ex._ddp_step(bucket, opt, dist if ddp else None)
                if not accepted:
                    raise FloatingPointError(f"Nonfinite stage {stage} update {update}")
                if valid:
                    model.e0.update_spread_(bucket.observed)
                schedule.step()
                if rank == 0:
                    row = dict(stage=stage, update=update, batch=batch, micro_batch=micro_batch,
                               score=metrics["archive"]+metrics["live"])
                    if stage == "E":
                        row.update(generated_plans=update % 2 == 1, bridge_steps=args.bridge_steps,
                                   bridge_ps=args.bridge_steps*STEP_PS)
                    if valid is not None:
                        row.update(archive=metrics["archive"], live=metrics["live"] if valid else None,
                                   valid_forks=valid, invalid_forks=args.fork_batch-valid)
                    with (args.out/"metrics.jsonl").open("a", encoding="utf-8") as log:
                        print(json.dumps(row, allow_nan=False), file=log)
                    if update == 1 or update % 10 == 0:
                        print(row, flush=True)
        opt.zero_grad(set_to_none=True)
        summary["updates"][stage] = updates
        if stage.startswith("B"):
            del model.predictor
        if stage == "B1":
            continue
        if rank == 0:
            if stage == "D":
                summary["mz_decomposition"] = _diagnose(model, data, paths[0], device)
            ckpt = dict(summary, stage=stage[0], model=model.state_dict())
            ex.atomic(args.out/f"model_{stage[0]}.pt", ckpt)
    if rank == 0:
        ex.atomic(args.out/"checkpoint.pt", ckpt)
        hyp._json(args.out/"train_summary.json", summary)
    return summary


def load_hierarchy(path, device="cpu"):
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    if ckpt["version"] != HMZPhaseWM.version or ckpt["timing"]["operator_step_ps"] != STEP_PS:
        raise ValueError(f"Expected a {HMZPhaseWM.version} checkpoint with 0.1 ps atomic cadence")
    model = HMZPhaseWM(checkpoint_config(ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def _run(args, device):
    _, ddp, rank, _ = ex._ddp_info()
    torch.manual_seed(args.seed)
    bank = torch.load(args.bank, weights_only=True, map_location="cpu")
    if args.command == "build-enriched-clean476":
        if ddp or device.type != "cuda":
            raise ValueError("Use one CUDA device for native trajectory generation")
        if args.bank.resolve() == args.out.resolve():
            raise ValueError("The enriched split needs a separate output file")
        if ex.verify_split(bank["test"]) != ex.HORIZON:
            raise ValueError("Expected the original 96 ps test split")
        bank["train"] = ex.build_split(bank["atoms"], args.train_parents, args.seed, args.gpu)
        ex.verify_split(bank["train"])
        bank["train_seed"] = args.seed
        ex.atomic(args.out, bank)
        return
    args.out.mkdir(exist_ok=True, parents=True)
    if args.ckpt:
        model = load_hierarchy(args.ckpt, device)
    elif args.e0_ckpt:
        model = HMZPhaseWM(e0=load_model(args.e0_ckpt)).to(device)
        if args.multi_law and not model.cfg.multi_law:
            raise ValueError("Requested multi-law training with a single-law E0 checkpoint")
    else:
        cfg = PhaseConfig(hidden=args.hidden, multi_law=args.multi_law, substeps=args.substeps,
                          max_h=args.max_h, cutoff=args.cutoff, max_neighbors=args.max_neighbors,
                          rank=args.rank, mod_gain=args.mod_gain)
        model = HMZPhaseWM(cfg).to(device)
    if device.type == "cuda":
        model.e0.compile_()
    if args.command == "train":
        return train(model, bank["train"], device, args)
    if args.command == "eval":
        summary = sealed_evaluation(model, bank[args.split], args.modes, device, args)
        if rank == 0:
            hyp._json(args.out/"summary.json", summary)
        return summary
    evaluation = torch.load(args.eval_bank, weights_only=True, map_location="cpu") if args.eval_bank else bank
    return optimize_hypotheses(model, bank["train"], evaluation[args.split], args.modes, device, args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--bank", type=Path, required=True)
    common.add_argument("--out", type=Path, required=True)
    common.add_argument("--gpu", type=int, default=0, help="Local CUDA index, -1 for CPU")
    common.add_argument("--seed", type=int, default=42)
    build = commands.add_parser("build-enriched-clean476", parents=[common], help="Replace only the train split")
    build.add_argument("--train-parents", type=int, default=48)
    fit = commands.add_parser("train", parents=[common], help="Fit E0, projections, E1, E2 and bridges")
    source = fit.add_mutually_exclusive_group()
    source.add_argument("--ckpt", type=Path)
    source.add_argument("--e0-ckpt", type=Path)
    fit.add_argument("--stages", default="ABCDE", help="Ordered subset of ABCDE. B fits both projections")
    fit.add_argument("--updates", type=int, default=100, help="Stage A updates and default for B, C and D")
    fit.add_argument("--proj-updates", type=int, help="Updates for each projector B1 and B2 (default --updates)")
    fit.add_argument("--field-updates", type=int, help="Updates for each field C and D (default --updates)")
    fit.add_argument("--bridge-updates", type=int, default=120, help="Stage E updates (default 120)")
    fit.add_argument("--bridge-steps", type=int, default=2, choices=range(1, MESO+1),
                     help="Atomic forecast frames per Stage E window (default 2 frames, 0.2 ps)")
    fit.add_argument("--batch", type=int, default=6)
    fit.add_argument("--micro-batch", type=int, default=1)
    fit.add_argument("--batch-long", type=int, help="Global batch for D and E (default --batch)")
    fit.add_argument("--micro-batch-long", type=int, help="Per-rank cap for D and E (default --micro-batch)")
    fit.add_argument("--no-live", action="store_true", help="Archive-only Stage A (automatic on CPU)")
    fit.add_argument("--fork-every", type=int, default=2)
    fit.add_argument("--fork-batch", type=int, default=18, help="Global number of paired Stage A restarts")
    fit.add_argument("--probe-substeps", type=int, default=2, help="Probe ticks at E0 resolution (2/10 = 20 fs)")
    fit.add_argument("--lr", type=float, default=.001)
    fit.add_argument("--multi-law", action="store_true")
    for flag in ("hidden", "rank", "max_h", "substeps", "max_neighbors", "cutoff", "mod_gain"):
        value = getattr(PhaseConfig(), flag)
        fit.add_argument("--"+flag.replace("_", "-"), type=type(value), default=value)
    for name in ("eval", "optimize-hypotheses"):
        cmd = commands.add_parser(name, parents=[common], help=("Score physical trajectories and throughput"
                                  if name == "eval" else "Fit and compress trajectory law codes"))
        cmd.add_argument("--ckpt", type=Path, required=True)
        cmd.add_argument("--split", default="test")
        cmd.add_argument("--eval-batch", type=int, default=2)
        modes = list(HierarchicalSimulator.strides) if name == "eval" else ["micro", "macro"]
        cmd.add_argument("--modes", nargs="+", choices=modes, default=modes)
        if name == "eval":
            cmd.add_argument("--draws", type=int, default=4)
        else:
            cmd.add_argument("--eval-bank", type=Path)
            cmd.add_argument("--opt-steps", type=int, default=35)
    args = parser.parse_args(argv)
    for key in ("batch", "micro_batch", "updates", "batch_long", "micro_batch_long", "proj_updates",
                "field_updates", "bridge_updates",
                "fork_every", "fork_batch", "probe_substeps", "lr", "eval_batch", "draws", "train_parents", "opt_steps"):
        value = getattr(args, key, None)
        if value is not None and not value > 0:
            parser.error(f"Expected positive --{key.replace('_', '-')}")
    if args.command == "train" and (not args.stages or args.stages != "".join(c for c in "ABCDE" if c in args.stages)):
        parser.error("Use an ordered subset of ABCDE")
    gpu = int(os.getenv("LOCAL_RANK", args.gpu)) if args.gpu >= 0 and torch.cuda.is_available() else None
    device = torch.device("cpu" if gpu is None else f"cuda:{gpu}")
    if gpu is not None:
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
    init = int(os.getenv("WORLD_SIZE", 1)) > 1 and not dist.is_initialized()
    if init:
        dist.init_process_group("nccl" if gpu is not None else "gloo", timeout=datetime.timedelta(hours=2))
    try:
        return _run(args, device)
    finally:
        if init:
            dist.destroy_process_group()


# Frozen-operator law discovery

def _hypothesis_cases(model, data, mode, steps, device, rank, world, batch):
    """Shard by parent. Project each completed reference block only once."""
    ids = np.arange(rank, len(data["q"]), world)
    if not len(ids):
        return
    with torch.no_grad():
        if mode == "macro":
            # A test bank can also contain panels and labels on unrelated axes.
            shard = {k: data[k][rank::world] for k in ("q", "v", "box")}
            clock = data["time_ps"]
            shard["time_ps"] = clock if clock.ndim == 1 else clock[rank::world]
            target = macro_path(model, project_bank(model, shard, device), data=shard)
        else:
            window = slice(ex.HISTORY-1, ex.HISTORY+steps)
            target = physical_path(*ex.frames(data, ids, window, device))
    for start in range(0, len(ids), batch):
        sl = slice(start, start+batch)
        with torch.no_grad():
            prefix, p, enc = batch_context(model, data, ids[sl], device)
            origin = model.e0.initialize(*prefix, protocol=p) if mode == "micro" else None
        yield ids[sl], enc, origin, p, target.select((sl, slice(steps+1)))


def _law_objective(model, origin, p, target, seed):
    """Same independent draw pair for every code at these conditioning origins."""
    def draw(z):
        if origin is None:
            return temporal_draw(model, 2, target, p, z)
        path = model.e0.rollout(origin, target.q.size(1)-1, p, z, calibrate_noise=True,
                                checkpointed=torch.is_grad_enabled())
        return state_path([origin, *path])

    def score(z, iteration=0):
        with torch.random.fork_rng(devices=[p.device] if p.is_cuda else []):
            if p.is_cuda:
                torch.cuda.manual_seed(seed)
            else:
                torch.default_generator.manual_seed(seed)
            a, b = draw(z), draw(z)
        sc = model.e2.scales if origin is None else None
        return multiscale_kernel_score(a, b, target, cfg=model.cfg, scales=sc, per_window=True)
    return score


def _macro_meter(model):
    """Count only modules used for prefix encoding and autonomous macro dynamics."""
    meter = torch.nn.Module()
    meter.cfg, meter.code_origin = model.cfg, model.e0.code_origin
    meter.E_law = model.e0.E_law
    meter.pi1, meter.pi2, meter.e2 = model.pi1, model.pi2, model.e2
    return meter


def optimize_hypotheses(model, train, test, modes, device, args):
    """Fit on training paths. Only prefix encodings assign held-out laws."""
    if not model.cfg.multi_law or not modes or set(modes)-{"micro", "macro"}:
        raise ValueError("Law discovery requires a multi-law checkpoint and micro or macro modes")
    _, _, rank, world = ex._ddp_info()
    model.eval().requires_grad_(False)
    report, artifacts = {}, {}
    durations = [ex.verify_split(data) for data in (train, test)]
    for mode in modes:
        stride = MACRO if mode == "macro" else 1
        limit = ex.HORIZON if mode == "macro" else model.cfg.max_h
        fit_h, eval_h = [min(limit, t)//stride for t in durations]
        if min(fit_h, eval_h) < 1:
            raise ValueError(f"{mode} law discovery needs at least {stride} forecast frames")
        local = []
        for ids, enc, origin, p, target in _hypothesis_cases(
                model, train, mode, fit_h, device, rank, world, 1):
            i = int(ids[0])
            objective = _law_objective(model, origin, p, target, args.seed+100003*i)
            code, stats = hyp.optimize_code(objective, enc, steps=args.opt_steps, z_max=model.cfg.z_max)
            local.append((i, code.cpu(), enc[0].cpu(), stats))
        fitted = sorted(hyp._gather(local))
        otp, encoded = [torch.stack([row[j] for row in fitted]) for j in (1, 2)]
        meter = _macro_meter(model) if mode == "macro" else model.e0
        sweep = list(hyp.dictionary_sweep(meter, otp.to(device), encoded.to(device)))

        local = []
        with torch.no_grad():
            for ids, enc, origin, p, target in _hypothesis_cases(
                    model, test, mode, eval_h, device, rank, world, args.eval_batch):
                choices = [enc if stats["name"] == "encoder" else
                           book[(enc[:, None]-book).square().sum(-1).argmin(1)] for stats, book, _ in sweep]
                score = _law_objective(model, origin, p, target, args.seed+50000000+100003*int(ids[0]))
                values = torch.stack([score(z) for z in choices], 1).cpu()
                local.extend(zip(ids.tolist(), torch.stack(choices, 1).cpu(), values, strict=True))
        held = sorted(hyp._gather(local))
        choices, values = [torch.stack([row[j] for row in held]) for j in (1, 2)]
        if not values.isfinite().all():
            raise FloatingPointError(f"Nonfinite {mode} held-out trajectory score")

        rows, tables = [], []
        for j, (stats, book, labels) in enumerate(sweep):
            loss = float(values[:, j].mean())
            g = 1/(1+max(0., loss))
            rows.append(dict(stats, table=j, assignment="encoder" if j == 0 else "nearest_enc",
                             heldout_archive_loss=loss, G_mean=g, GxC=g*stats["C_mean"]))
            tables.append(dict(codebook=book.cpu(), train_indices=labels.cpu(), eval_codes=choices[:, j]))
        points = np.array([(row["G_mean"], row["C_mean"]) for row in rows])
        frontier = [j for j, x in enumerate(points)
                    if not ((points >= x).all(1) & (points > x).any(1)).any()]
        dt = stride*STEP_PS
        meta = dict(seed=args.seed, opt_steps=args.opt_steps, history_frames=ex.HISTORY,
                    history_ps=(ex.HISTORY-1)*STEP_PS, source_step_ps=STEP_PS, operator_step_ps=dt,
                    train_frames=fit_h, train_ps=fit_h*dt, forecast_frames=eval_h, forecast_ps=eval_h*dt,
                    scored_path="periodic fields" if mode == "macro" else "physical",
                    G_mean="1 / (1 + nonnegative held-out kernel score)",
                    C_mean="mean savings in law count, code rate, model bits and dimension")
        report[mode] = dict(meta=meta, simulations=[dict(index=i, **s) for i, _, _, s in fitted],
                            rows=rows, pareto_indices=frontier, pareto=[rows[i] for i in frontier])
        artifacts[mode] = dict(meta=meta, z_otp=otp, z_enc=encoded, z_enc_eval=choices[:, 0],
                               tables=tables, heldout_scores=values)
    if rank == 0:
        ex.atomic(args.out/"hypotheses_opt.pt", artifacts)
        hyp._json(args.out/"hypotheses_pareto.json", report)
    return report


# Sealed evaluation

@torch.no_grad()
def mz_decomposition(model, target, draws, memory, prefix):
    """Split squared RKHS error using nested empirical conditional means."""
    from phasewm.scoring import kernel_gram

    n = len(memory)
    result = dict(parents=n, draws_per_parent=len(draws), coarse_counts=[], refined_counts=[],
                  transition_mmd=None, compression_memory_sufficiency_gap=None,
                  estimator="In-sample squared kernel distances on nested finite partitions. "
                            "Includes sampling noise and binning error. Requires at least eight parents.")
    if n < 8:
        return result
    # Split on a leading component of each conditioning summary. No forecast
    # outcomes enter either partition. Keep at least two parents per leaf.
    def bisect(features, ids, minimum):
        x = features.double().cpu()[ids]
        x = (x-x.mean(0))/x.std(0).clamp_min(1e-10)
        axis = torch.linalg.svd(x, full_matrices=False).Vh[0]
        values, order = (x @ axis).sort()
        cuts = torch.arange(minimum, len(ids)-minimum+1)
        cuts = cuts[values[cuts]-values[cuts-1] > 1e-8]
        if not len(cuts):
            return [ids]
        cut = int(cuts[(2*cuts-len(ids)).abs().argmin()])
        return [ids[order[:cut]], ids[order[cut:]]]

    state = torch.cat((_at(target, 0).local().mean((1, 2, 3)), memory.mean((1, 2, 3)),
                       target.length[:, 0].flatten(1), target.K[:, 0].flatten(1)), 1)
    history = torch.cat((prefix.length.flatten(1), prefix.v.square().mean((2, 3)),
                         image(prefix.q.diff(dim=1)).square().mean((2, 3))), 1)
    coarse = bisect(state, torch.arange(n), 4)
    refined = [part for group in coarse for part in bisect(history, group, 2)]
    result.update(coarse_counts=list(map(len, coarse)), refined_counts=list(map(len, refined)))

    def projector(groups):
        matrix = torch.zeros(n, n, dtype=torch.float64)
        for ids in groups:
            matrix[ids[:, None], ids] = 1/len(ids)
        return matrix

    # For nested projectors F C = C, the errors C(Y-M) and (F-C)Y are
    # orthogonal. M is the empirical two-draw model mean for each parent.
    c, f = projector(coarse), projector(refined)
    paths = FieldRecord(*(torch.cat(xs) for xs in zip(target, *draws, strict=True)))
    gram = kernel_gram(paths, cfg=model.cfg, scales=model.e2.scales).double().cpu()

    def squared_norm(weights):
        size = weights.size(1)
        return float(((weights @ gram[:size, :size])*weights).sum().clamp_min(0)/n)

    result["transition_mmd"] = squared_norm(torch.cat((c, -c/2, -c/2), 1))
    if len(refined) > len(coarse):
        result["compression_memory_sufficiency_gap"] = squared_norm(f-c)
    return result


def _path_stats(x, box):
    """Physical samples including the conditioning origin, at the reported cadence."""
    from phasewm.graph import HAS_TRITON, cell_list, radius_graph

    q = x / box[:, :, None]
    dx = (image(q.diff(dim=1)) * box[:, 1:, None]).sum(1)
    n = q.size(2)
    center = torch.arange(n, device=x.device)[None, :, None]
    # A single close neighbor suffices. Do not drop tied shells on collapsed paths.
    fast = HAS_TRITON and x.is_cuda and x.dtype == torch.float32 and n <= 8192
    search = radius_graph if fast else cell_list
    close = []
    for batch in q[:, 1:].flatten(0, 1).split(max(1, 65536 // n)):
        idx = search(batch, .65 * 2**(1/6), 4)
        close.append((idx != center).any(-1).float().mean(-1))
    return torch.stack((box[:, -1, 0]/box[:, 0, 0], dx.square().sum(-1).mean(1),
                        torch.cat(close).reshape(len(x), -1).mean(1)), 1).cpu().numpy()


def _events(counts, stats, n, dt):
    """First passage and restricted mean in ps. Missing hits are right censored."""
    hit = counts >= round(.1*n)
    seen = hit.any(-1)
    first = np.where(seen, hit.argmax(-1)+1, counts.shape[-1]) * dt
    ratio, msd, close = stats.mean(0)
    return dict(P10=float(seen.mean()), t10=float(np.median(first[seen])) if seen.any() else None,
                RMST10=float(first.mean()), box_ratio=float(ratio), rmsd=math.sqrt(msd),
                u065=float(close), final_crystal_pct=float(counts[:, -1].mean()*100/n))


@torch.inference_mode()
def sealed_evaluation(model, data, modes, device, args):
    """Match both paths to each output clock, without fabricating intermediate frames."""
    import csv
    import io
    from phasewm.hierarchy import deposit_cic
    from . import gpu_labels

    _, ddp, rank, world = ex._ddp_info()
    device = torch.device(device)
    available = ex.verify_split(data)
    materials, controls, p = ex.conditions(data)
    n, draws, history = data["q"].size(2), args.draws, ex.HISTORY
    stride = HierarchicalSimulator.strides
    block = max(stride[m] for m in modes)
    horizon = min(available, ex.HORIZON) // block * block
    if not horizon:
        raise ValueError(f"Need at least {block} forecast frames for this evaluation")
    sims = {mode: HierarchicalSimulator(model, mode=mode) for mode in modes}
    warm_batch = {}
    local = {mode: [] for mode in modes}
    fields = [mode for mode in modes if mode in ("meso", "macro")]
    pending = {mode: [] for mode in fields}
    # Sufficient statistics for one 22-feature ridge probe per cadence.
    totals = torch.zeros(len(fields), 22, 23, dtype=torch.float64, device=device)

    def label(x, box, material):
        # Column zero counts instantaneous solid atoms. Persistence columns need
        # a different history at each cadence and must not be compared here.
        return gpu_labels.label_trajectories(x, box, material, 13, batch_frames=64)[:, 4:, 0].cpu()

    def design(record):
        return torch.cat((torch.ones_like(record.kin[..., :1]), record.shells, record.kin), -1).flatten(2, 4)

    def md_fields(ids, x, v, box, material):
        # Column zero of label_trajectories counts precisely the atoms with
        # positive component IDs. Recover those indicators at field endpoints.
        clock = data["time_ps"]
        clock = clock if clock.ndim == 1 else clock[ids]
        shard = dict(q=x, v=v, box=box, time_ps=clock[..., :x.size(1)])
        meso = project_bank(model, shard, device)
        step = min(stride[m] for m in fields)
        endpoints = slice(history-1+step, None, step)
        cells = []
        for xyz, lengths in zip(x[:, endpoints].flatten(0, 1).split(64),
                                box[:, endpoints].flatten(0, 1).split(64), strict=True):
            sides = lengths.double()
            comp = gpu_labels.crystal_components(xyz.double() % sides[:, None], sides, material)[0]
            fraction, _ = deposit_cic((xyz/lengths[:, None]).remainder(1), (comp > 0).to(xyz)[..., None])
            cells.append(fraction.flatten(1, 3))
        y = torch.cat(cells).unflatten(0, (len(ids), -1))
        result = {}
        for mode in fields:
            path = meso if mode == "meso" else macro_path(model, meso, data=shard)
            every = stride[mode]//step
            result[mode] = (design(path)[:, 1:], y[:, every-1::every])
        return result

    def probe_counts(x, beta):
        fraction = (x*beta[:, None, None]).sum(-1).clamp(0, 1)
        return fraction, n*(fraction*(1+x[..., -1])).mean(-1)

    for material in sorted(set(materials)):
        rows = [i for i in range(rank, len(materials), world) if materials[i] == material]
        for offset in range(0, len(rows), args.eval_batch):
            ids = rows[offset:offset+args.eval_batch]
            x, v, box = ex.frames(data, ids, slice(0, history+horizon), device)
            prefix = x[:, :history], v[:, :history], box[:, :history]
            md = (data["counts"][ids, :horizon, 0].cpu() if not fields and "counts" in data else
                  label(x[:, history-4:], box[:, history-4:], material))
            targets = md_fields(ids, x, v, box, material) if fields else {}
            protocol = p[ids].to(x)
            reference = {}
            for mode, sim in sims.items():
                step = stride[mode]
                if step not in reference:
                    reference[step] = _path_stats(x[:, history-1::step], box[:, history-1::step])
                options = dict(draws=draws, seed=args.seed+100003*ids[0], protocol=protocol)
                if device.type == "cuda":
                    # Keep lazy kernels and shape-specific graph capture outside the benchmark.
                    if warm_batch.get(mode) != len(ids):
                        sim(*prefix, steps=min(horizon//step, max(1, MESO//step)), **options)
                        warm_batch[mode] = len(ids)
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                forecast = sim(*prefix, steps=horizon//step, **options)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ms = (time.perf_counter()-start)*1000 / (len(ids)*draws)
                truth = md[:, step-1::step].numpy()
                if mode in fields:
                    if forecast.shells.shape[:2] != (len(ids)*draws, horizon//step):
                        raise ValueError("Unexpected field batch or cadence")
                    x_md, y_md = targets[mode]
                    xy = torch.cat((x_md, y_md), -1).flatten(1, 2).double()
                    gram = xy[..., :-1].transpose(1, 2) @ xy
                    totals[fields.index(mode)].add_(gram.sum(0))
                    origin = prefix[2][:, -1, 0].repeat_interleave(draws)
                    ratio = forecast.length[:, -1, 0, 0]/origin
                    kin = forecast.kin
                    msd = (kin[..., 1]*(1+kin[..., 3])).mean((2, 3, 4)).sum(1)*(origin/n**(1/3)).square()
                    stats = torch.stack((ratio, msd, torch.zeros_like(msd)), 1).view(len(ids), draws, 3)
                    pending[mode].append((ids, truth, stats.cpu().numpy(), reference[step], ms,
                                          design(forecast), x_md, y_md[..., 0], gram))
                    continue
                y, _, lengths = forecast
                if y.shape != (len(ids)*draws, horizon//step, n, 3) or lengths.shape != (*y.shape[:2], 3):
                    raise ValueError("Unexpected trajectory batch or cadence")
                if not (lengths > 0).all():
                    raise ValueError(f"{mode} generated invalid boxes")
                y, lengths = (torch.cat((a[:, -4:].repeat_interleave(draws, 0), b), 1)
                              for a, b in ((prefix[0], y), (prefix[2], lengths)))
                counts = label(y, lengths, material).numpy().reshape(len(ids), draws, -1)
                wm_stats = _path_stats(y[:, 3:], lengths[:, 3:]).reshape(len(ids), draws, 3)
                for j, i in enumerate(ids):
                    local[mode].append((i, counts[j], truth[j], wm_stats[j], reference[step][j], ms))

    if fields and ddp:
        dist.all_reduce(totals)
    for mode, total in zip(fields, totals, strict=True):
        ridge = .01*torch.eye(22, dtype=total.dtype, device=device)
        for ids, truth, stats, ref, ms, forecast, x_md, y_md, gram in pending[mode]:
            # Hold out the entire parent, including every time and grid cell.
            fit = total-gram if len(materials) > 1 else gram
            beta = torch.linalg.solve(fit[..., :22]+ridge, fit[..., 22:]).squeeze(-1).to(x_md)
            _, counts = probe_counts(forecast, beta.repeat_interleave(draws, 0))
            counts = counts.view(len(ids), draws, -1).cpu().numpy()
            pred, md_hat = probe_counts(x_md, beta)
            mass = (1+x_md[..., -1]).double()
            diag = torch.stack((mass, mass*y_md, mass*y_md.square(),
                                mass*(pred-y_md).square()), -1).sum((1, 2)).cpu().numpy()
            err = np.abs(md_hat.cpu().numpy()-truth).mean(1)*100/n
            for j, i in enumerate(ids):
                local[mode].append((i, counts[j], truth[j], stats[j], ref[j], ms, diag[j], err[j]))
    gathered = [local]
    if ddp:
        gathered = [None]*world
        dist.all_gather_object(gathered, local)

    stream = io.StringIO()
    csv_out = csv.writer(stream, lineterminator="\n")
    csv_out.writerow(("mode", "material", "temp_K", "time_ps", "md_crystal_pct",
                      "wm_crystal_pct", "md_P10", "wm_P10"))
    groups = {}
    for i, (mat, control) in enumerate(zip(materials, controls)):
        groups.setdefault((mat, float(control.temp_start)), []).append(i)
    result = {}
    for mode in modes:
        step = stride[mode]
        dt = step*STEP_PS
        rows = sorted((row for part in gathered for row in part[mode]), key=lambda r: r[0])
        _, wm, md, wm_stats, md_stats, ms = map(np.stack, zip(*(r[:6] for r in rows)))

        def summarize(ids):
            predicted, truth = wm[ids], md[ids]
            metrics = _events(np.concatenate(predicted), np.concatenate(wm_stats[ids]), n, dt)
            if mode in fields:
                weight, y, yy, residual = np.sum([rows[i][6] for i in ids], axis=0)
                variance = yy-y*y/weight
                r2 = 1-residual/variance if variance > 1e-10 else float(residual <= 1e-10)
                metrics.update(field_probe_r2=float(r2),
                               field_probe_md_mae_pct=float(np.mean([rows[i][7] for i in ids])))
            return dict(parents=len(ids), **metrics,
                        md=_events(truth, md_stats[ids], n, dt),
                        atomMAE=float(np.abs(predicted.mean(1)-truth).mean()*100/n))

        by_temp = []
        for (mat, temp), ids in sorted(groups.items()):
            by_temp.append(dict(material=mat, temp_K=temp, **summarize(ids)))
            curves = []
            for counts in (md[ids], np.concatenate(wm[ids])):
                curves.append((counts.mean(0)*100/n,
                               np.maximum.accumulate(counts >= round(.1*n), axis=1).mean(0)))
            for t, (a, b, c, d) in enumerate(zip(*curves[0], *curves[1]), 1):
                csv_out.writerow((mode, mat, temp, round(t*dt, 8), a, c, b, d))
        result[mode] = dict(**summarize(list(range(len(rows)))), per_temperature=by_temp,
                            draws=draws, history_frames=history, history_ps=(history-1)*STEP_PS,
                            source_frames=available, source_step_ps=STEP_PS, source_ps=available*STEP_PS,
                            forecast_frames=horizon//step, step_ps=dt, operator_step_ps=dt,
                            forecast_ps=horizon*STEP_PS, growth_curve="growth_curves.csv",
                            ms_per_rollout=float(ms.mean()), ms_per_96ps=float(ms.mean()*ex.HORIZON/horizon),
                            timing_extrapolated=horizon != ex.HORIZON)
        if mode in fields:
            result[mode].update(field_probe_fit="leave_one_parent_out" if len(rows) > 1 else "single_parent_in_sample",
                                field_probe_lambda=.01, field_probe_r2_scope="mass_weighted_cell_fraction",
                                u065_applicable=False, rmsd_method="cumulative_cell_msd")
    if "micro" in result:
        for metrics in result.values():
            metrics["speedup_vs_micro"] = result["micro"]["ms_per_96ps"]/metrics["ms_per_96ps"]
    if rank == 0:
        ex.atomic(args.out/"growth_curves.csv", stream.getvalue())
    return result


if __name__ == "__main__":
    main()
