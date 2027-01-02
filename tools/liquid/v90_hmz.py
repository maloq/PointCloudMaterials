"""HMZ-PhaseWM v10.0. Train, discover laws and evaluate conditional paths."""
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

from phasewm import (STEP_PS, PhaseConfig, HMZPhaseWM, HierarchicalSimulator, bounded_code,
                     hypothesis_mdl_bits, multiscale_kernel_score, physical_path, state_path)
from phasewm import FastEAMOracle, calibrate_scales, phase_loss
from phasewm.graph import image
from phasewm.hierarchy import FieldRecord, block_kin, stack_records, MESO, MACRO, OBS_CHANNELS
from phasewm.simulate import checkpoint_config, load_model
from . import v83_experiment as ex
from . import v83_hypotheses as hyp


def batch_context(model, data, rows, device):
    """Use only the observed prefix and externally supplied protocol controls."""
    prefix = ex.frames(data, rows, slice(0, ex.HISTORY), device)
    p = ex.conditions(data)[2][rows].to(prefix[0])
    z = model.e0.encode_law(*prefix) if model.cfg.multi_law else None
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
            kin = block_kin(physical_path(*block), model.cfg.atoms_per_cell)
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
        guide = None if conditioning is None else model.b1(current, *conditioning, z_law=z)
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


def _atomic_window(model, data, rows, rng, device, horizon, laws=None):
    prefix, p, z = batch_context(model, data, rows if laws is None else laws, device)
    reference = prefix[2][:, 0] if laws is None else data["box"][rows, 0].to(device)
    span = ex.HISTORY+horizon
    starts = rng.integers(data["q"].size(1)-span+1, size=len(rows))
    block = ex.frames(data, rows[:, None], starts[:, None]+np.arange(span), device)
    state = model.e0.initialize(*(x[:, :ex.HISTORY] for x in block), protocol=p, l_ref=reference)
    target = physical_path(*(x[:, MESO:] for x in block)) if horizon else None
    return state, p, z, target


def _strain_probe(state, signs, amplitude):
    """Keep fractional coordinates, velocities and the trajectory reference fixed."""
    strain = state.length.new_tensor(signs).view(-1, 1, 1)*amplitude
    return state._replace(length=state.length*strain.exp())


def _live_forks(model, data, rows, paths, rng, device, oracle, bucket, args, update):
    """Keep the material/protocol dispatch in the oracle, never in the learned inputs."""
    group, ddp, rank, world = ex._ddp_info()
    # Select interventions before sharding, including when a rank only has one fork.
    seed = args.seed+1_000_000*update
    sampler = np.random.default_rng(seed)
    half, n = len(rows)//2, len(data["q"])
    laws = rows.copy()
    if model.cfg.multi_law and n > 1:
        ids = sampler.permutation(len(rows))[:half]
        laws[ids] = (rows[ids]+sampler.integers(1, n, size=half)) % n
    signs = np.zeros(len(rows))
    signs[sampler.permutation(len(rows))[:half]] = sampler.choice([-1, 1], half)
    shard = np.array_split(np.arange(len(rows)), world)[rank]
    rows, laws = rows[shard], laws[shard]
    md = None
    if len(rows):
        state, p, z, _ = _atomic_window(model, data, rows, rng, device, 0, laws)
        specs = [paths["fork_specs"][i] for i in laws]
        state = _strain_probe(state, signs[shard], args.strain_probe)
        with torch.no_grad():
            md = ex._fork_pairs(oracle, state, specs, False, seed+10_000*rank, args.probe_substeps, model.cfg.substeps)
    local, total, keep, _ = ex._fork_stats(md, data["q"][:0].to(device), False, group if ddp else None, rank, world)
    if local:
        if local != len(rows):
            state, p, z = state.select(keep), p[keep], None if z is None else z[keep]
        a, b = ex._replicas(md.path, keep)
        probe_a, probe_b = ex._replicas(md.probe_path, keep)
        with ex._eager_for_partial_batch(model.e0, local != len(rows)):
            live, observed = phase_loss(model.e0, state, a, paths["scales"], p, z, paired=b,
                                        probe_substeps=args.probe_substeps, probe_target=probe_a,
                                        probe_paired=probe_b, defer_ema=True, rollout_substeps=paths["substeps"])
            weight = local/total
            bucket.record("live", live, weight)
            bucket.observed.add_(observed, alpha=weight)
            bucket.backward(weight*live)
    return total


def _training_fidelity(cfg, args, update):
    if args.multi_fidelity and update <= int(.6*args.updates):
        return min(2, cfg.max_h), min(4, cfg.substeps)
    return cfg.max_h, cfg.substeps


def _distill(model, stage, data, rows, device):
    """Distill E0 into E1, then four frozen E1 steps into E2 at the same perturbed law."""
    with torch.no_grad():
        prefix, p, z = batch_context(model, data, rows, device)
        u = (z+model.code_origin+.15*torch.randn_like(z))*(torch.rand_like(z) > .5)
        z = bounded_code(u, model.cfg.z_max, model.cfg.code_step)-model.code_origin
        w = model.pi1(physical_path(*prefix))
        if stage == "C":
            s = model.e0.initialize(*prefix, protocol=p)
            path = state_path([s, *model.e0.rollout(s, MESO, p, z)])
            level, op, target = 1, model.e1, stack_records([w, model.pi1(path)])
        else:
            c, m, fields = model.init_macro_from_prefix(w), None, []
            for _ in range(MACRO//MESO):
                m = model.e1.observe(w, m, z)
                w = model.e1(w, m, p, z)
                fields.append(w)
            level, op, target = 2, model.e2, stack_records([c, model.pi2(stack_records(fields))])
    draws = temporal_draw(model, level, *_twice(target, p, z))
    return _pair_score(model, draws, target, op.scales)


def _loss(model, stage, data, rows, paths, update, rng, device, *, bridge_steps=2):
    if stage.startswith("B"):
        return _projection_loss(model, stage, data, rows, paths.get("meso"), rng, device, update=update)
    if stage == "A":
        h = paths["horizon"]
        s, p, z, target = _atomic_window(model, data, rows, rng, device, h)
        loss = phase_loss(model.e0, s, target, paths["scales"], p, z, rollout_substeps=paths["substeps"])
        return loss if z is None else loss+model.cfg.law_l1*(z+model.code_origin).abs().sum(1).mean()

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
    plan1 = (model.e1(w, m1, p, z, guidance=model.b1(w, plan2, m2, z_law=z)) if generated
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
    if args.strain_probe is None:
        args.strain_probe = .015 if model.cfg.multi_law else 0.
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
                   multi_fidelity=args.multi_fidelity, strain_probe=args.strain_probe,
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
            width = OBS_CHANNELS*(MESO if stage == "B1" else 4)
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
                if stage == "A":
                    h, paths["substeps"] = _training_fidelity(model.cfg, args, update)
                    paths["horizon"] = min(h, duration)
                for i in range(0, len(shard), micro_batch):
                    rows = shard[i:i+micro_batch]
                    loss = _loss(model, stage, data, rows, paths, update, rng, device, bridge_steps=args.bridge_steps)
                    weight = len(rows)/batch
                    bucket.record("archive", loss, weight)
                    bucket.backward(loss*weight)
                if model.cfg.multi_law and stage in ("C", "D") and update % 4 == 0:
                    loss = _distill(model, stage, data, shard[:2], device)
                    bucket.record("tangent", loss, .25/world)
                    bucket.backward(loss*(.25/world))
                valid = None
                if oracle is not None and (update-1) % args.fork_every == 0:
                    parents = sampler.integers(len(data["q"]), size=args.fork_batch)
                    valid = _live_forks(model, data, parents, paths, rng, device, oracle, bucket, args, update)
                accepted, metrics = ex._ddp_step(bucket, opt, dist if ddp else None)
                if not accepted:
                    raise FloatingPointError(f"Nonfinite stage {stage} update {update}")
                if valid:
                    model.e0.update_spread_(bucket.observed)
                schedule.step()
                if rank == 0:
                    row = dict(stage=stage, update=update, batch=batch, micro_batch=micro_batch,
                               score=metrics["archive"]+metrics["live"]+metrics["tangent"])
                    if stage == "A":
                        row.update(archive_frames=paths["horizon"], archive_ps=STEP_PS*paths["horizon"],
                                   rollout_substeps=paths["substeps"])
                    if metrics["tangent"]:
                        row["distillation"] = metrics["tangent"]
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
    bank = torch.load(args.bank, weights_only=True, map_location="cpu", mmap=args.command == "optimize-hypotheses")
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
                          rank=args.rank, mod_gain=args.mod_gain, atoms_per_cell=args.atoms_per_cell,
                          z_law_dim=args.z_law_dim, law_l1=args.law_l1)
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
    evaluation = torch.load(args.eval_bank, weights_only=True, map_location="cpu", mmap=True) if args.eval_bank else bank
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
    fit.add_argument("--multi-fidelity", action="store_true")
    fit.add_argument("--strain-probe", type=float, help="Log-side perturbation (multi-law default 0.015)")
    for flag in ("hidden", "rank", "max_h", "substeps", "max_neighbors", "cutoff", "mod_gain",
                 "atoms_per_cell", "z_law_dim", "law_l1"):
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
            cmd.add_argument("--codes", type=Path)
            cmd.add_argument("--code-key", choices=("discovered", "encoder", "nearest"), default="discovered")
        else:
            cmd.add_argument("--eval-bank", type=Path)
            cmd.add_argument("--opt-steps", type=int, default=35)
            cmd.add_argument("--no-live", action="store_true")
    args = parser.parse_args(argv)
    for key in ("batch", "micro_batch", "updates", "batch_long", "micro_batch_long", "proj_updates",
                "field_updates", "bridge_updates",
                "fork_every", "fork_batch", "probe_substeps", "lr", "eval_batch", "draws", "train_parents", "opt_steps"):
        value = getattr(args, key, None)
        if value is not None and not value > 0:
            parser.error(f"Expected positive --{key.replace('_', '-')}")
    if args.command == "train":
        if not args.stages or args.stages != "".join(c for c in "ABCDE" if c in args.stages):
            parser.error("Use an ordered subset of ABCDE")
        if args.strain_probe is None and not (args.ckpt or args.e0_ckpt):
            args.strain_probe = .015 if args.multi_law else 0.
        if args.strain_probe is not None and not 0 <= args.strain_probe <= .1:
            parser.error("Expected --strain-probe within the supported log-side range [0, 0.1]")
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

@torch.no_grad()
def _law_case(model, data, i, scales, device, oracle, seed, modes=()):
    """Cache numeric restarts once. Only training parents have archive forecasts."""
    from phasewm.hierarchy import field_channels

    e0 = model.e0
    prefix, p, enc = batch_context(model, data, [i], device)
    origin = e0.initialize(*prefix, protocol=p)
    sx, sv, sl = scales

    n_atoms = prefix[0].size(2)

    def increments(path):
        dx, dv, dl = path.increments()
        # Balance 3N displacement, 3N velocity/force, and 1 box-strain observable equally (1:1:1).
        dl_bal = (dl/sl).flatten(1)*math.sqrt(3*n_atoms)
        return torch.cat(((dx/sx).flatten(1), (dv/sv).flatten(1), dl_bal), 1)

    # One-step restarts strictly inside the observed prefix. No endpoint enters its own state.
    starts = torch.arange(0, MESO, 5, device=device)
    xyz = [x[0, starts] for x in prefix]
    states = [e0.initialize(*xyz, protocol=p, l_ref=prefix[2][:, 0].expand(len(starts), -1))]
    times = starts[:, None]+torch.arange(2, device=device)
    targets = [increments(physical_path(*(x[0, times] for x in prefix)))]
    if oracle is not None:
        pair = _strain_probe(origin.select([0, 0, 0]), [0, -1, 1], .015)
        md = ex._fork_pairs(oracle, pair, [hyp._specs(data)[i]]*3, False, seed)
        keep = md.valid.view(3, 2).all(1)
        if keep.any():
            a, b = ex._replicas(md.path, keep)
            states.append(pair.select(keep))
            targets.append(.5*(increments(a)+increments(b)))
    probe_count = sum(map(len, targets))

    if modes:
        # Hold out the last forecast block at each requested cadence.
        final = data["q"].size(1)-1
        if final-MESO > (MACRO if "macro" in modes else 1):
            states.append(origin)
            targets.append(increments(physical_path(*_block(data, [i], MESO, 2, device))))
        if "micro" in modes:
            tail = _block(data, [i], final-ex.HISTORY, ex.HISTORY+1, device)
            check = e0.initialize(*(x[:, :-1] for x in tail), protocol=p, l_ref=prefix[2][:, 0])
            truth = increments(physical_path(*(x[:, -2:] for x in tail)))
        if "macro" in modes:
            start = final-MACRO
            fields = [model.pi1(physical_path(*_block(data, [i], start-MESO+j, MESO+1, device)))
                      for j in range(0, MACRO+1, MESO)]
            initial = model.init_macro_from_prefix(fields[0])
            kin = block_kin(physical_path(*_block(data, [i], start, MACRO+1, device)), model.cfg.atoms_per_cell)
            future = model.pi2(stack_records(fields[1:]), kin=kin)

    state = pytree.tree_map(lambda *xs: None if xs[0] is None else torch.cat(xs), *states)
    target = torch.cat(targets)

    def predict(s, z):
        noise = s.q.new_zeros(len(s.q), s.q.size(1)+1, e0.noise_width)
        end = e0.step(s, p, noise, z.expand(len(s.q), -1), checkpointed=s.q.is_cuda and torch.is_grad_enabled())
        return increments(state_path((s, end)))

    # Reserve one prefix transition for novel-law validation, with no test forecast.
    windows = dict(probe=slice(probe_count), fit=slice(0 if modes else 1, None))
    if not modes:
        windows["predict"] = slice(1)

    def residual(z, use):
        if use in windows:
            rows = windows[use]
            return (predict(state.select(rows), z)-target[rows]).flatten()
        errors = []
        if "micro" in modes:
            errors.append((predict(check, z)-truth).flatten())
        if "macro" in modes:
            op = model.e2
            eps = initial.A.new_zeros(*initial.A.shape[:-1], op.noise_width)
            code = z.reshape(1, -1)
            pred = op(initial, op.observe(initial, z_law=code), p, code, noise=eps)
            errors.append(((field_channels(pred)-field_channels(future))/op.scales[:-2]).flatten())
        return torch.cat(errors)
    return enc[0], residual


def _sum_ranks(x):
    if dist.is_initialized():
        dist.all_reduce(x)
    return x


def _refit(model, cases, ids, start, steps):
    """Projected Adam for independent codes or one shared code, retaining the best lattice iterate."""
    cfg, origin = model.cfg, model.code_origin
    z = torch.nn.Parameter(start+origin)
    opt = torch.optim.Adam([z], lr=.05)
    best = torch.full((len(z),), torch.inf, device=z.device)
    codes = torch.zeros_like(z)
    group = [(0 if len(z) == 1 else j, cases[i]) for j, i in enumerate(ids) if i in cases]
    # Compare zero, the initialization and each projected update on identical windows.
    for step in range(steps+2):
        with torch.no_grad():
            q = bounded_code(z, cfg.z_max, cfg.code_step, shrink=step > 1) if step else torch.zeros_like(z)
        q.requires_grad_(0 < step <= steps)
        loss = z.new_zeros(len(z))
        for j, residual in group:
            value = residual(q[j]-origin, "fit").square().mean()+cfg.law_l1*q[j].abs().sum()
            loss[j] += value.detach()
            if q.requires_grad:
                value.backward()
        _sum_ranks(loss)
        with torch.no_grad():
            codes = torch.where((loss < best)[:, None], q, codes)
            best = torch.where(loss < best, loss, best)
            if q.requires_grad:
                # Straight-through gradient, pooled over all members even on empty ranks.
                z.grad = _sum_ranks(q.grad if group else torch.zeros_like(q)).mul_(len(z)/len(ids))
                opt.step()
                z.copy_(hyp._project(z, cfg.z_max))
    if not best.isfinite().all():
        raise FloatingPointError("No finite quantized law fit")
    return codes-origin


@torch.no_grad()
def _errors(cases, ids, assigned, use):
    """Residual sum of squares and number of observed coordinates per parent."""
    result = assigned.new_zeros(len(ids), 2, dtype=torch.float64)
    for j, i in enumerate(ids):
        if i in cases:
            r = cases[i](assigned[j], use)
            result[j, 0], result[j, 1] = r.double().square().sum(), r.numel()
    return _sum_ranks(result)


def _dictionary(model, cases, ids, initial, steps):
    """Ward proposes merges. Refit each distinct cluster once, then compare predictive descriptions."""
    m, d = initial.shape
    otp = _refit(model, cases, ids, initial, steps)
    errors = _errors(cases, ids, otp, "predict")
    variance = max(1e-12, float(errors[:, 0].sum()/errors[:, 1].sum()))
    cache = {(i,): (otp[j], errors[j]) for j, i in enumerate(ids)}
    rows, tables = [], []
    levels = [k for k in (m, 24, 16, 12, 8, 6, 5, 4, 3, 2, 1) if k <= m]
    levels = list(dict.fromkeys(levels))
    for k, labels in hyp._ward_levels(otp.cpu(), levels).items():
        centers, totals = [], []
        for label in range(k):
            members = (labels == label).nonzero().flatten().tolist()
            key = tuple(ids[j] for j in members)
            if key not in cache:
                code = _refit(model, cases, key, otp[members].mean(0, True), 16)
                score = _errors(cases, key, code.expand(len(key), -1), "predict")
                cache[key] = code[0], score.sum(0)
            center, total = cache[key]
            centers.append(center)
            totals.append(total)
        assigned = torch.stack(centers)[labels]
        book, labels = assigned.unique(dim=0, return_inverse=True)
        bits = hypothesis_mdl_bits(book+model.code_origin, model.cfg.code_step, m)
        sse, count = torch.stack(totals).sum(0).tolist()
        mse = sse/max(1., count)
        eff_dof = 24.*m
        pred = .5*eff_dof*(mse/variance+math.log(2*math.pi*variance))/math.log(2)
        struct = bits["hypothesis_bits"]
        g, c = 1/(1+mse), 1-struct/(32*d*m)
        rows.append(dict(K=k, **bits, B_struct=struct, B_pred=pred, MDL_bits=struct+pred,
                         G_mean=g, C_mean=c, GxC=g*c, predictive_mse=mse))
        tables.append(dict(codebook=book.cpu(), train_indices=labels.cpu()))
    best = min(range(len(rows)), key=lambda j: rows[j]["MDL_bits"])
    table = tables[best]
    book, labels = table["codebook"].to(otp), table["train_indices"]
    points = np.array([(row["G_mean"], row["C_mean"]) for row in rows])
    frontier = [j for j, x in enumerate(points) if not ((points >= x).all(1) & (points > x).any(1)).any()]
    report = dict(rows=rows, pareto_indices=frontier, pareto=[rows[i] for i in frontier],
                  residual_variance=variance, K_star=len(book), selected_index=best)
    return book, labels, report, dict(z_otp=otp.cpu(), tables=tables)


def optimize_hypotheses(model, train, test, modes, device, args):
    """Choose one shared dictionary using train forecasts. Falsify with prefix restarts only."""
    if not model.cfg.multi_law or not modes or set(modes)-{"micro", "macro"}:
        raise ValueError("Law discovery requires a multi-law checkpoint and micro or macro modes")
    _, _, rank, world = ex._ddp_info()
    model.eval().requires_grad_(False)
    old_eager = model.e0._force_eager
    model.e0._force_eager = True
    try:
        return _optimize_hypotheses_impl(model, train, test, modes, device, args, rank, world)
    finally:
        model.e0._force_eager = old_eager


def _optimize_hypotheses_impl(model, train, test, modes, device, args, rank, world):
    duration = ex.verify_split(train)
    if "macro" in modes and duration < MACRO:
        raise ValueError("Macro validation requires a 6.4 ps training forecast")
    clock_prefix = test["time_ps"][..., :ex.HISTORY]
    if clock_prefix.shape not in ((ex.HISTORY,), (len(test["q"]), ex.HISTORY)):
        raise ValueError("Missing or misaligned discovery timestamps")
    for clock in clock_prefix.reshape(-1, ex.HISTORY):
        ex.check_clock(clock, ex.HISTORY)
    scales = calibrate_scales(physical_path(*_block(train, slice(None), 0, ex.HISTORY, device)))
    device = torch.device(device)
    live = device.type == "cuda" and not getattr(args, "no_live", False)

    def prepare(data, training):
        enc = model.code_origin.new_zeros(len(data["q"]), model.cfg.z_law_dim)
        cases = {}
        for i in range(rank, len(enc), world):
            seed = args.seed+100003*i+(0 if training else 50000000)
            enc[i], cases[i] = _law_case(model, data, i, scales, device, oracle, seed, modes if training else ())
        return _sum_ranks(enc), cases

    with closing(FastEAMOracle(gpu=device.index)) if live else nullcontext() as oracle:
        enc, cases = prepare(train, True)
        held, probes = prepare(test, False)
    ids = list(range(len(enc)))
    book, labels, report, artifacts = _dictionary(model, cases, ids, enc, args.opt_steps)
    train_probe = _errors(cases, ids, book[labels], "probe")
    loss = train_probe[:, 0]/train_probe[:, 1]
    tau = max(float(loss.mean()+3.5*loss.std(correction=0)), 2.2*float(loss.median()))
    ratio = 1.
    if len(book) > 1:
        swap = _errors(cases, ids, book.roll(1, 0)[labels], "probe")
        ratio = float((swap[:, 0]/swap[:, 1]).mean()/loss.mean().clamp_min(1e-12))

    eval_ids = list(range(len(held)))
    scores = []
    for code in book:
        errors = _errors(probes, eval_ids, code.expand_as(held), "probe")
        scores.append(errors[:, 0]/errors[:, 1])
    minimum, choice = torch.stack(scores, 1).min(1)
    if not minimum.isfinite().all():
        raise FloatingPointError("Nonfinite discovery probe")
    nearest = book[choice]
    discovered = nearest.clone()
    novel = (minimum > tau).nonzero().flatten().tolist()
    novel_count = 0
    if novel:
        extra, mapping, report["novel"], artifacts["novel_fit"] = _dictionary(model, probes, novel, held[novel], 40)
        discovered[novel] = extra[mapping]
        novel_count = len(extra)

    meta = dict(seed=args.seed, modes=modes, live=live, opt_steps=args.opt_steps, history_frames=ex.HISTORY,
                history_ps=MESO*STEP_PS, source_step_ps=STEP_PS, operator_step_ps=STEP_PS,
                probe_frames=1, probe_ps=STEP_PS, strain_probe=.015 if live else 0.,
                validation={mode: _clocks(HierarchicalSimulator.strides[mode])[mode] for mode in modes})
    report.update(meta=meta, tau_falsify=tau, falsified_count=len(novel), novel_K_eff=novel_count,
                  novel_indices=novel, probe_loss=minimum.tolist(), train_probe_loss=loss.tolist(),
                  nearest_indices=choice.tolist(), swap_applicable=len(book) > 1,
                  causal_swap_ratio=ratio)
    codes = dict(z_enc_eval=held.cpu(), z_nearest_eval=nearest.cpu(), z_discovered_eval=discovered.cpu())
    if rank == 0:
        ex.atomic(args.out/"hypotheses_opt.pt", dict(**report, **codes, **artifacts, z_enc=enc.cpu()))
    report.update({name: z.tolist() for name, z in codes.items()})
    if rank == 0:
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
    from phasewm.hierarchy import deposit_tsc
    from . import gpu_labels

    _, ddp, rank, world = ex._ddp_info()
    device = torch.device(device)
    available = ex.verify_split(data)
    materials, controls, p = ex.conditions(data)
    codes = None
    code_key = "encoder" if model.cfg.multi_law else "single_law"
    if getattr(args, "codes", None):
        code_key = getattr(args, "code_key", "discovered")
        key = "z_"+("enc" if code_key == "encoder" else code_key)+"_eval"
        codes = torch.load(args.codes, weights_only=True, map_location="cpu")[key]
        if (not model.cfg.multi_law or codes.shape != (len(materials), model.cfg.z_law_dim)
                or not codes.isfinite().all()):
            raise ValueError("Expected one finite code per trajectory for this multi-law checkpoint")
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
    width = 1+OBS_CHANNELS
    totals = torch.zeros(len(fields), width, width+1, dtype=torch.float64, device=device)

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
            fraction, _ = deposit_tsc((xyz/lengths[:, None]).remainder(1), (comp > 0).to(xyz)[..., None],
                                      atoms_per_cell=model.cfg.atoms_per_cell)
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
                if codes is not None:
                    options["z_law"] = codes[ids].to(x)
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
                    msd = (kin[..., 1]*(1+kin[..., -1])).mean((2, 3, 4)).sum(1)*(origin/n**(1/3)).square()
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
        ridge = .01*torch.eye(width, dtype=total.dtype, device=device)
        for ids, truth, stats, ref, ms, forecast, x_md, y_md, gram in pending[mode]:
            # Hold out the entire parent, including every time and grid cell.
            fit = total-gram if len(materials) > 1 else gram
            beta = torch.linalg.solve(fit[..., :-1]+ridge, fit[..., -1:]).squeeze(-1).to(x_md)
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
                            code_key=code_key,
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
