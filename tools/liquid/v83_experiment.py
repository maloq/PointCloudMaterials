"""PhaseWM v8.3. Run with python -m tools.liquid.v83_experiment.

build-{clean476,multitemp,discovery} creates raw tensor banks.
run-{clean476,multitemp,discovery} consumes these or the corresponding v8.2 banks.
Only sealed_evaluation reads crystal labels or the held-out CLEAN-476 futures.
"""
import argparse
from contextlib import contextmanager, nullcontext
import csv
from dataclasses import asdict
import functools
import io
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from phasewm import (STEP_PS, ContinuationCritic, ContinuationValue, FastEAMOracle, Pair,
                     Path as Trajectory, PhaseConfig, PhaseOperator, PhaseSimulator, ProtocolControl,
                     greybox_mechanics_loss, phase_loss, physical_path, state_path,
                     state_to_physical, total_mdl_bits)
from phasewm.graph import gather, geometry, image
from phasewm.model import advance_box
from tools.md import fast_eam_gpu as eam
from tools.md.generate import MATERIALS, init_bulk, melt_and_verify


HISTORY, HORIZON, SIM_CHUNK = 17, 960, 16
DEFAULT_MICRO_BATCH, DEFAULT_FORK_BATCH = 64, 12
HOLD = ProtocolControl(eam.MODE_NPT_ISO, 476., 476., .1, 0., .5, MATERIALS["Al"]["beta"])
HANDOFF, SUFFIX, TANGENT = 16, 64, 4
TEMPS = {
    "Al": [40, 100, 160, 220, 280, 340, 400, 440, 476, 510, 545, 580, 640, 760, 933, 1100],
    "Ni": [60, 180, 300, 420, 540, 660, 780, 870, 960, 1040, 1100, 1160, 1280, 1500, 1728, 2000],
    "Fe": [80, 240, 400, 560, 700, 800, 900, 980, 1060, 1140, 1200, 1280, 1450, 1650, 1811, 2100],
}


def protocol_for(material, temp):
    return ProtocolControl(eam.MODE_NPT_ISO, temp, temp, .1, 0., .5, MATERIALS[material]["beta"])


def interventions(p):
    def rescaled(factor):
        temp = p.temp_start*factor
        return p._replace(temp_start=temp, temp_end=temp)
    return (p._replace(mode=eam.MODE_NVT), rescaled(.8), rescaled(1.2))


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            if isinstance(value, str):
                f.write(value.encode("utf-8"))
            else:
                torch.save(value, f)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def check_clock(times, frames):
    tol = 1e-8 if times.dtype == torch.float64 else 2e-5
    if (not times.is_floating_point() or times.shape != (frames,)
            or not torch.allclose(times.diff(), times.new_full((frames-1,), STEP_PS), rtol=0., atol=tol)):
        raise ValueError("Expected uninterrupted 0.1 ps frames including the history seam")


def build_split(n, parents, seed, gpu, material="Al", temp=476., horizon=HORIZON):
    spec = MATERIALS[material]
    hot = spec["t_hot"]
    hold = protocol_for(material, temp)
    if n == 1024:
        # 2*8^3 sites at the requested initial number density.
        a = spec["a0"] if spec["lattice"] == "bcc" else spec["a0"]/2**(1/3)
        q, box = eam.bulk_bcc(8, a)
        types = None
    else:
        q, box, _, types = init_bulk(material, n)
    v = eam.thermal_velocities(material, n, hot, batches=parents, seed=seed, types=types)
    frames, ticks = {}, []
    with eam.FastEAMBatchedGPU(material, n, batches=parents, seed=seed+17, device=gpu) as md:
        md.set_state(q, v, box, types)
        melt_and_verify(md, material, seed)
        md.step_block(20000, dt=.001, **hold._replace(temp_start=hot)._asdict())
        after_quench = md.elapsed_steps
        md.step_block(400, dt=.001, **hold._asdict())
        for i in range(HISTORY+horizon):
            if i:
                md.step_block(100, dt=.001, **hold._asdict())
            ticks.append(md.elapsed_steps)
            st = md.get_state()
            for key in ("q", "v", "box"):
                x = torch.as_tensor(st[key], dtype=torch.float32)
                if i == 0:
                    frames[key] = x.new_empty(parents, HISTORY+horizon, *x.shape[1:])
                frames[key][:, i] = x
    if ticks[0] != after_quench+400:
        raise ValueError("Unexpected hold origin")
    frames["q"].remainder_(frames["box"][:, :, None])
    times = torch.tensor(ticks, dtype=torch.float64)*.001
    check_clock(times, HISTORY+horizon)
    return dict(frames, time_ps=times, seed=seed, material=[material]*parents,
                temp_K=[temp]*parents, protocols=[hold._asdict() for _ in range(parents)])


def build_bank(args):
    discovery = args.command == "build-discovery"
    materials = args.materials.split(",") if discovery else [args.material]
    if (any(m not in TEMPS for m in materials) or len(materials) != len(set(materials))
            or (discovery and len(materials) < 2)):
        raise ValueError("Discovery requires at least two distinct supported materials")
    bank = dict(atoms=args.atoms, materials=materials, version=PhaseOperator.version,
                timing=PhaseConfig().timing(args.horizon))
    seed = args.seed
    for split in (("train", "test") if discovery else ("train",)):
        groups = []
        for mat in materials:
            indices = range(16)
            if discovery:
                indices = (0, 2, 4, 6, 8, 10, 13, 15) if split == "train" else (1, 7, 11, 14)
            for i in indices:
                parents = args.parents_per_temp if split == "train" else 1
                groups.append(build_split(args.atoms, parents, seed, args.gpu, mat,
                                          TEMPS[mat][i], args.horizon))
                seed += 100003
        data = {k: torch.cat([g[k] for g in groups]) for k in ("q", "v", "box")}
        for key in ("material", "temp_K", "protocols"):
            data[key] = [item for g in groups for item in g[key]]
        data["time_ps"] = torch.stack([g["time_ps"] for g in groups for _ in g["temp_K"]])
        data["seeds"] = [g["seed"] for g in groups for _ in g["temp_K"]]
        bank[split] = data
    atomic(args.out, bank)


def frames(data, rows, time, device):
    return tuple(data[key][rows, time].to(device) for key in ("q", "v", "box"))


def _training_bank(data, device):
    """Keep the original host bank for large datasets and hold-out evaluation."""
    keys = ("q", "v", "box")
    if device.type == "cuda":
        size = sum(data[key].nbytes for key in keys)
        if size < .25*torch.cuda.mem_get_info(device)[0]:
            return dict(data, **{key: data[key].to(device) for key in keys})
    return data


def build_clean476(args):
    train = build_split(args.atoms, args.train_parents, args.seed, args.gpu)
    test = build_split(args.atoms, args.test_parents, args.seed+1000003, args.gpu)
    origin = frames(test, slice(None), HISTORY-1, "cpu")
    forks = FastEAMOracle(material="Al", gpu=args.gpu).branch_short(*origin, HOLD, 1, 8, seed=args.seed+2000003)
    if not forks.valid.all():
        raise RuntimeError(f"Bad test panel {forks.errors}")
    test["panel"] = tuple(forks.path)
    test["panel_time_ps"] = forks.time_ps+test["time_ps"][HISTORY-1]
    check_clock(torch.cat((test["time_ps"][:HISTORY-1], test["panel_time_ps"])), HISTORY+1)
    atomic(args.out, dict(train=train, test=test, atoms=args.atoms, protocol=HOLD._asdict(),
                          timing=PhaseConfig().timing(HORIZON), version=PhaseOperator.version))


def conditions(data):
    count = len(data["q"])
    mats = data.get("material", ["Al"]*count)
    if "protocols" in data:
        protocols = [ProtocolControl(**p) for p in data["protocols"]]
    elif "temp_K" in data:
        protocols = [protocol_for(mat, temp) for mat, temp in zip(mats, data["temp_K"], strict=True)]
    else:
        protocols = [HOLD]*count
    if count != len(protocols) or count != len(mats):
        raise ValueError("Missing trajectory metadata")
    features = torch.cat([p.features(1) for p in protocols])
    return mats, protocols, features


def verify_split(data):
    q = data["q"]
    batch, size, _, dim = q.shape
    if (not batch or size <= HISTORY or dim != 3 or data["v"].shape != q.shape
            or data["box"].shape != (batch, size, 3)):
        raise ValueError("Invalid bank dimensions")
    if data["time_ps"].shape not in ((size,), (len(data["q"]), size)):
        raise ValueError("Missing or misaligned trajectory timestamps")
    for clock in data["time_ps"].reshape(-1, size):
        check_clock(clock, size)
    return size-HISTORY


def load_bank(path, task):
    bank = torch.load(path, map_location="cpu", weights_only=True)
    data = bank["train"]
    steps = verify_split(data)
    expected = PhaseConfig().timing(steps)
    for k, v in bank["timing"].items():
        if k in expected and k not in ("substeps", "substep_ps") and not math.isclose(v, expected[k]):
            raise ValueError(f"Bad bank timing for {k}")
    if bank["atoms"] != data["q"].size(2):
        raise ValueError("Inconsistent particle count")
    mats, controls, _ = conditions(data)
    if task == "clean476":
        if (steps != HORIZON or bank["protocol"] != HOLD._asdict() or set(mats) != {"Al"}
                or any(c != HOLD for c in controls)):
            raise ValueError("Incompatible CLEAN-476 protocol")
    elif (task == "discovery") != (len(set(mats)) > 1):
        raise ValueError("Material split does not match task")
    return bank


def _step_lr(base_lr, update, total):
    """5% linear warmup followed by cosine decay to 5% of peak learning rate."""
    if total <= 2:
        return base_lr
    warmup = min(25, max(1, total//20))
    if update <= warmup:
        return base_lr*(.15+.85*(update-1)/max(1, warmup-1)) if warmup > 1 else base_lr
    progress = (update-warmup)/max(1, total-warmup)
    return base_lr*(.05+.475*(1.+math.cos(math.pi*progress)))


def _training_fidelity(cfg, args, update):
    """Shorten only the rollout horizon early on; keep full K substeps throughout."""
    if getattr(args, "multi_fidelity", False) and args.updates >= 20 and update <= int(.60*args.updates):
        return min(cfg.max_h, 2), None
    return cfg.max_h, None


def _ddp_info():
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        return dist, True, dist.get_rank(), dist.get_world_size()
    return dist, False, 0, 1


class _StepBuffer:
    """One reusable reduction for already sample-weighted gradients and statistics."""
    names = ("archive", "code_rate", "live", "mechanical", "tangent", "continuation")

    def __init__(self, model, extra_names=(), observations=3):
        self.names += tuple(extra_names)
        if model.cfg.experts > 1:
            self.names += ("moe_balance",)
        self.params = [p for p in model.parameters() if p.requires_grad]
        sizes = [p.numel() for p in self.params]
        count, n = sum(sizes), len(sizes)
        layout = (count, n, 1, len(self.names), observations)
        self.flat = self.params[0].new_zeros(sum(layout))
        self.grads, self.mask, self.bad, metrics, self.observed = self.flat.split(layout)
        self.views = [g.view_as(p) for g, p in zip(self.grads.split(sizes), self.params)]
        self.tail = self.flat[count:]
        self.metrics = dict(zip(self.names, metrics))
        self.host_mask = torch.empty(n, dtype=self.flat.dtype, pin_memory=self.flat.is_cuda)

    def record(self, name, value, weight=1.):
        self.metrics[name].add_(value.detach(), alpha=weight)

    def backward(self, loss):
        self.bad.add_(~loss.detach().isfinite())
        loss.backward()


@torch.no_grad()
def _ddp_step(bucket, optimizer, dist):
    """SUM once, clip globally and expose only participating views to AdamW."""
    present = [p.grad is not None for p in bucket.params]
    bucket.host_mask.numpy()[:] = present
    bucket.mask.copy_(bucket.host_mask, non_blocking=True)
    if any(present):
        dst = [g for g, used in zip(bucket.views, present) if used]
        src = [p.grad for p in bucket.params if p.grad is not None]
        torch._foreach_copy_(dst, src)
    if dist is not None:
        dist.all_reduce(bucket.flat, op=dist.ReduceOp.SUM)

    norm = torch.linalg.vector_norm(bucket.grads)
    bucket.bad.add_(~norm.isfinite() | ~bucket.tail.isfinite().all())
    bucket.grads.mul_((1./(norm+1e-6)).clamp_max_(1.))
    # One device-to-host read for the optimizer decision, mask and log values.
    values = bucket.tail.tolist()
    n = len(bucket.params)
    metrics = dict(zip(bucket.names, values[n+1:]))
    bucket.host_observed = values[n+1+len(bucket.names):]
    if values[n]:
        optimizer.zero_grad(set_to_none=True)
        return False, metrics
    for p, view, used in zip(bucket.params, bucket.views, values[:n]):
        p.grad = view if used else None
    optimizer.step()
    return True, metrics


def optimize(loss, network, optimizer, row=None):
    optimizer.zero_grad(set_to_none=True)
    if torch.isfinite(loss):
        loss.backward()
        total_norm = torch.nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=False)
        if torch.isfinite(total_norm):
            optimizer.step()
            return True
    optimizer.zero_grad(set_to_none=True)
    if row is not None:
        row["skipped_nonfinite"] = True
    else:
        print("skipped_nonfinite=True", flush=True)
    return False


def train_readouts(pair, critic, opt_c, row, value=None, opt_v=None):
    """Distinguish MD→MD from WM→MD and distill future scores at the handoff."""
    row["invalid_pairs"] = int((~pair.valid).sum())
    if row["invalid_pairs"] == len(pair.valid):
        return None
    ok = pair.valid.nonzero().flatten() if row["invalid_pairs"] else slice(None)
    real, fake = pair.tau_a.select(ok), pair.tau_b.select(ok)
    joint = Trajectory(*(torch.cat(t) for t in zip(real, fake)))
    critic.train()
    for _ in range(3):
        a, b = critic(joint).chunk(2)
        if not optimize(.5*(F.softplus(-a)+F.softplus(b)).mean(), critic, opt_c, row):
            critic.eval()
            return None
    critic.eval()
    with torch.no_grad():
        ta, tb = critic(joint).sigmoid().chunk(2)
        row["D_future"] = float((ta.mean()-tb.mean()).abs())
    if value is not None:
        value.train().requires_grad_(True)
        a, b = pair.state_a.select(ok), pair.state_b.select(ok)
        for _ in range(3):
            fit = .5*(F.mse_loss(value(a).sigmoid(), ta)+F.mse_loss(value(b).sigmoid(), tb))
            if not optimize(fit, value, opt_v, row):
                value.eval().requires_grad_(False)
                return None
        row["value_mse"] = float(fit.detach())
        value.eval().requires_grad_(False)
    return ta


def tangent_loss(model, s, p, mat, oracle, scales, z, seed, row, *, substeps=None):
    """Score paired finite differences in intensive observables with common random numbers."""
    def response(path):
        k = path.v.square().mean((2, 3))
        dk = (k[:, 1:]-k[:, :1])/k[:, :1].clamp_min(1e-12)
        strain = (path.length[:, 1:]/path.length[:, :1]).log().flatten(1)
        return torch.cat((dk/model.s_dk, strain/scales[2]), 1)

    # Repeat each origin twice, with independent replica draws reused across controls.
    ids = torch.arange(len(s.q), device=s.q.device).repeat_interleave(2)
    start, code = s.select(ids), None if z is None else z[ids]
    noise = s.q.new_empty(TANGENT, len(ids), s.q.size(1)+1, model.noise_width).normal_()
    targets, draws = [], []
    for ctrl in (p, *interventions(p)):
        md = oracle.branch_short(*state_to_physical(s), ctrl, TANGENT,
                                 replicas=2, seed=seed, material=mat)
        if not md.valid.all():
            row["tangent_errors"] = md.errors
            return None
        targets.append(response(md.path))
        rollout = model.rollout(start, TANGENT, ctrl, code, noise=noise, checkpointed=True,
                                substeps=substeps)
        draws.append(response(state_path([start, *rollout])))

    def contrasts(outputs):
        base, nvt, cold, hot = outputs
        return torch.cat((nvt-base, (hot-cold)/.4), 1)

    row["tangent_protocols"] = len(targets)
    a, b = contrasts(draws).view(len(s.q), 2, -1).unbind(1)
    truth = contrasts(targets)
    distance = torch.stack([(a-y).norm(dim=1)+(b-y).norm(dim=1) for y in (truth[::2], truth[1::2])])
    return .5*(distance.mean()-(a-b).norm(dim=1).mean())/math.sqrt(a.size(1))


def _strain_probe(handoff, protocol, seed, amp=0.):
    """Perturb only the second half of a local fork shard, at fixed fractional positions."""
    batch = len(handoff.q)
    if batch < 2 or amp == 0:
        return handoff
    device = handoff.length.device
    rng = torch.Generator(device=device).manual_seed(seed)
    eps = torch.empty_like(handoff.length).uniform_(-amp, amp, generator=rng)
    select = (torch.arange(batch, device=device) >= batch//2) & (protocol[:, 2] > .5)
    length = torch.where(select[:, None, None], advance_box(handoff, eps, protocol), handoff.length)
    return handoff._replace(length=length)


def _fork_pairs(oracle, handoff, specs, greybox, seed, probe_substeps=0, substeps_per_01ps=10):
    """Group parents sharing (material, protocol) into batched native engine restarts."""
    groups = {}
    for idx, spec in enumerate(specs):
        groups.setdefault(spec, []).append(idx)
    if len(groups) == 1:
        mat, p = specs[0]
        return oracle.branch_short(*state_to_physical(handoff), p, 1, replicas=2, greybox=greybox,
                                   seed=seed, material=mat, probe_substeps=probe_substeps,
                                   substeps_per_01ps=substeps_per_01ps)
    n_parents = len(specs)
    rows = 2*n_parents
    device, dtype = handoff.q.device, handoff.q.dtype
    n = handoff.q.size(1)
    out_q = torch.zeros(rows, 2, n, 3, device=device, dtype=dtype)
    out_v = torch.zeros(rows, 2, n, 3, device=device, dtype=dtype)
    out_l = torch.ones(rows, 2, 1, 1, device=device, dtype=dtype)
    pr_q = torch.zeros_like(out_q) if probe_substeps else None
    pr_v = torch.zeros_like(out_v) if probe_substeps else None
    pr_l = torch.ones_like(out_l) if probe_substeps else None
    valid = torch.zeros(rows, device=device, dtype=torch.bool)
    mech = ([torch.zeros(rows, n, 3, device=device, dtype=dtype),
             torch.zeros(rows, device=device, dtype=dtype),
             torch.zeros(rows, 3, device=device, dtype=dtype)] if greybox else None)
    errors, time_ps, probe_time_ps = {}, None, None
    for offset, ((mat, p), ids) in enumerate(groups.items()):
        pick = torch.tensor(ids, device=device, dtype=torch.long)
        sub = oracle.branch_short(*state_to_physical(handoff.select(pick)), p, 1, replicas=2,
                                  greybox=greybox, seed=seed+200*offset, material=mat,
                                  probe_substeps=probe_substeps, substeps_per_01ps=substeps_per_01ps)
        time_ps, probe_time_ps = sub.time_ps, sub.probe_time_ps
        slots = torch.tensor([2*i+r for i in ids for r in (0, 1)], device=device, dtype=torch.long)
        out_q[slots], out_v[slots], out_l[slots] = sub.path
        if probe_substeps:
            pr_q[slots], pr_v[slots], pr_l[slots] = sub.probe_path
        valid[slots] = sub.valid
        if greybox:
            for dst, src in zip(mech, sub.mechanics, strict=True):
                dst[slots] = src
        for local_row, msg in sub.errors.items():
            errors[2*ids[local_row//2]+(local_row % 2)] = msg
    from phasewm.oracle import Branches
    return Branches(Trajectory(out_q, out_v, out_l), valid, tuple(mech) if greybox else None,
                    errors, time_ps, Trajectory(pr_q, pr_v, pr_l) if probe_substeps else None,
                    probe_time_ps)


def _fork_stats(md, ref, init_scales, dist, rank, world):
    """Count valid parents and, once, pool elementwise RMS statistics in the same SUM."""
    n, device = ref.size(2), ref.device
    valid = (md.valid.reshape(-1, 2).all(1) if md is not None
             else torch.empty(0, dtype=torch.bool, device=device))
    stats = torch.zeros(world+(6 if init_scales else 0), dtype=torch.float64, device=device)
    stats[rank] = valid.sum()
    if init_scales and md is not None:
        for i, (x, divisor) in enumerate(zip(md.mechanics, (1, n, n), strict=True)):
            # Use one frame-zero label per pair. Rejected labels may contain NaNs.
            values = x[::2].reshape(len(valid), -1).double()/divisor
            stats[world+i] = values.square().sum(1).masked_fill(~valid, 0).sum()
            stats[world+3+i] = stats[rank]*values.size(1)
    if dist is not None:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    counts = [int(x) for x in stats[:world].tolist()]
    local, total = counts[rank], sum(counts)
    scales = None
    if init_scales and total:
        sums, sizes = stats[world:].chunk(2)
        scales = (sums/sizes).sqrt().clamp_min_(1e-6).to(ref).unbind()
    keep = valid.nonzero().flatten() if 0 < local < len(valid) else slice(None)
    return local, total, keep, scales


def _replicas(path, keep):
    """Split parent-major pairs with strided views unless a parent was rejected."""
    if path is None:
        return None, None
    a, b = path.select(slice(0, None, 2)), path.select(slice(1, None, 2))
    return (a, b) if isinstance(keep, slice) else (a.select(keep), b.select(keep))


@contextmanager
def _eager_for_partial_batch(model, partial):
    """Keep irregular fork sizes out of Inductor and the spread graph cache."""
    previous = model._force_eager
    model._force_eager = previous or partial
    try:
        yield
    finally:
        model._force_eager = previous


def _audit_pairs(model, oracle, audit, prefixes, mats, controls, ids, seed, dist, rank, world):
    """Generate one pair per rank per round, then fit on rank zero in original order."""
    if not len(ids):
        return
    if dist is not None:
        # Only the snapshots used by the frozen-operator critic need to cross devices.
        q = prefixes[0]
        n, t = q.size(2), audit.snapshots
        frame_ids = torch.linspace(0, SUFFIX-1, t, device=q.device).round().long()
        packet = q.new_zeros(1+2*t*(6*n+1))
        gathered = [torch.empty_like(packet) for _ in range(world)] if rank == 0 else None
    for base in range(0, len(ids), world):
        i = base+rank
        if i < len(ids):
            idx = ids[i]
            with torch.no_grad():
                prefix = tuple(a[idx:idx+1] for a in prefixes)
                origin = model.initialize(*prefix, protocol=controls[idx])
                code = model.encode_law(*prefix, controls[idx]) if model.cfg.multi_law else None
                pair = oracle.paired_continuation(origin, model, controls[idx], HANDOFF, SUFFIX,
                                                  seed=seed+3000000000+i*300007, z_law=code,
                                                  material=mats[idx])
            if dist is None:
                yield pair
                continue
            packet[0] = pair.valid[0]
            parts = [x.index_select(1, frame_ids).flatten()
                     for field in zip(pair.tau_a, pair.tau_b) for x in field]
            torch.cat(parts, out=packet[1:])
        dist.gather(packet, gather_list=gathered, dst=0)
        if rank == 0:
            for buf in gathered[:len(ids)-base]:
                x, v, length = buf[1:].split((6*t*n, 6*t*n, 2*t))
                joint = Trajectory(x.view(2, t, n, 3), v.view(2, t, n, 3), length.view(2, t, 1, 1))
                yield Pair(None, None, joint.select(slice(1)), joint.select(slice(1, 2)), buf[:1].bool())


def train(data, model, oracle, args, device, *, competition=None):
    """No held-out trajectories, panel outcomes or event labels enter training."""
    ddp_info = _ddp_info()
    _, _, rank, _ = ddp_info
    stream = nullcontext()
    if rank == 0 and getattr(args, "out", None) is not None:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stream = (out/"metrics.jsonl").open("w", encoding="utf-8")
    with stream as log:
        return _train(data, model, oracle, args, device, ddp_info, log, competition)


def _train(data, model, oracle, args, device, ddp_info, log, competition=None):
    duration = verify_split(data)
    h = model.cfg.max_h
    if h > duration:
        raise ValueError("Training horizon exceeds bank duration")
    device = torch.device(device)
    dist, ddp, rank, world = ddp_info
    group = dist if ddp else None
    data = _training_bank(data, device)
    offsets = torch.arange(HISTORY+h, device=data["q"].device)
    probe_substeps = args.probe_substeps
    strain_probe = getattr(args, "strain_probe", 0.)
    prefixes = frames(data, slice(None), slice(HISTORY), device)
    scale_vec = (torch.stack(model.calibrate_(physical_path(*prefixes))) if rank == 0
                 else prefixes[0].new_empty(3))
    if ddp:
        dist.broadcast(scale_vec, src=0)
        for tensor in model.state_dict().values():
            dist.broadcast(tensor, src=0)
    scales = scale_vec.unbind()
    mats, controls, features = conditions(data)
    features = features.to(device)
    rng = np.random.default_rng(args.seed)
    batch = args.batch
    micro = min(batch, getattr(args, "micro_batch", DEFAULT_MICRO_BATCH))
    batch_fork = min(getattr(args, "fork_batch", DEFAULT_FORK_BATCH), batch)
    mdl_beta = args.mdl_beta if model.cfg.multi_law else 0.
    shard = np.array_split(np.arange(batch), world)[rank]
    fork_shard = np.array_split(np.arange(batch_fork), world)[rank]
    # Avoid recomputing the field in backward for tiny CPU windows only.
    n = data["q"].size(2)
    edges = max(micro, len(fork_shard))*n*min(n, model.cfg.max_neighbors)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.mdl_decay)
    bucket = _StepBuffer(model) if competition is None else competition.buffer(model)
    greybox = args.arm == "greybox"
    if greybox:
        masses = {m: eam.potential(m).mass for m in set(mats)}
    guided = args.arm in ("cont", "greybox")
    if guided and rank == 0:
        critic, value = ContinuationCritic(model.cfg).to(device), ContinuationValue(model.cfg).to(device)
        opt_c = torch.optim.AdamW(critic.parameters(), lr=.001, weight_decay=args.mdl_decay)
        opt_v = torch.optim.AdamW(value.parameters(), lr=.001, weight_decay=args.mdl_decay)

    def read_windows(rows, first, horizon):
        rows, first = torch.as_tensor(np.stack((rows, first)), device=offsets.device)
        x = frames(data, rows[:, None], first[:, None]+offsets[:HISTORY+horizon], device)
        rows = rows.to(device)
        p = features[rows]
        target = physical_path(*(a[:, HISTORY-1:] for a in x)) if horizon else None
        return tuple(a[:, :HISTORY] for a in x), p, rows, target

    def windows(indices, horizon):
        return read_windows(ids[indices], starts[indices], horizon)

    def parents(indices, horizon=0):
        prefix, p, rows, target = windows(indices, horizon)
        # Markovian 17-frame window state; multi-law infers code from the original prefix.
        s = model.initialize(*prefix, protocol=p)
        z = model.encode_law(*(a[rows] for a in prefixes), p) if model.cfg.multi_law else None
        return s, p, z, target

    records, mechanical_scales, last_live = [], None, None

    def record(row):
        # A skipped update must also be serializable with allow_nan=False.
        row = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in row.items()}
        records.append(row)
        if log is not None:
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
        return row

    for update in range(1, args.updates+1):
        cur_h, cur_substeps = _training_fidelity(model.cfg, args, update)
        k = cur_substeps or model.cfg.substeps
        checkpointed = device.type != "cpu" or edges*cur_h*(k+1) > 4096
        cur_lr = _step_lr(args.lr, update, args.updates)
        for param_group in opt.param_groups:
            param_group["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        bucket.flat.zero_()
        row = dict(update=update, lr=round(cur_lr, 8), archive_frames=cur_h, archive_ps=cur_h*STEP_PS,
                   rollout_substeps=k,
                   operator_step_ps=STEP_PS, batch=batch, micro_batch=micro, world_size=world)
        if competition is not None:
            ids, starts = competition.sample(model, read_windows, rng, len(mats), duration, scales, row)
            competition.archive(model, bucket, windows, shard, scales, row, checkpointed)
        else:
            ids = rng.integers(len(mats), size=batch)
            starts = rng.integers(duration-cur_h+1, size=batch)
            for lo in range(0, len(shard), micro):
                indices = shard[lo:lo+micro]
                weight = len(indices)/batch
                s, p, z, target = parents(indices, cur_h)
                loss = phase_loss(model, s, target, scales, p, z, rollout_substeps=cur_substeps,
                                  checkpointed=checkpointed)
                bucket.record("archive", loss, weight)
                if model.cfg.experts > 1:
                    balance = model.moe_balance_loss()
                    bucket.record("moe_balance", balance, weight)
                    loss = loss+.01*balance
                if z is not None:
                    rate = torch.log2(1+z.abs()/model.cfg.code_step).mean()
                    bucket.record("code_rate", rate, weight)
                    loss = loss+mdl_beta*rate
                bucket.backward(weight*loss)

        seed = args.seed+update*1000000
        fork = args.fork_every and (update-1) % args.fork_every == 0
        total_valid = 0
        if fork:
            depth = (0, 1, 4, 16)[((update-1)//args.fork_every) % 4]
            if args.updates >= 40 and update <= min(25, max(1, args.updates//20)):
                depth = min(depth, 1)
            md = None
            if len(fork_shard):
                specs = [(mats[i], controls[i]) for i in ids[fork_shard]]
                handoff, fork_p, fork_z, _ = parents(fork_shard)
                with torch.no_grad():
                    for handoff in model.rollout(handoff, depth, fork_p, fork_z, substeps=cur_substeps):
                        pass
                    if strain_probe > 0:
                        handoff = _strain_probe(handoff, fork_p, seed+1000*rank+17, amp=strain_probe)
                    md = _fork_pairs(oracle, handoff, specs, greybox, seed+1000*rank,
                                     probe_substeps, model.cfg.substeps)
            local, total_valid, keep, initial = _fork_stats(
                md, prefixes[0], greybox and mechanical_scales is None, group, rank, world)
            if initial is not None:
                mechanical_scales = initial
            errors = md.errors if md is not None else {}
            if ddp and total_valid < batch_fork:
                gathered = [None]*world
                dist.all_gather_object(gathered, errors)
                errors = {f"r{r}_{k}": v for r, d in enumerate(gathered) for k, v in d.items()}
            row.update(depth_frames=depth, depth_ps=depth*STEP_PS, fork_frames=1, fork_ps=STEP_PS,
                       fork_parents=batch_fork, invalid_forks=errors, probe_substeps=probe_substeps,
                       probe_frames=int(bool(probe_substeps)), probe_ps=probe_substeps*STEP_PS/model.cfg.substeps)
            if local:
                weight = local/total_valid
                partial = local < len(fork_shard)
                if partial:
                    handoff, fork_p = handoff.select(keep), fork_p[keep]
                    fork_z = None if fork_z is None else fork_z[keep]
                a, b = _replicas(md.path, keep)
                probe_a, probe_b = _replicas(md.probe_path, keep)

                # Checkpoint recomputation must take the same eager/compiled path.
                context = (competition.live_context(model) if competition is not None
                           else _eager_for_partial_batch(model, partial))
                with context:
                    if competition is None:
                        live, observed = phase_loss(
                            model, handoff, a, scales, fork_p, fork_z, paired=b, probe_substeps=probe_substeps,
                            probe_target=probe_a, probe_paired=probe_b, defer_ema=True,
                            rollout_substeps=cur_substeps, checkpointed=checkpointed)
                    else:
                        live, observed = competition.live(model, handoff, fork_p, a, b, probe_a, probe_b,
                                                          scales, checkpointed)
                    bucket.record("live", live, weight)
                    bucket.observed.add_(observed, alpha=weight)
                    if greybox:
                        truth = tuple(x[::2][keep] for x in md.mechanics)
                        mass = handoff.length.new_tensor([masses[m] for m, _ in specs])
                        factor = mass[keep, None, None]/eam.ACCEL_CONV
                        pred = model.predict_mechanics(handoff._replace(force_scale=factor), fork_z)
                        mech = greybox_mechanics_loss(*pred, *truth, mechanical_scales)
                        bucket.record("mechanical", mech, weight)
                        live = live+mech
                    bucket.backward(weight*live)

        tangent_due = fork and args.proto_tangents
        cont_due = guided and (update-1) % args.cont_every == 0
        if rank == 0 and (tangent_due or cont_due):
            mat, p = mats[ids[0]], controls[ids[0]]
            same = [i for i, j in enumerate(ids) if mats[j] == mat and controls[j] == p][:4]
            parent, _, code, _ = parents(same)
            aux = []
            if tangent_due:
                tangent = tangent_loss(model, parent, p, mat, oracle, scales, code, seed+32, row,
                                       substeps=cur_substeps)
                if tangent is not None and tangent.requires_grad:
                    aux.append(tangent)
                    bucket.record("tangent", tangent)
            if cont_due:
                depth = min(cur_h, 4)
                # Bind the same resolution for the oracle's WM branch and the correction.
                continuation = model
                if cur_substeps is not None:
                    continuation = SimpleNamespace(initialize=model.initialize, noise_width=model.noise_width,
                                                   rollout=functools.partial(model.rollout, substeps=cur_substeps))
                pair = oracle.paired_continuation(parent, continuation, p, depth, SUFFIX, seed+64,
                                                  z_law=code, material=mat)
                goal = train_readouts(pair, critic, opt_c, row, value, opt_v)
                if goal is not None:
                    if row["invalid_pairs"]:
                        keep = pair.valid.nonzero().flatten()
                        parent = parent.select(keep)
                        code = None if code is None else code[keep]
                    for end in continuation.rollout(parent, depth, p, code, checkpointed=True):
                        pass
                    correction = F.mse_loss(value(end).sigmoid(), goal)
                    aux.append(correction)
                    bucket.record("continuation", correction)
                    row.update(correction_frames=depth, correction_ps=depth*STEP_PS)
            if aux:
                # The two losses share the differentiable parent memory and law code.
                bucket.backward(sum(aux))

        accepted, metrics = _ddp_step(bucket, opt, group)
        if not accepted:
            row["skipped_nonfinite"] = True
        elif total_valid and competition is None:
            model.update_spread_(bucket.observed)
        if competition is not None:
            competition.finish(model, bucket, metrics, row, accepted and total_valid)
        row["archive"] = metrics["archive"]
        if model.cfg.experts > 1:
            row["moe_balance"] = metrics["moe_balance"]
        if model.cfg.multi_law:
            row["code_rate"] = metrics["code_rate"]
        if total_valid:
            row["live"] = metrics["live"]
            if greybox:
                row["mechanical"] = metrics["mechanical"]
        if "tangent_protocols" in row:
            row["tangent"] = metrics["tangent"]
        if "correction_frames" in row:
            row["continuation"] = metrics["continuation"]
        weights = {"code_rate": mdl_beta, "moe_balance": .01}
        row["loss"] = sum(weights.get(k, 1.)*v for k, v in metrics.items())
        row = record(row)
        if rank == 0:
            if row.get("live") is not None:
                last_live = row["live"]
            if update % 10 == 0:
                report = dict(row, last_live=last_live) if last_live is not None else row
                print(json.dumps(report, allow_nan=False), flush=True)
                last_live = None
            if log is not None and args.updates >= 40 and update == args.updates//2:
                snapshot = dict(version=model.version, config=asdict(model.cfg), model=model.state_dict(),
                                update=update, arm=args.arm, seed=args.seed, scales=scales,
                                archive_frames=cur_h, archive_ps=cur_h*STEP_PS,
                                rollout_substeps=row["rollout_substeps"], **model.cfg.timing(cur_h))
                if getattr(args, "command", None) == "run-clean476":
                    snapshot["protocol"] = HOLD._asdict()
                if competition is not None:
                    snapshot["piecewise_meta"] = dict(num_specialists=model.num_specialists)
                atomic(Path(args.out)/f"checkpoint_u{update:04d}.pt", snapshot)

    # Fit an independent discriminator on training parents after freezing the operator.
    model.eval()
    audit = ContinuationCritic(model.cfg).to(device)
    if rank == 0:
        opt_a = torch.optim.AdamW(audit.parameters(), lr=.001, weight_decay=args.mdl_decay)
    audit_ids = rng.integers(len(mats), size=args.audit_updates)
    pairs = _audit_pairs(model, oracle, audit, prefixes, mats, controls, audit_ids, args.seed,
                         group, rank, world)
    for i, pair in enumerate(pairs):
        row = dict(audit_update=i+1)
        train_readouts(pair, audit, opt_a, row)
        record(row)
    audit.eval()
    fits = sum("audit_update" in r and "D_future" in r for r in records)
    if ddp:
        for tensor in audit.state_dict().values():
            dist.broadcast(tensor, src=0)
        fits_vec = torch.tensor([fits], device=device, dtype=torch.long)
        dist.broadcast(fits_vec, src=0)
        fits = int(fits_vec.item())
    return audit, dict(scales=scales, mechanical_scales=mechanical_scales, audit_fits=fits,
                       critic=critic.state_dict() if guided and rank == 0 else None,
                       value=value.state_dict() if guided and rank == 0 else None), records


# Sealed evaluation. Only this section can see labels or the held-out parents.
def event_stats(counts, n, bootstrap):
    """First passage after time zero. No hit contributes the full restricted horizon."""
    hits = counts >= round(.1*n)
    seen = hits.any(-1)
    first = np.where(seen, hits.argmax(-1)+1, HORIZON+1)
    restricted = np.minimum(first, HORIZON)*STEP_PS
    ci = np.percentile(restricted.mean(1)[bootstrap].mean(1), [2.5, 97.5])
    curve = {str(t): float((first <= round(t/STEP_PS)).mean()) for t in range(0, 97, 4)}
    return dict(p10_96ps=float(seen.mean()), t10_med_ps=float(np.median(first[seen])*STEP_PS)
                if seen.any() else None, rmst96_ps=float(restricted.mean()),
                rmst96_ci95_ps=ci.tolist(), p10_curve_ps=curve)


def audit_metrics(md, wm):
    # All percentages use the RMS of the corresponding individual MD outcome.
    def rms(x):
        return x.square().mean().sqrt()
    def compare(x, y):
        denom = rms(x).clamp_min(1e-12)
        return [float(100*rms(v)/denom) for v in
                (x.mean(1)-y.mean(1), x-x.mean(1, True), y-y.mean(1, True))]
    disp, md_spread, wm_spread = compare(md[0], wm[0])
    vel, md_vel, wm_vel = compare(md[1], wm[1])
    return dict(disp_mean_rmse_pct=disp, vel_mean_rmse_pct=vel, md_disp_spread_pct=md_spread,
                wm_disp_spread_pct=wm_spread, md_vel_spread_pct=md_vel, wm_vel_spread_pct=wm_vel)


AUDIT_LAGS = (1, 2, 4, 8, 16, 40, 80, 160, 320, 640, HORIZON)


def path_diagnostics(x, v, box, cfg, temperature_factor):
    """One conditioning frame plus 960 forecast frames. Keep one row per replica."""
    b, _, n, _ = x.shape
    frac = x/box[:, :, None]
    dx = image(frac.diff(dim=1))*box[:, 1:, None]
    disp2 = dx.cumsum(1).square().sum(-1)
    v2 = v.square().mean((2, 3))
    speed2 = v[:, 1:].square().sum(-1)
    vacf = []
    for lag in AUDIT_LAGS:
        before, after = v[:, :-lag], v[:, lag:]
        vacf.append((before*after).mean((1, 2, 3))/v2[:, :-lag].mean(1).clamp_min(1e-12))
    rnn = 2**(1/6)  # CLEAN-476 convention
    local = []
    for q, u in zip(frac[:, 1:].flatten(0, 1).split(256), v[:, 1:].flatten(0, 1).split(256)):
        idx, _, r, w = geometry(q, cfg)
        valid = w[..., 0] > 0
        radius = r[..., 0].masked_fill(~valid, cfg.cutoff)
        nearest, which = radius.min(2)
        nbr = gather(u, idx.gather(2, which.unsqueeze(-1))).squeeze(2)
        active = (nearest < cfg.cutoff).to(u)
        dot = (u*nbr).sum(2)*active
        norm = .5*(u.square()+nbr.square()).sum(2)*active
        corr = dot.sum(1)/norm.sum(1).clamp_min(1e-12)
        # Ordered-pair RDF in instantaneous mean-particle-spacing units.
        bins = (32*radius/cfg.cutoff).long().clamp(0, 31)
        rdf = q.new_zeros(len(q), 32).scatter_add_(1, bins.flatten(1), valid.to(u).flatten(1))
        nearest = nearest/rnn
        row = torch.stack((corr, nearest.mean(1), nearest.amin(1),
                           (nearest < .65).float().mean(1)), 1)
        local.append(torch.cat((row, rdf), 1))
    table = torch.cat(local).reshape(b, HORIZON, -1)
    shells = torch.linspace(0, cfg.cutoff, 33, device=x.device).pow(3).diff()*4*math.pi/3
    stats = dict(v2_ratio=v2[:, -1]/v2[:, 0].clamp_min(1e-12), temp=v2[:, 1:]*temperature_factor,
                 length=box[:, 1:, 0], box_ratio=box[:, -1, 0]/box[:, 0, 0],
                 com=v[:, 1:].mean(2).norm(dim=-1), vacf=torch.stack(vacf, 1),
                 excess=.6*speed2.square().mean(2)/speed2.mean(2).square().clamp_min(1e-12)-1,
                 msd=disp2.mean(2), disp_q=torch.quantile(disp2[:, -1].sqrt(), x.new_tensor([.5, .95]), dim=1).T,
                 corr=table[..., 0], nearest=table[..., 1], minimum=table[..., 2], u065=table[..., 3],
                 rdf=table[..., 4:].mean(1)/((n-1)*shells))
    return {k: a.cpu() for k, a in stats.items()}


def physical_audit(batches, parents):
    """Aggregate the same eight diagnostic groups for MD and free simulation."""
    def cat(key):
        return torch.cat([batch[key] for batch in batches])

    def fluctuations(values):
        width = values.reshape(parents, -1, HORIZON)
        return dict(mean=float(values.mean()), end=float(values[:, -1].mean()),
                    temporal_std=float(values.std(1, unbiased=False).mean()),
                    final_std=float(values[:, -1].std(unbiased=False)),
                    replica_std=float(width.std(1, unbiased=True).mean()) if width.size(1) > 1 else None)

    msd = cat("msd").mean(0)
    return dict(
        temperature_K=dict(**fluctuations(cat("temp")), v2_ratio_96ps=float(cat("v2_ratio").mean())),
        box_A=dict(**fluctuations(cat("length")), ratio_96ps=float(cat("box_ratio").mean())),
        momentum=dict(mean_com_speed_A_ps=float(cat("com").mean()), max_com_speed_A_ps=float(cat("com").max())),
        speeds=dict(maxwell_excess=float(cat("excess").mean())),
        neighbors=dict(nearest_velocity_corr=float(cat("corr").mean())),
        structure=dict(min_pair_rnn=float(cat("minimum").min()), mean_nearest_rnn=float(cat("nearest").mean()),
                       u065=float(cat("u065").mean()), rdf=cat("rdf").mean(0).tolist()),
        vacf=dict(lag_frames=AUDIT_LAGS, lag_ps=[t*STEP_PS for t in AUDIT_LAGS],
                  correlation=cat("vacf").mean(0).tolist()),
        transport=dict(lag_frames=AUDIT_LAGS, lag_ps=[t*STEP_PS for t in AUDIT_LAGS],
                       msd_A2=msd[[t-1 for t in AUDIT_LAGS]].tolist(),
                       final_disp_p50_p95_A=cat("disp_q").mean(0).tolist(),
                       apparent_diffusivity_A2_ps=float((msd[-1]-msd[HORIZON//2-1])/(3*HORIZON*STEP_PS))))


def rollout_batch(model, prefix, *, simulator=None, seed=0):
    """Keep four causal label-context frames and all 960 free-running samples."""
    if hasattr(model, "piecewise_simulator"):
        simulator = model.piecewise_simulator()
    simulator = simulator or PhaseSimulator(model)
    output = [x.new_empty(len(x), HORIZON+4, *x.shape[2:]) for x in prefix]
    for dst, x in zip(output, prefix):
        dst[:, :4] = x[:, -4:]
    start = 4
    for block in simulator.stream(*prefix, HORIZON, chunk=SIM_CHUNK, seed=seed, protocol=HOLD):
        stop = start+block[0].size(1)
        for dst, x in zip(output, block):
            dst[:, start:stop] = x
        start = stop
    return output


@torch.no_grad()
def sealed_evaluation(test, model, audit, oracle, device, seed, eval_batch=16):
    from tools.liquid import gpu_labels

    if verify_split(test) != HORIZON or any(p != HOLD for p in conditions(test)[1]):
        raise ValueError("Held-out bank lacks the CLEAN-476 horizon or protocol")
    check_clock(torch.cat((test["time_ps"][:HISTORY-1], test["panel_time_ps"])), HISTORY+1)
    torch.manual_seed(seed)
    q, v, box = frames(test, slice(None), slice(HISTORY), device)
    parents, _, n, _ = q.shape
    prefix = (q, v, box)
    origin = model.initialize(*prefix, protocol=HOLD)
    z = model.encode_law(*prefix, HOLD) if model.cfg.multi_law else None
    panel = Trajectory(*(x.to(device) for x in test["panel"]))
    rows = torch.arange(parents, device=device)
    draws = rows.repeat_interleave(8)
    if (panel.q.shape != (8*parents, 2, n, 3)
            or image(panel.q[:, 0]-origin.q[draws]).abs().max() > 1e-5
            or not torch.allclose(panel.length[:, 0], origin.length[draws])
            or not torch.allclose(panel.v[:, 0], v[draws, -1], atol=1e-4)):
        raise ValueError("Panel and test origins disagree")

    def outcomes(path):
        return path.increments()[0][:, 0], path.v[:, -1]

    dist, ddp, rank, world = _ddp_info()
    # Keep the original RNG calls on each rank, then evaluate disjoint draws.
    noise = q.new_empty(len(draws), n+1, model.noise_width)
    for eps in noise.split(eval_batch):
        eps.normal_()
    samples = q.new_zeros(len(draws), 2, n, 3)
    lo, hi = (math.ceil(len(draws)*r/world) for r in (rank, rank+1))
    for i in range(lo, hi, eval_batch):
        part = slice(i, min(i+eval_batch, hi))
        ids = draws[part]
        start = origin.select(ids)
        end = model.step(start, HOLD, noise=noise[part], z_law=None if z is None else z[ids])
        samples[part, 0], samples[part, 1] = outcomes(state_path([start, end]))
    if ddp:
        dist.all_reduce(samples)

    def group(xs):
        return tuple(x.reshape(parents, 8, n, 3) for x in xs)

    result = audit_metrics(group(outcomes(panel)), group(samples.unbind(1)))
    parent_step = min(eval_batch, max(1, math.ceil(len(rows)/world)))
    for null, key in ((False, "D_future_heldout"), (True, "D_future_null")):
        diffs = []
        if audit is not None:
            local_diffs = []
            for i, ids in enumerate(rows.split(parent_step)):
                if i % world != rank:
                    continue
                pair = oracle.paired_continuation(origin.select(ids), model, HOLD, HANDOFF, SUFFIX,
                                                  seed=seed+700001+i*parent_step, null=null, material="Al",
                                                  z_law=None if z is None else z[ids])
                if pair.valid.any():
                    a, b = (audit(x.select(pair.valid)).sigmoid() for x in (pair.tau_a, pair.tau_b))
                    local_diffs.append((i, (a-b).cpu()))
            if ddp:
                gathered = [None]*world
                dist.all_gather_object(gathered, local_diffs)
                local_diffs = sorted((item for sub in gathered for item in sub), key=lambda x: x[0])
            diffs = [d for _, d in local_diffs]
        result[key] = float(torch.cat(diffs).mean().abs()) if diffs else None
        result[key+"_valid_parents"] = sum(len(t) for t in diffs)

    factor = eam.potential("Al").mass*n/((n-1)*eam.KB_EV*eam.ACCEL_CONV)
    physics, counts = {}, []
    simulator = PhaseSimulator(model)
    for name, ids in (("md", rows), ("wm", rows.repeat_interleave(4))):
        chunk_step = min(eval_batch, max(1, math.ceil(len(ids)/world)))
        local_chunks = []
        for i, batch in enumerate(ids.split(chunk_step)):
            if i % world != rank:
                continue
            if name == "md":
                x, u, L = frames(test, batch.cpu(), slice(HISTORY-4, None), device)
            else:
                x, u, L = rollout_batch(model, tuple(a[batch] for a in prefix),
                                        simulator=simulator, seed=seed+i*10007)
            y = gpu_labels.label_trajectories(x, L, "Al", 13, batch_frames=64)
            local_chunks.append((i, y[:, 4:, [0, 4]].cpu(),
                                 path_diagnostics(x[:, 3:], u[:, 3:], L[:, 3:], model.cfg, factor)))
        if ddp:
            gathered = [None]*world
            dist.all_gather_object(gathered, local_chunks)
            local_chunks = sorted((item for sub in gathered for item in sub), key=lambda x: x[0])
        labels = [item[1] for item in local_chunks]
        diagnostics = [item[2] for item in local_chunks]
        counts.append(torch.cat(labels).reshape(parents, -1, HORIZON, 2).numpy())
        physics[name] = physical_audit(diagnostics, parents)
    md, wm = counts
    boot = np.random.default_rng(seed).integers(parents, size=(5000, parents))
    stats = event_stats(wm[..., 0], n, boot)
    truth = event_stats(md[..., 0], n, boot)
    diag = physics["wm"]
    msd = diag["transport"]["msd_A2"][-1]
    result.update(stats, md=truth, min_pair_rnn=diag["structure"]["min_pair_rnn"],
                  u065=diag["structure"]["u065"], physical_audit=physics,
                  rdf_bin_edges=torch.linspace(0, model.cfg.cutoff, 33).tolist(),
                  atom_mae_pct=float(100*np.abs(wm[..., 0].mean(1)-md[:, 0, :, 0]).mean()/n),
                  mono_crystal_ratio=float(wm[..., 1].sum()/max(1, wm[..., 0].sum())),
                  v2_ratio_96ps=diag["temperature_K"]["v2_ratio_96ps"],
                  T_drift_pct=100*(diag["temperature_K"]["end"]/476-1),
                  box_ratio_96ps=diag["box_A"]["ratio_96ps"], rmsd_96ps_A=math.sqrt(msd),
                  msd_96ps_A2=msd, msd_units="angstrom^2", draws=4, parents=parents, chunk=1,
                  simulation_chunk=SIM_CHUNK, audit_draws=8, audit_normalization="individual MD outcome RMS",
                  mono_definition="sum of largest component sizes / sum of solid counts",
                  temperature_reference_K=476, bootstrap_parent_resamples=len(boot),
                  **model.cfg.timing(HORIZON))
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["time_ps", "md_p10", "wm_p10", "md_atoms", "wm_atoms"])
    def curve(a):
        return np.maximum.accumulate(a >= round(.1*n), axis=2).mean((0, 1)), a.mean((0, 1))
    (p, a), (u, c) = (curve(y[..., 0]) for y in (md, wm))
    writer.writerow([0, 0, 0, "", ""])
    for j in range(HORIZON):
        writer.writerow([round((j+1)*STEP_PS, 1), p[j], u[j], a[j], c[j]])
    return result, buffer.getvalue()


@torch.no_grad()
def prefix_codes(data, model, device, *, shard=False):
    verify_split(data)
    _, _, features = conditions(data)
    dist, ddp, rank, world = _ddp_info()
    if not shard:
        rank, world = 0, 1
    codes = data["q"].new_zeros((len(features), model.cfg.z_law_dim), device=device)
    for i in range(4*rank, len(features), 4*world):
        rows = slice(i, i+4)
        prefix = frames(data, rows, slice(HISTORY), device)
        codes[rows] = model.encode_law(*prefix, features[rows].to(device))
    if shard and ddp:
        dist.all_reduce(codes)
    return codes


def clustering(train_codes, train_mat, test_codes, test_mat):
    names = sorted(set(train_mat))
    def indices(labels):
        return torch.tensor([names.index(m) for m in labels], device=train_codes.device)
    train_ids, test_ids = indices(train_mat), indices(test_mat)
    centers = torch.stack([train_codes[train_ids == i].mean(0) for i in range(len(names))])
    predicted = torch.cdist(test_codes, centers).argmin(1)
    confusion = torch.bincount(predicted*len(names)+test_ids, minlength=len(names)**2).view(len(names), -1)
    held_centers = torch.stack([test_codes[test_ids == i].mean(0) for i in range(len(names))])
    within = (test_codes-held_centers[test_ids]).square().sum(-1).mean()
    between = (held_centers-held_centers.mean(0)).square().sum(-1).mean()
    distances = torch.cdist(held_centers, held_centers)
    return dict(centroid_purity=float(confusion.amax(1).sum()/len(test_ids)),
                centroid_accuracy=float((predicted == test_ids).float().mean()),
                centroid_distances={a: {b: float(distances[i, j]) for j, b in enumerate(names)}
                                    for i, a in enumerate(names)},
                between_mat_var=float(between), within_mat_temp_var=float(within),
                variance_ratio=float(between/within.clamp_min(1e-12)))


@torch.no_grad()
def discovery_evaluation(bank, model, oracle, codes, scales, device, seed, live=True):
    data = bank["test"]
    h = min(model.cfg.max_h, verify_split(data))
    dist, ddp, rank, world = _ddp_info()
    test_z = prefix_codes(data, model, device, shard=True)
    mats, controls, _ = conditions(data)
    summary = clustering(codes, bank["train"]["material"], test_z, mats)
    rng = np.random.default_rng(seed)
    errors = {"archive": [], "interventions": []}
    rejected = []
    groups = [rng.permutation([j for j, label in enumerate(mats) if label == name])
              for name in sorted(set(mats))]
    order = np.concatenate(groups)
    largest = max(map(len, groups))
    if 2*largest > len(order):
        raise ValueError("Held-out material counts do not permit cross-material shuffling")
    shuffled = dict(zip(order, np.roll(order, largest)))
    generator = torch.Generator(device=device)
    for i in range(len(mats)*rank//world, len(mats)*(rank+1)//world):
        mat = mats[i]
        other = int(shuffled[i])
        prefix = frames(data, [i], slice(HISTORY), device)
        protocol = controls[i]
        s = model.initialize(*prefix, protocol=protocol)
        target = physical_path(*frames(data, [i], slice(HISTORY-1, HISTORY+h), device))
        probes = interventions(protocol) if live else ()
        for choice, control in enumerate((protocol, *probes)):
            if choice:
                forks = oracle.branch_short(*state_to_physical(s), control, 4, 2,
                                            seed=seed+100*i+choice*10, material=mat)
                if not forks.valid.all():
                    rejected.append(dict(parent=i, swap=choice, errors=forks.errors))
                    continue
                targets = [forks.path.select([j]) for j in range(2)]
            else:
                targets = [target]
            # True and shuffled codes share innovations keyed by the global case.
            generator.manual_seed(seed+5000000+4*i+choice)
            noise = torch.randn(2, targets[0].q.size(1)-1, 1, s.q.size(1)+1, model.noise_width,
                                device=device, generator=generator)
            pair = [float(phase_loss(model, s, targets[0], scales, control, test_z[j:j+1],
                                     paired=targets[1] if choice else None, noise=noise))
                    for j in (i, other)]
            errors["interventions" if choice else "archive"].append(pair)
    if ddp:
        gathered = [None]*world
        dist.all_gather_object(gathered, (errors, rejected))
        errors = {k: [pair for shard, _ in gathered for pair in shard[k]] for k in errors}
        rejected = [item for _, shard in gathered for item in shard]

    def report(values):
        if not values:
            return None
        true, shuffled = np.mean(values, axis=0).tolist()
        return dict(err_true=true, err_shuffled=shuffled, n=len(values),
                    shuffled_law_error_ratio=shuffled/max(true, 1e-12),
                    G_causal=1-true/max(shuffled, 1e-12))
    summary.update(report(errors["archive"]+errors["interventions"]))
    summary.update(archive=report(errors["archive"]), interventions=report(errors["interventions"]),
                   rejected_interventions=rejected, G_definition="1 - err_true / err_shuffled")
    return summary


def run_bank(args, *, model_factory=PhaseOperator, fit=train):
    import datetime
    import torch.distributed as dist

    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(args.gpu)))
    init_ddp = world_env > 1 and not dist.is_initialized()
    if init_ddp:
        if args.gpu < 0:
            dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=30))
        else:
            torch.cuda.set_device(local_rank)
            dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30),
                                    device_id=torch.device(f"cuda:{local_rank}"))
    oracle = None
    try:
        _, ddp, rank, world = _ddp_info()
        gpu_idx = local_rank if ddp and args.gpu >= 0 else args.gpu
        device = torch.device("cpu" if gpu_idx < 0 else f"cuda:{gpu_idx}")
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("high")
        torch.manual_seed(args.seed+100003*rank)
        task = args.command.removeprefix("run-")
        bank = load_bank(args.bank, task)
        cfg = PhaseConfig(use_memory=args.use_memory, multi_law=args.multi_law, max_h=args.max_h,
                          hidden=args.hidden, cutoff=args.cutoff, max_neighbors=args.max_neighbors,
                          substeps=args.substeps, skin_rebuild=args.skin_rebuild, experts=args.experts,
                          rank=args.rank, mod_gain=args.mod_gain)
        model = model_factory(cfg).to(device)
        if getattr(args, "compile", False) and device.type == "cuda":
            model.compile_()
        oracle = FastEAMOracle(gpu=gpu_idx)
        data = bank["train"]
        audit, training, _ = fit(data, model, oracle, args, device)
        codes = torch.zeros(1, cfg.z_law_dim, device=device)
        if cfg.multi_law:
            if rank == 0:
                codes = prefix_codes(data, model, device)
                model.absorb_code_(codes.mean(0), codes)
            else:
                codes = codes.new_empty(len(data["q"]), cfg.z_law_dim)
            if ddp:
                dist.broadcast(codes, src=0)
                for tensor in model.state_dict().values():
                    dist.broadcast(tensor, src=0)
        probe = args.probe_substeps if args.fork_every else 0
        meta = dict(arm=args.arm, seed=args.seed, atoms=bank["atoms"], updates=args.updates,
                    multi_fidelity=getattr(args, "multi_fidelity", False),
                    strain_probe=getattr(args, "strain_probe", 0.),
                    probe_substeps=probe, probe_ps=probe*STEP_PS/cfg.substeps, probe_frames=int(bool(probe)),
                    audit_fits=training.pop("audit_fits"), archive_frames=cfg.max_h, archive_ps=cfg.max_h*STEP_PS,
                    handoff_frames=HANDOFF, handoff_ps=HANDOFF*STEP_PS, continuation_frames=SUFFIX,
                    continuation_ps=SUFFIX*STEP_PS, proto_tangents=args.proto_tangents,
                    tangent_frames=TANGENT, tangent_ps=TANGENT*STEP_PS,
                    train_parents=len(data["q"]), version=model.version, config=asdict(cfg),
                    mdl_beta=args.mdl_beta if cfg.multi_law else 0., mdl_decay=args.mdl_decay, batch=args.batch,
                    micro_batch=getattr(args, "micro_batch", DEFAULT_MICRO_BATCH),
                    fork_batch=getattr(args, "fork_batch", DEFAULT_FORK_BATCH),
                    world_size=world, compiled=bool(getattr(model, "_compiled", False)),
                    fork_every=args.fork_every, cont_every=args.cont_every, audit_updates=args.audit_updates,
                    learning_rate=args.lr, mdl=total_mdl_bits(model, codes, len(data["q"])),
                    **cfg.timing(verify_split(data)))
        if task == "clean476":
            meta["protocol"] = HOLD._asdict()
        else:
            meta.update(materials=bank["materials"], temperatures_K=data["temp_K"])
        if hasattr(model, "piecewise_meta"):
            meta["piecewise_meta"] = model.piecewise_meta()
        if rank == 0:
            atomic(args.out/"checkpoint.pt", dict(meta, model=model.state_dict(), audit=audit.state_dict(), **training))
        if task == "clean476":
            stats, curves = sealed_evaluation(bank["test"], model, audit if meta["audit_fits"] else None,
                                              oracle, device, args.seed+5000000, args.eval_batch)
            if hasattr(model, "piecewise_meta"):
                meta["piecewise_meta"] = model.piecewise_meta()
                if rank == 0:
                    atomic(args.out/"checkpoint.pt", dict(meta, model=model.state_dict(), audit=audit.state_dict(), **training))
            meta.update(stats)
            if rank == 0:
                atomic(args.out/"ttt_476K_curves.csv", curves)
            name = "summary.json"
        elif task == "discovery" and cfg.multi_law:
            meta.update(discovery_evaluation(bank, model, oracle, codes, training["scales"], device,
                                             args.seed, live=bool(args.fork_every)))
            name = "discovery_summary.json"
        else:
            name = "train_summary.json"
        if rank == 0:
            atomic(args.out/name, json.dumps(meta, allow_nan=False, indent=2)+"\n")
        if ddp:
            dist.barrier()
        return meta
    finally:
        if oracle is not None:
            oracle.close()
        if init_ddp and dist.is_initialized():
            dist.destroy_process_group()


def add_run_options(run, task):
    run.add_argument("--bank", type=Path, required=True)
    run.add_argument("--arm", choices=("raw", "cont", "greybox"), default="raw")
    run.add_argument("--updates", type=int, default=180 if task == "clean476" else 200)
    run.add_argument("--multi-fidelity", action=argparse.BooleanOptionalAction, default=False,
                     help="Use two archive frames for the first 60%% of training at full K substeps")
    run.add_argument("--fork-every", type=int, default=2, help="0 disables live forks for offline runs")
    run.add_argument("--fork-batch", type=int, default=DEFAULT_FORK_BATCH,
                     help="Global number of live MD parents per fork step")
    run.add_argument("--probe-substeps", type=int, default=2,
                     help="Inner steps for a live trajectory probe (2 = 0.02 ps, 0 disables)")
    run.add_argument("--strain-probe", type=float, default=0.,
                     help="Maximum absolute log-side strain for live NPT probes (0 disables)")
    run.add_argument("--cont-every", type=int, default=8)
    run.add_argument("--audit-updates", type=int, default=32 if task == "clean476" else 0)
    run.add_argument("--lr", type=float, default=.0012)
    run.add_argument("--batch", type=int, default=192, help="Global archive windows per optimizer update")
    run.add_argument("--micro-batch", type=int, default=DEFAULT_MICRO_BATCH,
                     help="Maximum archive windows per backward pass on each rank")
    run.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--max-h", type=int, default=6)
    run.add_argument("--experts", type=int, default=PhaseConfig.experts)
    run.add_argument("--hidden", type=int, default=PhaseConfig.hidden)
    run.add_argument("--cutoff", type=float, default=PhaseConfig.cutoff)
    run.add_argument("--max-neighbors", type=int, default=PhaseConfig.max_neighbors)
    run.add_argument("--substeps", type=int, default=PhaseConfig.substeps)
    run.add_argument("--skin-rebuild", type=int, default=PhaseConfig.skin_rebuild)
    run.add_argument("--rank", type=int, default=PhaseConfig.rank)
    run.add_argument("--mod-gain", type=float, default=PhaseConfig.mod_gain)
    run.add_argument("--mdl-beta", type=float, default=1e-3)
    run.add_argument("--mdl-decay", type=float, default=.01)
    run.add_argument("--proto-tangents", action="store_true")
    run.add_argument("--multi-law", action=argparse.BooleanOptionalAction, default=task == "discovery")
    run.add_argument("--use-memory", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--no-memory", dest="use_memory", action="store_false")


def validate_args(parser, args):
    for k in ("atoms", "parents_per_temp", "test_parents", "train_parents", "horizon", "updates",
              "cont_every", "max_h", "hidden", "cutoff", "max_neighbors", "substeps", "skin_rebuild",
              "experts", "num_specialists", "rank", "mod_gain", "batch", "micro_batch", "fork_batch",
              "lr", "eval_batch"):
        if getattr(args, k, 1) <= 0:
            parser.error(f"{k} must be positive")
    if args.command.startswith("build-"):
        return
    if min(args.fork_every, args.audit_updates, args.mdl_beta, args.mdl_decay) < 0:
        parser.error("Expected nonnegative fork interval, audit budget and MDL weights")
    if not 0 <= args.probe_substeps <= args.substeps:
        parser.error("Probe must fit within one operator step")
    if not math.isfinite(args.strain_probe) or args.strain_probe < 0:
        parser.error("--strain-probe must be finite and nonnegative")
    if not args.fork_every and (args.arm == "greybox" or args.proto_tangents):
        parser.error("Greybox labels and protocol tangents require live forks")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name):
        p = commands.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--gpu", type=int, default=0, help="CUDA index, -1 for offline CPU runs")
        p.add_argument("--seed", type=int, default=42)
        return p

    for task in ("clean476", "multitemp", "discovery"):
        build, run = command("build-"+task), command("run-"+task)
        build.add_argument("--atoms", type=int, default=1024 if task == "discovery" else 2048)
        if task == "clean476":
            build.add_argument("--train-parents", type=int, default=16)
            build.add_argument("--test-parents", type=int, default=16)
            run.add_argument("--eval-batch", type=int, default=64)
        else:
            build.add_argument("--parents-per-temp", type=int, default=2)
            build.add_argument("--horizon", type=int, default=160 if task == "discovery" else 240)
            if task == "multitemp":
                build.add_argument("--material", choices=TEMPS, default="Al")
            else:
                build.add_argument("--materials", default="Al,Ni,Fe")
        add_run_options(run, task)
    args = parser.parse_args(argv)
    validate_args(parser, args)
    if args.command == "build-clean476":
        return build_clean476(args)
    if args.command.startswith("build-"):
        return build_bank(args)
    return run_bank(args)


if __name__ == "__main__":
    main()
