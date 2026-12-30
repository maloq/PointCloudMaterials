"""CLEAN-476, protocol sweeps, TTT88 and blind law discovery. Run with python -m tools.liquid.v82_clean_experiment."""
import argparse
import copy
import csv
from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from cleanwm import (STEP_PS, CleanConfig, CleanPhaseOperator, CleanState, ContinuationCritic,
                     ContinuationValuePredictor, FastEAMOracle, ProtocolControl, Walker,
                     critic_loss, greybox_mechanical_loss, physical_path,
                     raw_joint_energy_score, state_path, state_to_physical, total_mdl_bits,
                     value_loss, weighted_ensemble_step, wm_continuation_loss)
from cleanwm.model import geometry
from cleanwm.state import image
from tools.md import fast_eam_gpu as eam
from tools.md.generate import MATERIALS, init_bulk, melt_and_verify


HISTORY, HORIZON = 17, 960
HOLD = ProtocolControl(eam.MODE_NPT_ISO, 476., 476., .1, 0., .5, MATERIALS["Al"]["beta"])
LAGS = (1, 2, 4, 16)
TEMPS = {
    "Al": [40, 100, 160, 220, 280, 340, 400, 440, 476, 510, 545, 580, 640, 760, 933, 1100],
    "Ni": [60, 180, 300, 420, 540, 660, 780, 870, 960, 1040, 1100, 1160, 1280, 1500, 1728, 2000],
    "Fe": [80, 240, 400, 560, 700, 800, 900, 980, 1060, 1140, 1200, 1280, 1450, 1650, 1811, 2100],
}


def protocol_for(material, temp):
    return ProtocolControl(eam.MODE_NPT_ISO, temp, temp, .1, 0., .5, MATERIALS[material]["beta"])


def intervention(p, choice):
    if choice == 2:
        return p._replace(mode=eam.MODE_NVT)
    temp = min(max(p.temp_start*(.5 if choice == 0 else 1.5), 30.), 2200.)
    return p._replace(temp_start=temp, temp_end=temp)


def curriculum(update, updates):
    if update <= .2*updates:
        return 1, 2, (1, 2, 4)
    if update <= .5*updates:
        return 2, 6, (2, 4, 16, 32)
    return 3, 16, (4, 16, 64, 160, 320)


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
    if times.shape != (frames,) or not torch.allclose(times.diff(), times.new_full((frames-1,), STEP_PS),
                                                      rtol=0., atol=1e-8 if times.dtype == torch.float64 else 2e-5):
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
    bank = dict(atoms=args.atoms, materials=materials, version=CleanPhaseOperator.version,
                timing=CleanConfig().timing(args.horizon))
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


def build_clean476(args):
    train = build_split(args.atoms, args.train_parents, args.seed, args.gpu)
    test = build_split(args.atoms, args.test_parents, args.seed+1000003, args.gpu)
    origin = frames(test, slice(None), HISTORY-1, "cpu")
    forks = FastEAMOracle(gpu=args.gpu).branch_short(*origin, HOLD, 1, 8, seed=args.seed+2000003)
    if not forks.valid.all():
        raise RuntimeError(f"Bad test panel {forks.errors}")
    test["panel"] = tuple(forks.path)
    test["panel_time_ps"] = forks.time_ps+test["time_ps"][HISTORY-1]
    check_clock(torch.cat((test["time_ps"][:HISTORY-1], test["panel_time_ps"])), HISTORY+1)
    atomic(args.out, dict(train=train, test=test, atoms=args.atoms, protocol=HOLD._asdict(),
                          timing=CleanConfig().timing(HORIZON), version=CleanPhaseOperator.version))


def select_state(state, index):
    return CleanState(*(x[index] if x is not None else None for x in state))


def stack_states(states):
    return CleanState(*(torch.cat(xs) if xs[0] is not None else None for xs in zip(*states)))


def optimize(loss, network, optimizer, row=None):
    optimizer.zero_grad(set_to_none=True)
    if torch.isfinite(loss):
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=False)
        if torch.isfinite(norm):
            optimizer.step()
            return True
    optimizer.zero_grad(set_to_none=True)
    if row is not None:
        row["skipped_grad"] = True
    return False


def raw_loss(model, s, targets, scales, protocol=HOLD, code=None, noise=None):
    k = targets[0].q.size(1)-1
    draws = [state_path([s, *model.rollout(s, k, protocol, code, checkpointed=True,
                                         noise=None if noise is None else noise[i])]) for i in range(2)]
    return torch.stack([raw_joint_energy_score(*draws, y, scales, s.v_ref) for y in targets]).mean()


def valid_pair(pair):
    ok = pair.valid
    if not ok.any():
        return None
    return (select_state(pair.state_a, ok), select_state(pair.state_b, ok),
            pair.tau_a.select(ok), pair.tau_b.select(ok))


def train_readouts(pair, critic, value, opt_c, opt_v, row, steps=3):
    valid = valid_pair(pair)
    row["invalid_pairs"] = int((~pair.valid).sum())
    if valid is None:
        return None
    a, b, ta, tb = valid
    critic.train()
    for _ in range(steps):
        loss, row["D_future"] = critic_loss(critic, ta, tb)
        optimize(loss, critic, opt_c, row)
    critic.eval()
    if value is not None:
        value.train()
        for _ in range(steps):
            fit = value_loss(value, critic, a, b, ta, tb)
            optimize(fit, value, opt_v, row)
        row["value_mse"] = float(fit.detach())
        value.eval()
    return valid


def advance_pool(pool, model, value, oracle, seed, row, protocol, material):
    # Split by sensitivity, then propagate every child with independent MD randomness.
    merged = stack_states([w.state for w in pool])
    probe = merged.q.detach().requires_grad_()
    grad, = torch.autograd.grad(value(merged._replace(q=probe)).sum(), probe)
    priority = {id(w.state): g for w, g in zip(pool, grad.flatten(1).norm(dim=1))}
    walkers = weighted_ensemble_step(pool, lambda s: priority[id(s)])
    initial = stack_states([w.state for w in walkers])
    md = oracle.branch_short(*state_to_physical(initial), protocol, 16, 1, seed=seed, material=material)
    if not md.valid.all():
        row["invalid_pool"] = md.errors
        return pool
    with torch.no_grad():
        end = model.initialize(md.path.q*md.path.length, md.path.v, md.path.length)
    return [Walker(select_state(end, slice(i, i+1)), w.weight) for i, w in enumerate(walkers)]


def conditions(data):
    count = len(data["q"])
    mats = data.get("material", ["Al"]*count)
    protocols = [ProtocolControl(**p) for p in data.get("protocols", [HOLD._asdict()]*count)]
    if count != len(protocols) or count != len(mats):
        raise ValueError("Missing trajectory metadata")
    features = torch.cat([p.features(1) for p in protocols])
    return mats, protocols, features


def verify_split(data):
    size = data["q"].size(1)
    if data["time_ps"].shape not in ((size,), (len(data["q"]), size)):
        raise ValueError("Missing or misaligned trajectory timestamps")
    for clock in data["time_ps"].reshape(-1, size):
        check_clock(clock, size)
    return size-HISTORY


def train(train_data, model, oracle, args, device):
    duration = verify_split(train_data)
    if duration < 16:
        raise ValueError("Training requires at least 16 forecast frames")
    prefixes = frames(train_data, slice(None), slice(HISTORY), device)
    scales = model.calibrate_(physical_path(*prefixes))
    mats, controls, features = conditions(train_data)
    features = features.to(device)
    critic = ContinuationCritic(model.cfg).to(device)
    guided = args.arm != "raw"
    value = ContinuationValuePredictor(model.cfg).to(device) if guided else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.updates, eta_min=args.lr*.1)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=.001)
    opt_v = torch.optim.AdamW(value.parameters(), lr=.001) if guided else None
    rng = np.random.default_rng(args.seed)
    parents = len(prefixes[0])
    records, pools = [], {}
    mechanical_scales = None
    if args.arm == "greybox":
        samples = []
        for i in range(parents):
            ref = oracle.branch_short(*(x[i:i+1, -1] for x in prefixes), controls[i], 0, 1, True,
                                      seed=args.seed+i, material=mats[i])
            if ref.valid.all():
                samples.append(ref.mechanics)
        if not samples:
            raise ValueError("No valid training prefix for mechanical calibration")
        force, pe, vir = (torch.cat(xs) for xs in zip(*samples))
        n = force.size(1)
        mechanical_scales = tuple(x.square().mean().sqrt().clamp_min(1e-6) for x in (force, pe/n, vir/n))
    batch_sz = min(4, parents)
    best, ema, best_update = None, None, None
    best_loss = math.inf
    fork_counts = [0]*4
    for update in range(1, args.updates+1):
        phase, h, depths = curriculum(update, args.updates)
        ids = rng.integers(parents, size=batch_sz).tolist()
        starts = rng.integers(duration-h+1, size=batch_sz)
        windows = [frames(train_data, [p], slice(int(st), int(st)+HISTORY+h), device)
                   for p, st in zip(ids, starts)]
        x = tuple(torch.cat(parts, 0) for parts in zip(*windows))
        p = ids[0]
        protocol, mat = controls[p], mats[p]
        s = model.initialize(*(a[:, :HISTORY] for a in x))
        target = physical_path(*(a[:, HISTORY-1:] for a in x))
        z = z0 = None
        if model.cfg.multi_law:
            z = model.encode_law(*(a[ids] for a in prefixes), features[ids])
            z0 = z[:1]
        loss = raw_loss(model, s, [target], scales, features[ids], z)
        row = dict(update=update, phase=phase, archive_frames=h, archive_ps=h*STEP_PS,
                   archive=float(loss.detach()), operator_step_ps=STEP_PS, temp_K=protocol.temp_start)
        if z is not None:
            rate = z.abs().mean()
            row["code_l1"] = float(rate.detach())
            loss = loss+args.mdl_beta*rate
        seed = args.seed+update*1000000
        if update % args.fork_every == 0:
            i = fork_counts[phase]
            fork_counts[phase] += 1
            depth = depths[i % len(depths)]
            k = min(h, LAGS[(i+i//len(depths)) % len(LAGS)])
            swapped = intervention(protocol, int(rng.integers(3))) if z is not None else protocol
            with torch.no_grad():
                handoff = model.initialize(*(a[p:p+1] for a in prefixes))
                for handoff in model.rollout(handoff, depth, protocol, z0):
                    pass
                md = oracle.branch_short(*state_to_physical(handoff), swapped, k, 2,
                                         args.arm == "greybox", seed=seed, material=mat)
            row.update(depth_frames=depth, depth_ps=depth*STEP_PS, fork_frames=k, fork_ps=k*STEP_PS,
                       fork_protocol=swapped._asdict(), invalid_forks=md.errors)
            if md.valid.all():
                live = raw_loss(model, handoff, [md.path.select([j]) for j in range(2)], scales, swapped, z0)
                row["live"] = float(live.detach())
                loss = loss+live
                if md.mechanics is not None:
                    mech = greybox_mechanical_loss(*model.predict_mechanics(handoff, z0),
                                                    *(t[:1] for t in md.mechanics), mechanical_scales)
                    row["mechanical"] = float(mech.detach())
                    loss = loss+mech
        if guided and phase >= 2 and update % args.cont_every == 0:
            # Pools are intervention-homogeneous. A child keeps its original law prefix.
            pool = pools.get(p, [])
            if not pool or len(pool) >= 12:
                origins = model.initialize(*(a[p:p+1] for a in prefixes)).detach()
                pool = [Walker(origins, 1.)]
            pools[p] = pool = advance_pool(pool, model, value.eval(), oracle, seed+1, row, protocol, mat)
            row["pool_mass"] = sum(w.weight for w in pool)
            we = pool[rng.choice(len(pool), p=[w.weight for w in pool])]
            origin = stack_states([select_state(s.detach(), slice(0, 1)), we.state])
            codes = None if z0 is None else z0.expand(2, -1)
            pair = oracle.paired_continuation(origin, model, protocol, 16, 64, seed+2,
                                              material=mat, z_law=codes)
            if train_readouts(pair, critic, value, opt_c, opt_v, row) is not None:
                horizon = 4 if (update//args.cont_every) % 2 else 8
                short = oracle.paired_continuation(origin, model, protocol, horizon, 64, seed+3,
                                                   material=mat, z_law=codes)
                ok = short.valid
                row["invalid_short"] = int((~ok).sum())
                if ok.any():
                    with torch.no_grad():
                        goal = .5*(critic(short.tau_a.select(ok))+value(select_state(short.state_a, ok)))
                    corr = wm_continuation_loss(model, value, select_state(origin, ok), goal,
                                                protocol, horizon, None if codes is None else codes[ok])
                    row.update(continuation=float(corr.detach()), correction_frames=horizon,
                               correction_ps=horizon*STEP_PS)
                    loss = loss+corr
        if optimize(loss, model, opt, row):
            sched.step()
            if phase == 3:
                # The archive component is comparable across updates with and without live queries.
                ema = row["archive"] if ema is None else .95*ema+.05*row["archive"]
                row["archive_ema"] = ema
                if ema < best_loss:
                    best, best_loss, best_update = copy.deepcopy(model.state_dict()), ema, update
        row["loss"] = float(loss.detach())
        row = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in row.items()}
        records.append(row)
        if update % 10 == 0:
            print(json.dumps(row), flush=True)

    last_state = copy.deepcopy(model.state_dict())
    if best is not None:
        model.load_state_dict(best)
    model.eval()
    audit = ContinuationCritic(model.cfg).to(device)
    opt_a = torch.optim.AdamW(audit.parameters(), lr=.001)
    for i in range(args.audit_updates):
        p = int(rng.integers(parents))
        with torch.no_grad():
            prefix = tuple(a[p:p+1] for a in prefixes)
            origin = model.initialize(*prefix)
            code = model.encode_law(*prefix, controls[p]) if model.cfg.multi_law else None
            pair = oracle.paired_continuation(origin, model, controls[p], seed=args.seed+3000000000+i*300007,
                                              material=mats[p], z_law=code)
        row = dict(audit_update=i+1)
        train_readouts(pair, audit, None, opt_a, None, row)
        records.append(row)
    fitted = sum("audit_update" in r and "D_future" in r and not r.get("skipped_grad") for r in records)
    return audit.eval(), dict(scales=scales, mechanical_scales=mechanical_scales, audit_fits=fitted,
                              last_state=last_state, best_update=best_update,
                              best_ema=best_loss if best is not None else None,
                              critic=critic.state_dict() if guided else None,
                              value=value.state_dict() if guided else None), records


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
    vel, _, _ = compare(md[1], wm[1])
    return dict(disp_mean_rmse_pct=disp, vel_mean_rmse_pct=vel, md_disp_spread_pct=md_spread,
                wm_disp_spread_pct=wm_spread)


def discrepancy(pair, critic):
    valid = valid_pair(pair)
    if valid is None:
        return None
    _, _, a, b = valid
    return float((critic(a).mean()-critic(b).mean()).abs())


@torch.no_grad()
def rollout_batch(model, prefix, protocol, material):
    """Record every physical frame plus four frames of causal label context."""
    q, v, box = prefix
    initial = s = model.initialize(*prefix)
    code = model.encode_law(*prefix, protocol) if model.cfg.multi_law else None
    b, n, _ = s.q.shape
    x = q.new_empty(b, HORIZON+4, n, 3)
    lengths = box.new_empty(b, HORIZON+4, 3)
    x[:, :4], lengths[:, :4] = q[:, -4:], box[:, -4:]
    disp = torch.zeros_like(s.q)
    features = protocol.features(b, q.device)
    for i, current in enumerate(model.rollout(initial, HORIZON, features, code), start=4):
        disp += image(current.q-s.q)*current.length
        s = current
        x[:, i], _, lengths[:, i] = state_to_physical(s)
    if not (x.isfinite().all() and lengths.isfinite().all() and s.v.isfinite().all()):
        raise FloatingPointError("Nonfinite sealed rollout")
    # Convert to the benchmark's nearest-neighbor units for diagnostics only.
    unit = math.sqrt(3)/2**(2/3) if material == "Fe" else 2**(1/6)
    minimum, under = x.new_tensor(torch.inf), x.new_zeros(())
    for frac in (x[:, 4:]/lengths[:, 4:, None]).flatten(0, 1).split(16):
        _, _, r, w = geometry(frac, model.cfg)
        nearest = r.masked_fill(w == 0, model.cfg.cutoff).amin(2)/unit
        minimum = torch.minimum(minimum, nearest.min())
        under += (nearest < .65).sum()
    v2 = (s.v*s.v_ref).square().mean((1, 2))
    ref = (initial.v*initial.v_ref).square().mean((1, 2))
    temp = v2*eam.potential(material).mass*n/((n-1)*eam.KB_EV*eam.ACCEL_CONV)
    diag = torch.stack((v2/ref.clamp_min(1e-12), temp, (s.length/initial.length).flatten(),
                        disp.square().sum(-1).mean(1), s.length.flatten()), 1)
    return x, lengths, diag, float(minimum), float(under), code


@torch.no_grad()
def sealed_evaluation(test, model, audit, oracle, device, seed, eval_batch=8):
    from tools.liquid import gpu_labels
    from cleanwm import Path as RawPath

    check_clock(test["time_ps"], HISTORY+HORIZON)
    check_clock(torch.cat((test["time_ps"][:HISTORY-1], test["panel_time_ps"])), HISTORY+1)
    torch.manual_seed(seed)
    q, v, box = frames(test, slice(None), slice(HISTORY), device)
    parents, _, n, _ = q.shape
    origin = model.initialize(q, v, box)
    panel = RawPath(*(x.to(device) for x in test["panel"]))
    if not torch.allclose(panel.q[:, 0], origin.q.repeat_interleave(8, 0), atol=1e-5):
        raise ValueError("Panel and test origins disagree")
    start = select_state(origin, torch.arange(parents, device=device).repeat_interleave(8))
    draw = state_path([start, model.step(start, HOLD)])
    def outcomes(path):
        return tuple(x.reshape(parents, 8, n, 3) for x in
                     (path.increments()[0], path.v[:, -1]))
    result = audit_metrics(outcomes(panel), outcomes(draw))
    for null, key in ((False, "D_future_heldout"), (True, "D_future_null")):
        pair = oracle.paired_continuation(origin, model, HOLD, seed=seed+700001, null=null)
        result[key] = discrepancy(pair, audit)
        result[key+"_valid_parents"] = int(pair.valid.sum())

    def labels(x, L):
        return gpu_labels.label_trajectories(x, L, "Al", 13, batch_frames=64)[:, 4:, [0, 4]].cpu()

    reference, generated, final = [], [], []
    minimum, under, visits = float("inf"), 0., 0
    for i in range(0, parents, eval_batch):
        rows = slice(i, i+eval_batch)
        reference.append(labels(test["q"][rows, HISTORY-4:].to(device),
                                test["box"][rows, HISTORY-4:].to(device)))
    for ids in torch.arange(parents, device=device).repeat_interleave(4).split(eval_batch):
        x, L, diag, low, count, _ = rollout_batch(model, (q[ids], v[ids], box[ids]), HOLD, "Al")
        generated.append(labels(x, L))
        minimum = min(minimum, low)
        under += count
        visits += len(ids)*n*HORIZON
        final.append(diag)
    md = torch.cat(reference).numpy()[:, None]
    wm = torch.cat(generated).reshape(parents, 4, HORIZON, 2).numpy()
    boot = np.random.default_rng(seed).integers(parents, size=(5000, parents))
    stats = event_stats(wm[..., 0], n, boot)
    truth = event_stats(md[..., 0], n, boot)
    diag = torch.cat(final).mean(0).tolist()
    result.update(stats, md=truth, min_pair_rnn=minimum, u065=under/visits,
                  atom_mae_pct=float(100*np.abs(wm[..., 0].mean(1)-md[:, 0, :, 0]).mean()/n),
                  mono_crystal_ratio=float(wm[..., 1].sum()/max(1, wm[..., 0].sum())),
                  v2_ratio_96ps=diag[0], T_drift_pct=100*(diag[1]/476-1), box_ratio_96ps=diag[2],
                  rmsd_96ps_A=math.sqrt(diag[3]), msd_96ps_A2=diag[3], msd_units="angstrom^2", draws=4, parents=parents, chunk=1,
                  audit_draws=8, audit_normalization="individual MD outcome RMS",
                  mono_definition="sum of largest component sizes / sum of solid counts",
                  temperature_reference_K=476, bootstrap_parent_resamples=len(boot))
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


def runtime(args):
    device = torch.device("cpu" if args.gpu < 0 else f"cuda:{args.gpu}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    return device


def ttt_events(counts, n):
    hits = counts >= round(.1*n)
    seen = hits.any(1)
    first = (hits.argmax(1)+1)*STEP_PS
    return (float(seen.mean()), float(np.median(first[seen])) if seen.any() else None,
            float(np.where(seen, first, HORIZON*STEP_PS).mean()), float(counts[:, -1].mean()/n))


@torch.no_grad()
def eval_ttt88(args):
    from tools.liquid import gpu_labels

    device = runtime(args)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (ckpt.get("operator_step_ps", STEP_PS) != STEP_PS
            or ckpt.get("version", CleanPhaseOperator.version) != CleanPhaseOperator.version):
        raise ValueError("Incompatible checkpoint version or clock")
    model = CleanPhaseOperator(CleanConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    rows, codes = [], []
    for path in sorted(args.bench_dir.glob("T*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            temp = (float(archive["T"].item()) if "T" in archive else
                    float(archive["T_K"].item()) if "T_K" in archive else float(path.stem[1:]))
            protocol = protocol_for(args.material, temp)
            prefix = tuple(torch.as_tensor(archive[key][:args.reps], device=device, dtype=torch.float32)
                           for key in ("q_pref", "v_pref", "box_pref"))
            reps, t, n, _ = prefix[0].shape
            if (not reps or t != HISTORY or prefix[1].shape != prefix[0].shape
                    or prefix[2].shape != (reps, HISTORY, 3)):
                raise ValueError(f"Bad prefix layout in {path}")
            if "time_ps" in archive:
                clock = np.asarray(archive["time_ps"])
                if not np.allclose(np.diff(clock, axis=-1), STEP_PS, atol=2e-5, rtol=0):
                    raise ValueError(f"Discontinuous clock in {path}")
            side = int(archive["side"].item())
            md = archive["targets"][:reps, HISTORY-1:, 0]
            physical = [archive[key][:reps, HISTORY-1:] for key in ("md_temp_K", "md_box_L", "md_msd_A")]
            if any(x.shape != (reps, HORIZON) for x in [md, *physical]):
                raise ValueError(f"Expected 960 aligned forecast frames in {path}")
            md_temp, md_box, md_disp = [float(x[:, -1].mean()) for x in physical]
        labels, diagnostics = [], []
        minimum, under = math.inf, 0.
        for ids in torch.arange(reps, device=device).repeat_interleave(args.draws).split(args.batch):
            x, L, diag, low, count, code = rollout_batch(model, tuple(a[ids] for a in prefix),
                                                        protocol, args.material)
            labels.append(gpu_labels.label_trajectories(x, L, args.material, side,
                                                       batch_frames=80)[:, 4:, [0, 4]].cpu())
            diagnostics.append(diag.cpu())
            minimum, under = min(minimum, low), under+count
            if code is not None:
                codes.append(code.cpu())
        diag = torch.cat(diagnostics)
        wm = torch.cat(labels).numpy()[..., 0]
        mp, mt, mr, me = ttt_events(md, n)
        wp, wt, wr, we = ttt_events(wm, n)
        rows.append(dict(T_K=temp, md_p10=mp, wm_p10=wp, md_t10_ps=mt, wm_t10_ps=wt,
                         md_rmst96_ps=mr, wm_rmst96_ps=wr, md_end_frac=me, wm_end_frac=we,
                         md_end_T_K=md_temp, wm_end_T_K=float(diag[:, 1].mean()),
                         md_end_box_A=md_box, wm_end_box_A=float(diag[:, 4].mean()),
                         md_end_rmsd_A=md_disp, wm_end_rmsd_A=float(diag[:, 3].sqrt().mean()),
                         wm_u065=under/(len(wm)*HORIZON*n), wm_min_pair_rnn=minimum))
    if not rows:
        raise FileNotFoundError(f"No T*.npz files in {args.bench_dir}")
    rows.sort(key=lambda r: r["T_K"])
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    def errors(key, relative=False):
        a, b = [np.array([row[source+"_"+key] for row in rows]) for source in ("md", "wm")]
        return np.abs(a-b)/(np.maximum(np.abs(a), 1e-12) if relative else 1)
    ratio = np.array([row["T_K"] for row in rows])/MATERIALS[args.material]["tm_est"]
    p10 = 100*errors("p10")
    summary = dict(material=args.material, temperatures=len(rows), reps=args.reps, draws=args.draws,
                   version=model.version, p10_mae_pct=float(p10.mean()),
                   rmst96_mae_ps=float(errors("rmst96_ps").mean()),
                   end_frac_mae_pct=float(100*errors("end_frac").mean()),
                   temp_rel_err_pct=float(100*errors("end_T_K", True).mean()),
                   box_rel_err_pct=float(100*errors("end_box_A", True).mean()),
                   u065_max=max(r["wm_u065"] for r in rows),
                   min_pair_rnn_min=min(r["wm_min_pair_rnn"] for r in rows),
                   regime_boundaries_T_over_tm_est=[.35, .85], md_msd_A_units="RMS displacement in angstrom",
                   **model.cfg.timing(HORIZON))
    for label, mask in (("cold_glass", ratio < .35), ("dome", (.35 <= ratio) & (ratio < .85)),
                        ("hot_liquid", ratio >= .85)):
        summary[label+"_p10_mae_pct"] = float(p10[mask].mean()) if mask.any() else None
    if codes:
        z = torch.cat(codes)
        summary.update(z_law_mean=z.mean(0).tolist(), z_law_std=z.std(0, unbiased=False).tolist())
    base = args.out.with_suffix("") if args.out.suffix == ".csv" else args.out
    atomic(Path(str(base)+".csv"), buffer.getvalue())
    atomic(Path(str(base)+"_summary.json"), json.dumps(summary, allow_nan=False, indent=2)+"\n")
    return summary


@torch.no_grad()
def prefix_codes(data, model, device):
    verify_split(data)
    _, _, features = conditions(data)
    codes = []
    for i in range(0, len(features), 4):
        rows = slice(i, i+4)
        prefix = frames(data, rows, slice(HISTORY), device)
        codes.append(model.encode_law(*prefix, features[rows].to(device)))
    return torch.cat(codes)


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
def discovery_evaluation(bank, model, oracle, codes, scales, device, seed):
    data = bank["test"]
    test_z = prefix_codes(data, model, device)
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
    for i, mat in enumerate(mats):
        other = int(shuffled[i])
        prefix = frames(data, [i], slice(HISTORY), device)
        s = model.initialize(*prefix)
        protocol = controls[i]
        target = physical_path(*frames(data, [i], slice(HISTORY-1, HISTORY+15), device))
        for choice in (-1, 0, 1, 2):
            control = protocol if choice < 0 else intervention(protocol, choice)
            if choice >= 0:
                forks = oracle.branch_short(*state_to_physical(s), control, 4, 2,
                                            seed=seed+100*i+choice*10, material=mat)
                if not forks.valid.all():
                    rejected.append(dict(parent=i, swap=choice, errors=forks.errors))
                    continue
                targets = [forks.path.select([j]) for j in range(2)]
            else:
                targets = [target]
            # Common innovations isolate the effect of replacing the inferred code.
            noise = torch.randn(2, targets[0].q.size(1)-1, 1, s.q.size(1)+1, model.noise_width,
                                device=device)
            pair = [float(raw_loss(model, s, targets, scales, control, test_z[j:j+1], noise))
                    for j in (i, other)]
            errors["archive" if choice < 0 else "interventions"].append(pair)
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


def run_bank(args):
    device = runtime(args)
    bank = torch.load(args.bank, map_location="cpu", weights_only=True)
    discovery = args.command == "run-discovery"
    clean = args.command == "run-clean476"
    cfg = CleanConfig(use_memory=not args.no_memory, multi_law=discovery)
    data = bank["train"]
    duration = verify_split(data)
    ext = lambda t: {k: v for k, v in t.items() if k not in ("substeps", "substep_ps")}
    if ext(bank["timing"]) != ext(cfg.timing(duration)) or (clean and (
            duration != HORIZON or bank.get("protocol") != HOLD._asdict())):
        raise ValueError("Bank protocol or clock mismatch")
    if discovery and ("test" not in bank or len(set(data["material"])) < 2):
        raise ValueError("Expected a crossed discovery bank")
    if not clean and not discovery and len(set(data["material"])) != 1:
        raise ValueError("Expected a single-material bank")
    model = CleanPhaseOperator(cfg).to(device)
    oracle = FastEAMOracle(gpu=args.gpu)
    audit, training, records = train(data, model, oracle, args, device)
    codes = torch.zeros(1, cfg.z_law_dim, device=device)
    if discovery:
        codes = prefix_codes(data, model, device)
        model.absorb_code_(codes.mean(0), codes)
    meta = dict(arm=args.arm, seed=args.seed, atoms=bank["atoms"], updates=args.updates,
                audit_fits=training.pop("audit_fits"), archive_frames=16, archive_ps=16*STEP_PS,
                handoff_frames=16, handoff_ps=16*STEP_PS, continuation_frames=64, continuation_ps=64*STEP_PS,
                best_update=training.pop("best_update"), best_ema=training.pop("best_ema"),
                skipped_updates=sum(bool(r.get("skipped_grad")) for r in records if "update" in r),
                version=model.version, config=asdict(cfg), mdl_beta=args.mdl_beta if discovery else 0.,
                fork_every=args.fork_every, cont_every=args.cont_every, audit_updates=args.audit_updates,
                learning_rate=args.lr, **cfg.timing(duration))
    if clean:
        meta["protocol"] = HOLD._asdict()
    else:
        meta.update(materials=bank["materials"], train_parents=len(data["q"]), temperatures_K=data["temp_K"])
    atomic(args.out/"checkpoint.pt", dict(meta, model=model.state_dict(), audit=audit.state_dict(), **training))
    atomic(args.out/"metrics.jsonl", "".join(json.dumps(x, allow_nan=False)+"\n" for x in records))
    mdl = total_mdl_bits(model, codes, len(data["q"]))
    meta["mdl"] = mdl
    if clean:
        stats, curves = sealed_evaluation(bank["test"], model, audit, oracle, device, args.seed+5000000,
                                          args.eval_batch)
        if not meta["audit_fits"]:
            stats.update(D_future_heldout=None, D_future_null=None)
        meta.update(stats)
        atomic(args.out/"ttt_476K_curves.csv", curves)
        name = "summary.json"
    elif discovery:
        meta.update(discovery_evaluation(bank, model, oracle, codes, training["scales"], device, args.seed))
        shared = mdl["theta_0_bits"]+mdl["E_env_bits"]
        meta.update(C=1-mdl["total_bits"]/(shared*len(bank["materials"])),
                    C_definition="fraction saved versus one independent base and environment per material",
                    **mdl)
        name = "discovery_summary.json"
    else:
        name = "train_summary.json"
    atomic(args.out/name, json.dumps(meta, allow_nan=False, indent=2)+"\n")
    return meta


def run_clean476(args):
    return run_bank(args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    def command(name):
        p = commands.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--gpu", type=int, default=0, help="CUDA index, -1 for CPU evaluation or mock tests")
        p.add_argument("--seed", type=int, default=42)
        return p
    for task in ("clean476", "multitemp", "discovery"):
        build, run = command("build-"+task), command("run-"+task)
        build.add_argument("--atoms", type=int, default=1024 if task == "discovery" else 2048)
        if task == "clean476":
            build.add_argument("--train-parents", type=int, default=16)
            build.add_argument("--test-parents", type=int, default=16)
            run.add_argument("--chunk", type=int, choices=[1], default=1)
            run.add_argument("--eval-batch", type=int, default=8)
        else:
            build.add_argument("--parents-per-temp", type=int, default=2)
            build.add_argument("--horizon", type=int, default=160 if task == "discovery" else 240)
            if task == "multitemp":
                build.add_argument("--material", choices=TEMPS, default="Al")
            else:
                build.add_argument("--materials", default="Al,Ni,Fe")
                run.add_argument("--mdl-beta", type=float, default=1e-3)
        run.add_argument("--bank", type=Path, required=True)
        arms = ("raw", "cont") if task == "discovery" else ("raw", "cont", "greybox")
        run.add_argument("--arm", choices=arms, required=True)
        run.add_argument("--updates", type=int, default=1000 if task == "clean476" else 1600)
        run.add_argument("--fork-every", type=int, default=10)
        run.add_argument("--cont-every", type=int, default=20)
        run.add_argument("--audit-updates", type=int, default=32 if task == "clean476" else 0)
        run.add_argument("--lr", type=float, default=.0003)
        run.add_argument("--no-memory", action="store_true")
    bench = command("eval-ttt88")
    bench.add_argument("--checkpoint", type=Path, required=True)
    bench.add_argument("--bench-dir", type=Path, required=True)
    bench.add_argument("--material", choices=TEMPS, default="Al")
    bench.add_argument("--reps", type=int, default=8)
    bench.add_argument("--draws", type=int, default=1)
    bench.add_argument("--batch", type=int, default=8)
    args = parser.parse_args(argv)
    for k in ("atoms", "parents_per_temp", "test_parents", "train_parents", "updates", "fork_every",
              "cont_every", "lr", "eval_batch", "reps", "draws", "batch"):
        if getattr(args, k, 1) <= 0:
            parser.error(f"{k} must be positive")
    if getattr(args, "horizon", 16) < 16 or getattr(args, "audit_updates", 0) < 0:
        parser.error("Expected horizon >= 16 and nonnegative audit updates")
    if args.command == "eval-ttt88":
        return eval_ttt88(args)
    if args.command == "build-clean476":
        return build_clean476(args)
    if args.command.startswith("build-"):
        return build_bank(args)
    return run_bank(args)


if __name__ == "__main__":
    main()
