"""PhaseWM v8.3 frozen-operator hypothesis fitting and sealed transfer experiments.

Use --gpu -1 --no-live for offline fits. torchrun shards independent simulations
and held-out cases. Fitting consumes numeric controls and trajectories only.
"""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, replace
from datetime import timedelta
import io
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

from phasewm import (STEP_PS, FastEAMOracle, ModulatedLinear, Path as Trajectory,
                     PhaseConfig, PhaseOperator, PhaseSimulator, PhaseState, calibrate_scales, phase_loss,
                     physical_path, state_path, state_to_physical, total_mdl_bits)
from phasewm.graph import image
from phasewm.objectives import _coherent, _collective, _macro_spread, _spread
from phasewm.simulate import load_model
from . import v83_experiment as ex
from .v83_experiment import HISTORY, HORIZON, atomic, protocol_for


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _json(path, value):
    atomic(Path(path), json.dumps(value, indent=2, allow_nan=False)+"\n")


def _csv(path, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(Path(path), buf.getvalue())


def _gather(items):
    if not dist.is_initialized():
        return items
    shards = [None]*dist.get_world_size()
    dist.all_gather_object(shards, items)
    return [item for shard in shards for item in shard]


def _override(bank, mode):
    if mode in ("probe", "otp"):
        return bank["z_probe_eval"]
    if mode == "encoder":
        return bank["z_enc_eval"]
    return bank["tables"][mode]["eval_codes"]


def _frozen(path, device, *, compile_model=False):
    model = load_model(path, device).eval().requires_grad_(False)
    if not model.cfg.multi_law:
        raise ValueError("Hypothesis optimization requires a multi-law checkpoint")
    if model.cfg.history_frames != HISTORY or not math.isclose(model.operator_step_ps.item(), STEP_PS):
        raise ValueError("Expected 17 history frames on the 0.1 ps grid")
    if compile_model and torch.device(device).type == "cuda":
        model.compile_()
    return model


def _scales(ckpt, train, device):
    values = _load(ckpt).get("scales")
    if values is None:
        values = calibrate_scales(physical_path(*ex.frames(train, slice(None), slice(HISTORY), "cpu")))
    return tuple(torch.as_tensor(x, device=device) for x in values)


@dataclass
class Window:
    """Fixed physical targets and common innovations, with optional paired forks."""
    state: PhaseState
    protocol: torch.Tensor
    target: Trajectory
    noise: torch.Tensor
    paired: Trajectory | None = None
    probe: Trajectory | None = None
    probe_pair: Trajectory | None = None

    def loss(self, model, z, scales):
        return phase_loss(model, self.state, self.target, scales, self.protocol,
                          z.expand(len(self.state.q), -1), noise=self.noise,
                          checkpointed=self.state.q.is_cuda and torch.is_grad_enabled(),
                          paired=self.paired, probe_target=self.probe, probe_paired=self.probe_pair)


def _window(model, state, p, target, seed, paired=None, probe=None, probe_pair=None):
    b, t, n, _ = target.q.shape
    rng = torch.Generator(device=state.q.device).manual_seed(seed)
    noise = state.q.new_empty(2, t-1, b, n+1, model.noise_width).normal_(generator=rng)
    return Window(state, p, target, noise, paired, probe, probe_pair)


def _fork(model, state, p, oracle, specs, seed, *, intervention=False):
    """Only the physical restart backend needs to resolve a potential."""
    if oracle is None:
        return None
    if intervention:
        mat, ctrl = specs[0]
        branch = oracle.branch_short(*state_to_physical(state), ctrl, 4, 2, seed=seed, material=mat)
    else:
        branch = ex._fork_pairs(oracle, state, specs, False, seed, 2, model.cfg.substeps)
    keep = slice(None)
    if not branch.valid.all():
        keep = branch.valid.view(-1, 2).all(1).nonzero().flatten()
        print(json.dumps(dict(restart_seed=seed, rejected_replicas=branch.errors,
                              valid_parents=len(keep))), flush=True)
        if not len(keep):
            return None
        state, p = state.select(keep), p[keep]
    a, b = ex._replicas(branch.path, keep)
    return _window(model, state, p, a, seed+1, b, *ex._replicas(branch.probe_path, keep))


def _specs(data):
    mats, controls, _ = ex.conditions(data)
    return list(zip(mats, controls, strict=True))


@torch.no_grad()
def _prefix(model, data, ids, device, specs):
    xyz = ex.frames(data, ids, slice(HISTORY), device)
    p = torch.cat([ctrl.features(1, device) for _, ctrl in specs])
    origin = model.initialize(*xyz, protocol=p)
    return xyz, p, origin, model.encode_law(*xyz, p)


def _causal_windows(model, xyz, p, live, seed):
    # The last five observed transitions. Never initialize on their endpoints.
    if any(x.size(1) != HISTORY for x in xyz):
        raise ValueError("Prefix optimization can only see frames 0 through 16")
    start = model.initialize(*(x[:, 11:12] for x in xyz), protocol=p)
    target = physical_path(*(x[:, 11:] for x in xyz))
    return _window(model, start, p, target, seed), live


def _archive(model, tensors, controls, horizon, count, seed):
    """Draw windows only from the selected numeric trajectories."""
    rng = torch.Generator().manual_seed(seed)
    rows = torch.randperm(len(controls), generator=rng).repeat(math.ceil(count/len(controls)))[:count]
    starts = torch.randint(tensors[0].size(1)-HISTORY-horizon+1, (count, 1), generator=rng)
    times = starts+torch.arange(HISTORY+horizon)
    p = controls[rows]
    xyz = [x[rows[:, None], times].to(p.device) for x in tensors]
    state = model.initialize(*(x[:, :HISTORY] for x in xyz), protocol=p)
    target = physical_path(*(x[:, HISTORY-1:] for x in xyz))
    return _window(model, state, p, target, seed+1)


def _project(z, limit):
    return z*(limit/z.norm(dim=-1, keepdim=True).clamp_min(limit))


def optimize_code(objective, encoder, *, steps=35, lr=.05, z_max=2., adapters=()):
    """Projected Adam. Compare starts and the final iterate on the same CRN windows."""
    encoder = encoder.detach().reshape(1, -1)
    params = list(adapters)
    with torch.no_grad():
        zero = torch.zeros_like(encoder)
        f0, fe = objective(zero, 0), objective(encoder, 0)
        start = _project(encoder, z_max)
        fs = objective(start, 0) if encoder.norm() > z_max else fe
        if not fs.isfinite() or f0 < fs:
            start, fs = zero, f0
        if not fs.isfinite():
            raise FloatingPointError("No finite hypothesis initialization")
        initial = [x.detach().clone() for x in params]
    z = torch.nn.Parameter(start.clone())
    opt = torch.optim.Adam([z, *params], lr=lr)
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = lr*.5*(1+math.cos(math.pi*i/steps))
        loss = objective(z, i)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([z, *params], 1.)
        if not (loss.isfinite() & norm.isfinite()):
            break
        opt.step()
        with torch.no_grad():
            z.copy_(_project(z, z_max))
    with torch.no_grad():
        final = objective(z, 0)
        if not final.isfinite() or final > fs:
            z.copy_(start)
            for x, old in zip(params, initial):
                x.copy_(old)
            final = fs
    return z.detach()[0], dict(loss_zero=float(f0) if f0.isfinite() else None,
                               loss_encoder=float(fe) if fe.isfinite() else None, loss_otp=float(final))


def _objective(model, scales, archive, live):
    def loss(z, i):
        f = archive(i).loss(model, z, scales)
        return f if live is None else f+live.loss(model, z, scales)
    return loss


def _train_case(model, data, ids, scales, device, oracle, args, seed):
    all_specs = _specs(data)
    specs = [all_specs[i] for i in ids]
    _, p, state, enc = _prefix(model, data, ids, device, specs)
    live = _fork(model, state, p, oracle, specs, seed)
    tensors = tuple(data[key][ids] for key in ("q", "v", "box"))
    h = min(model.cfg.max_h, tensors[0].size(1)-HISTORY)
    count = args.windows_per_step
    fixed = _archive(model, tensors, p, h, max(count, len(ids)), seed+100)
    def sample(i):
        return fixed if i == 0 else _archive(model, tensors, p, h, count, seed+100+2*i)
    return enc.mean(0), _objective(model, scales, sample, live)


def _fit(model, case, args, adapters=()):
    encoder, objective = case
    return optimize_code(objective, encoder, steps=args.opt_steps, lr=args.lr,
                         z_max=model.cfg.z_max, adapters=adapters)


# Candidate evaluation is batched over codes. Keep the per-case reductions of
# phase_loss until after assignment, including all steps of the energy score.
@torch.no_grad()
def _score(model, window, codes, scales):
    w = window
    b = len(codes)
    if len(w.state.q) != 1:
        raise ValueError("Candidate scoring requires one common conditioning state")
    s = w.state.select(torch.zeros(b, dtype=torch.long, device=codes.device))
    horizon = w.noise.size(1)
    steps = 1 if w.paired is not None else min(2, horizon)
    p = w.protocol.expand(b, -1)
    initial = s.select(torch.arange(b, device=codes.device).repeat(2))
    eps = w.noise.expand(-1, -1, b, -1, -1).transpose(0, 1).flatten(1, 2)
    draws = model.rollout(initial, horizon, p.repeat(2, 1), codes.repeat(2, 1), noise=eps)
    both = state_path([initial, *draws])
    a, d = both.select(slice(b)), both.select(slice(b, None))
    zero = torch.zeros_like(eps[:steps, :b])
    det = state_path([s, *model.rollout(s, steps, p, codes, noise=zero)])

    def smooth(x, y):
        return F.smooth_l1_loss(x, y.expand_as(x), reduction="none").flatten(1).mean(1)

    def truth(f, first, second):
        return f(first) if second is None else .5*(f(first)+f(second))

    def drift(x):
        return _coherent(x, scales, steps)

    loss = smooth(drift(det), truth(drift, w.target, w.paired))
    micro, macro = model.predict_noise_spread(s, p, codes)
    spread = micro/torch.stack(scales[:2])
    macro = macro/torch.stack((model.s_dk, scales[2]))
    if w.paired is None:
        loss += .25*((spread-model.aleatoric_spread).abs().mean(1)
                     +(macro-model.macro_spread_target).abs().mean(1))
    else:
        obs = _spread(drift(w.target), drift(w.paired))
        obs_m = _macro_spread(w.target, w.paired, w.state.v_ref, scales, model.s_dk)
        loss += (spread-obs).abs().mean(1)+(macro-obs_m).abs().mean(1)
    if w.probe is not None:
        end = model.step(s, p, zero[0], codes, substeps=2)
        def probe(x):
            return _coherent(x, [v*2/model.cfg.substeps for v in scales[:2]], 1)
        loss += smooth(probe(state_path([s, end])), truth(probe, w.probe, w.probe_pair))

    def distance(x, y):
        return (x-y).flatten(1).norm(dim=1)/math.sqrt(x[0].numel())

    targets = [w.target] if w.paired is None else [w.target, w.paired]
    views = [_collective(x, scales, s.v_ref if j < 2 else w.state.v_ref, model.cfg, model.s_dk)
             for j, x in enumerate([a, d, *targets])]
    terms = []
    for x, y, *ys in zip(*views, strict=True):
        terms.append(.5*(sum(distance(x, t)+distance(y, t) for t in ys)/len(ys)-distance(x, y)))
    return loss+sum(terms)/len(terms), a, d


def _prefix_select(model, windows, books, scales, batch):
    # Evaluate each distinct vector only once across the whole quantization grid.
    unique, inverse = torch.unique(torch.cat(books), dim=0, return_inverse=True)
    values = torch.cat([sum(_score(model, w, z, scales)[0] for w in windows if w is not None)
                        for z in unique.split(batch)])
    if not values.isfinite().all():
        raise FloatingPointError("Nonfinite prefix score")
    ids = inverse.split([len(book) for book in books])
    return unique[torch.stack([part[values[part].argmin()] for part in ids])]


def _heldout(model, data, i, device, oracle, seed):
    """Read the forecast only after causal selection. Reserve fresh MD seeds."""
    specs = [_specs(data)[i]]
    _, p, s, _ = _prefix(model, data, [i], device, specs)
    h = min(model.cfg.max_h, data["q"].size(1)-HISTORY)
    y = physical_path(*ex.frames(data, [i], slice(HISTORY-1, HISTORY+h), device))
    archive = _window(model, s, p, y, seed)
    if "panel" in data and len(data["panel"][0]) == 2*len(data["q"]):
        stored = Trajectory(*(x[2*i:2*i+2].to(device) for x in data["panel"]))
        a, b = ex._replicas(stored, slice(None))
        panel = _window(model, s, p, a, seed+10, b)
    else:
        panel = _fork(model, s, p, oracle, specs, seed+10)
    interventions = []
    if oracle is not None:
        mat, ctrl = specs[0]
        for j, alt in enumerate(ex.interventions(ctrl)):
            interventions.append(_fork(model, s, alt.features(1, device), oracle, [(mat, alt)],
                                       seed+20+10*j, intervention=True))
    return archive, panel, interventions


@torch.no_grad()
def _evaluate(model, cases, codes, scales, batch):
    archive, panel, interventions = cases
    unique, inverse = torch.unique(codes, dim=0, return_inverse=True)
    result = []
    for z in unique.split(batch):
        loss, a, b = _score(model, archive, z, scales)
        # Match audit_metrics: one-step displacement, final velocity and
        # replica deviations about the pair mean (half the pair difference).
        def first(x):
            return x.increments()[0][:, 0], x.v[:, 1]
        targets = [archive.target] if panel is None else [panel.target, panel.paired]
        cols = [loss]
        errors = []
        for x, y, *md in zip(*(first(t) for t in (a, b, *targets)), strict=True):
            def rms(t):
                return t.square().mean((1, 2)).sqrt()
            reference = sum(rms(t).square() for t in md).div(len(md)).sqrt().clamp_min(1e-8)
            cols.append(100*rms((x+y)/2-sum(md)/len(md))/reference)
            if panel is not None:
                observed = rms(md[0]-md[1])
                errors.append(50*(rms(x-y)-observed).abs()/reference)
        cols.append(sum(errors)/len(errors) if errors else None)
        cols.extend(_score(model, w, z, scales)[0] if w is not None else None for w in interventions)
        if not torch.stack([x for x in cols if x is not None]).isfinite().all():
            raise FloatingPointError("Nonfinite held-out score")
        # A missing restart is never a zero error. Keep columns aligned across ranks.
        result.append(torch.stack([x if x is not None else torch.full_like(loss, torch.nan) for x in cols], 1))
    return torch.cat(result)[inverse].cpu()


def _summarize(scores, groups, shuffled=None):
    """Rows are parents, columns archive, dx, velocity, optional spread and interventions."""
    loss = scores[:, 0]
    means = [loss[[i for i, g in enumerate(groups) if g == group]].mean() for group in sorted(set(groups))]

    def average(x):
        return float(x.nanmean()) if x.isfinite().any() else None

    def total(x):
        return torch.cat((x[:, :1], x[:, 4:]), 1).nanmean()

    interventions = scores[:, 4:]
    return dict(heldout_archive_loss=float(loss.mean()), heldout_worst_group_loss=float(max(means)),
                heldout_disp_rmse_pct=float(scores[:, 1].mean()), heldout_vel_rmse_pct=float(scores[:, 2].mean()),
                heldout_spread_err_pct=average(scores[:, 3]), valid_panels=int(scores[:, 3].isfinite().sum()),
                heldout_intervention_loss=average(interventions), valid_interventions=int(interventions.isfinite().sum()),
                intervention_losses=dict(zip(("NVT", "0.8T", "1.2T"), map(average, interventions.T))),
                err_true=float(total(scores)), err_shuffled=float(total(shuffled)) if shuffled is not None else None)


def _shuffle(mats, seed):
    rng = np.random.default_rng(seed)
    groups = [rng.permutation([i for i, x in enumerate(mats) if x == m]) for m in sorted(set(mats))]
    if len(groups) < 2:
        return None
    ids = np.concatenate(groups)
    offset = max(map(len, groups))
    # A perfect cross-group permutation exists for the balanced discovery bank.
    other = np.roll(ids, offset)
    swaps = np.empty_like(ids)
    for i, j in zip(ids, other):
        swaps[i] = j if mats[i] != mats[j] else rng.choice([k for k in ids if mats[k] != mats[i]])
    return swaps.tolist()



# Ward linkage and code accounting. The tiny linkage tree runs in float64 on CPU.
def _ward_levels(codes, levels):
    x = codes.detach().cpu().double().numpy().copy()
    n = len(x)
    if x.ndim != 2 or not n or not np.isfinite(x).all() or not all(1 <= k <= n for k in levels):
        raise ValueError("Ward linkage needs finite codes and 1 <= K <= M")
    labels, size = np.arange(n), np.ones(n)
    out = {}
    for k in range(n, 0, -1):
        if k in levels:
            out[k] = torch.tensor(labels, device=codes.device, dtype=torch.long)
        if k == 1:
            break
        # The first upper-triangle minimum breaks ties by original row order.
        i, j = np.triu_indices(k, 1)
        cost = size[i]*size[j]/(size[i]+size[j])*np.square(x[i]-x[j]).sum(1)
        best = cost.argmin()
        a, b = i[best], j[best]
        x[a] += (x[b]-x[a])*(size[b]/(size[a]+size[b]))
        size[a] += size[b]
        x, size = np.delete(x, b, 0), np.delete(size, b)
        labels[labels == b] = a
        labels[labels > b] -= 1
    return out


def ward_labels(codes, k):
    return _ward_levels(codes, [k])[k]


def _quantize(centers, origin, step, radius):
    """Round on the original lattice. Pull only out-of-ball points inward."""
    def snap(x):
        return ((x+origin)/step).round()*step-origin

    bound = radius-.5*math.sqrt(centers.size(1))*step
    if not math.isfinite(step) or step <= 0 or bound < 0:
        raise ValueError("Code step must be positive with half-cell diagonal <= z_max")
    q = snap(centers)
    # Leave room for the largest possible rounding error in the fallback.
    inside = centers*(bound/centers.norm(dim=1, keepdim=True).clamp_min(1e-12))
    return torch.where(q.norm(dim=1, keepdim=True) <= radius, q, snap(inside))


def _effective_dimension(assigned):
    centered = assigned.double().cpu().numpy()
    centered = centered-centered.mean(0)
    gram = centered.T @ centered
    power = np.square(gram).sum()
    return float(np.trace(gram)**2/power) if power else 0.


def _code_stats(assigned, ids, materials):
    """Post-hoc diagnostics only. Material IDs never enter linkage or assignment."""
    z = assigned.double().cpu().numpy()
    labels = np.unique(materials, return_inverse=True)[1]
    groups = int(labels.max())+1
    means = np.stack([z[labels == i].mean(0) for i in range(groups)])
    counts = np.zeros((len(z), groups), dtype=int)
    np.add.at(counts, (ids.cpu().numpy(), labels), 1)
    return dict(within_mat_var=float(np.square(z-means[labels]).sum()/len(z)),
                between_mat_var=float(np.square(means[labels]-z.mean(0)).sum()/len(z)),
                blind_cluster_purity=float(counts.max(1).sum()/len(z)))


def dictionary_sweep(model, otp, encoder, targets=None, steps=None):
    """Yield metrics, unique codebook and training assignments.

    C compares law count to M independent laws, hypothesis rate to float32
    vectors, total bits to M copies of the shared network, and rank to D.
    """
    from copy import copy

    otp, encoder = otp.detach(), encoder.detach()
    m, d = otp.shape
    if encoder.shape != otp.shape or not m:
        raise ValueError("Expected aligned per-trajectory codes")
    if targets is None:
        grid = (48, 24, 16, 12, 8, 6, 5, 4, 3, 2, 1) if m > 32 else (32, 16, 8, 4, 3, 2, 1)
        targets = (m, *grid)
    levels = sorted({k for k in targets if k <= m}, reverse=True)
    steps = (.01, .025, .05, .10, .20, .50) if steps is None else steps
    tree = _ward_levels(otp, levels)
    meter = copy(model)  # Share weights but never mutate the simulator's config.

    def describe(name, k, step, z):
        book, ids = torch.unique(z, dim=0, return_inverse=True)
        meter.cfg = replace(model.cfg, code_step=step or model.cfg.code_step)
        bits = total_mdl_bits(meter, book, num_simulations=m)
        # Continuous baselines store exact float32 vectors. Both baselines and
        # quantized dictionaries include the absorbed origin and row assignments.
        weights = bits["theta_0_bits"]+bits["E_env_bits"]+bits["E_law_bits"]
        payload = bits["code_bits"] if step else 32*book.numel()
        hyp = payload+bits["origin_bits"]+m*math.log2(len(book))
        total = weights+hyp
        ratio = m*weights/total
        stats = dict(d_eff=_effective_dimension(z))
        stats.update(name=name, K_target=k, K_eff=len(book), code_step=step,
                     hyp_bits_per_sim=hyp/m, total_mdl_bits=total, otp_network_compression_x=ratio,
                     C_laws=(m-len(book))/max(1, m-1), C_hyp=max(0., 1-hyp/(32*d*m)),
                     C_mdl=max(0., 1-1/ratio), C_dim=max(0., 1-stats["d_eff"]/d))
        stats["C_mean"] = sum(stats[key] for key in ("C_laws", "C_hyp", "C_mdl", "C_dim"))/4
        return stats, book, ids

    yield describe("encoder", m, None, encoder)
    yield describe("single_mean", 1, None, otp.mean(0, keepdim=True).expand_as(otp))
    for k in levels:
        ids = tree[k]
        centers = torch.stack([otp[ids == i].mean(0) for i in range(k)])
        for step in steps:
            q = _quantize(centers, model.code_origin, step, model.cfg.z_max)
            yield describe("ward", k, step, q[ids])


def score_rows(rows):
    """Maximize mean G and mean C. Also flag the frontier in absolute MDL bits.

    Archive, worst-group and mean fractional micro errors map to 1/(1+error).
    Average only available components, omitting offline spread and unavailable
    cross-material comparisons. Preserve the signed causal gain before clipping.
    """
    for row in rows:
        micro = [row[k] for k in ("heldout_disp_rmse_pct", "heldout_vel_rmse_pct",
                                  "heldout_spread_err_pct") if row[k] is not None]
        shuffled = row["err_shuffled"]
        gain = 1-row["err_true"]/shuffled if shuffled else None
        row.update(G_archive=1/(1+max(0., row["heldout_archive_loss"])),
                   G_micro=1/(1+sum(micro)/(100*len(micro))),
                   G_worst=1/(1+max(0., row["heldout_worst_group_loss"])),
                   G_causal_raw=gain, G_causal=None if gain is None else min(1., max(0., gain)))
        scores = [row[k] for k in ("G_archive", "G_micro", "G_worst", "G_causal") if row[k] is not None]
        row["G_mean"] = sum(scores)/len(scores)

    def frontier(key, sign=1):
        values = np.array([(row["G_mean"], sign*row[key]) for row in rows])
        return [not ((values >= v).all(1) & (values > v).any(1)).any() for v in values]

    primary = frontier("C_mean")
    for row, keep, mdl in zip(rows, primary, frontier("total_mdl_bits", -1)):
        row.update(pareto=keep, pareto_mdl=mdl)
    return [i for i, keep in enumerate(primary) if keep]


def _regimes(train):
    groups = defaultdict(list)
    for i, (mat, t) in enumerate(zip(train["material"], train["temp_K"], strict=True)):
        groups[(mat, float(t))].append(i)
    return groups


def _sharp_codes(model, train, scales, device, oracle, args, rank, world):
    regimes = _regimes(train)
    n = len(train["q"])
    tasks = [[i] for i in range(n)]+list(regimes.values())
    local = []
    for i in range(rank, len(tasks), world):
        case = _train_case(model, train, tasks[i], scales, device, oracle, args, args.seed+100003*i)
        code, report = _fit(model, case, args)
        local.append((i, code.cpu(), case[0].cpu(), report))
    results = sorted(_gather(local))
    codes = torch.stack([x[1] for x in results]).to(device)
    enc = torch.stack([x[2] for x in results[:n]]).to(device)
    sharp = codes[n:]
    # Column j is one fixed set of archive windows and forks across every source code.
    local = []
    with torch.no_grad():
        for j in range(rank, len(sharp), world):
            _, objective = _train_case(model, train, tasks[n+j], scales, device, oracle, args,
                                       args.seed+100003*(n+j))
            column = torch.stack([objective(z, 0) for z in sharp])
            local.append((j, column.cpu()))
    matrix = torch.stack([x[1] for x in sorted(_gather(local))], 1)
    reports = [dict(index=i, rows=tasks[i], **report) for i, _, _, report in results]
    info = dict(simulations=reports[:n], regimes=reports[n:], regime_keys=list(regimes),
                transfer_loss=matrix.tolist())
    return codes[:n], enc, sharp, info


def _assign(model, prefixes, specs, scales, device, oracle, args, rank, world, sweep):
    local = []
    books = [book for _, book, _ in sweep[2:]]
    for i in range(rank, len(specs), world):
        seed = args.seed+20000000+i*100003
        xyz, p, state, enc = _prefix(model, prefixes, [i], device, [specs[i]])
        live = _fork(model, state, p, oracle, [specs[i]], seed)
        windows = _causal_windows(model, xyz, p, live, seed+100)
        objective = _objective(model, scales, lambda _: windows[0], live)
        probe, report = optimize_code(objective, enc, steps=args.probe_steps, lr=args.lr,
                                      z_max=model.cfg.z_max)
        picked = _prefix_select(model, windows, books, scales, args.eval_batch)
        local.append((i, enc[0].cpu(), probe.cpu(), picked.cpu(), report))
    results = sorted(_gather(local))
    enc, probe, selected = [torch.stack([row[j] for row in results]).to(device) for j in (1, 2, 3)]
    choices = [enc, sweep[1][1].expand_as(enc)]
    rows = [dict(stats, assignment=stats["name"], book_id=j) for j, (stats, _, _) in enumerate(sweep[:2])]
    for j, (stats, book, _) in enumerate(sweep[2:], 2):
        closest = (enc[:, None]-book).square().sum(-1).argmin(1)
        for method, codes in (("nearest_enc", book[closest]), ("prefix_select", selected[:, j-2])):
            choices.append(codes)
            rows.append(dict(stats, assignment=method, book_id=j))
    return rows, torch.stack(choices, 1), enc, probe, [x[4] for x in results]


def _generalization(model, data, scales, device, oracle, args, rank, world, rows, choices):
    groups = list(zip(data["material"], data["temp_K"], strict=True))
    swaps = _shuffle(data["material"], args.seed)
    local = []
    for i in range(rank, len(groups), world):
        cases = _heldout(model, data, i, device, oracle, args.seed+50000000+100003*i)
        codes = choices[i] if swaps is None else torch.cat((choices[i], choices[swaps[i]]))
        local.append((i, _evaluate(model, cases, codes, scales, args.eval_batch)))
    scores = torch.stack([x[1] for x in sorted(_gather(local))])
    for j, row in enumerate(rows):
        other = None if swaps is None else scores[:, j+len(rows)]
        row.update(_summarize(scores[:, j], groups, other))
        _, ids = torch.unique(choices[:, j], dim=0, return_inverse=True)
        diagnostics = _code_stats(choices[:, j], ids, data["material"])
        row.update({"heldout_"+k: v for k, v in diagnostics.items()})
    return score_rows(rows)


def _tables(rows, choices, sweep, step):
    # Precommit to the nearest training lattice and causal rule, never optimize
    # table selection against held-out outcomes.
    candidates = [i for i, r in enumerate(rows) if r["assignment"] == "prefix_select" and r["name"] == "ward"]
    sizes = {rows[i]["K_eff"] for i in candidates}
    tables = {}
    for key, size in (("k1", 1), ("k3", 3), ("kmax", max(sizes))):
        valid = [i for i in candidates if rows[i]["K_eff"] == size]
        if not valid and size <= max(sizes):
            nearest_k = min(sizes, key=lambda s: abs(s-size))
            valid = [i for i in candidates if rows[i]["K_eff"] == nearest_k]
        if not valid:
            continue
        i = min(valid, key=lambda j: (abs(rows[j]["code_step"]-step), rows[j]["K_target"]))
        _, book, ids = sweep[rows[i]["book_id"]]
        tables[key] = dict(stats=rows[i], codebook=book.cpu(), train_indices=ids.cpu(),
                           eval_codes=choices[:, i].contiguous().cpu())
    return tables


def optimize_hypotheses(args, device, rank, world, oracle=None):
    model = _frozen(args.ckpt, device)
    source = _load(args.train_bank)
    train = source["train"]
    evaluation = _load(args.eval_bank) if args.eval_bank else source
    if "test" not in evaluation:
        raise ValueError("Provide --eval-bank with a held-out test split")
    held = evaluation["test"]
    if args.k_targets and (min(args.k_targets) < 1 or min(args.k_targets) > len(train["q"])):
        raise ValueError("Expected positive K targets with at least one fitting the training split")
    if args.code_steps and not all(0 < x <= 2*model.cfg.z_max/math.sqrt(model.cfg.z_law_dim)
                                   for x in args.code_steps):
        raise ValueError("Invalid code steps for the law-code radius")
    h = min(model.cfg.max_h, ex.verify_split(train))
    he = min(model.cfg.max_h, ex.verify_split(held))
    scales = _scales(args.ckpt, train, device)
    otp, enc, sharp, info = _sharp_codes(model, train, scales, device, oracle, args, rank, world)
    sweep = list(dictionary_sweep(model, otp, enc, args.k_targets, args.code_steps))
    if rank == 0:
        print(f"Fitted {len(otp)} simulations and {len(sharp)} regimes, testing {len(sweep)} dictionaries", flush=True)
    prefixes = {k: held[k][:, :HISTORY] for k in ("q", "v", "box")}
    rows, choices, eval_enc, probe, reports = _assign(
        model, prefixes, _specs(held), scales, device, oracle, args, rank, world, sweep)
    for row in rows:
        _, book, ids = sweep[row["book_id"]]
        row.update(_code_stats(book[ids], ids, train["material"]))
    frontier = _generalization(model, held, scales, device, oracle, args, rank, world, rows, choices)
    if rank == 0:
        tables = _tables(rows, choices, sweep, model.cfg.code_step)
        meta = dict(ckpt=str(args.ckpt), seed=args.seed, live=oracle is not None, opt_steps=args.opt_steps,
                    probe_steps=args.probe_steps, windows_per_step=args.windows_per_step, lr=args.lr,
                    train_frames=h, train_ps=h*STEP_PS, prefix_fit_frames=5, prefix_fit_ps=5*STEP_PS,
                    probe_ps=2*STEP_PS/model.cfg.substeps if oracle else None,
                    intervention_frames=4 if oracle else 0, intervention_ps=4*STEP_PS if oracle else 0.,
                    **model.cfg.timing(he))
        atomic(args.out/"hypotheses_opt.pt", dict(meta=meta, z_otp=otp.cpu(), z_enc=enc.cpu(),
               z_regime=sharp.cpu(), z_enc_eval=eval_enc.cpu(), z_probe_eval=probe.cpu(), tables=tables,
               transfer_loss=torch.tensor(info["transfer_loss"]), regime_keys=info["regime_keys"],
               simulations=info["simulations"], prefix_reports=reports, eval_temps=list(map(float, held["temp_K"]))))
        _json(args.out/"hypotheses_pareto.json",
              dict(meta=meta, **info, prefix_reports=reports, rows=rows, pareto_indices=frontier,
                   pareto=[rows[i] for i in frontier], tables={k: v["stats"] for k, v in tables.items()},
                   definitions=dict(transfer="rows are source regimes, columns are fixed target windows",
                                    micro="Replica mean RMSE and absolute spread error relative to MD outcome RMS",
                                    causal="1 - err_true / err_shuffled, clipped for G_mean",
                                    generalization="mean of available 1/(1+error) scores and clipped causal gain",
                                    compressibility="mean savings in law count, code rate, model bits and dimension")))
        print(f"Scored {len(rows)} assignments, {len(frontier)} on the Pareto frontier", flush=True)


def _anomaly(id_scores, fe_scores):
    # Pairwise comparisons give the exact empirical AUROC including half credit for ties.
    diff = fe_scores[:, None]-id_scores
    p95 = float(torch.quantile(id_scores, .95))
    return dict(id_mean=float(id_scores.mean()), id_max=float(id_scores.max()), id_p95=p95,
                fe_mean=float(fe_scores.mean()), fe_min=float(fe_scores.min()),
                fe_to_id_p95_ratio=float(fe_scores.mean())/p95 if p95 else None,
                auroc=float((diff.gt(0).double()+.5*diff.eq(0)).mean()))


def eval_novel_fe(args, device, oracle=None):
    bank = _load(args.bank)
    train, test, fe_train, fe_test = [bank[k] for k in ("train", "test", "fe_train", "fe_test")]
    for data, labels in zip((train, test, fe_train, fe_test), ({"Al", "Ni"},)*2+({"Fe"},)*2):
        ex.verify_split(data)
        if set(data["material"]) != labels:
            raise ValueError("Novel-Fe evaluation requires a strict Al/Ni versus Fe split")
    model = _frozen(args.ckpt, device)
    saved = _load(args.ckpt)
    if "materials" in saved and set(saved["materials"]) != {"Al", "Ni"}:
        raise ValueError("Expected a checkpoint trained only on Al/Ni")
    scales = _scales(args.ckpt, train, device)
    codes = ex.prefix_codes(train, model, device)
    means = [codes[[i for i, m in enumerate(train["material"]) if m == label]].mean(0)
             for label in ("Al", "Ni")]
    def detect(data):
        enc = ex.prefix_codes(data, model, device)
        losses = []
        for i, z in enumerate(enc):
            window, _, _ = _heldout(model, data, i, device, None, args.seed+100003*i)
            losses.append(_score(model, window, torch.stack([*means, z]), scales)[0].cpu())
        values = torch.stack(losses)
        return torch.cat((values, values[:, :2].amin(1, keepdim=True)), 1).T
    detection = {name: _anomaly(a, b) for name, a, b in
                 zip(("z_Al", "z_Ni", "encode_law", "best_known"), detect(test), detect(fe_test))}
    one = [i for i, t in enumerate(fe_train["temp_K"]) if float(t) == 1060.]
    if not one:
        raise ValueError("Fe training bank has no 1060 K trajectory")
    arms = {}
    # Identical untouched MD realizations for each discovery arm.
    held = [_heldout(model, fe_test, i, device, oracle, args.seed+50000000+100003*i)
            for i in range(len(fe_test["q"]))]
    for name in ("zero_shot_encoder", "z_opt_1temp", "z_opt_all_fe", "lowrank_adapter_fe"):
        current, params = model, []
        fit = {}
        if name == "zero_shot_encoder":
            z = ex.prefix_codes(fe_test, model, device)
        else:
            ids = one if name == "z_opt_1temp" else list(range(len(fe_train["q"])))
            if name == "lowrank_adapter_fe":
                current = _frozen(args.ckpt, device)
                for layer in current.modules():
                    if isinstance(layer, ModulatedLinear) and layer.code_dim:
                        params.extend(x.requires_grad_(True) for x in (layer.a, layer.b, layer.m))
            case = _train_case(current, fe_train, ids, scales, device, oracle, args, args.seed+10000000)
            code, fit = _fit(current, case, args, params)
            current.requires_grad_(False)
            fit.update(z_Fe=code.tolist(), adapter_parameters=sum(x.numel() for x in params))
            z = code.expand(len(fe_test["q"]), -1)
        scores = torch.cat([_evaluate(current, cases, z[i:i+1], scales, args.eval_batch)
                            for i, cases in enumerate(held)])
        temps = list(map(float, fe_test["temp_K"]))
        per_temp = {str(t): _summarize(scores[[j for j, x in enumerate(temps) if x == t]], [t]*temps.count(t))
                    for t in sorted(set(temps))}
        arms[name] = dict(**fit, **_summarize(scores, temps), per_temperature=per_temp)
    h = min(model.cfg.max_h, ex.verify_split(fe_test))
    _json(args.out/"novel_fe_discovery.json", dict(ood=detection, arms=arms, ckpt=str(args.ckpt),
          live=oracle is not None, seed=args.seed, opt_steps=args.opt_steps, lr=args.lr,
          intervention_frames=4 if oracle else 0, intervention_ps=4*STEP_PS if oracle else 0.,
          **model.cfg.timing(h)))



STAGE1_SPARSE_TEMPS = (40, 160, 280, 400, 476, 545, 760, 1100)
STAGE1_TEST24_TEMPS = (40, 100, 160, 220, 250, 280, 310, 340, 370, 400, 420, 440,
                       460, 476, 510, 530, 545, 565, 580, 610, 640, 760, 933, 1100)


def _subset(data, indices):
    """Select bank rows without splitting a shared trajectory clock."""
    ex.verify_split(data)
    if not indices:
        raise ValueError("Empty trajectory selection")
    result = {}
    for key, x in data.items():
        if isinstance(x, torch.Tensor) and x.ndim and not (key == "time_ps" and x.ndim == 1):
            result[key] = x[indices]
        elif isinstance(x, (tuple, list)):
            result[key] = [x[i] for i in indices]
        else:
            result[key] = x
    return result


def prepare_fe(args):
    source = ex.load_bank(args.discovery_bank, "discovery")
    out = {k: source[k] for k in ("atoms", "version", "timing")}
    out["materials"] = ["Al", "Ni"]
    for key in ("train", "test"):
        data = source[key]
        if set(data["material"]) != {"Al", "Ni", "Fe"}:
            raise ValueError("Expected Al, Ni and Fe in both discovery splits")
        for prefix, fe in (("", False), ("fe_", True)):
            ids = [i for i, m in enumerate(data["material"]) if (m == "Fe") == fe]
            out[prefix+key] = _subset(data, ids)
    atomic(args.out, out)


@torch.no_grad()
def _label_al_trajectories(x, v, box):
    """Sealed MD test-bank labeling and free-run diagnostics with four context frames."""
    from tools.liquid import gpu_labels

    counts = gpu_labels.label_trajectories(x, box, "Al", 13, batch_frames=64)[:, 4:, [0, 4]].cpu()
    n = x.size(2)
    factor = ex.eam.potential("Al").mass*n/((n-1)*ex.eam.KB_EV*ex.eam.ACCEL_CONV)
    frac = x[:, 3:]/box[:, 3:, None]
    displacement = (image(frac.diff(dim=1))*box[:, 4:, None]).sum(1)
    return dict(counts=counts, box_ratio_96ps=(box[:, -1, 0]/box[:, 3, 0]).cpu(),
                T_end_K=(v[:, -1].square().mean((1, 2))*factor).cpu(),
                msd_96ps_A2=displacement.square().sum(-1).mean(1).cpu())


def _al_test_group(args, oracle, idx):
    temp = STAGE1_TEST24_TEMPS[idx]
    seed = args.seed+2000000+idx*100003
    data = ex.build_split(2048, args.parents_per_temp, seed, args.gpu, "Al", temp, args.horizon)
    device = torch.device("cuda", args.gpu)
    origin = ex.frames(data, slice(None), HISTORY-1, device)
    md = oracle.branch_short(*origin, protocol_for("Al", temp), 1, 2, seed=seed+50003, probe_substeps=2)
    if not md.valid.all():
        raise RuntimeError(f"Invalid test panel at {temp} K: {md.errors}")
    t = data["time_ps"][HISTORY-1]
    data.update(panel=tuple(x.cpu() for x in md.path), probe_panel=tuple(x.cpu() for x in md.probe_path),
                panel_time_ps=t+md.time_ps, probe_time_ps=t+md.probe_time_ps)
    data.update(_label_al_trajectories(*ex.frames(data, slice(None), slice(HISTORY-4, None), device)))
    return data


def _merge_test24(args):
    paths = [args.out_dir/f"shard_{i}.pt" for i in range(args.num_shards)]
    groups = []
    for i, path in enumerate(paths):
        part = _load(path)
        if [g["temp_K"][0] for g in part] != list(STAGE1_TEST24_TEMPS[i::args.num_shards]):
            raise ValueError(f"Wrong temperatures in {path}")
        groups.extend(part)
    groups.sort(key=lambda g: g["temp_K"][0])
    for i, g in enumerate(groups):
        if (ex.verify_split(g) != args.horizon or len(g["q"]) != args.parents_per_temp
                or g["seed"] != args.seed+2000000+i*100003):
            raise ValueError("Stale test shard, rebuild before merging")
        ex.check_clock(torch.cat((g["time_ps"][:HISTORY-1], g["panel_time_ps"])), HISTORY+1)
        if not math.isclose(float(g["probe_time_ps"].diff()), .02):
            raise ValueError("Probe clock mismatch")
    test = {k: torch.cat([g[k] for g in groups])
            for k in ("q", "v", "box", "counts", "box_ratio_96ps", "T_end_K", "msd_96ps_A2")}
    for k in ("material", "temp_K", "protocols"):
        test[k] = [v for g in groups for v in g[k]]
    for k in ("time_ps", "panel_time_ps", "probe_time_ps"):
        test[k] = torch.stack([g[k] for g in groups]).repeat_interleave(args.parents_per_temp, 0)
    for k in ("panel", "probe_panel"):
        test[k] = tuple(torch.cat(col) for col in zip(*(g[k] for g in groups), strict=True))
    test["seeds"] = [g["seed"] for g in groups for _ in g["temp_K"]]
    atomic(args.out_dir/"al_test24_n2048.pt",
           dict(test=test, atoms=2048, materials=["Al"], version=PhaseOperator.version,
                timing=PhaseConfig().timing(args.horizon), probe_substeps=2, probe_ps=.02))
    for path in paths:
        path.unlink()


def prepare_stage1(args):
    if args.mode == "slices":
        if not args.multitemp_bank:
            raise ValueError("--multitemp-bank required for slices")
        source = ex.load_bank(args.multitemp_bank, "multitemp")
        data = source["train"]
        ids = [i for i, t in enumerate(data["temp_K"]) if t in STAGE1_SPARSE_TEMPS]
        if (source["atoms"] != 2048 or set(data["material"]) != {"Al"} or len(data["q"]) != 32
                or sorted(data["temp_K"]) != sorted(2*ex.TEMPS["Al"])):
            raise ValueError("Expected the two-parent, 16-temperature Al bank with 2048 atoms")
        atomic(args.out_dir/"al_sparse8t_n2048.pt", dict(source, train=_subset(data, ids)))
    elif args.mode in ("otp220", "otp933"):
        temp = int(args.mode[3:])
        seed = args.seed+(100000 if temp == 220 else 200000)
        train = ex.build_split(2048, args.parents, seed, args.gpu, "Al", temp, args.horizon)
        atomic(args.out_dir/f"al_otp_{temp}K_n2048.pt",
               dict(train=train, atoms=2048, materials=["Al"], version=PhaseOperator.version,
                    timing=PhaseConfig().timing(args.horizon)))
    elif args.mode == "test24-merge":
        _merge_test24(args)
    else:
        if args.shard_id is None or not 0 <= args.shard_id < args.num_shards <= len(STAGE1_TEST24_TEMPS):
            raise ValueError("Invalid test shard number")
        oracle = FastEAMOracle(material="Al", gpu=args.gpu)
        try:
            groups = [_al_test_group(args, oracle, i)
                      for i in range(args.shard_id, len(STAGE1_TEST24_TEMPS), args.num_shards)]
            atomic(args.out_dir/f"shard_{args.shard_id}.pt", groups)
        finally:
            oracle.close()


def _al_events(counts, n):
    hits = counts[..., 0] >= round(.1*n)
    seen = hits.any(1)
    first = torch.where(seen, hits.int().argmax(1)+1, hits.size(1))
    return dict(p10_96ps=float(seen.float().mean()), rmst96_ps=float(first.float().mean()*STEP_PS),
                final_solid_pct=float(counts[:, -1, 0].float().mean()*100/n),
                mono_crystal_ratio=float(counts[..., 1].sum()/counts[..., 0].sum().clamp_min(1)))


@torch.no_grad()
def _al_at_temperature(sim, test, temp, ids, z, draws, seed, device):
    model = sim.model
    protocol = protocol_for("Al", temp)
    prefix = ex.frames(test, ids, slice(HISTORY), device)
    origin = model.initialize(*prefix, protocol=protocol)
    b, n = origin.q.shape[:2]
    h = test["counts"].size(1)
    if z is None and model.cfg.multi_law:
        z = model.encode_law(*prefix, protocol)
    md_ids = (2*torch.as_tensor(ids)[:, None]+torch.arange(2)).flatten()
    replicas = torch.arange(b, device=device).repeat_interleave(8)
    start = origin.select(replicas)
    noise = start.q.new_empty(8*b, n+1, model.noise_width)
    noise.normal_(generator=torch.Generator(device=device).manual_seed(seed))
    metrics = {}
    for key, substeps in (("panel", None), ("probe_panel", 2)):
        md = Trajectory(*(x[md_ids].to(device) for x in test[key]))
        if (image(md.q[:, 0]-origin.q.repeat_interleave(2, 0)).abs().max() > 1e-5
                or not torch.allclose(md.v[:, 0], prefix[1][:, -1].repeat_interleave(2, 0), atol=1e-4)
                or not torch.allclose(md.length[:, 0], origin.length.repeat_interleave(2, 0))):
            raise ValueError(f"{key} and history have different origins")
        end = model.step(start, protocol=protocol, noise=noise, z_law=None if z is None else z[replicas],
                         substeps=substeps)

        def outcomes(path):
            return tuple(x.reshape(b, -1, n, 3) for x in (path.increments()[0][:, 0], path.v[:, -1]))

        row = ex.audit_metrics(outcomes(md), outcomes(state_path([start, end])))
        metrics.update({("probe_" if substeps else "")+k: v for k, v in row.items()})

    out = [x.new_empty(b*draws, 4+h, *x.shape[2:]) for x in prefix]
    for dst, x in zip(out, prefix):
        dst[:, :4] = x[:, -4:].repeat_interleave(draws, 0)
    offset = 4
    for block in sim.stream(*prefix, steps=h, draws=draws, protocol=protocol, z_law=z, seed=seed+1):
        stop = offset+block[0].size(1)
        for dst, x in zip(out, block):
            dst[:, offset:stop] = x
        offset = stop
    wm = _label_al_trajectories(*out)
    truth = test["counts"][ids]
    pred = wm.pop("counts")
    for tag, counts in (("md", truth), ("wm", pred)):
        metrics.update({f"{tag}_{k}": v for k, v in _al_events(counts, n).items()})
    for key, values in wm.items():
        metrics["wm_"+key] = float(values.mean())
        metrics["md_"+key] = float(test[key][ids].mean())
    metrics["atom_mae_pct"] = float((pred[..., 0].float().view(b, draws, h).mean(1)
                                     -truth[..., 0]).abs().mean()*100/n)
    for k in ("p10_96ps", "rmst96_ps", "T_end_K", "box_ratio_96ps", "msd_96ps_A2"):
        metrics["abs_err_"+k] = abs(metrics["wm_"+k]-metrics["md_"+k])
    return metrics


def _al_groups(rows):
    groups = dict(overall=rows, seen=[r for r in rows if r["seen"]],
                  unseen=[r for r in rows if not r["seen"]],
                  cold=[r for r in rows if r["temp_K"] <= 280],
                  nose=[r for r in rows if 310 <= r["temp_K"] <= 610],
                  hot=[r for r in rows if r["temp_K"] >= 640])
    keys = rows[0].keys()-{"arm", "temp_K", "seen"}
    return {name: dict(temperatures=len(group), **{k: float(np.mean([r[k] for r in group]))
                                                  for k in sorted(keys) if group})
            for name, group in groups.items()}


def _al_arm(spec):
    name, sep, payload = spec.partition("=")
    if not name or not sep or not payload:
        raise ValueError("Expected name=checkpoint.pt[:encoder|otp|override.pt[:mode]]")
    ckpt, sep, suffix = payload.partition(".pt:")
    if sep:
        ckpt += ".pt"
    mode = suffix or "encoder"
    if mode in ("encoder", "otp"):
        return name, Path(ckpt), None, mode
    table, sep, mode = suffix.partition(".pt:")
    return name, Path(ckpt), Path(table+".pt" if sep else table), mode or "otp"


def _load_sim(path, device):
    ck = _load(path)
    if ck.get("version") == "v8.3-PiecewiseOTP":
        from .v83_piecewise_otp import load_model as load_piecewise
        model = load_piecewise(path, device)
        if torch.device(device).type == "cuda":
            model.compile_()
        return model, model.piecewise_simulator(), ck
    model = load_model(path, device)
    if torch.device(device).type == "cuda":
        model.compile_()
    return model, PhaseSimulator(model), ck


def eval_stage1(args, device, rank, world):
    test = _load(args.test_bank)["test"]
    h = ex.verify_split(test)
    temps = sorted(set(test["temp_K"]))
    if tuple(temps) != STAGE1_TEST24_TEMPS or set(test["material"]) != {"Al"}:
        raise ValueError("Expected the Al test24 bank")
    clocks = test["time_ps"].reshape(-1, HISTORY+h)
    for key, dt in (("panel_time_ps", STEP_PS), ("probe_time_ps", .02)):
        times = test[key]
        if not (torch.allclose(times[:, :1], clocks[:, HISTORY-1:HISTORY], atol=1e-7, rtol=0.)
                and torch.allclose(times.diff(), times.new_full((len(times), 1), dt), atol=1e-7, rtol=0.)):
            raise ValueError(f"{key} mismatch at the test origin")
    summary, table, missing = {}, [], []
    for spec in args.arms:
        name, path, override, mode = _al_arm(spec)
        if name in summary:
            raise ValueError(f"Duplicate arm {name}")
        absent = [str(x) for x in (path, override) if x is not None and not x.is_file()]
        if absent:
            missing.extend(absent)
            summary[name] = dict(status="missing", files=absent)
            continue
        model, sim, ck = _load_sim(path, device)
        seen = set(ck.get("temperatures_K", [ck.get("protocol", {}).get("temp_start", 476.)]))
        bits = ck.get("mdl", {}).get("total_bits")
        if bits is None:
            bits = total_mdl_bits(model, model.code_origin.new_zeros(1, model.cfg.z_law_dim))["total_bits"]
        codes = None
        if override is not None:
            if not model.cfg.multi_law:
                raise ValueError("Code overrides require a multi-law checkpoint")
            saved = _load(override)
            if "eval_temps" in saved and saved["eval_temps"] != list(test["temp_K"]):
                raise ValueError("Override code rows do not match test temperatures")
            if mode in ("k1", "k3", "kmax"):
                if mode not in saved["tables"]:
                    summary[name] = dict(status="unavailable", reason=f"No {mode} table after quantization")
                    continue
                bits = saved["tables"][mode]["stats"]["total_mdl_bits"]
            codes = _override(saved, mode)
            if codes.shape != (len(test["q"]), model.cfg.z_law_dim):
                raise ValueError("Expected one law code per test trajectory")
        local = []
        for i in range(rank, len(temps), world):
            t = temps[i]
            ids = [j for j, temp in enumerate(test["temp_K"]) if temp == t]
            z = codes[ids].to(device) if codes is not None else None
            if override is None and mode == "otp" and model.cfg.multi_law:
                z = model.code_origin.new_zeros(len(ids), model.cfg.z_law_dim)
            values = _al_at_temperature(sim, test, t, ids, z, args.draws, args.seed+100003*i, device)
            local.append(dict(arm=name, temp_K=t, seen=t in seen, **values))
        rows = sorted(_gather(local), key=lambda row: row["temp_K"])
        table.extend(rows)
        summary[name] = dict(ckpt=str(path), mode=mode, override=str(override) if override else None,
                             total_mdl_bits=bits, **_al_groups(rows))
        del sim, model
    if rank == 0:
        if table:
            _csv(args.out/"stage1_al_ttt24.csv", table)
        # A partial report must not satisfy the overnight completion sentinel.
        output = "stage1_al_summary.json" if table and not missing else "stage1_al_summary.partial.json"
        _json(args.out/output,
              dict(arms=summary, per_temperature=table, draws=args.draws, panel_draws=8,
                   panel_replicas=2, probe_ps=.02, **PhaseConfig().timing(h)))
    if missing:
        raise FileNotFoundError(f"Missing arm inputs: {sorted(set(missing))}")
    if not table:
        raise ValueError("No requested arm has an available code table")


def _ttt88_code(model, prefix, protocol, override):
    """External vector, one code per replica, or blind matching to a training codebook."""
    if override is None:
        return None
    if not model.cfg.multi_law:
        raise ValueError("A code override needs a multi-law checkpoint")
    if isinstance(override, dict):
        if "tables" in override:
            tables = override["tables"]
            override = tables["k3" if "k3" in tables else "kmax"]
        if "codebook" in override:
            book = torch.as_tensor(override["codebook"]).to(prefix[0])
            enc = model.encode_law(*prefix, protocol)
            return book[torch.cdist(enc, book).argmin(1)]
        override = override["z_law"]
    return torch.as_tensor(override).to(prefix[0])


def _ttt88_row(path, args, device, simulator, override, seed):
    """Sealed evaluation of one temperature. Target index 15 is the conditioning endpoint."""
    from tools.liquid import gpu_labels

    with np.load(path, allow_pickle=False) as data:
        temp = (float(data["T"].item()) if "T" in data else float(data["T_K"].item())
                if "T_K" in data else float(path.stem[1:]))
        prefix = tuple(torch.as_tensor(data[k][:args.reps], device=device, dtype=torch.float32)
                       for k in ("q_pref", "v_pref", "box_pref"))
        q, v, box = prefix
        reps, t, n, _ = q.shape
        if not reps or t != HISTORY or n <= 1 or v.shape != q.shape or box.shape != (reps, HISTORY, 3):
            raise ValueError(f"Bad TTT88 prefix layout in {path}")
        if "step_ps" in data and not np.isclose(data["step_ps"].item(), STEP_PS):
            raise ValueError(f"Expected 0.1 ps frames in {path}")
        if "time_ps" in data and not np.allclose(np.diff(data["time_ps"], axis=-1), STEP_PS, rtol=0, atol=2e-5):
            raise ValueError(f"Discontinuous TTT88 clock in {path}")
        start = HISTORY-1
        md_box = data["md_box_L"][:reps]
        md = dict(atoms=data["targets"][:reps, start:, 0], temp_K=data["md_temp_K"][:reps, start:],
                  box_ratio=md_box[:, start:]/md_box[:, start-1:start], disp_A=data["md_msd_A"][:reps, start:])
        if any(x.shape != (reps, HORIZON) or not np.isfinite(x).all() for x in md.values()):
            raise ValueError(f"Expected 960 aligned finite MD outcomes in {path}")

    protocol = protocol_for(args.material, temp)
    code = _ttt88_code(simulator.model, prefix, protocol, override)
    x, u, length = simulator(*prefix, HORIZON, seed=seed, protocol=protocol, z_law=code)
    x_full = torch.cat((q[:, -4:], x), 1)
    L_full = torch.cat((box[:, -4:], length), 1)
    counts = gpu_labels.label_trajectories(x_full, L_full, args.material, 18, batch_frames=32)[:, 4:, 0]
    frac = x_full[:, 3:]/L_full[:, 3:, None]
    rel_dx = (image(frac.diff(dim=1))*length[:, :, None]).cumsum(1)
    factor = ex.eam.potential(args.material).mass*n/((n-1)*ex.eam.KB_EV*ex.eam.ACCEL_CONV)
    wm = dict(atoms=counts.cpu().numpy(), temp_K=(u.square().mean((2, 3))*factor).cpu().numpy(),
              box_ratio=(length[:, :, 0]/box[:, -1:, 0]).cpu().numpy(),
              disp_A=rel_dx.norm(dim=-1).mean(dim=-1).cpu().numpy())
    row = dict(T_K=temp, replicas=reps, atoms=n,
               wm_msd_96ps_A2=float(rel_dx[:, -1].square().sum(-1).mean()))
    for name, result in (("md", md), ("wm", wm)):
        hits = result["atoms"] >= round(.1*n)
        seen = hits.any(1)
        first = (hits.argmax(1)+1)*STEP_PS
        row[name+"_p10"] = float(seen.mean())
        row[name+"_t10_ps"] = float(np.median(first[seen])) if seen.any() else None
        row[name+"_rmst96_ps"] = float(np.where(seen, first, HORIZON*STEP_PS).mean())
        for key, values in result.items():
            row[name+"_end_"+key] = float(values[:, -1].mean())
    for key in md:
        row[key+"_mae"] = float(np.abs(wm[key]-md[key]).mean())
    row["atom_mae_pct"] = 100*row["atoms_mae"]/n
    row["p10_mae_pct"] = 100*abs(row["wm_p10"]-row["md_p10"])
    row["rmst96_mae_ps"] = abs(row["wm_rmst96_ps"]-row["md_rmst96_ps"])
    return row


@torch.no_grad()
def eval_ttt88(args, device):
    """Subsample temperatures, retaining every 0.1 ps frame within each trajectory."""
    model, simulator, _ = _load_sim(args.ckpt, device)
    override = _load(args.z_override_pt) if args.z_override_pt else None
    folder = args.bench_root/args.material
    files = sorted(folder.glob("T*.npz"), key=lambda p: float(p.stem[1:]))
    if not files:
        raise FileNotFoundError(f"No T*.npz in {folder}")
    rows = [_ttt88_row(files[i], args, device, simulator, override, args.seed+100003*i)
            for i in range(0, len(files), args.stride)]
    summary = dict(material=args.material, temperatures=len(rows), reps=args.reps, stride=args.stride,
                   version=model.version, ckpt=str(args.ckpt), **model.cfg.timing(HORIZON))
    for key in ("atom_mae_pct", "p10_mae_pct", "rmst96_mae_ps", "temp_K_mae", "box_ratio_mae",
                "disp_A_mae", "wm_msd_96ps_A2"):
        summary[key] = float(np.mean([r[key] for r in rows]))
    _csv(args.out_csv, rows)
    _json(args.out_json, summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help_text, *, output=True, seed=42):
        sub = commands.add_parser(name, help=help_text)
        if output:
            sub.add_argument("--out", "--out-dir", type=Path, required=True)
        sub.add_argument("--gpu", type=int, default=0, help="CUDA index, -1 for offline CPU")
        sub.add_argument("--seed", type=int, default=seed)
        return sub

    p = command("prepare-stage1-banks", "Build Al slices, OTP banks or test24 shards", output=False, seed=7000042)
    p.add_argument("--mode", required=True, choices=("slices", "otp220", "otp933", "test24-shard", "test24-merge"))
    p.add_argument("--multitemp-bank", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--shard-id", type=int)
    p.add_argument("--num-shards", type=int, default=3)
    p.add_argument("--parents-per-temp", type=int, default=4)
    p.add_argument("--parents", type=int, default=8)
    p.add_argument("--horizon", type=int, help="Forecast frames, default 960 for test24 and 240 for OTP")

    p = commands.add_parser("prepare-novel-fe-bank", help="Separate Fe from both discovery splits")
    p.add_argument("--discovery-bank", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)

    fit = command("optimize-hypotheses", "Fit bounded codes and sweep Ward dictionaries and code rates")
    fit.add_argument("--train-bank", type=Path, required=True)
    fit.add_argument("--eval-bank", type=Path, help="Defaults to the train bank's test split")
    fit.add_argument("--probe-steps", "--probe-opt-steps", type=int, default=25)
    fit.add_argument("--k-targets", type=int, nargs="+")
    fit.add_argument("--code-steps", type=float, nargs="+")
    fe = command("eval-novel-fe", "Score OOD detection and frozen-backbone Fe adaptation")
    fe.add_argument("--bank", type=Path, required=True)
    for sub in (fit, fe):
        sub.add_argument("--ckpt", type=Path, required=True)
        sub.add_argument("--opt-steps", type=int, default=35)
        sub.add_argument("--lr", type=float, default=.05)
        sub.add_argument("--windows-per-step", type=int, default=6)
        sub.add_argument("--eval-batch", type=int, default=32)
        sub.add_argument("--no-live", action="store_true", help="Use only stored trajectories")

    p = command("eval-stage1-al", "Compare Al arms on the paired panel and 96 ps test24 forecasts")
    p.add_argument("--test-bank", "--bank", type=Path, required=True)
    p.add_argument("--draws", type=int, default=2)
    p.add_argument("--arms", nargs="+", required=True,
                   help="name=checkpoint.pt[:encoder|otp|hypotheses_opt.pt[:probe|k1|k3|kmax]]")

    p = command("eval-ttt88", "Compare 8192-atom free trajectories to TTT88", output=False)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--bench-root", type=Path, required=True)
    p.add_argument("--material", choices=("Al", "Ni", "Fe"), required=True)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--z-override-pt", type=Path)
    p.add_argument("--out-csv", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare-novel-fe-bank":
        return prepare_fe(args)
    if args.command == "prepare-stage1-banks" and args.horizon is None:
        args.horizon = 240 if args.mode.startswith("otp") else HORIZON
    for key in ("draws", "num_shards", "parents", "parents_per_temp", "horizon", "windows_per_step",
                "eval_batch", "stride", "reps", "lr"):
        value = getattr(args, key, 1)
        if value <= 0 or not math.isfinite(value):
            parser.error(f"{key} must be finite and positive")
    if min(getattr(args, "opt_steps", 0), getattr(args, "probe_steps", 0)) < 0:
        parser.error("Optimizer step counts must be nonnegative")
    if args.command == "prepare-stage1-banks":
        if args.mode in ("test24-shard", "otp220", "otp933"):
            torch.cuda.set_device(args.gpu)
        return prepare_stage1(args)

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed and args.command not in ("optimize-hypotheses", "eval-stage1-al"):
        parser.error("Only code fitting and the Stage 1 panel are distributed")
    gpu = int(os.environ["LOCAL_RANK"]) if distributed and args.gpu >= 0 else args.gpu
    if getattr(args, "no_live", False) and not torch.cuda.is_available():
        gpu = -1
    device = torch.device("cpu" if gpu < 0 else f"cuda:{gpu}")
    if gpu >= 0:
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
    elif not getattr(args, "no_live", False):
        parser.error("Native MD and crystal labeling need CUDA. Use --no-live for offline fits.")
    init = distributed and not dist.is_initialized()
    if init:
        if gpu >= 0:
            dist.init_process_group("nccl", timeout=timedelta(hours=3), device_id=device)
        else:
            dist.init_process_group("gloo", timeout=timedelta(hours=3))
    oracle = None
    try:
        _, _, rank, world = ex._ddp_info()
        torch.manual_seed(args.seed)
        if args.command == "eval-stage1-al":
            return eval_stage1(args, device, rank, world)
        if args.command == "eval-ttt88":
            return eval_ttt88(args, device)
        if not args.no_live:
            oracle = FastEAMOracle(gpu=gpu)
        if args.command == "eval-novel-fe":
            return eval_novel_fe(args, device, oracle)
        return optimize_hypotheses(args, device, rank, world, oracle)
    finally:
        if oracle is not None:
            oracle.close()
        if init:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

