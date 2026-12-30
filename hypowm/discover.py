"""Cell-balanced evaluation and hypothesis discovery. No law labels enter fitting."""
import copy
import math
from dataclasses import dataclass, field

import torch
from torch import nn

from .model import Transition
from .mdl import library_mdl_bits, prune_core_, quantize_ste
from .score import (coherence_diagnostics, coherence_loss, energy_score_loss,
                    oracle_relative_error, order_summary, semigroup_ck_loss)
from .state import PhaseState, batch_value, tau_kin, u_from_dt


@dataclass
class Library:
    model: nn.Module
    codes: torch.Tensor
    epsilon: float = .5
    draws: int = 2
    cell_radius: float = .25
    code_step: float = .05
    events: list = field(default_factory=list)
    transplant_matrix: list = field(default_factory=list)
    clusters: list = field(default_factory=list)

    def bits(self, n):
        return library_mdl_bits(self.model, self.codes, n, self.code_step)


@torch.no_grad()
def descriptor(model, s):
    scales = torch.stack(((s.ell/model.ell_ref).log().flatten(),
                          (s.rms/model.rms_ref).log().flatten()), -1)
    summary = order_summary(s, model)
    return torch.cat((scales, summary/math.sqrt(summary.size(-1))), -1)


def _lags(entry):
    """One OracleItem or a sequence of checkpoints sharing the same origin."""
    return (entry,) if isinstance(entry[0], PhaseState) else entry


def training_lags(model, entry, rollout_steps=1):
    lags = _lags(entry)
    steps = torch.cat([u_from_dt(s, dt) for s, dt, *_ in lags]).tolist()
    cap = max(1, int(rollout_steps)) * model.cfg.u_max
    valid = [item for u, item in sorted(zip(steps, lags), key=lambda x: x[0])
             if 0 < u <= cap]
    if not valid:
        raise ValueError("No oracle lag within the operator clock")
    return valid


def _put(full, idx, part):
    if full is None:
        return None
    out = full.clone()
    out[idx] = part.to(out.dtype)
    return out


def _detach_state(s):
    return PhaseState(*(x.detach() if isinstance(x, torch.Tensor) else x for x in s))


def _rollout_pair(model, s, target_dt, z, max_steps):
    """Pushforward coherent rollout: exact match to adaptive_rollout step sizing,
    differentiating cumulative displacements/box strain across all steps and final structure
    without unstable multi-hop radius-graph Jacobians."""
    b = len(s.q)
    s2 = s.repeat(2)
    z2 = None if z is None else z.repeat(2, 1)
    target = batch_value(s, target_dt).repeat(2)
    u0 = target / tau_kin(s2)
    if max_steps <= 1:
        out = model(s2, u0.clamp_max(model.cfg.u_max), z=z2)
        nxt1, nxt2 = (PhaseState(*(None if x is None else x[sl] for x in out.state))
                      for sl in (slice(0, b), slice(b, 2*b)))
        return (Transition(nxt1, out.dx_phys[:b], out.dl[:b], out.u_coh[:b]),
                Transition(nxt2, out.dx_phys[b:], out.dl[b:], out.u_coh[b:]))
    cur = s2
    elapsed = torch.zeros_like(target)
    total_dx = torch.zeros_like(s2.q)
    total_dl = torch.zeros_like(s2.length)
    first_coh = None
    limit = max(max_steps, 10)
    for step_idx in range(limit):
        active = elapsed < target - 1e-6
        if not active.any():
            break
        rem_slots = limit - step_idx
        if active.all():
            cur_in = cur if step_idx == 0 else _detach_state(cur)
            tau = tau_kin(cur_in)
            remain = ((target - elapsed) / tau).clamp_min(1e-6)
            with torch.no_grad():
                coh = model.predict_coherence(cur_in, z2)
            min_u = (remain / rem_slots).clamp_max(model.cfg.u_max)
            u_step = torch.minimum(remain, torch.maximum(coh, min_u)).clamp(0., model.cfg.u_max)
            out = model(cur_in, u_step, z=z2)
            if first_coh is None:
                first_coh = out.u_coh
            dt_step = torch.where(u_step >= remain - 1e-6, target - elapsed, u_step * tau)
            elapsed = (elapsed + dt_step).clamp_max(target)
            cur = out.state
            total_dx = total_dx + out.dx_phys
            total_dl = total_dl + out.dl
        else:
            idx = active.nonzero().flatten()
            sub = _detach_state(PhaseState(*(None if x is None else x[idx] for x in cur)))
            z_sub = None if z2 is None else z2[idx]
            tau = tau_kin(sub)
            remain = ((target[idx] - elapsed[idx]) / tau).clamp_min(1e-6)
            with torch.no_grad():
                coh = model.predict_coherence(sub, z_sub)
            min_u = (remain / rem_slots).clamp_max(model.cfg.u_max)
            u_sub = torch.minimum(remain, torch.maximum(coh, min_u)).clamp(0., model.cfg.u_max)
            out = model(sub, u_sub, z=z_sub)
            dt_sub = torch.where(u_sub >= remain - 1e-6, target[idx] - elapsed[idx], u_sub * tau)
            elapsed = _put(elapsed, idx, (elapsed[idx] + dt_sub).clamp_max(target[idx]))
            cur = PhaseState(*(_put(x, idx, y) for x, y in zip(cur, out.state)))
            total_dx = _put(total_dx, idx, total_dx[idx] + out.dx_phys)
            total_dl = _put(total_dl, idx, total_dl[idx] + out.dl)
    if first_coh is None:
        first_coh = model.predict_coherence(s2, z2)
    nxt1, nxt2 = (PhaseState(*(None if x is None else x[sl] for x in cur))
                  for sl in (slice(0, b), slice(b, 2*b)))
    return (Transition(nxt1, total_dx[:b], total_dl[:b], first_coh[:b]),
            Transition(nxt2, total_dx[b:], total_dl[b:], first_coh[b:]))


def _origins(model, bank):
    if not bank:
        raise ValueError("Empty discovery bank")
    features = []
    for i in range(0, len(bank), 16):
        states = [_lags(item)[0][0] for item in bank[i:i+16]]
        if len({(s.q.size(1), s.types is None) for s in states}) == 1:
            features.append(descriptor(model, PhaseState.cat(states)))
        else:
            features.extend(descriptor(model, s) for s in states)
    x = torch.cat(features).cpu()
    if len(x) != len(bank):
        raise ValueError("Each discovery item must have one origin")
    return x.unique(dim=0, return_inverse=True)


def _net(points, radius):
    """Gonzalez net. Canonical unique rows make ties independent of input multiplicity."""
    if radius < 0:
        raise ValueError("Need nonnegative radius")
    dist = torch.full((len(points),), torch.inf)
    ids = torch.zeros_like(dist, dtype=torch.long)
    for k in range(len(points)):
        center = points[dist.argmax()]
        d = (points-center).norm(dim=1)
        ids[d < dist] = k
        dist = torch.minimum(dist, d)
        if dist.max() <= radius:
            break
    return ids


def physical_cells(model, bank, radius=.25):
    points, inv = _origins(model, bank)
    return _net(points, radius)[inv]


@torch.no_grad()
def _panel(lib, bank, codes=None, cache=None):
    """Common random numbers for paired transactional tests. Rows index hypotheses."""
    codes = lib.codes if codes is None else codes
    device = codes.device
    cache = {} if cache is None else cache
    rows = []
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        for z, key in zip(codes, codes.tolist()):
            row = []
            for entry in bank:
                # Challenge specialists on the longest retained training lag.
                item = _lags(entry)[-1]
                pair = tuple(key), id(item)
                if pair not in cache:
                    torch.random.default_generator.manual_seed(8000)
                    if device.type == "cuda":
                        torch.cuda.default_generators[device.index].manual_seed(8000)
                    try:
                        res = oracle_relative_error(lib.model, item, z, draws=lib.draws)
                        if not math.isfinite(res["E_rel"]):
                            res = dict(res, E_rel=1e6)
                    except RuntimeError:
                        res = dict(E_rel=1e6, mean_steps=float("nan"), mean_sigma_div=float("nan"))
                    cache[pair] = res
                row.append(cache[pair])
            rows.append(row)
    return rows


def _best(rows):
    return [min(enumerate(col), key=lambda x: x[1]["E_rel"]) for col in zip(*rows)]


def _errors(lib, bank, codes=None, cache=None):
    return torch.tensor([r["E_rel"] for _, r in _best(_panel(lib, bank, codes, cache))])


def _representatives(cells):
    groups = [[] for _ in range(int(cells.max())+1)]
    for i, c in enumerate(cells.tolist()):
        groups[c].append(i)
    return [g if len(g) <= 2 else [g[0], g[-1]] for g in groups]


def _transplants(lib, bank, cells, sharp):
    groups = _representatives(cells)
    panel = [bank[i] for group in groups for i in group]
    errors = torch.tensor([[r["E_rel"] for r in row] for row in _panel(lib, panel)])
    # A donor must work on both representatives of each recipient cell.
    by_cell = torch.stack([x.amax(1) for x in errors.split(list(map(len, groups)), 1)], 1)
    owners = list(range(len(groups))) if sharp else by_cell.argmin(0).tolist()
    return by_cell[owners].tolist(), owners, errors, panel


def transplant_matrix(lib, bank, *, sharp=False):
    cells = physical_cells(lib.model, bank, lib.cell_radius)
    return _transplants(lib, bank, cells, sharp)[:2]


def evaluate_library_2d_6d(library, eval_bank, unseen_bank=None, *, step_bank=None,
                           epsilon=None, core_bits_ref=None, num_simulations=None):
    """G uses equal cell mass. An identical repeated observation contributes once."""
    lib = library
    tol = lib.epsilon if epsilon is None else epsilon

    def assess(bank):
        points, inv = _origins(lib.model, bank)
        ids = _net(points, lib.cell_radius)[inv]
        best = _best(_panel(lib, bank))
        records, cells = [], {}
        for j, ((k, result), c) in enumerate(zip(best, ids.tolist())):
            records.append(dict(j=j, cell=c, hypothesis=k, **result))
            cells.setdefault(c, set()).add((int(inv[j]), result["E_rel"], result["mean_steps"]))
        def coverage(limit):
            return sum(sum(e <= tol and steps <= limit for _, e, steps in rows)/len(rows)
                       for rows in cells.values())/len(cells)
        return coverage(math.inf), records, coverage(1)

    g, records, single = assess(eval_bank)
    ok = [r["j"] for r in records if r["E_rel"] <= tol]
    bad = [r["j"] for r in records if r["E_rel"] > tol]
    bits = lib.bits(num_simulations or len(eval_bank))
    steps = sum(r["mean_steps"] for r in records)/len(records)

    n_cells = len({r["cell"] for r in records})
    b_core = max(1., bits["core_bits"] if core_bits_ref is None else core_bits_ref)
    b_codes = max(64., n_cells*64.)
    c_codes = 1/(1+(bits["code_bits"]+bits["assign_bits"])/b_codes)
    c_core = 1/(1+bits["core_bits"]/b_core)
    return dict(G=g, C=.5*(c_codes+c_core), G_rollout=g, n_cells=n_cells,
                G_step=assess(step_bank)[0] if step_bank else single,
                G_unseen=assess(unseen_bank)[0] if unseen_bank else None,
                C_codes=c_codes, C_core=c_core, C_steps=1/max(1., steps),
                compression_vs_ponies=n_cells*bits["core_bits"]/max(1., bits["total_bits"]),
                omega=ok, omega_bar=bad, regimes=records, **bits)


def _fit(model, bank, codes, mapping, updates, lr, *, train_codes=True, balanced=True,
         sharp=False, code_step=.05, l1=.001, batch_size=8, ck_every=8, cell_radius=.25,
         rollout_steps=1):
    """Joint minibatches of specialists. Dual ascent emphasizes high-loss niches."""
    z = nn.Parameter(codes.clone(), requires_grad=train_codes)
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [dict(params=params, lr=lr)] if params else []
    if train_codes:
        groups.append(dict(params=[z], lr=max(.025, lr)))
    if not groups or updates < 1:
        return quantize_ste(z.detach(), code_step)
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, updates), eta_min=lr*.1)
    teacher = copy.deepcopy(model).eval().requires_grad_(False) if ck_every else None
    ids = (physical_cells(model, bank, cell_radius) if balanced or sharp
           else torch.zeros(len(bank), dtype=torch.long))
    mass = 1./ids.bincount()[ids].float()
    dual = torch.zeros(int(ids.max())+1, device=z.device)
    mapping = torch.as_tensor(mapping, device=z.device)
    lags_short = [training_lags(model, entry, 1) for entry in bank]
    lags_full = [training_lags(model, entry, rollout_steps) for entry in bank]
    warmup = updates // 3 if rollout_steps > 1 and updates >= 16 else 0
    pending = [[] for _ in bank]
    visits = [0]*len(bank)
    bad_steps = 0
    for t in range(updates):
        if t == warmup and warmup > 0:
            pending = [[] for _ in bank]
        lags = lags_short if t < warmup else lags_full
        cur_rsteps = 1 if t < warmup else rollout_steps
        if len(bank) <= batch_size:
            selected = list(range(len(bank)))
        else:
            selected = torch.multinomial(mass, batch_size, replacement=True).tolist()
        items, targets = [], []
        for i in selected:
            if not pending[i]:
                pending[i] = torch.randperm(len(lags[i])).tolist()
            item = lags[i][pending[i].pop()]
            branch = (visits[i]//len(lags[i])) % len(item[2])
            visits[i] += 1
            items.append(item)
            targets.append((item[2][branch], item[3][branch]))
        s = PhaseState.cat([i[0] for i in items])
        dts = torch.cat([batch_value(i[0], i[1]) for i in items])
        u = dts / tau_kin(s)
        truth, dx = zip(*targets)
        code = quantize_ste(z[mapping[selected]], code_step) if train_codes else None
        a, b = _rollout_pair(model, s, dts, code, cur_rsteps)
        losses = energy_score_loss(a, b, PhaseState.cat(truth), s, u, torch.cat(dx), model, reduce=False)
        if not losses.isfinite().all():
            bad_steps += 1
            if bad_steps >= 10:
                raise RuntimeError("Exceeded 10 consecutive nonfinite training losses")
            continue
        cell = ids[selected].to(z.device)
        weights = mass[selected].to(z.device) if len(bank) <= batch_size else torch.ones_like(losses)
        if sharp:
            with torch.no_grad():
                gap = losses.detach() - losses.detach().mean()
                dual.scatter_add_(0, cell, .1*gap/cell.bincount()[cell]).clamp_(0, 10)
            weights = weights*(1+dual[cell])
        loss = (weights*losses).sum()/weights.sum()
        if train_codes:
            loss = loss + l1*z.abs().mean()
        if ck_every and (t+1) % ck_every == 0:
            probe = torch.empty_like(u).uniform_(model.cfg.u_min, model.cfg.u_max)
            d = coherence_diagnostics(model, s, probe, code)
            loss = loss + coherence_loss(a.u_coh, probe, d["delta_ck"], d["sigma_div"], model.cfg)
            alpha = torch.empty(()).uniform_(.25, .75).item()
            loss = loss + .1*semigroup_ck_loss(model, teacher, s, probe, code, split_alpha=alpha)
        if not loss.isfinite():
            bad_steps += 1
            if bad_steps >= 10:
                raise RuntimeError("Exceeded 10 consecutive nonfinite training losses")
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_([*params, z], 1., error_if_nonfinite=False)
        if not torch.isfinite(grad_norm):
            opt.zero_grad(set_to_none=True)
            bad_steps += 1
            if bad_steps >= 10:
                raise RuntimeError("Exceeded 10 consecutive nonfinite gradients")
            continue
        bad_steps = 0
        opt.step()
        sched.step()
        if teacher is not None:
            with torch.no_grad():
                for p_t, p in zip(teacher.parameters(), model.parameters()):
                    p_t.lerp_(p, .05)
    return quantize_ste(z.detach(), code_step)


def _zero(model, n=1):
    return model.ell_ref.new_zeros(n, model.cfg.code_dim)


def train_baseline_erm(model, bank, *, balanced_cells, updates, lr=.002, epsilon=.5,
                       draws=2, **fit):
    codes = _zero(model)
    _fit(model, bank, codes, [0]*len(bank), updates, lr, train_codes=False,
         balanced=balanced_cells, **fit)
    return Library(model, codes, epsilon, draws, cell_radius=fit.get("cell_radius", .25))


def complete_link(matrix, epsilon):
    """Merge only if every bidirectional cross-transplant passes."""
    groups = [[i] for i in range(len(matrix))]
    while len(groups) > 1:
        distance, i, j = min((max(max(matrix[a][b], matrix[b][a]) for a in left for b in right),
                              i, j) for i, left in enumerate(groups)
                             for j, right in enumerate(groups) if i < j)
        if distance > epsilon:
            break
        groups[i].extend(groups.pop(j))
    return groups


def _protected(before, after, tol):
    """Preserve all covered (Omega) niches; uncovered items do not veto discovery."""
    covered = before <= tol
    if not covered.any():
        return bool(after.mean() <= before.mean())
    return bool((after[covered] <= tol).all())


def _collapse(lib, bank, prune):
    """Commit a shorter description only after re-testing all covered regimes."""
    cache = {}
    before = _errors(lib, bank, cache=cache)
    cost = lib.bits(len(bank))["total_bits"]
    for row in reversed(range(len(lib.codes))):
        coordinates = lib.codes[row].nonzero().flatten().tolist()
        if not coordinates:
            continue
        for k in [-1, *coordinates]:
            candidate = lib.codes.clone()
            if k < 0:
                candidate[row].zero_()
            else:
                candidate[row, k] = 0
            # Keep indices stable when a shorter code coincides with another row.
            others = torch.cat((candidate[:row], candidate[row+1:]))
            duplicate = (others == candidate[row]).all(1).any()
            if duplicate:
                candidate = others
            price = library_mdl_bits(lib.model, candidate, len(bank), lib.code_step)["total_bits"]
            if price >= cost:
                continue
            after = _errors(lib, bank, candidate, cache)
            if _protected(before, after, lib.epsilon):
                lib.codes, before, cost = candidate, after, price
                if k < 0 or duplicate:
                    break
    if prune:
        snapshot = copy.deepcopy(lib.model.state_dict())
        prune_core_(lib.model, prune)
        if lib.bits(len(bank))["total_bits"] >= cost or not _protected(
                before, _errors(lib, bank), lib.epsilon):
            lib.model.load_state_dict(snapshot)
    return lib


def _consolidate(lib, bank, prune, *, sharp=False, cells=None):
    if cells is None:
        cells = physical_cells(lib.model, bank, lib.cell_radius)
    matrix, owners, errors, panel = _transplants(lib, bank, cells, sharp)
    lib.transplant_matrix = matrix
    counts = cells.bincount()
    lib.clusters = sorted(complete_link(matrix, lib.epsilon),
                          key=lambda group: int(counts[group].sum()), reverse=True)
    representatives = [min(group, key=lambda a: max(matrix[a][b] for b in group))
                       for group in lib.clusters]
    selected = [owners[i] for i in representatives]
    if not _protected(errors.amin(0), errors[selected].amin(0), lib.epsilon):
        selected = [selected[0], *range(len(lib.codes))]
    reduced = lib.codes[selected]
    dominant = reduced[0].clone()
    lib.model.absorb_code_(dominant)
    lib.codes = torch.unique(quantize_ste(reduced-dominant, lib.code_step), dim=0)
    lib.events.append(dict(phase="transplant", clusters=lib.clusters, dominant=dominant.tolist()))
    return _collapse(lib, panel, prune)


def run_variant_a(model, bank, *, updates=32, lr=.002, epsilon=.5, draws=2,
                  code_step=.05, prune=.01, report=None, cell_radius=.25, **fit):
    cells = physical_cells(model, bank, cell_radius)
    codes = _fit(model, bank, _zero(model, int(cells.max())+1), cells, updates, lr,
                 sharp=True, code_step=code_step, cell_radius=cell_radius, **fit)
    lib = Library(model, codes, epsilon, draws, cell_radius, code_step)
    lib.events.append(dict(phase="sharp", codes=codes.tolist(), cells=cells.tolist(),
                           representatives=_representatives(cells)))
    if report:
        report(Library(model, torch.unique(codes, dim=0), epsilon, draws, cell_radius, code_step),
               "sharp")
    return _consolidate(lib, bank, prune, sharp=True, cells=cells)


def run_variant_b(model, bank, live_oracle_fn=None, *, updates=32, rounds=4, lr=.002,
                  epsilon=.5, draws=2, code_step=.05, prune=.01, library=None, report=None, **fit):
    """A live oracle receives (library, round_index) and can append one new item."""
    bank = list(bank)
    lib = library or Library(model, _zero(model), epsilon, draws, fit.get("cell_radius", .25), code_step)
    if library is None:
        seed_batch = bank[:1] * (8 if isinstance(bank[0], list) else 1)
        _fit(model, seed_batch, lib.codes, [0]*len(seed_batch), updates, lr, train_codes=False, **fit)
    if report:
        report(lib, "seed")
    visited = [0]
    challenged = [0] if library is None else []
    for t in range(rounds):
        if live_oracle_fn is not None:
            extra = live_oracle_fn(lib, t)
            if extra is not None:
                bank.append(extra)
        cells = physical_cells(model, bank, lib.cell_radius)
        visited_cells = {int(cells[i]) for i in challenged}
        rep_ids = [i for g in _representatives(cells) for i in g]
        panel_ids = sorted(set(rep_ids) | set(visited))
        panel = [bank[i] for i in panel_ids]
        best = _best(_panel(lib, panel))
        before = torch.tensor([r["E_rel"] for _, r in best])
        panel_cells = [int(cells[i]) for i in panel_ids]
        ok_cells = {c for c in set(panel_cells)
                    if all(before[k] <= epsilon for k, pc in enumerate(panel_cells) if pc == c)}
        covered = [i for i, c in enumerate(cells.tolist()) if c in ok_cells]
        if (before <= epsilon).all():
            lib.events.append(dict(phase="challenge", covered=covered, errors=before.tolist()))
            break
        fresh = [k for k, pc in enumerate(panel_cells)
                 if before[k] > epsilon and pc not in visited_cells]
        pool = fresh or [k for k in range(len(panel)) if before[k] > epsilon]
        if not pool:
            break
        j_loc = max(pool, key=lambda k: float(before[k]))
        j = panel_ids[j_loc]
        challenged.append(j)
        event = dict(phase="challenge", covered=covered, errors=before.tolist())
        lib.events.append(event)
        event["counterexample"] = j
        snapshot = copy.deepcopy(model.state_dict())
        keep_locs = sorted(set((before <= epsilon).nonzero().flatten().tolist())
                           | {panel_ids.index(v) for v in visited if v != j})
        replay = [panel[k] for k in keep_locs] + [bank[j]]
        owners = [best[k][0] for k in keep_locs] + [len(lib.codes)]
        start = torch.cat((lib.codes, lib.codes[best[j_loc][0]:best[j_loc][0]+1]))
        fitted = _fit(model, replay, start, owners, updates, lr, sharp=True,
                      code_step=code_step, **fit)
        cache = {}
        after = _errors(lib, panel, fitted, cache)
        if not _protected(before, after, epsilon) or after[j_loc] >= before[j_loc]:
            model.load_state_dict(snapshot)
            # Zero-regression fallback: freeze shared core and fit only the new specialist code.
            for p in model.parameters():
                p.requires_grad_(False)
            try:
                solo = [bank[j]] * (8 if isinstance(bank[j], list) else 1)
                only_z = _fit(model, solo, lib.codes[best[j_loc][0]:best[j_loc][0]+1],
                              [0]*len(solo), updates, lr, sharp=False, code_step=code_step, ck_every=0, **fit)
            finally:
                for p in model.parameters():
                    p.requires_grad_(True)
            fitted = torch.cat((lib.codes, only_z))
            cache = {}
            after = _errors(lib, panel, fitted, cache)
            if after[j_loc] >= before[j_loc]:
                event["rollback"] = True
                continue
            event["code_only"] = True
        visited = sorted(set(visited) | {j})
        lib.codes = fitted
        # Try old code, specialist, then their quantized midpoint for each pair.
        for i in range(len(fitted)-1):
            for alpha in (0., 1., .5):
                candidate = fitted[:-1].clone()
                candidate[i] = quantize_ste(fitted[i].lerp(fitted[-1], alpha), code_step)
                if _protected(after, _errors(lib, panel, candidate, cache), epsilon):
                    lib.codes = candidate
                    event["merged"] = i
                    break
            if len(lib.codes) < len(fitted):
                break
        lib.codes = torch.unique(lib.codes, dim=0)
        _collapse(lib, panel, 0)
        if report:
            report(lib, f"round_{t+1}")
    cells = physical_cells(model, bank, lib.cell_radius)
    final_ids = sorted(set(i for g in _representatives(cells) for i in g) | set(visited))
    return _collapse(lib, [bank[i] for i in final_ids], prune)


def run_hybrid_ab(model, bank, live_oracle_fn=None, *, seed_size=None, rounds=4, **kwargs):
    archive = list(bank)
    seed = archive[:seed_size or max(1, len(bank)//2)]
    lib = run_variant_a(model, seed, **kwargs)

    def query(library, t):
        item = live_oracle_fn(library, t)
        if item is not None:
            archive.append(item)
        return item

    run_variant_b(model, archive, query if live_oracle_fn else None,
                  rounds=rounds, library=lib, **kwargs)
    return _consolidate(lib, archive, kwargs.get("prune", .01))
