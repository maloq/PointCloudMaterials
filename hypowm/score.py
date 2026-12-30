"""Distributional scores and adaptive physical-time integration."""
import math
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F
from .model import Transition, local_features
from .state import PhaseState, batch_value, tau_kin, u_from_dt


class OracleItem(NamedTuple):
    state0: PhaseState
    target_dt: float | Tensor
    oracle_branch_states: list[PhaseState]
    oracle_branch_dx: list[Tensor]


class Rollout(NamedTuple):
    state: PhaseState
    u_history: Tensor
    dt_history: Tensor
    sigma_div_history: Tensor
    cumulative_dx_phys: Tensor


def order_summary(s, model):
    x = (local_features(s, model)-model.order_mean)/model.order_std
    ordered = x.sort(1).values
    n = x.size(1)
    k = max(1, round(.05*n))
    quantiles = [ordered[:, round(p*(n-1))] for p in (.1, .25, .5, .75, .9)]
    return torch.cat((x.mean(1), x.std(1, correction=0), *quantiles,
                      ordered[:, -k:].mean(1), ordered[:, :k].mean(1)), -1)


def _embedding(s, dx, origin, u, model):
    """Euclidean representation shared by all pairs for this origin and horizon."""
    u = batch_value(origin, u)[:, None, None]
    n = s.q.size(1)
    micro = (-.5*u/model.cfg.u_mix).exp()/math.sqrt(3*n)
    x = dx/origin.ell
    v = s.v * (s.rms/origin.rms)
    order = order_summary(s, model)
    radii = x.norm(dim=-1).sort(1).values / ((u[..., 0]+1e-4)*n).sqrt()
    thermo = torch.cat(((s.rms/origin.rms).log()/.10, (s.length/origin.length).log()/.05), -1)
    return torch.cat(((micro*x/(u+u.square()+1e-4).sqrt()).flatten(1),
                      (micro*v).flatten(1), order/math.sqrt(order.size(1)), radii,
                      thermo.flatten(1)), -1)


def _distance(x, y):
    return ((x-y).square().sum(-1)+1e-10).sqrt()


def transition_distance(pred_state, target_state, origin_state, u_cum, pred_dx_phys,
                        target_dx_phys, model):
    return _distance(_embedding(pred_state, pred_dx_phys, origin_state, u_cum, model),
                     _embedding(target_state, target_dx_phys, origin_state, u_cum, model))


def energy_score_loss(draw1, draw2, truth, origin, u_cum, target_dx_phys, model, *, reduce=True):
    states = PhaseState.cat((draw1.state, draw2.state, truth))
    dx = torch.cat((draw1.dx_phys, draw2.dx_phys, target_dx_phys))
    u = batch_value(origin, u_cum).repeat(3)
    a, b, t = _embedding(states, dx, origin.repeat(3), u, model).chunk(3)
    loss = .5*(_distance(a, t)+_distance(b, t)-_distance(a, b))
    return loss.mean() if reduce else loss


def _within(x):
    i, j = torch.triu_indices(len(x), len(x), 1, device=x.device)
    return _distance(x[i], x[j]).mean(0)


def _energy(x, y):
    cross = _distance(x[:, None], y[None]).mean((0, 1))
    return 2*cross - _within(x) - _within(y)


def _repeat_code(z, b, draws):
    return None if z is None else z.expand(b, -1).repeat(draws, 1)


def _fans(model, teacher, s, u, z, draws, alpha):
    if draws < 2:
        raise ValueError("Energy distance needs at least two draws")
    origin = s.repeat(draws)
    u = batch_value(s, u).repeat(draws)
    z = _repeat_code(z, len(s.q), draws)

    def embed(draw, offset=0):
        x = _embedding(draw.state, draw.dx_phys+offset, origin, u, model)
        return x.unflatten(0, (draws, -1))

    direct = embed(model(origin, u, z=z))
    with torch.no_grad():
        first = teacher(origin, u*alpha, z=z)
        u2 = (u*(1-alpha)*tau_kin(origin)/tau_kin(first.state).clamp_min(1e-12)).clamp(0., model.cfg.u_max)
        composed = embed(teacher(first.state, u2, z=z), first.dx_phys)
    return direct, composed


def semigroup_ck_loss(model, teacher_model, state0, u, z=None, split_alpha=.5):
    return (.5*_energy(*_fans(model, teacher_model, state0, u, z, 2, split_alpha))).mean()


@torch.no_grad()
def coherence_diagnostics(model, state, u, z=None, draws=2):
    a, b = _fans(model, model, state, u, z, draws, .5)
    frozen = _embedding(state, torch.zeros_like(state.q), state, u, model)
    ref = _distance(a, frozen).mean(0).clamp_min(1e-6)
    return dict(sigma_div=_within(a), delta_ck=(.5*_energy(a, b)).clamp_min(0)/ref)


def coherence_loss(u_coh_pred, u_sampled, delta_ck_detached, sigma_div_detached, cfg):
    ok = (delta_ck_detached <= cfg.coh_ck_tol) & (sigma_div_detached <= cfg.coh_div_max)
    good = F.relu(u_sampled-u_coh_pred).square() - .02*(u_coh_pred/cfg.u_min).log()
    bad = F.relu(u_coh_pred-.85*u_sampled).square()
    return torch.where(ok, good, bad).mean()


@torch.no_grad()
def adaptive_rollout(model, state0, target_dt, z=None, *, draws=1, verify_ck=False, max_steps=2048):
    """Draw-major batch. Histories have shape [steps, draws*B], zero padded."""
    if draws < 1:
        raise ValueError("Need at least one rollout")
    s = state0.repeat(draws)
    z = _repeat_code(z, len(state0.q), draws)
    target = batch_value(state0, target_dt).repeat(draws)
    if not ((target >= 0) & target.isfinite()).all():
        raise ValueError("Expected finite nonnegative target times")
    elapsed = torch.zeros_like(target)
    total = torch.zeros_like(s.q)
    history = []
    while (elapsed < target).any():
        if len(history) >= max_steps:
            raise RuntimeError("Adaptive rollout exhausted max_steps before target")
        tau = tau_kin(s)
        if not (tau.isfinite() & (tau > 0)).all():
            raise RuntimeError("Nonfinite kinematic timescale during adaptive rollout")
        remain = (target-elapsed)/tau
        u = torch.minimum(remain, model.predict_coherence(s, z)).clamp(0., model.cfg.u_max)
        if not u.isfinite().all() or ((elapsed < target) & (u <= 0)).any():
            raise RuntimeError("Stalled or nonfinite step during adaptive rollout")
        if verify_ck:
            while True:
                diag = coherence_diagnostics(model, s, u, z)
                bad = (diag["delta_ck"] > model.cfg.coh_ck_tol) & (u > model.cfg.u_min)
                if not bad.any():
                    break
                u = torch.where(bad, (.5*u).clamp_min(model.cfg.u_min), u)
            spread = diag["sigma_div"]
            out = model(s, u, z=z)
        else:
            # Paired conditional draws share the same current state, even after branching.
            origin = s.repeat(2)
            pair = model(origin, u.repeat(2), z=_repeat_code(z, len(s.q), 2))
            emb = _embedding(pair.state, pair.dx_phys, origin, u.repeat(2), model)
            spread = _distance(*emb.chunk(2))
            nxt = PhaseState(*(None if x is None else x[:len(u)] for x in pair.state))
            out = Transition(nxt, pair.dx_phys[:len(u)], pair.dl[:len(u)], pair.u_coh[:len(u)])
        dt = torch.where(u == remain, target-elapsed, u*tau)
        history.append((u, dt, torch.where(u > 0, spread, 0.)))
        elapsed = torch.where(u == remain, target, elapsed+dt)
        s, total = out.state, total+out.dx_phys
    records = [torch.stack(col) for col in zip(*history)] if history else [target[None][:0]]*3
    return Rollout(s, *records, total)


@torch.no_grad()
def oracle_relative_error(model, sim_item, z=None, *, draws=8):
    s, dt, branches, displacements = sim_item
    if draws < 2 or not branches or len(branches) != len(displacements):
        raise ValueError("Need two model draws and aligned oracle branches")
    run = adaptive_rollout(model, s, dt, z, draws=draws)
    u = u_from_dt(s, dt)
    count = draws + len(branches) + 1
    states = PhaseState.cat((run.state, *branches, s))
    dx = torch.cat((run.cumulative_dx_phys, *displacements, torch.zeros_like(s.q)))
    vectors = _embedding(states, dx, s.repeat(count), u.repeat(count), model).unflatten(0, (count, -1))
    generated, oracle, frozen = vectors[:draws], vectors[draws:-1], vectors[-1]
    spread = .5*_within(oracle) if len(oracle) > 1 else 0.
    base = (_distance(oracle, frozen).mean(0) + spread).clamp_min(.25)
    if len(oracle) > 1:
        error = (.5*_energy(generated, oracle)).clamp_min(0)/base
    else:
        error = (_distance(generated, oracle).mean(0) - .5*_within(generated)).clamp_min(0)/base
    steps = (run.u_history > 0).float().sum(0)
    return dict(E_rel=float(error.mean()), mean_steps=float(steps.mean()),
                mean_sigma_div=float(run.sigma_div_history.sum()/steps.sum().clamp_min(1)))
