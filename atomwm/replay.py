"""Exact path-score derivatives, with checkpointed gradients through the atomic memory."""

from contextlib import nullcontext

import torch

from . import HISTORY
from .balanced import BalancedAtom, balanced_score
from .coupled import CoupledAtom, coupled_score
from .flow import KNOTS
from .ib import IBOrderAtom
from .loss import start
from .model import State
from .multiscale import predict, score
from .order import UniversalOrderAtom, universal_order_score
from .topological import TopologicalAtom, topological_score
from .universal import UniversalAtom, universal_score


class Segment:
    """One inference or vector-Jacobian product graph. Static buffers never hold the target."""

    def __init__(self, engine, state, noise, backward):
        self.model = engine.model
        self.graphs = engine.graphs and noise.is_cuda
        self.amp = engine.amp and noise.is_cuda
        self.state = State(*(torch.empty_like(t) for t in state))
        self.eps = torch.empty_like(noise)
        self.backward = backward
        self.has_ib = isinstance(self.model, IBOrderAtom)
        self.cache = isinstance(self.model, CoupledAtom) and self.model.lock_noise
        self.residuals = None
        if backward:
            if self.has_ib:
                self.kl_weight = state.q.new_zeros(())
            if self.cache:
                self.residuals = state.q.new_empty((len(noise), *state.q.shape[:2], 2 * KNOTS, 3))
            self.state.h.requires_grad_()
            self.state.h.grad = torch.zeros_like(state.h)
            self.terminal = torch.zeros_like(state.h)
            self.dpath = noise.new_empty((len(state.q), len(noise), state.q.size(1), 7))
        self.graph = None
        self.calls = 0

    def compute(self):
        with torch.set_grad_enabled(self.backward):
            with torch.autocast("cuda", dtype=torch.bfloat16) if self.amp else nullcontext():
                result = predict(
                    self.model, self.state, self.eps, residuals=self.residuals,
                    return_residuals=self.cache and not self.backward,
                    return_kl=self.has_ib and self.backward,
                )
            if self.backward:
                end, path, bad = result[:3]
                self.state.h.grad.zero_()
                if self.has_ib:
                    kl_mean = result[3]
                    torch.autograd.backward(
                        (path, end.h, kl_mean), (self.dpath, self.terminal, self.kl_weight)
                    )
                else:
                    torch.autograd.backward((path, end.h), (self.dpath, self.terminal))
                return self.state.h.grad, bad
            return result

    def __call__(self, state, noise, grad=None, terminal=None, residuals=None, *, kl_weight=0.0):
        with torch.no_grad():
            for buf, value in zip(self.state, state, strict=True):
                buf.copy_(value)
            self.eps.copy_(noise)
            if self.backward:
                self.dpath.copy_(grad)
                self.terminal.copy_(terminal)
                if self.has_ib:
                    self.kl_weight.fill_(kl_weight)
                if self.cache:
                    self.residuals.copy_(residuals)
        self.calls += 1
        if self.graphs and self.calls > 3:
            if self.graph is None:
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.output = self.compute()
            self.graph.replay()
            result = self.output
        else:
            result = self.compute()
        if self.backward:
            return result[0].clone(), result[1].clone()
        end, path, bad = result[:3]
        out = State(*(v.clone() for v in end)), path.clone(), bad.clone()
        return (*out, result[3].detach().clone()) if self.cache else out


def replay(engine, x, species, noise, segment):
    """Truncate chaotic geometry feedback, keeping the memory path across all boundaries."""
    model = engine.model
    length = x.size(1) - HISTORY - 1
    prefix = x[:, : HISTORY + 1]
    initial = start(model, prefix, species)
    if noise is None:
        noise = x.new_empty(length, 2 * len(x), x.size(2), model.noise_width).normal_()
    blocks = noise.split(segment)
    checkpoints, paths, errors, residuals = [], [], [], []
    cache = isinstance(model, CoupledAtom) and model.lock_noise
    for backward in (False, True):
        key = (segment, backward)
        if key not in engine.blocks or engine.blocks[key].cache != cache:
            engine.blocks[key] = Segment(engine, initial, blocks[0], backward)
    forward, backward = (engine.blocks[segment, flag] for flag in (False, True))
    z = initial.detach()
    for eps in blocks:
        checkpoints.append(z)
        result = forward(z, eps)
        z, path, bad = result[:3]
        residuals.append(result[3] if cache else None)
        paths.append(path)
        errors.append(bad)
    pred = torch.cat(paths, 1).requires_grad_()
    del paths
    if isinstance(model, UniversalOrderAtom):
        objective = universal_order_score
    elif isinstance(model, BalancedAtom):
        objective = balanced_score
    elif isinstance(model, TopologicalAtom):
        objective = topological_score
    elif isinstance(model, UniversalAtom):
        objective = universal_score
    elif isinstance(model, CoupledAtom):
        objective = coupled_score
    else:
        objective = score
    if isinstance(model, CoupledAtom):
        # Segment already cloned the outputs away from CUDA Graph storage. Keep
        # both draws in start() order, excluding the observed origin and warmup.
        engine.last_rollout_states = [
            state.detach() for i, state in enumerate(checkpoints[1:] + [z], 1) if i * segment >= 4
        ]
    stats, bad = objective(model, pred, x[:, HISTORY:], x[:, HISTORY])
    errors.append(bad)
    # This derivative includes bins spanning the entire trajectory. No future MD enters z.
    dp = torch.autograd.grad(stats[0], pred)[0].split(segment, 1)
    grad_h = torch.zeros_like(initial.h)
    kl_weight = model.ib_beta / len(blocks) if backward.has_ib else 0.0
    norms = []
    for i in reversed(range(len(blocks))):
        grad_h, bad = backward(
            checkpoints[i], blocks[i], dp[i], grad_h, residuals.pop(), kl_weight=kl_weight
        )
        errors.append(bad)
        if i:
            # Clipping the combined derivative here would rescale KL in earlier blocks.
            norm = grad_h.norm()
            norms.append(norm)
            if not backward.has_ib:
                grad_h = grad_h / norm.clamp_min(1.0)
    if backward.has_ib and model.ib_beta > 0.0:
        # start() duplicates a single sampled prefix. Charge its KL exactly once.
        torch.autograd.backward(
            (initial.h, model._last_init_kl), (grad_h, grad_h.new_tensor(model.ib_beta))
        )
    else:
        initial.h.backward(grad_h)
    if backward.has_ib:
        model._last_init_kl = None
    values = torch.stack(norms) if norms else pred.new_zeros(1)
    clipped = values.new_zeros(()) if backward.has_ib else (values > 1).float().mean()
    debug = torch.stack((values.max(), clipped, torch.stack(errors).any()))
    return torch.cat((stats.detach(), debug)), z
