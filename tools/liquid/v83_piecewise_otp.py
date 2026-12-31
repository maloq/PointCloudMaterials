"""Causal piecewise PhaseWM specialists for CLEAN-476.

Run with python -m tools.liquid.v83_piecewise_otp run-clean476 --bank BANK --out DIR.
"""
import argparse
from contextlib import ExitStack
from functools import lru_cache
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from phasewm import STEP_PS, PhaseConfig, PhaseOperator, PhaseSimulator, PhaseState, ProtocolControl, phase_loss
from phasewm.config import box_sides, controls, relative_controls
from phasewm.graph import geometry, image, radial_basis
from phasewm.model import mlp
from . import v83_experiment as ex


class PrefixRouter(nn.Module):
    """Invariant local geometry and motion statistics from observed frames only."""
    def __init__(self, cfg, num_specialists):
        super().__init__()
        self.cfg = cfg
        self.temporal = nn.GRU(17+4+8, cfg.hidden, batch_first=True)
        self.head = mlp(cfg.hidden, cfg.hidden, num_specialists)

    def forward(self, q, v, box, protocol=None):
        b, t, n, _ = q.shape
        x = q/box_sides(box, q)[:, :, None]
        pooled = []
        for frames in x.flatten(0, 1).split(max(1, 16384//n)):
            _, _, r, w = geometry(frames, self.cfg)
            pooled.append((w*radial_basis(r, self.cfg.cutoff)).sum(2).mean(1))
        radial = torch.cat(pooled).view(b, t, -1)
        rms = v.square().mean((2, 3)).clamp_min(1e-12).sqrt()
        u = v/rms[:, :1, None, None]
        lag = torch.cat((u[:, :1], u[:, :-1]), 1)
        dx = image(x.diff(dim=1)).norm(dim=-1).mean(2)*n**(1/3)
        motion = torch.stack(((rms/rms[:, :1]).log(), (u*lag).mean((2, 3)),
                              (u-lag).norm(dim=-1).mean(2), F.pad(dx, (1, 0))), -1)
        p = controls(protocol, q)
        env = relative_controls(p, p[:, 4:5])[:, None].expand(-1, t, -1)
        _, h = self.temporal(torch.cat((radial, motion, env), -1))
        return self.head(h[-1])


@dataclass(frozen=True)
class RoutedState:
    """Keep the discrete choice separate from the physical state and its memory."""
    state: PhaseState
    route: torch.Tensor

    def __getattr__(self, name):
        return getattr(self.state, name)

    def select(self, index):
        return RoutedState(self.state.select(index), self.route[index])

    def detach(self):
        return RoutedState(self.state.detach(), self.route)

    def _replace(self, **fields):
        return RoutedState(self.state._replace(**fields), self.route)


def _groups(route, count):
    """One host read for the entire partition, including empty specialists."""
    order = route.argsort(stable=True)
    sizes = route.new_zeros(count).scatter_add_(0, route, torch.ones_like(route))
    return [(k, ids) for k, ids in enumerate(order.split(sizes.tolist())) if len(ids)]


def _restore(groups, outputs):
    inverse = torch.cat([ids for _, ids in groups]).argsort()
    return tuple(None if xs[0] is None else torch.cat(xs)[inverse] for xs in zip(*outputs, strict=True))


class PiecewiseEnsembleOperator(nn.Module):
    version = "v8.3-PiecewiseOTP"

    def __init__(self, cfg=PhaseConfig(), num_specialists=3, seed=42):
        super().__init__()
        if num_specialists < 1 or cfg.multi_law:
            raise ValueError("Expected one or more single-law specialists")
        self.cfg, self.noise_width = cfg, cfg.noise_width
        self.num_specialists = num_specialists
        self.specialists = nn.ModuleList()
        with torch.random.fork_rng(devices=[]):
            for k in range(num_specialists):
                torch.default_generator.manual_seed(seed+k)
                self.specialists.append(PhaseOperator(cfg))
            torch.default_generator.manual_seed(seed+num_specialists)
            self.router = PrefixRouter(cfg, num_specialists)
        self._compiled = False
        self._simulator = None
        self.router_accuracy = None
        self.register_buffer("usage", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("switch_count", torch.zeros((), dtype=torch.long), persistent=False)
        self.reset_usage()

    @property
    def code_origin(self):
        return self.specialists[0].code_origin

    @property
    def s_dk(self):
        return self.specialists[0].s_dk

    def compile_(self):
        for model in self.specialists:
            model.compile_()
        self._compiled = self.specialists[0]._compiled
        return self

    @torch.no_grad()
    def calibrate_(self, train_prefix):
        first = self.specialists[0]
        scales = first.calibrate_(train_prefix)
        for model in self.specialists[1:]:
            for key in ("s_dk", "s_dl", "s_dl_fluct"):
                getattr(model, key).copy_(getattr(first, key))
        return scales

    def reset_usage(self, steps=ex.HORIZON):
        self.usage = self.usage.new_zeros(math.ceil(steps/ex.SIM_CHUNK), self.num_specialists)
        self.switch_count.zero_()

    def piecewise_simulator(self):
        if self._simulator is None:
            self._simulator = PiecewiseSimulator(self)
        return self._simulator

    def piecewise_meta(self):
        totals = torch.cat((self.usage.flatten(), self.switch_count.view(1)))
        dist, ddp, _, _ = ex._ddp_info()
        if ddp:
            dist.all_reduce(totals)
        counts = totals[:-1].view_as(self.usage)
        shares = counts/counts.sum(1, keepdim=True).clamp_min(1)
        return dict(num_specialists=self.num_specialists, router_accuracy=self.router_accuracy,
                    chunk_frames=ex.SIM_CHUNK, chunk_ps=ex.SIM_CHUNK*STEP_PS,
                    mean_switches_per_96ps=(totals[-1]/counts[0].sum().clamp_min(1)).item(),
                    regime_usage_over_time=shares.tolist(), regime_counts=counts.tolist())

    def initialize(self, q, v, box, types=None, force_scale=1., protocol=None, *, l_ref=None, route=None):
        box = box_sides(box, q)
        if q.ndim == 3:  # Single-frame MD endpoint in paired continuations.
            q, v, box = q[:, None], v[:, None], box[:, None]
        t = self.cfg.history_frames
        q, v, box = q[:, :t], v[:, :t], box[:, :t]
        p = controls(protocol, q)
        if route is None:
            route = self.router(q, v, box, p).argmax(-1)
        groups = _groups(route, self.num_specialists)
        ref = box[:, 0] if l_ref is None else box_sides(l_ref, q[:, 0])
        scale = torch.as_tensor(force_scale, device=q.device, dtype=q.dtype).reshape(-1).expand(len(q))
        if types is not None:
            types = torch.as_tensor(types, device=q.device).expand(len(q), q.size(2))
        states = [self.specialists[k].initialize(q[i], v[i], box[i], None if types is None else types[i],
                                                 scale[i], p[i], l_ref=ref[i]) for k, i in groups]
        return RoutedState(PhaseState(*_restore(groups, states)), route)

    def predict_mechanics(self, s, z_law=None, *, full_virial=False):
        groups = _groups(s.route, self.num_specialists)
        return _restore(groups, [self.specialists[k].predict_mechanics(s.state.select(i), full_virial=full_virial)
                                 for k, i in groups])

    def step(self, state, protocol=None, noise=None, z_law=None, **options):
        p = controls(protocol, state.q, state.t_ref)
        groups = _groups(state.route, self.num_specialists)
        outputs = [self.specialists[k].step(state.state.select(i), p[i], None if noise is None else noise[i],
                                            **options) for k, i in groups]
        return RoutedState(PhaseState(*_restore(groups, outputs)), state.route)

    forward = step

    def rollout(self, s, steps, protocol=None, z_law=None, *, noise=None, **options):
        """One fixed routing decision for the entire short handoff."""
        p = controls(protocol, s.q, s.t_ref)
        groups = _groups(s.route, self.num_specialists)
        paths = [self.specialists[k].rollout(s.state.select(i), steps, p[i],
                                            noise=None if noise is None else noise[:, i], **options)
                 for k, i in groups]
        for outputs in zip(*paths, strict=True):
            yield RoutedState(PhaseState(*_restore(groups, outputs)), s.route)


def load_model(path, device="cpu"):
    """Restore a trained ensemble, including its routing network and protocol."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("version") != PiecewiseEnsembleOperator.version:
        raise ValueError("Expected a piecewise OTP checkpoint")
    meta = ck["piecewise_meta"]
    model = PiecewiseEnsembleOperator(PhaseConfig(**ck["config"]), meta["num_specialists"])
    model.load_state_dict(ck["model"])
    model.router_accuracy = meta.get("router_accuracy")
    model.checkpoint_protocol = ProtocolControl(**ck["protocol"])
    return model.to(device).eval()


class PiecewiseSimulator(PhaseSimulator):
    """Continuous member state with occasional decisions from trailing observations."""
    def __init__(self, model, graphs=True, *, check_every=32, min_dwell_frames=128, hysteresis=.25):
        super().__init__(model, graphs)
        if check_every < 1 or min_dwell_frames < 0 or not 0 <= hysteresis <= 1:
            raise ValueError("Invalid routing interval, dwell time or probability margin")
        self.check_every, self.min_dwell_frames = check_every, min_dwell_frames
        self.hysteresis, self.max_switches = hysteresis, model.num_specialists-1
        self.members = [PhaseSimulator(m, graphs) for m in model.specialists]

    @property
    def usage(self):
        return self.model.usage

    @staticmethod
    def _write(state, ids, result):
        # The input to block is a gathered copy. Never scatter graph padding.
        for dst, src in zip(state, result, strict=True):
            if dst is not None:
                dst[ids] = src[:len(ids)]

    @torch.no_grad()
    def stream(self, q_hist, v_hist, L_hist, steps, draws=1, types=None, chunk=ex.SIM_CHUNK, seed=0,
               protocol=None, *, z_law=None):
        model = self.model
        history = model.cfg.history_frames
        if min(steps, draws, chunk) < 1 or q_hist.size(1) != history or z_law is not None:
            raise ValueError("Expected a complete single-law prefix and positive rollout dimensions")
        if protocol is None:
            protocol = getattr(model, "checkpoint_protocol", None)
        if self.usage.size(0) != math.ceil(steps/ex.SIM_CHUNK):
            model.reset_usage(steps)

        def repeat(x):
            return x.repeat_interleave(draws, dim=0) if draws > 1 else x

        p = repeat(controls(protocol, q_hist))
        prefix = tuple(map(repeat, (q_hist, v_hist, box_sides(L_hist, q_hist))))
        b, _, n, _ = prefix[0].shape
        ref = prefix[2][:, 0]
        if types is not None:
            types = repeat(torch.as_tensor(types, device=q_hist.device).expand(len(q_hist), n))
        rng = torch.Generator(device=q_hist.device).manual_seed(seed)
        ema = model.router(*prefix, p).softmax(-1)
        route = ema.argmax(-1)
        state = model.initialize(*prefix, types=types, protocol=p, l_ref=ref, route=route).state
        last_change, switches = torch.zeros_like(route), torch.zeros_like(route)
        groups = _groups(route, model.num_specialists)
        width = math.ceil(b/model.num_specialists) if self.graphs and q_hist.is_cuda else b

        for first in range(0, steps, chunk):
            size = min(chunk, steps-first)
            output = tuple(x.new_empty(b, size, *x.shape[2:]) for x in prefix)
            pos = 0
            while pos < size:
                frame = first+pos
                if frame and frame % self.check_every == 0 and self.max_switches:
                    ema.lerp_(model.router(*prefix, p).softmax(-1), .5)
                    best, candidate = ema.max(1)
                    margin = best-ema.gather(1, route[:, None]).squeeze(1)
                    change = ((margin > self.hysteresis) & (frame-last_change >= self.min_dwell_frames)
                              & (switches < self.max_switches))
                    rows = change.nonzero().flatten()
                    if len(rows):
                        route[rows] = candidate[rows]
                        last_change[rows] = frame
                        switches[rows] += 1
                        model.switch_count.add_(len(rows))
                        tags = state.types[rows] if state.types is not None else None
                        reset = model.initialize(*(x[rows] for x in prefix), types=tags, protocol=p[rows],
                                                 l_ref=ref[rows], route=route[rows])
                        self._write(state, rows, reset.state)
                        groups = _groups(route, model.num_specialists)

                # Neither output chunking nor graph batching sets the decision clock.
                span = min(size-pos, self.check_every-frame % self.check_every)
                for t in range(frame+(-frame % ex.SIM_CHUNK), frame+span, ex.SIM_CHUNK):
                    self.usage[t//ex.SIM_CHUNK].scatter_add_(0, route, torch.ones_like(route))
                noise = q_hist.new_empty(span, b, n+1, model.noise_width)
                for eps in noise:
                    eps.normal_(generator=rng)
                for k, group in groups:
                    for ids in group.split(width):
                        take = ids
                        if self.graphs and q_hist.is_cuda and len(ids) < width:
                            take = torch.cat((ids, ids[-1:].expand(width-len(ids))))
                        block = self.members[k].block if span == chunk else self.members[k]._run
                        end, *frames = block(state.select(take), noise[:, take], p[take], None)
                        self._write(state, ids, end)
                        for dst, src in zip(output, frames, strict=True):
                            dst[ids, pos:pos+span] = src[:len(ids)]
                prefix = tuple(torch.cat((x, y[:, pos:pos+span]), 1)[:, -history:]
                               for x, y in zip(prefix, output, strict=True))
                pos += span
            if not torch.stack([x.isfinite().all() for x in output]).all():
                raise FloatingPointError("Nonfinite trajectory")
            yield output


@torch.no_grad()
def sinkhorn(losses, tau=.30, iterations=5):
    """Balanced responsibilities with unit row mass and B/K mass per column."""
    if losses.ndim != 2 or not losses.numel() or tau <= 0 or iterations < 1:
        raise ValueError("Expected a nonempty loss matrix and positive temperature and iteration count")
    b, k = losses.shape
    log_r = -(losses-losses.amin(1, keepdim=True))/tau
    for _ in range(iterations):
        log_r = log_r-log_r.logsumexp(1, keepdim=True)
        log_r = log_r-log_r.logsumexp(0, keepdim=True)+math.log(b/k)
    # Round off the remaining marginal error even for very sharp costs. Only
    # excess column mass is moved, keeping each observation's total unchanged.
    r = log_r.softmax(1)
    target = b/k
    keep = (target/r.sum(0).clamp_min(torch.finfo(r.dtype).tiny)).clamp_max(1)
    excess = (r*(1-keep)).sum(1, keepdim=True)
    r = r*keep
    missing = (target-r.sum(0)).clamp_min(0)
    return r+excess*(missing/missing.sum().clamp_min(torch.finfo(r.dtype).tiny))


def _viterbi(cost, penalty, dwell):
    """Exact minimum over 1..K contiguous runs, each at least dwell blocks.

    dp[r,t,p] ends r runs at boundary t of trajectory p. Adjacent runs
    with equal labels are dominated by their merge for positive penalties.
    """
    parents, steps, k = cost.shape
    limit = min(k, steps//dwell)
    sums = np.zeros((steps+1, parents, k))
    sums[1:] = cost.transpose(1, 0, 2).cumsum(0)
    dp = np.full((limit+1, steps+1, parents), np.inf)
    links = np.zeros_like(dp, dtype=np.int64)
    dp[0, 0] = 0.
    rows = np.arange(parents)
    for runs in range(1, limit+1):
        for stop in range(runs*dwell, steps+1):
            # All legal starts and current labels, vectorized over trajectories.
            n = stop-dwell+1
            scores = dp[runs-1, :n, :, None]+sums[stop]-sums[:n]
            scores = scores.transpose(1, 0, 2).reshape(parents, n*k)
            choice = scores.argmin(1)
            links[runs, stop] = choice
            dp[runs, stop] = scores[rows, choice]+(penalty if runs > 1 else 0.)
    paths = np.empty((parents, steps), dtype=np.int64)
    for p, runs in enumerate(dp[:, steps].argmin(0)):
        stop = steps
        for r in range(runs, 0, -1):
            start, label = divmod(links[r, stop, p], k)
            paths[p, start:stop] = label
            stop = start
    return paths


def _quota_path(cost, counts):
    """Minimum-cost order of contiguous runs with prescribed integer sizes."""
    sums = np.vstack((np.zeros(cost.shape[1]), cost.cumsum(0)))

    @lru_cache(None)
    def solve(left):
        if not left:
            return 0., ()
        stop = sum(counts[i] for i in left)
        def end_with(i):
            value, order = solve(left-{i})
            return value+sums[stop, i]-sums[stop-counts[i], i], order+(i,)
        return min(map(end_with, left))

    _, order = solve(frozenset(np.flatnonzero(counts)))
    return np.repeat(order, counts[list(order)])


def _repair_ties(cost, paths, dwell):
    # Discrete dual optima can jump over the target (e.g. identical parents).
    # Transfer the cheapest surplus units, then refit only affected paths.
    k = cost.shape[-1]
    result = paths.copy()
    counts = np.bincount(paths.ravel(), minlength=k)
    target = np.full(k, paths.size//k)
    target[np.argsort(-counts)[:paths.size % k]] += 1
    while (counts < target).any():
        dest = (target-counts).argmax()
        delta = cost[..., dest]-np.take_along_axis(cost, result[..., None], -1)[..., 0]
        delta[(counts <= target)[result]] = np.inf
        index = np.unravel_index(delta.argmin(), delta.shape)
        counts[result[index]] -= 1
        counts[dest] += 1
        result[index] = dest
    original = np.stack([np.bincount(row, minlength=k) for row in paths])
    quotas = np.stack([np.bincount(row, minlength=k) for row in result])
    # An isolated reassignment must not create a one-block regime. Exchange
    # units between parents, preserving both margins. Each exchange reduces
    # the total deficit below dwell, including empty cells.
    while ((quotas > 0) & (quotas < dwell)).any():
        p, i = np.argwhere((quotas > 0) & (quotas < dwell))[0]
        q = quotas[:, i].argmax()
        j = quotas[p].argmax()
        quotas[p, i] += 1
        quotas[q, i] -= 1
        quotas[p, j] -= 1
        quotas[q, j] += 1
    result = paths.copy()
    for p in np.flatnonzero((quotas != original).any(1)):
        result[p] = _quota_path(cost[p], quotas[p])
    return result


@torch.no_grad()
def balanced_viterbi(cost, switch_penalty=1., iterations=40):
    """Dual prices balance globally, while each Viterbi path has at most K-1 changes."""
    if cost.ndim != 3 or not cost.numel() or iterations < 1 or switch_penalty < 0:
        raise ValueError("Expected finite [parents, blocks, specialists] costs and a valid switch budget")
    x = cost.detach().to(device="cpu", dtype=torch.float64).numpy()
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite regime costs")
    p, s, k = x.shape
    # Remove common loss and initialize prices at each member's mean offset.
    x = x-x.mean(2, keepdims=True)
    x -= x.mean((0, 1))
    x /= max(x.std(), 1e-12)
    target = p*s/k
    dwell = max(1, s//(k+1))
    bias = np.zeros(k)
    best = None
    for i in range(iterations):
        paths = _viterbi(x-bias, switch_penalty, dwell)
        counts = np.bincount(paths.ravel(), minlength=k)
        error = np.abs(counts-target).max()
        value = np.take_along_axis(x, paths[..., None], -1).sum()
        value += switch_penalty*np.count_nonzero(np.diff(paths, axis=1))
        if best is None or (error, value) < best[:2]:
            best = error, value, paths
        if error <= max(.05*target, .5) or not x.any():
            break
        bias += (1-counts/target)/math.sqrt(i+1)
    error, _, paths = best
    # With five members even a single missing block violates the 20% floor.
    floor = min(math.ceil(.2*p*s), math.floor(target))
    if error > .2*target or np.bincount(paths.ravel(), minlength=k).min() < floor:
        paths = _repair_ties(x, paths, dwell)
    return torch.as_tensor(paths, device=cost.device)


class _Competition:
    """Refresh global regime paths periodically, then sample within their blocks."""
    def __init__(self, args):
        self.args = args

    def buffer(self, model):
        k = model.num_specialists
        self.shares = [f"winner_{i}" for i in range(k)]
        return ex._StepBuffer(model, ["router_ce", "router_acc", *self.shares], observations=4*k)

    @torch.no_grad()
    def _segment(self, model, read_windows, scales, row):
        dist, ddp, rank, world = ex._ddp_info()
        parents, blocks = self.labels.shape
        k, h = model.num_specialists, row["archive_frames"]
        # One centered forecast per block, shared innovations for every member.
        costs = scales[0].new_zeros(parents*blocks, k)
        local = np.array_split(np.arange(len(costs)), world)[rank]
        centers = (self.edges[1:]+self.edges[:-1]-h)//2
        micro = row["micro_batch"]
        for lo in range(0, len(local), micro):
            flat = local[lo:lo+micro]
            prefix, p, _, target = read_windows(flat//blocks, centers[flat % blocks], h)
            noise = p.new_empty(2, h, len(flat), prefix[0].size(2)+1, model.noise_width).normal_()
            for i, member in enumerate(model.specialists):
                state = member.initialize(*prefix, protocol=p)
                costs[flat[0]:flat[-1]+1, i] = phase_loss(
                    member, state, target, scales, p, noise=noise, per_window=True, checkpointed=False)
        if ddp:
            # Disjoint rows, including ranks with no representatives.
            dist.all_reduce(costs)
        costs = costs.view(parents, blocks, k)
        if not costs.isfinite().all():
            row["segmentation_skipped_nonfinite"] = True
            return
        self.labels = balanced_viterbi(costs.cpu()).numpy()

    def sample(self, model, read_windows, rng, parents, duration, scales, row):
        k, h = model.num_specialists, row["archive_frames"]
        if row["update"] == 1:
            # Every block must fit even the longest scheduled forecast.
            blocks = min(duration//model.cfg.max_h, max(15, math.ceil(duration/64)))
            self.edges = np.arange(blocks+1)*duration//blocks
            # Interleaving parents distributes remainders for very small banks.
            self.labels = np.arange(parents*blocks).reshape(blocks, parents).T*k//(parents*blocks)
        elif row["update"] % 15 == 0:
            self._segment(model, read_windows, scales, row)

        blocks = self.labels.shape[1]
        counts = np.bincount(self.labels.ravel(), minlength=k)
        row.update(macro_blocks=blocks, macro_block_frames=np.diff(self.edges).tolist(),
                   macro_block_ps=(np.diff(self.edges)*STEP_PS).tolist(),
                   regime_shares=(counts/self.labels.size).tolist(),
                   mean_training_switches=float((np.diff(self.labels, axis=1) != 0).sum(1).mean()))
        # Stratify the global draw before sharding. Each rank sees the same
        # parents and starts for the archive, live forks and continuation tasks.
        active = rng.permutation(np.flatnonzero(counts))
        self.winners = np.resize(active, row["batch"])
        chosen = np.empty(row["batch"], dtype=np.int64)
        for i in active:
            take = self.winners == i
            chosen[take] = rng.choice(np.flatnonzero(self.labels.ravel() == i), take.sum())
        ids, block = np.divmod(chosen, blocks)
        starts = rng.integers(self.edges[block], self.edges[block+1]-h+1)
        return ids, starts

    def archive(self, model, bucket, windows, shard, scales, row, checkpointed):
        batch, micro, h = row["batch"], row["micro_batch"], row["archive_frames"]
        winners = self.winners[shard]
        for i, member in enumerate(model.specialists):
            ids = shard[winners == i]
            for lo in range(0, len(ids), micro):
                take = ids[lo:lo+micro]
                prefix, p, _, target = windows(take, h)
                logits = model.router(*prefix, p)
                ce = -logits.log_softmax(1)[:, i].sum()/batch
                bucket.record("router_ce", ce)
                bucket.record("router_acc", (logits.argmax(1) == i).sum()/batch)
                state = member.initialize(*prefix, protocol=p)
                weight = len(take)/batch
                loss = phase_loss(member, state, target, scales, p, checkpointed=checkpointed)
                bucket.record(self.shares[i], p.new_tensor(weight))
                bucket.record("archive", loss, weight)
                if member.cfg.experts > 1:
                    balance = member.moe_balance_loss()
                    bucket.record("moe_balance", balance, weight)
                    loss = loss+.01*balance
                bucket.backward(weight*loss+ce)

    def live_context(self, model):
        # A router produces small irregular sub-batches. Keep backward replay
        # eager as well to avoid specializing static kernels on each size.
        stack = ExitStack()
        for member in model.specialists:
            stack.enter_context(ex._eager_for_partial_batch(member, True))
        return stack

    def live(self, model, handoff, p, a, b, probe_a, probe_b, scales, checkpointed):
        # Carry each specialist's sufficient statistics through the main gradient SUM.
        stats = p.new_zeros(model.num_specialists, 4)
        loss = p.new_zeros(())
        for i, ids in _groups(handoff.route, model.num_specialists):
            weight = len(ids)/len(p)
            live, observed = phase_loss(
                model.specialists[i], handoff.state.select(ids), a.select(ids), scales, p[ids],
                paired=b.select(ids), probe_substeps=self.args.probe_substeps,
                probe_target=None if probe_a is None else probe_a.select(ids),
                probe_paired=None if probe_b is None else probe_b.select(ids),
                checkpointed=checkpointed, defer_ema=True)
            loss = loss+weight*live
            stats[i, :3] = weight*observed
            stats[i, 3] = weight
        return loss, stats.flatten()

    def finish(self, model, bucket, metrics, row, update_spread):
        row.update(router_acc=metrics.pop("router_acc"), router_ce=metrics["router_ce"],
                   specialist_shares=[metrics.pop(name) for name in self.shares])
        if update_spread:
            stats = bucket.observed.view(-1, 4)
            for i, member in enumerate(model.specialists):
                if bucket.host_observed[4*i+3] > 0:
                    member.update_spread_(stats[i, :3]/stats[i, 3])


def train(data, model, oracle, args, device):
    audit, training, rows = ex.train(data, model, oracle, args, device, competition=_Competition(args))
    acc = [row["router_acc"] for row in rows if "update" in row and not row.get("skipped_nonfinite")]
    model.router_accuracy = sum(acc)/len(acc) if acc else None
    return audit, training, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_subparsers(dest="command", required=True).add_parser("run-clean476")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--gpu", type=int, default=0, help="CUDA index, -1 for offline CPU runs")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--eval-batch", type=int, default=64)
    run.add_argument("--num-specialists", type=int, default=3)
    ex.add_run_options(run, "clean476")
    args = parser.parse_args(argv)
    ex.validate_args(parser, args)
    if args.multi_law:
        parser.error("Piecewise OTP requires single-law specialists")
    def build(cfg):
        return PiecewiseEnsembleOperator(cfg, args.num_specialists, args.seed)
    return ex.run_bank(args, model_factory=build, fit=train)


if __name__ == "__main__":
    main()
