"""Checkpointed free trajectories with reproducible block noise and optional CUDA graphs."""
import copy
import warnings

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .state import ParticleState
from .model import Rollout


def philox_noise(seed, shape, device, dtype=torch.float32):
    """Private device generator (Philox on CUDA). No mutation of the training RNG."""
    gen = torch.Generator(device=device).manual_seed(int(seed) % (1 << 64))
    return torch.randn(shape, generator=gen, device=device, dtype=dtype)


class _Block(nn.Module):
    def __init__(self, model, typed, detach_geom, return_psr):
        super().__init__()
        self.model = model
        self.typed = typed
        self.detach_geom = detach_geom
        self.return_psr = return_psr

    def forward(self, *args):
        *values, noise = args
        if not self.typed:
            values.insert(9, None)
        out = self.model.unroll(ParticleState(*values), len(noise), noise, self.return_psr,
                                detach_geom=self.detach_geom)
        return (*out.state[:7], out.path, out.kl, out.rate, *out[4:]) if self.return_psr else (
            *out.state[:7], out.path, out.kl, out.rate)


class _CapturedBlock:
    """Two device programs sharing static inputs, but no live autograd leaves.

    The reverse program recomputes the block before taking its VJP. Thus multiple
    outstanding forwards can share the same scratch, even with retain_graph=True.
    """
    def __init__(self, wrapper, args):
        device = args[-1].device
        torch.cuda.synchronize(device)
        with torch.cuda.device(device), torch.no_grad():
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                # Construct every differentiable leaf on the capture stream. In
                # particular, current may already have a live prefix AccumulateGrad.
                self.module = copy.deepcopy(wrapper)
                self.params = tuple(self.module.parameters())
                self.inputs = tuple(x.detach().contiguous().clone().requires_grad_(x.requires_grad)
                                    for x in args)
                sample = self.module(*self.inputs)
                self.cotangents = tuple(torch.zeros_like(x) for x in sample)
                del sample
                for _ in range(2):
                    self.module(*self.inputs)
                    self._vjp()
            torch.cuda.synchronize(device)
            self.forward_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.forward_graph, stream=stream):
                self.outputs = self.module(*self.inputs)
            self.backward_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.backward_graph, stream=stream):
                self.grads = self._vjp()
            torch.cuda.synchronize(device)

    @torch.enable_grad()
    def _vjp(self):
        outputs = self.module(*self.inputs)
        leaves = self.inputs + self.params
        active = [x for x in leaves if x.requires_grad]
        pairs = [(y, g) for y, g in zip(outputs, self.cotangents) if y.requires_grad]
        if not active or not pairs:
            return (None,) * len(leaves)
        ys, dy = zip(*pairs)
        grads = iter(torch.autograd.grad(ys, active, dy, allow_unused=True))
        return tuple(next(grads) if x.requires_grad else None for x in leaves)

    @torch.no_grad()
    def load(self, args):
        # Refresh the private weights after optimizer updates. copy_ never connects
        # the caller's parameters to the autograd graph used during capture.
        for dst, src in zip(self.inputs + self.params, args, strict=True):
            dst.copy_(src)


class _Replay(torch.autograd.Function):
    """Route VJPs back to the caller's state and parameters on its own stream."""
    @staticmethod
    def forward(ctx, graph, seed, *args):
        ctx.graph = graph
        ctx.seed = seed
        ctx.set_materialize_grads(False)
        # A seeded checkpoint holds no noise field. Saving the parameters also
        # gives autograd its usual version check if weights change before backward.
        i = len(graph.inputs) - 1
        ctx.save_for_backward(*args[:i], args[i] if seed is None else None, *args[i+1:])
        graph.load(args)
        graph.forward_graph.replay()
        return tuple(x.clone() for x in graph.outputs)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *cotangents):
        graph = ctx.graph
        args = list(ctx.saved_tensors)
        if ctx.seed is not None:
            noise = graph.inputs[-1]
            args[len(graph.inputs)-1] = philox_noise(ctx.seed, noise.shape, noise.device, noise.dtype)
        graph.load(args)
        for dst, src in zip(graph.cotangents, cotangents, strict=True):
            if src is None:
                dst.zero_()
            else:
                dst.copy_(src)
        graph.backward_graph.replay()
        # Neither the next block nor a later optimizer update may alias these.
        return (None, None, *(None if g is None else g.clone() for g in graph.grads))


class ReplaySegment:
    """One reusable fixed-shape CUDA forward/VJP pair, or an eager reference block."""
    def __init__(self, model, graphs=True, detach_geom=True, return_psr=False):
        self.model, self.graphs = model, graphs
        self.detach_geom, self.return_psr = detach_geom, return_psr
        self.graph = self.signature = None

    def _capture(self, state, args, params):
        key = (tuple((x.shape, x.requires_grad, x.dtype, x.device) for x in args),
               tuple(p.requires_grad for p in params))
        if key != self.signature:
            wrapper = _Block(self.model, state.types is not None, self.detach_geom, self.return_psr)
            try:
                self.graph = _CapturedBlock(wrapper, args)
            except RuntimeError as err:
                self.graphs = False
                self.graph = self.signature = None
                warnings.warn(f"CUDA replay capture failed, using eager blocks: {err}",
                              RuntimeWarning, stacklevel=3)
                return
            self.signature = key

    def __call__(self, state, noise, anchors=None, observe=None, *, seed=None):
        if noise.is_cuda and self.graphs and self.model.fast and state.q.size(1) <= 16384:
            args = (*(x for x in state if x is not None), noise)
            params = tuple(self.model.parameters())
            self._capture(state, args, params)
            if self.graph is not None:
                out = _Replay.apply(self.graph, seed, *args, *params)
                return self._unpack(state, out, anchors, observe)
        return self.model.unroll(state, len(noise), noise, self.return_psr,
                                 detach_geom=self.detach_geom, anchors=anchors, observe=observe)

    def _unpack(self, state, out, anchors, observe):
        end = ParticleState(*out[:7], *state[7:])
        def select(x, ids):
            if ids is None:
                return x
            indices = [i for i in range(x.size(1)) if i in ids]
            return x[:, indices] if indices else None
        pred = select(out[10], anchors) if self.return_psr else None
        obs = select(out[11], observe) if self.return_psr else None
        return Rollout(end, *out[7:10], pred, obs)


def _clip(h, limit):
    if limit and h.requires_grad:
        h = h.view_as(h)
        h.register_hook(lambda grad: grad * (limit / grad.norm().clamp_min(limit)))
    return h


def replay_rollout(model, s0, truth_or_horizon, segment=16, use_philox_seeds=True,
                   grad_h_clip=1., noise=None, *, seed=0, return_psr=False,
                   detach_geom=True, graphs=True, anchors=None, observe=None, cache=None):
    """Return a differentiable Rollout. Only target length is read, never future values.

    Like unroll, truncate geometric feedback at every transition by default.
    For complete physical Jacobians set detach_geom=False and grad_h_clip=0.
    """
    steps = truth_or_horizon if isinstance(truth_or_horizon, int) else truth_or_horizon.size(1)
    if segment < 1 or steps < 1 or (noise is not None and len(noise) != steps):
        raise ValueError("Invalid replay length")
    state = s0
    pieces = [[] for _ in range(5)]
    if cache is None:
        cache = {}
    for start in range(0, steps, segment):
        size = min(segment, steps-start)
        shape = (size, len(state.q), state.q.size(1)+1, model.noise_width)
        block_seed = seed + start//segment
        eps = None if noise is None else noise[start:start+size]
        if eps is None and not use_philox_seeds:
            eps = philox_noise(block_seed, shape, state.q.device)
        def local(indices):
            return None if indices is None else tuple(i-start for i in indices if start <= i < start+size)
        a, o = local(anchors), local(observe)
        key = (shape, state.types is not None, detach_geom, return_psr, graphs)
        if key not in cache:
            cache[key] = ReplaySegment(model, graphs, detach_geom, return_psr)
        block = cache[key]

        def run(*values, block=block, shape=shape, eps=eps, seed=block_seed, a=a, o=o):
            z = ParticleState(*values)
            field = eps if eps is not None else philox_noise(seed, shape, z.q.device)
            result = block(z, field, a, o, seed=seed if eps is None else None)
            return (*result.state[:7], *result[1:])

        # The captured VJP already performs checkpoint recomputation. Eager
        # blocks use non-reentrant checkpointing, including after a failed capture.
        capture = block.graphs and state.q.is_cuda and model.fast and state.q.size(1) <= 16384
        if torch.is_grad_enabled() and not capture:
            flat = checkpoint(run, *state, use_reentrant=False, preserve_rng_state=False)
        else:
            flat = run(*state)
        end = ParticleState(*flat[:7], *state[7:])
        for dest, x in zip(pieces, flat[7:], strict=True):
            if x is not None:
                dest.append(x)
        if start+size < steps:
            state = (end.detach() if detach_geom else end)._replace(h=_clip(end.h, grad_h_clip))
    return Rollout(end, *(torch.cat(xs, 1) if xs else None for xs in pieces))
