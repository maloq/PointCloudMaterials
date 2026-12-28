"""Generate independent atom-resolved paths from observed frames only."""

import torch

from . import HISTORY
from .ib import IBOrderAtom
from .model import State, physical


class Simulator:
    """Replay the same steps used in training. Captured state only ever receives predictions."""

    def __init__(self, model, graphs=True):
        self.model = model.eval()
        self.graphs = graphs and next(model.parameters()).is_cuda
        self.graph = None

    def _next(self, state, noise):
        xyz, vel, cell, errors = [], [], [], []
        for z, bad in self.model.rollout(state, len(noise), noise):
            q, v, b = physical(z)
            xyz.append(q)
            vel.append(v)
            cell.append(b)
            errors.append(bad)
        return (
            z,
            torch.stack(xyz, 1),
            torch.stack(vel, 1),
            torch.stack(cell, 1),
            torch.stack(errors).any(),
        )

    def _capture(self, state, noise):
        self.buffers = State(*(x.clone() for x in state))
        self.eps = noise.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._next(self.buffers, self.eps)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.result = self._next(self.buffers, self.eps)

    def _initialize(self, history, species, g):
        if isinstance(self.model, IBOrderAtom):
            b, _, n, _ = history.shape
            eps = torch.randn((b, n - 1, self.model.width), device=history.device, generator=g)
            return self.model.initialize(history, species, ib_noise=eps)
        return self.model.initialize(history, species)

    @torch.no_grad()
    def __call__(self, history, species, steps, seed):
        if steps < 1:
            raise ValueError("Positive free horizon required")
        g = torch.Generator(device=history.device).manual_seed(seed)
        b, _, n, _ = history.shape
        state = self._initialize(history, species, g)
        qs, vs, ls, errors = [], [], [], []
        for i in range(0, steps, HISTORY):
            length = min(HISTORY, steps - i)
            eps = torch.randn((length, b, n, self.model.noise_width), device=history.device, generator=g)
            if self.graphs and length == HISTORY:
                if self.graph is None or self.eps.shape != eps.shape:
                    self._capture(state, eps)
                for target, source in zip(self.buffers, state, strict=True):
                    target.copy_(source)
                self.eps.copy_(eps)
                self.graph.replay()
                state, q, v, lbox, failed = self.result
                # A later replay overwrites all graph outputs.
                qs.append(q.clone())
                vs.append(v.clone())
                ls.append(lbox.clone())
                errors.append(failed.clone())
            else:
                state, q, v, lbox, failed = self._next(state, eps)
                qs.append(q)
                vs.append(v)
                ls.append(lbox)
                errors.append(failed)
        out = tuple(torch.cat(seq, dim=1) for seq in (qs, vs, ls))
        if torch.stack(errors).any() or any(not x.isfinite().all() for x in out):
            raise FloatingPointError("Nonfinite prediction or neighbor list overflow")
        return out
