"""Fixed-size forward/backward CUDA graphs with continuation state, never truth resets."""

from contextlib import nullcontext

import torch

from . import HISTORY
from .loss import start, loss_block
from .model import State
from .multiscale import MemoryAtom
from .replay import replay
from .trajectory import TrajectoryAtom, path_loss


class Block:
    """One gradient accumulation. Input and output buffers never alias on replay."""

    def __init__(self, model, batch, n, length, first, graphs=True, amp=True):
        self.model = model
        self.objective = path_loss if isinstance(model, TrajectoryAtom) else loss_block
        dev = next(model.parameters()).device
        self.first = first
        self.amp = amp and dev.type == "cuda"
        self.graphs = graphs and dev.type == "cuda"
        self.graph = None
        self.calls = 0

        def buf(*dims):
            return torch.empty(*dims, device=dev)

        self.origin = buf(batch, n + 1, 6)
        self.truth = buf(batch, length + 1, n + 1, 6)
        self.age = buf(length)
        self.noise = buf(length, 2 * batch, n + 1, 6)
        if first:
            self.prefix = buf(batch, HISTORY + 1, n + 1, 6)
            self.species = buf(batch)
        else:
            self.state = State(
                *(buf(2 * batch, n, c) for c in (3, 3, model.width, 3)),
                *(buf(2 * batch, 1, 1) for _ in range(5)),
            )

    def compute(self):
        with torch.autocast("cuda", dtype=torch.bfloat16) if self.amp else nullcontext():
            s = start(self.model, self.prefix, self.species) if self.first else self.state
            z, stats = self.objective(self.model, s, self.truth, self.origin, self.age, self.noise)
        stats[0].backward()
        return z.detach(), stats.detach()

    def __call__(self, history, species, truth, age, state, noise=None):
        self.origin.copy_(history[:, -1])
        self.truth.copy_(truth)
        self.age.copy_(age)
        if self.first:
            self.prefix.copy_(history)
            self.species.copy_(species)
        else:
            for a, b in zip(self.state, state, strict=True):
                a.copy_(b)
        if noise is None:
            self.noise.normal_()
        else:
            self.noise.copy_(noise)
        self.calls += 1
        if not self.graphs or self.calls <= 3:
            return self.compute()
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.compute()
        self.graph.replay()
        return self.out


class Engine:
    """Truncate only the backward graph between blocks. Preserve the full forward path."""

    def __init__(self, model, batch, n, block=16, graphs=True, amp=True):
        self.model = model
        self.batch = batch
        self.n = n
        self.block = block
        self.graphs = graphs
        self.amp = amp
        self.blocks = {}
        self.params = list(model.parameters())
        # Fixed addresses are shared by all captured graphs and the fused optimizer.
        for p in self.params:
            p.grad = torch.zeros_like(p)
        self.grads = [p.grad for p in self.params]

    def __call__(self, x, species, noise=None):
        b, frames, nodes, _ = x.shape
        horizon = frames - HISTORY - 1
        if (
            b != self.batch
            or horizon <= 0
            or nodes != self.n + 1
            or (noise is not None and len(noise) != horizon)
        ):
            raise ValueError("Invalid training window")
        segment = min(self.block, horizon)
        if horizon % segment:
            raise ValueError("Horizon must be a multiple of the gradient block")
        torch._foreach_zero_(self.grads)
        if isinstance(self.model, MemoryAtom):
            return replay(self, x, species, noise, segment)
        times = torch.arange(1, horizon + 1, device=x.device, dtype=torch.float32)
        rows = []
        z = None
        for offset in range(0, horizon, segment):
            key = segment, offset == 0
            if key not in self.blocks:
                self.blocks[key] = Block(self.model, b, self.n, *key, self.graphs, self.amp)
            end = offset + segment
            z, stats = self.blocks[key](
                x[:, : HISTORY + 1],
                species,
                x[:, HISTORY + offset : HISTORY + end + 1],
                times[offset:end],
                z,
                None if noise is None else noise[offset:end],
            )
            rows.append(stats.clone())
        if len(rows) > 1:
            torch._foreach_mul_(self.grads, 1.0 / len(rows))
        return torch.stack(rows).mean(0), z

    def summary(self):
        labels = ("forward", "backward") if isinstance(self.model, MemoryAtom) else ("continue", "start")
        return {
            f"{t}-{labels[first]}": b.calls
            for (t, first), b in self.blocks.items()
            if b.graph is not None
        }
