"""Streaming simulation from physical [B,17,N,3] histories."""
import torch
from .state import ParticleState, physical, type_batch
from .replay import philox_noise


class LagrangianSimulator:
    def __init__(self, model, graphs=True):
        self.model = model.eval()
        self.graphs = graphs and model.fast
        self.graph = None
        self.key = None

    def _run(self, s, noise):
        frames = []
        for field in noise:
            s = self.model.step(s, field)[0]
            frames.append(physical(s))
        return s, *(torch.stack(a, 1) for a in zip(*frames))

    @torch.no_grad()
    def block(self, s, noise):
        if not (self.graphs and noise.is_cuda and s.q.size(1) <= 16384):
            return self._run(s, noise)
        key = (noise.shape, noise.device, s.types is not None)
        if key != self.key:
            self.inputs = ParticleState(*(None if x is None else x.contiguous().clone() for x in s))
            self.field = noise.clone()
            stream = torch.cuda.Stream(device=noise.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._run(self.inputs, self.field)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self._run(self.inputs, self.field)
            self.key = key
        for dst, src in zip(self.inputs, s):
            if src is not None:
                dst.copy_(src)
        self.field.copy_(noise)
        self.graph.replay()
        state = ParticleState(*(None if x is None else x.clone() for x in self.out[0]))
        return state, *(x.clone() for x in self.out[1:])

    def stream(self, q_hist, v_hist, L_hist, steps, draws=1, types=None, chunk=16, seed=0):
        if min(steps, draws, chunk) < 1:
            raise ValueError("Expected positive steps, draws and chunk size")
        tags = type_batch(types, q_hist)
        def repeat(x):
            return x.repeat_interleave(draws, dim=0) if x is not None else None
        b, n = len(q_hist)*draws, q_hist.size(2)
        with torch.no_grad():
            eps = philox_noise(seed, (b, n, 64), q_hist.device)
            s = self.model.initialize(*map(repeat, (q_hist, v_hist, L_hist, tags)), noise=eps)[0]
        for j, start in enumerate(range(0, steps, chunk)):
            size = min(chunk, steps-start)
            noise = philox_noise(seed+j+1, (size, b, n+1, self.model.noise_width), q_hist.device)
            with torch.no_grad():
                run = self.block if size == chunk else self._run
                s, q, v, L = run(s, noise)
                if not all(x.isfinite().all() for x in (q, v, L)):
                    raise FloatingPointError("Nonfinite trajectory")
            yield q, v, L

    def __call__(self, *args, **kwargs):
        return tuple(torch.cat(a, 1) for a in zip(*self.stream(*args, **kwargs)))


def chunked_rollout(model, q_hist, v_hist, L_hist, steps, draws=1, types=None, chunk=16, seed=0,
                    *, graphs=True, stream=False, simulator=None):
    sim = simulator or LagrangianSimulator(model, graphs)
    run = sim.stream if stream else sim
    return run(q_hist, v_hist, L_hist, steps, draws, types, chunk, seed)
