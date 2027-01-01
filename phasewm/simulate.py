"""Stream physical particle trajectories from a fixed observed prefix."""
from dataclasses import fields
import torch

from .config import PhaseConfig, PhaseState, ProtocolControl, box_sides, controls, state_to_physical
from .model import PhaseOperator

LEGACY_ROUTING_KEY = "experts"


def checkpoint_config(config):
    """Keep supported settings from monolithic checkpoints across format revisions."""
    if config.get(LEGACY_ROUTING_KEY, 1) != 1:
        raise ValueError("Unsupported multi-expert checkpoint, expected experts == 1")
    return PhaseConfig(**{f.name: config[f.name] for f in fields(PhaseConfig) if f.name in config})


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    if "piecewise_meta" in ck or not str(ck.get("version", "")).startswith(("8.3", "v8.3")):
        raise ValueError("Expected a monolithic PhaseWM v8.3 checkpoint")
    model = PhaseOperator(checkpoint_config(ck["config"]))
    model.load_state_dict(ck["model"])
    model.checkpoint_protocol = ProtocolControl(**ck["protocol"]) if "protocol" in ck else None
    return model.to(device).eval()


class PhaseSimulator:
    def __init__(self, model, graphs: bool = True):
        self.model = model.eval()
        self.graphs = graphs
        self.graph = self.key = None

    def _run(self, s, noise, p, z):
        frames = []
        for eps in noise:
            s = self.model.step(s, p, eps, z)
            frames.append(state_to_physical(s))
        return s, *(torch.stack(xs, 1) for xs in zip(*frames))

    @torch.no_grad()
    def block(self, s, noise, p, z=None):
        """Replay a fixed-size chunk, refreshing every prefix-specific input."""
        if not (self.graphs and s.q.is_cuda and s.q.size(1) <= 16384):
            return self._run(s, noise, p, z)
        tensors = (*s, noise, p, z)
        key = (torch.is_inference_mode_enabled(), noise.device,
               tuple(None if x is None else (x.shape, x.dtype) for x in tensors))
        with torch.cuda.device(noise.device):
            if self.key != key:
                # Release the previous graph's private memory pool before warmup.
                self.key = self.graph = self.out = None
                self.inputs = tuple(None if x is None else x.clone(memory_format=torch.contiguous_format)
                                    for x in tensors)
                args = (PhaseState(*self.inputs[:len(s)]), *self.inputs[len(s):])
                stream = torch.cuda.Stream(device=noise.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self._run(*args)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.out = self._run(*args)
                self.key = key
            else:
                for dst, src in zip(self.inputs, tensors):
                    if src is not None:
                        dst.copy_(src)
            self.graph.replay()
            # Neither yielded frames nor the next state may alias replay storage.
            state = PhaseState(*(None if x is None else x.clone() for x in self.out[0]))
            return state, *(x.clone() for x in self.out[1:])

    @torch.no_grad()
    def stream(self, q_hist, v_hist, L_hist, steps, draws=1, types=None, chunk=16, seed=0, protocol=None,
               *, z_law=None):
        if min(steps, draws, chunk) < 1:
            raise ValueError("Expected positive steps, draws and chunk size")
        model = self.model
        if protocol is None:
            protocol = getattr(model, "checkpoint_protocol", None)
        p = controls(protocol, q_hist)
        box = box_sides(L_hist, q_hist)
        n = q_hist.size(-2)
        if types is not None:
            types = torch.as_tensor(types, device=q_hist.device).expand(len(q_hist), n)

        def repeat(x):
            return x.repeat_interleave(draws, dim=0) if x is not None else None

        # All replicas of one prefix share its code and external controls.
        if z_law is not None:
            z_law = torch.as_tensor(z_law, device=q_hist.device, dtype=q_hist.dtype)
            b, d = len(q_hist), model.cfg.z_law_dim
            if z_law.shape not in ((d,), (1, d), (b, d)):
                raise ValueError(f"Expected a law code of width {d} or one per prefix")
            z = repeat(z_law.expand(b, d))
        else:
            z = repeat(model.encode_law(q_hist, v_hist, box, p)) if model.cfg.multi_law else None
        p = repeat(p)
        state = model.initialize(repeat(q_hist), repeat(v_hist), repeat(box), repeat(types), protocol=p)
        rng = torch.Generator(device=state.q.device).manual_seed(seed)
        for start in range(0, steps, chunk):
            size = min(chunk, steps-start)
            noise = state.q.new_empty(size, len(state.q), n+1, model.noise_width)
            # Per-frame draws keep a fixed seed invariant to chunk boundaries.
            for eps in noise:
                eps.normal_(generator=rng)
            run = self.block if size == chunk else self._run
            state, q, v, length = run(state, noise, p, z)
            if not (q.isfinite().all() & v.isfinite().all() & length.isfinite().all()):
                raise FloatingPointError("Nonfinite trajectory")
            yield q, v, length

    def __call__(self, *args, **kwargs):
        return tuple(torch.cat(xs, 1) for xs in zip(*self.stream(*args, **kwargs)))


def chunked_rollout(model, q_hist, v_hist, L_hist, steps, draws=1, types=None, chunk=16, seed=0,
                    *, graphs=True, stream=False, simulator=None, protocol=None, z_law=None):
    sim = simulator or PhaseSimulator(model, graphs)
    run = sim.stream if stream else sim
    return run(q_hist, v_hist, L_hist, steps, draws, types, chunk, seed, protocol, z_law=z_law)
