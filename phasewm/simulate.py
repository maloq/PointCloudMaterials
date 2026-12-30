"""Stream physical particle trajectories from a fixed observed prefix."""
import torch

from .config import PhaseConfig, ProtocolControl, box_sides, controls, state_to_physical
from .model import PhaseOperator


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    if not str(ck.get("version", "")).startswith(("8.3", "v8.3")):
        raise ValueError("Expected a PhaseWM v8.3 checkpoint")
    model = PhaseOperator(PhaseConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.checkpoint_protocol = ProtocolControl(**ck["protocol"]) if "protocol" in ck else None
    return model.to(device).eval()


class PhaseSimulator:
    def __init__(self, model):
        self.model = model.eval()

    @torch.no_grad()
    def stream(self, q_hist, v_hist, L_hist, steps, draws=1, types=None, chunk=16, seed=0, protocol=None):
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
        z = repeat(model.encode_law(q_hist, v_hist, box, p)) if model.cfg.multi_law else None
        p = repeat(p)
        state = model.initialize(repeat(q_hist), repeat(v_hist), repeat(box), repeat(types), protocol=p)
        rng = torch.Generator(device=state.q.device).manual_seed(seed)
        for start in range(0, steps, chunk):
            frames = []
            for _ in range(min(chunk, steps-start)):
                noise = state.q.new_empty(len(state.q), n+1, model.noise_width).normal_(generator=rng)
                state = model.step(state, p, noise, z)
                frames.append(state_to_physical(state))
            block = tuple(torch.stack(xs, 1) for xs in zip(*frames))
            if not all(x.isfinite().all() for x in block):
                raise FloatingPointError("Nonfinite trajectory")
            yield block

    def __call__(self, *args, **kwargs):
        return tuple(torch.cat(xs, 1) for xs in zip(*self.stream(*args, **kwargs)))


def chunked_rollout(model, q_hist, v_hist, L_hist, steps, draws=1, types=None, chunk=16, seed=0,
                    *, stream=False, simulator=None, protocol=None):
    sim = simulator or PhaseSimulator(model)
    run = sim.stream if stream else sim
    return run(q_hist, v_hist, L_hist, steps, draws, types, chunk, seed, protocol)
