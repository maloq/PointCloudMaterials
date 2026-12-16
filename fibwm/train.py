"""One source-only rate-distortion objective. No PTM, class or temperature inputs."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
import math
import os
from pathlib import Path
import warnings

import torch

from . import timing
from .correlation import (correlation_score, spatial_coherence_score,
                          horizon_weights, trajectory_scores)
from .data import FORMAT, load
from .model import Config, WorldModel


def configure_precision(device):
    if torch.device(device).type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def amp_context(device):
    if torch.device(device).type == "cuda" and os.getenv("FIBWM_AMP", "bf16").lower() != "off":
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported():
                # Each recomputed checkpoint needs its own weight casts in autograd.
                return torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
    return nullcontext()


@torch.no_grad()
def clip_gradients(parameters, limit=2.5):
    """Finite FP32 gradients can overflow when their squares are summed in FP32."""
    grads = [p.grad for p in parameters if p.grad is not None]
    norm = torch.stack([torch.linalg.vector_norm(g, dtype=torch.float64) for g in grads]).norm()
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite gradient norm")
    torch._foreach_mul_(grads, (limit / (norm + 1e-6)).clamp(max=1).float())
    return norm


@dataclass(frozen=True)
class Beta:
    state: float = 0.0001
    environment: float = 0.001
    operator: float = 0.0001

    def __post_init__(self):
        if not all(math.isfinite(x) and x >= 0 for x in asdict(self).values()):
            raise ValueError("Invalid KL price")


METRICS = (
    "loss",
    "reconstruction",
    "energy",
    "state_bpc",
    "env_bits",
    "op_bpc_step",
    "correlation",
)


def distance(x, y):
    # Euclidean norm per sphere in fixed source units.
    return ((x.float() - y.float()).square().mean((-1, -2)) + 1e-8).sqrt()


def energy(a, b, truth):
    """Two independent samples. Return one score per sample, step and center."""
    return 0.5 * (distance(a, truth) + distance(b, truth) - distance(a, b))


def _checkpoint(fn, *args):
    from torch.utils.checkpoint import checkpoint

    return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=True)


def decode_training(model, latent, geo, block=0, retain_steps=0):
    """The prefix MSE sees the conditional mean. Noise only enters forecast scores."""
    parts = []
    if model.cfg.micro_noise:
        parts.append(model.decode_latent(latent[:, :1], geo, noise=False))
        latent = latent[:, 1:]
    # Use the same random draw shapes with and without recomputation.
    width = 16 if model.cfg.micro_noise else (block or latent.size(1))
    for k, part in enumerate(latent.split(width, 1)):
        if block and k * width >= retain_steps:
            y = _checkpoint(model.decode_latent, part, geo)
        else:
            y = model.decode_latent(part, geo)
        parts.append(y)
    return torch.cat(parts, 1) if len(parts) > 1 else parts[0]


def chunk_rollout(model, start, steps, block, retain_steps=0):
    """Full BPTT, retaining early blocks and recomputing the rest."""
    if block < 1:
        raise ValueError("Block length must be positive")

    def run(state, n):
        seq, rates = zip(*model.rollout(state, n))
        return seq[-1], torch.stack([s.z for s in seq], 1), torch.stack([r.total for r in rates], 1)

    # Non-reentrant checkpointing tracks tensors inside named tuples, including
    # the time bank. Each replay receives the exact state at its own boundary.
    state = start
    pieces = []
    for k in range(0, steps, block):
        n = min(block, steps - k)
        if k < retain_steps:
            state, *piece = run(state, n)
        else:
            state, *piece = _checkpoint(run, state, n)
        pieces.append(piece)
    states, total = zip(*pieces)
    latent = torch.cat((start.z[:, None], *states), 1)
    decoded = decode_training(model, latent, start.geometry, block, retain_steps)
    return decoded, torch.cat(total, 1)


def objective(
    model,
    x,
    pitch,
    h,
    beta=Beta(),
    warm=1.0,
    *,
    correlation_weight=0.0,
    sample_weight=None,
    checkpoint_steps=0,
    retain_steps=0,
    coherence_weight: float | None = None,
    trajectory_weight: float | None = None,
    atoms=None,
    history_velocity=None,
):
    """No teacher forcing. Every future observation is scored after simulation."""
    steps = x.shape[1] - h
    if steps < 1 or h < 1:
        raise ValueError("Need a history and a nonempty future")

    def reduce(values):
        values = values.float()
        if sample_weight is None:
            return values.mean()
        # The two ensemble samples are stacked as [a1,...,aB,b1,...,bB].
        per_sample = values.reshape(-1, len(x), values[0].numel()).mean(dim=(0, 2))
        return (per_sample * sample_weight).mean()

    history = x[:, :h].repeat(2, 1, 1, 1, 1)
    if torch.is_tensor(atoms):
        atoms = atoms.repeat(2)
    kwargs = {} if atoms is None else {"atoms": atoms}
    if history_velocity is not None:
        if history_velocity.shape[:2] != (len(x), h):
            raise ValueError("Velocity input must cover exactly the observed prefix")
        kwargs["velocity"] = history_velocity.repeat(2, 1, 1, 1, 1)
    start, r0, env = model.initialize(history, pitch.repeat(2), **kwargs)
    if checkpoint_steps:
        decoded, operator_rates = chunk_rollout(model, start, steps, checkpoint_steps, retain_steps)
    else:
        seq, rates = zip(*model.rollout(start, steps))
        latent = torch.stack([s.z for s in (start, *seq)], 1)
        decoded = decode_training(model, latent, start.geometry)
        operator_rates = torch.stack([r.total for r in rates], 1)
    target = model.normalize(x[:, h - 1 :])
    a, b = decoded.chunk(2)
    rec = reduce((decoded[:, 0] - target[:, 0].repeat(2, 1, 1, 1)).square())
    state_es = energy(a[:, 1:], b[:, 1:], target[:, 1:])
    if model.cfg.trajectory_loss:
        state_es = state_es * horizon_weights(steps, state_es)[None, :, None]
    score = reduce(state_es)
    rs = reduce(r0.total)
    rc = reduce(env)
    ro = reduce(operator_rates)
    corr = (
        correlation_score(target, decoded, start.geometry, reduce)
        if correlation_weight
        else rec.new_zeros(())
    )
    loss = (rec + score + warm * (beta.state * rs + beta.environment * rc + beta.operator * ro)
            + correlation_weight * corr)
    if coherence_weight is None:
        coherence_weight = 0.35 if model.cfg.coherence_loss else 0.0
    if coherence_weight:
        loss = loss + coherence_weight * spatial_coherence_score(target, decoded, start.geometry, reduce)
    if trajectory_weight is None:
        trajectory_weight = float(model.cfg.trajectory_loss)
    if trajectory_weight:
        trajectory = trajectory_scores(target, decoded, start.geometry, reduce)
        loss = loss + trajectory_weight * sum(trajectory)
    return torch.stack((loss, rec, score, rs, rc, ro, corr))


def training_panels(paths, device, loader=load, *, executor=None, mmap=False):
    groups = {}
    specs = []
    seen = set()
    use_mmap = mmap and loader is load and torch.device(device).type == "cpu"

    def read(path):
        if use_mmap:
            return loader(path, training=True, mmap=True)
        return loader(path, training=True)

    ordered = sorted(map(Path, paths))
    panels = map(read, ordered) if executor is None else executor.map(read, ordered)
    for x, a, _ in panels:
        if a["seed"] in seen:
            raise ValueError(f"Duplicate training parent {a['seed']}")
        seen.add(a["seed"])
        specs.append(a)
        key = a["side"]
        if use_mmap:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
                tensor = torch.from_numpy(x)
        else:
            tensor = torch.from_numpy(x).to(device)
        groups.setdefault(key, []).append((tensor, a["pitch_r0"]))
    if not specs or len({(a["history_fields"], a["target_pitch"]) for a in specs}) != 1:
        raise ValueError("Require one history and one resolution policy")
    return specs, groups


def checkpoint_config(saved):
    """Accept inert v4 metadata, but never silently load different dynamics."""
    defaults = dict(unified=True, memory=False, motion="none", thermal=0., emphasis="none",
                    spatial_decode=False, adaptive_memory=False, local_clock=False,
                    uniform_retention=False, forcing_share=0., forcing_ps=0.)
    for key, default in defaults.items():
        if saved.get(key, default) != default:
            raise ValueError(f"Unsupported checkpoint mode {key}={saved[key]!r}")
    names = {field.name for field in fields(Config)}
    return Config(**{k: v for k, v in saved.items() if k in names})


def restore(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    # Archived curriculum snapshots store the same model with nested metadata.
    meta = ck.get("meta", ck)
    if (meta["format"] != FORMAT or meta.get("time_unit", "ps") != "ps"
            or any(meta.get(k) != v for k, v in
                   timing(meta["history_fields"], meta["forecast_steps"]).items())):
        raise ValueError("Mismatched checkpoint clock or format")
    cfg = checkpoint_config(meta["config"])
    model = WorldModel(cfg).to(device)
    model.load_state_dict(ck.pop("model"), strict=True)
    if "meta" in ck:
        meta = dict(meta, stage=ck["stage"], updates=ck["updates"])
    return model.eval(), dict(meta, config=asdict(cfg))
