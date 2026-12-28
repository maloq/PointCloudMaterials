"""One source-only rate-distortion objective. No PTM, class or temperature inputs."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
import math
import os
from pathlib import Path
import warnings

import torch

from . import timing
from .correlation import (correlation_score, distributional_score, spatial_coherence_score,
                          horizon_weights, trajectory_scores)
from .data import FORMAT, load
from .model import Config, TimeState, WorldModel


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


@dataclass
class PathScore:
    """Three running sums per example. Only the current block retains a graph."""
    sums: torch.Tensor | None = None
    elements: int = 0

    def update(self, a, b, truth):
        def squared(x, y):
            return (x.float() - y.float()).square().sum(tuple(range(1, x.ndim)))

        # Recompute long residuals in backward instead of retaining three
        # additional [B, T, N, scales, channels] tensors per segment.
        def distance_sum(x, y):
            if x.size(1) > 64 and (x.requires_grad or y.requires_grad):
                return _checkpoint(squared, x, y)
            return squared(x, y)

        sums = torch.stack((distance_sum(a, truth), distance_sum(b, truth), distance_sum(a, b)))
        if self.sums is not None:
            sums = sums + self.sums
        self.sums = sums.detach()
        self.elements += a[0].numel()
        ay, by, ab = (1e-8 + sums / self.elements).sqrt().unbind()
        return .5 * (ay + by - ab)


@dataclass
class _LawRollout:
    history: int
    segments: int
    path: PathScore
    offset: int = 0
    prev_decoded: torch.Tensor | None = None
    previous_score: torch.Tensor | None = None


def _checkpoint(fn, *args):
    from torch.utils.checkpoint import checkpoint

    return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=True)


def decode_training(model, latent, geo, block=0, retain_steps=0):
    """The prefix MSE sees the conditional mean. Noise only enters forecast scores."""
    parts = []
    if model.cfg.micro_noise:
        parts.append(model.decode_latent(latent[:, :1], geo, noise=False))
        latent = latent[:, 1:]
    # Bound temporary Gram products independently of the transition checkpoint size.
    width = min(256, max(1, 262144 // (len(latent) * latent.size(2))))
    for k, part in enumerate(latent.split(width, 1)):
        if block and k * width + part.size(1) > retain_steps:
            y = _checkpoint(model.decode_latent, part, geo)
        else:
            y = model.decode_latent(part, geo)
        parts.append(y)
    return torch.cat(parts, 1) if len(parts) > 1 else parts[0]


def chunk_rollout(model, start, steps, block, retain_steps=0, *, flow_tail=None, psr=None):
    """Full BPTT, retaining early blocks and recomputing the rest."""
    if block < 1:
        raise ValueError("Block length must be positive")
    # A checkpoint boundary must never restart the ODE from an interpolation.
    stride = model.cfg.flow_stride if model.cfg.dynamics == "flow_step" else 1
    block = max(1, block // stride) * stride

    def run(state, n):
        seq, rates = zip(*model.rollout(state, n))
        # Return compact features from the checkpoint, never the full bank trace.
        inputs = () if psr is None else tuple(model.psr_features(s) for s in (state, *seq[:-1]))
        return seq[-1], tuple(s.z for s in seq), tuple(r.total for r in rates), inputs

    # Non-reentrant checkpointing tracks tensors inside named tuples, including
    # the time bank. Each replay receives the exact state at its own boundary.
    state = start
    states, total = [start.z], []
    length = steps
    if flow_tail is not None:
        # A detached segment may start midway through the preceding macro-step.
        # Consume its remaining interpolations before drawing any new noise.
        states.extend(flow_tail[:steps])
        del flow_tail[:steps]
        if psr is not None:
            psr.extend(model.psr_features(start._replace(z=z)) for z in states[:-1])
        state = start._replace(z=states[-1])
        total.extend(start.z.new_zeros(start.z.shape[:-1]) for _ in states[1:])
        length = math.ceil((steps - len(total)) / stride) * stride
    for k in range(0, length, block):
        n = min(block, length - k)
        if k < retain_steps:
            state, zs, rates, inputs = run(state, n)
        else:
            state, zs, rates, inputs = _checkpoint(run, state, n)
        if psr is not None:
            psr.extend(inputs[:steps - len(psr)])
        states.extend(zs)
        total.extend(rates)
    if flow_tail is not None:
        flow_tail.extend(z.detach() for z in states[steps + 1:])
        state = state._replace(z=states[steps])
    # Stack once, as in eager mode. Extra per-block stacks change the order of
    # gradient accumulation at the shared boundary state under autocast.
    latent = torch.stack(states[:steps + 1], 1)
    decoded = decode_training(model, latent, start.geometry, block, retain_steps)
    return state, decoded, torch.stack(total[:steps], 1)


def objective(model, x, pitch, h, beta=None, warm=1.0, **kwargs):
    """Differentiable single-window metrics for callers managing their own backward."""
    return _segment(model, x, pitch, h, beta, warm, **kwargs)[1]


def backward_objective(model, x, pitch, h, beta=None, warm=1.0, *,
                       self_rollout_segments=1, **kwargs):
    """Accumulate one update, releasing each segment before continuing the simulation."""
    k = self_rollout_segments
    steps = x.size(1) - h
    if not isinstance(k, int) or k < 1 or steps < k or steps % k:
        raise ValueError("Forecast must divide into positive, equal rollout segments")
    length = steps // k
    if model.cfg.law_ib:
        kwargs["law"] = _LawRollout(h, k, PathScore())
    if k > 1 and model.cfg.dynamics == "flow_step" and length % model.cfg.flow_stride:
        kwargs["flow_tail"] = []
    start = None
    metrics = []
    for i in range(k):
        # Keep the observed context for detached flow targets in later segments.
        history = h if not i or model.cfg.dynamics == "flow_step" else 1
        left = h - history + i * length
        window = x[:, left:h + (i + 1) * length]
        with amp_context(x.device):
            end, stats = _segment(model, window, pitch, history, beta, warm,
                                  start=start, **kwargs)
        (stats[0] / k).backward()
        metrics.append(stats.detach())
        if i + 1 < k:
            start = end._replace(z=end.z.detach(), env=end.env.detach())
            if isinstance(start, TimeState):
                start = start._replace(bank=start.bank.detach(),
                                       mz=None if start.mz is None else start.mz.detach())
        del end, stats
    if k == 1:
        return metrics[0]
    result = torch.stack(metrics).mean(0)
    # Initialization is priced once in the loss and reported in its original units.
    result[3:5] = metrics[0][3:5]
    if model.cfg.law_ib:
        result[1] = metrics[0][1]
    return result


def _flow_loss(model, x, h, geo):
    """Encode only the causal prefixes ending at selected macro endpoints."""
    steps, stride = x.size(1) - h, model.cfg.flow_stride
    available = max(1, steps // stride)
    n = min(available, 4)
    # For a partial horizon use history to complete the last observed pair.
    first = h - 1 + min(0, steps - stride)
    width = min(16, first + 1)
    if width < (2 if model.cfg.lagged_env or model.cfg.cage_env else 1):
        return x.new_zeros(())
    offsets = [first + stride * (i * (available - 1) // max(1, n - 1))
               for i in range(n)]
    targets = [t + stride for t in offsets]
    ends = sorted(set(offsets + targets))
    with torch.no_grad():
        # Adjacent pairs share an endpoint. Encode its prefix only once.
        prefixes = torch.cat([x[:, t + 1 - width:t + 1] for t in ends])
        z, env, _, _ = model.encoder(model.normalize(prefixes), sample=False)
        states = dict(zip(ends, z.chunk(len(ends)), strict=True))
        contexts = dict(zip(ends, env.chunk(len(ends)), strict=True))
        z0 = torch.cat([states[t] for t in offsets])
        z1 = torch.cat([states[t] for t in targets])
        env0 = torch.cat([contexts[t] for t in offsets])

        # Geometry is stored in ensemble order, pairs in offset-major order.
        def copies(value):
            if not torch.is_tensor(value):
                return value
            return value[:len(x)].repeat(n, *([1] * (value.ndim - 1)))

        pairs = type(geo)(*(copies(value) for value in geo))
    return model.operator.update.flow_matching_loss(z0, z1, pairs, env0)


def _psr_losses(model, features, target, decoded, reduce, *, geo=None):
    """Predict t+1 from t using two independent trajectories per history."""
    ma, mb = model.psr_head(features).float().chunk(2)

    def probes(x):
        if model.cfg.psr_local:
            # Bound FFT temporaries and save only the inputs for backward.
            width = max(1, 131072 // (len(x) * x.size(2)))
            fn = model.rff_probes
            return torch.cat([_checkpoint(fn, part, geo) if part.requires_grad else fn(part, geo)
                              for part in x.split(width, 1)], 1)
        if x.size(1) > 64 and x.requires_grad:
            return _checkpoint(model.rff_probes, x)
        return model.rff_probes(x)

    truth = probes(target)
    a, b = probes(decoded).chunk(2)
    if model.cfg.psr_unbiased:
        # Square unbounded head residuals. Only the bounded cross-draw
        # probe score should backpropagate through the decoded targets.
        supervised = .5 * (reduce((ma - truth).square()) + reduce((mb - truth).square()))
        consistency = .5 * (reduce((ma - a.detach()).square()) + reduce((mb - b.detach()).square()))
        mmd = .25 * reduce((a - truth) * (b - truth))
        return supervised, consistency, mmd
    supervised = .5 * (reduce((ma - truth).square()) + reduce((mb - truth).square()))
    consistency = .5 * (reduce((ma - b).square()) + reduce((mb - a).square()))
    return supervised, consistency


def _spatial_weights(initial, t, history, floor):
    # The v6.1 time constant is 16 operator steps (1.6 ps), even for a
    # shortened prefix. Archived runs use the supplied history length.
    decay = floor + (1 - floor) * torch.exp(-t / 16) if floor else torch.exp(-t / history)
    return 1 + (initial[:, None] - 1) * decay[None, :, None]


def _segment(
    model,
    x,
    pitch,
    h,
    beta=None,
    warm=1.0,
    *,
    start=None,
    flow_tail=None,
    correlation_weight=0.0,
    sample_weight=None,
    checkpoint_steps=0,
    retain_steps=0,
    coherence_weight: float | None = None,
    trajectory_weight: float | None = None,
    atoms=None,
    history_velocity=None,
    spatial_weight=None,
    rec_weight=1.,
    law=None,
):
    """No teacher forcing. Every future observation is scored after simulation."""
    steps = x.shape[1] - h
    if steps < 1 or h < 1:
        raise ValueError("Need a history and a nonempty future")
    if start is None and history_velocity is not None and history_velocity.shape[:2] != (len(x), h):
        raise ValueError("Velocity input must cover exactly the observed prefix")
    if beta is None:
        beta = Beta(operator=.008) if model.cfg.law_ib else Beta()
    initial = start is None
    if model.cfg.law_ib:
        if law is None:
            law = _LawRollout(h, 1, PathScore())
        if model.cfg.cagrad_phi:
            sample_weight = None
        if spatial_weight is None:
            spatial_weight = x.new_ones(len(x), x.size(2), dtype=torch.float32)
        t = torch.arange(1, steps + 1, device=x.device, dtype=torch.float32) + law.offset
        spatial = _spatial_weights(spatial_weight, t, law.history, model.cfg.spatial_weight_floor)

    def reduce(values):
        values = values.float()
        if sample_weight is None:
            return values.mean()
        # The two ensemble samples are stacked as [a1,...,aB,b1,...,bB].
        per_sample = values.reshape(-1, len(x), values[0].numel()).mean(dim=(0, 2))
        return (per_sample * sample_weight).mean()

    if start is None:
        history = x[:, :h].repeat(2, 1, 1, 1, 1)
        if torch.is_tensor(atoms):
            atoms = atoms.repeat(2)
        kwargs = {} if atoms is None else {"atoms": atoms}
        if history_velocity is not None:
            kwargs["velocity"] = history_velocity.repeat(2, 1, 1, 1, 1)
        start, r0, env = model.initialize(history, pitch.repeat(2), **kwargs)
        state_rate = r0.total
        if model.cfg.law_ib:
            state_rate = state_rate * spatial_weight.repeat(2, 1)
        rs, rc = reduce(state_rate), reduce(env)
    else:
        rs = rc = start.z.new_zeros(())
    psr = [] if model.cfg.psr_loss_weight else None
    if flow_tail is not None or (checkpoint_steps and retain_steps < steps):
        end, decoded, operator_rates = chunk_rollout(
            model, start, steps, checkpoint_steps or steps,
            retain_steps if checkpoint_steps else steps, flow_tail=flow_tail, psr=psr)
    else:
        seq, rates = zip(*model.rollout(start, steps))
        if psr is not None:
            psr.extend(model.psr_features(s) for s in (start, *seq[:-1]))
        end = seq[-1]
        latent = torch.stack([s.z for s in (start, *seq)], 1)
        decoded = decode_training(model, latent, start.geometry)
        operator_rates = torch.stack([r.total for r in rates], 1)
    target = model.normalize(x[:, h - 1 :])
    a, b = decoded.chunk(2)
    if not model.cfg.law_ib or initial:
        error = (decoded[:, 0] - target[:, 0].repeat(2, 1, 1, 1)).square()
        if model.cfg.law_ib:
            error = error * spatial_weight.repeat(2, 1)[..., None, None]
        rec = reduce(error)
    else:
        rec = decoded.new_zeros(())
    state_es = energy(a[:, 1:], b[:, 1:], target[:, 1:])
    prev_decoded = None
    if model.cfg.law_ib:
        state_es = state_es * spatial
        operator_rates = operator_rates * spatial.repeat(2, 1, 1)
        prev_decoded = law.prev_decoded
        law.offset += steps
        if law.segments > 1:
            law.prev_decoded = decoded[:, -1].detach().clone()
    if model.cfg.law_ib and model.cfg.trajectory_loss:
        weights = horizon_weights(steps * law.segments, state_es)
        state_es = state_es * weights[law.offset-steps:law.offset][None, :, None]
    elif model.cfg.trajectory_loss:
        state_es = state_es * horizon_weights(steps, state_es)[None, :, None]
    score = reduce(state_es)
    ro = reduce(operator_rates)
    full_target, full_decoded = target, decoded
    if model.obs_scalars > 4:
        # Only the legacy structural scores need the original 44-channel layout.
        target = torch.cat((target[..., :4], target[..., -40:]), -1)
        decoded = torch.cat((decoded[..., :4], decoded[..., -40:]), -1)
        if prev_decoded is not None:
            prev_decoded = torch.cat((prev_decoded[..., :4], prev_decoded[..., -40:]), -1)
    corr = (
        correlation_score(target, decoded, start.geometry, reduce, prev_decoded=prev_decoded)
        if correlation_weight
        else rec.new_zeros(())
    )
    if model.cfg.law_ib:
        # Backward averages equal segments. Sum the prefix once and telescope
        # cumulative path scores so the reported value covers the whole path.
        once = rec_weight * rec + warm * (beta.state * rs + beta.environment * rc)
        if model.cfg.path_loss_weight:
            path = reduce(law.path.update(a[:, 1:], b[:, 1:], full_target[:, 1:]))
            delta = path if law.previous_score is None else path - law.previous_score
            law.previous_score = path.detach()
            once = once + model.cfg.path_loss_weight * delta
        loss = law.segments * once + score + warm * beta.operator * ro + correlation_weight * corr
    else:
        loss = (rec + score + warm * (beta.state * rs + beta.environment * rc + beta.operator * ro)
                + correlation_weight * corr)
    if psr is not None:
        terms = _psr_losses(model, torch.stack(psr, 1), full_target[:, 1:],
                            full_decoded[:, 1:], reduce, geo=start.geometry)
        loss = loss + model.cfg.psr_loss_weight * sum(terms)
    if model.cfg.dynamics == "flow_step" and model.cfg.flow_loss_weight:
        loss = loss + model.cfg.flow_loss_weight * _flow_loss(model, x, h, start.geometry)
    if model.cfg.dist_loss_weight:
        loss = loss + model.cfg.dist_loss_weight * distributional_score(
            full_target, full_decoded, start.geometry, reduce, law_ib=model.cfg.law_ib)
    if coherence_weight is None:
        coherence_weight = 0.35 if model.cfg.coherence_loss else 0.0
    if coherence_weight:
        loss = loss + coherence_weight * spatial_coherence_score(target, decoded, start.geometry, reduce)
    if trajectory_weight is None:
        trajectory_weight = float(model.cfg.trajectory_loss)
    if trajectory_weight:
        trajectory = trajectory_scores(target, decoded, start.geometry, reduce, prev_decoded=prev_decoded)
        loss = loss + trajectory_weight * sum(trajectory)
    return end, torch.stack((loss, rec, score, rs, rc, ro, corr))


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
