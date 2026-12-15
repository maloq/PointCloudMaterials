"""One source-only rate-distortion objective. No PTM, class or temperature inputs."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
import math
import time
import numpy as np
import torch

from . import timing
from .data import FORMAT, load
from .graph import GraphStep
from .schedule import stage_schedule
from .batches import MixedBatches, epoch_windows, epoch_batches
from .joint import forecast, collective_loss
from .motion import shell_score, SPACE_LAGS
from .correlation import (LAGS, correlation_score, spatial_coherence_score,
                          horizon_weights, trajectory_scores)
from . import STEP_PS
from .model import Config, WorldModel
from .fields import SCALES, WIDTH
from .codes import ANGULAR
from .motion import scores as motion_scores, LAGS as MOTION_LAGS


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
    "state_memory_bpc",
    "op_memory_bpc_step",
    "trace_error",
    "tempo_error",
    "correlation",
    "distribution",
    "increment_score",
    "increment_corr",
    "increment_cross",
    "initial_motion_bpc",
    "op_motion_bpc_step",
    "shell_error",
    "collective_error",
    "global_state_bits",
    "global_env_bits",
)


def distance(x, y):
    # Euclidean norm per sphere in fixed source units.
    return ((x - y).square().mean((-1, -2)) + 1e-8).sqrt()


def energy(a, b, truth):
    """Two independent samples. Return one score per sample, step and center."""
    return 0.5 * (distance(a, truth) + distance(b, truth) - distance(a, b))


def distribution(model, x):
    """Rotation invariant statistics across centers at every step, in source units."""
    short, wide = x[..., 4:].unbind(-2)
    stats = torch.cat((x[..., :4].flatten(-2), model.encoder.invariants((short, wide))), -1)
    var, mean = torch.var_mean(stats, dim=-2, unbiased=False)
    return torch.stack((mean, (var + 1e-6).sqrt()), -2)


def kinetic_errors(model, x, h, latent, reduce):
    """Supervision from MD fields only, never feedback. All times are consecutive."""
    trace = tempo = latent.new_zeros(())
    if model.cfg.adaptive_memory:
        # A causal angular trace over h frames. Drop displacement (last three channels).
        orient = model.normalize(x)[..., 1, 4:-3]
        sums = torch.nn.functional.pad(orient.cumsum(1), (0, 0, 0, 0, 1, 0))
        truth = (sums[:, h:] - sums[:, :-h]) / h
        end = sum(model.cfg.core_layout)
        memory = latent[..., end - ANGULAR : end - 3]
        trace = reduce((memory - truth.repeat(2, 1, 1, 1)).square())
    if model.cfg.local_clock:
        # The wide-sphere channel is log1p of the squared non-affine displacement.
        # Constrain the clock *before* each transition by realized relative mobility.
        mobility = x[:, h:, :, 1, 2].float().expm1()
        reference = model.center[1, 2].expm1().clamp_min(1.0e-7)
        target = (mobility / reference).clamp(0.25, 4.0).log()
        pred = model.operator.log_tempo(latent[:, :-1]).squeeze(-1)
        tempo = reduce(
            torch.nn.functional.smooth_l1_loss(pred, target.repeat(2, 1, 1), reduction="none")
        )
    return trace, tempo


def decode_training(model, latent, geo, block=0):
    """The prefix MSE sees the conditional mean. Noise only enters forecast scores."""
    from torch.utils.checkpoint import checkpoint
    parts=[]
    if model.cfg.micro_noise:
        parts.append(model.decode_latent(latent[:,:1],geo,noise=False))
        latent=latent[:,1:]
    # Use the same random draw shapes with and without recomputation.
    width=16 if model.cfg.micro_noise else (block or latent.size(1))
    for part in latent.split(width,1):
        if block:
            y=checkpoint(model.decode_latent,part,geo,use_reentrant=False,preserve_rng_state=True)
        else:
            y=model.decode_latent(part,geo)
        parts.append(y)
    return torch.cat(parts,1) if len(parts)>1 else parts[0]


def chunk_rollout(model, start, steps, block):
    """Full BPTT. Replay transition noise and decoder activations inside each block."""
    from torch.utils.checkpoint import checkpoint
    if block < 1:
        raise ValueError("Block length must be positive")

    def run(state, n):
        seq, rates = zip(*model.rollout(state, n))
        return (seq[-1], torch.stack([s.z for s in seq], 1),
                torch.stack([r.total for r in rates], 1),
                torch.stack([r.memory for r in rates], 1))

    # Non-reentrant checkpointing tracks tensors inside named tuples, including
    # the time bank. Each replay receives the exact state at its own boundary.
    state = start
    pieces = []
    for k in range(0, steps, block):
        state, *piece = checkpoint(run, state, min(block, steps - k), use_reentrant=False,
                                   preserve_rng_state=True)
        pieces.append(piece)
    states, total, memory = zip(*pieces)
    latent = torch.cat((start.z[:, None], *states), 1)
    decoded = decode_training(model, latent, start.geometry, block)
    return latent, decoded, torch.cat(total, 1), torch.cat(memory, 1)


def objective(
    model,
    x,
    pitch,
    h,
    beta=Beta(),
    warm=1.0,
    distribution_weight=0.0,
    correlation_weight=0.0,
    dual=None,
    change_weights=(0.0, 0.0, 0.0),
    *,
    sample_weight=None,
    shell_weight=0.0,
    slow=None,
    slow_weight=0.0,
    checkpoint_steps=0,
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
    driving = None
    slow_error = price_state = price_env = x.new_zeros(())
    if slow is not None:
        driving, moments, state_bits, env_bits = forecast(slow, history, steps)
        price_state, price_env = reduce(state_bits), reduce(env_bits)
        slow_error = collective_loss(slow, moments, x[:, h:], reduce)
    if checkpoint_steps:
        if driving is not None or model.cfg.motion_size:
            raise ValueError("Chunked rollout requires a self-contained field without motion codes")
        latent, decoded, operator_rates, memory_rates = chunk_rollout(
            model, start, steps, checkpoint_steps)
    else:
        seq, rates = zip(*model.rollout(start, steps, driving=driving))
        latent = torch.stack([s.z for s in (start, *seq)], 1)
        decoded = decode_training(model, latent, start.geometry)
        operator_rates = torch.stack([r.total for r in rates], 1)
        memory_rates = torch.stack([r.memory for r in rates], 1)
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
    rm = reduce(memory_rates)
    extra = rec.new_zeros(())
    if distribution_weight:
        da, db = distribution(model, decoded[:, 1:]).chunk(2)
        dy = distribution(model, target[:, 1:])
        extra = reduce(energy(da, db, dy))
    corr = (
        correlation_score(target, decoded, start.geometry, reduce)
        if correlation_weight
        else rec.new_zeros(())
    )
    op = beta.operator * ro if dual is None else dual * (ro - model.cfg.bits)
    trace, tempo = kinetic_errors(model, x, h, latent, reduce)
    zero = rec.new_zeros(())
    ds, ac, cc = (
        motion_scores(decoded, target, model.encoder.delta_scale[0], reduce)
        if any(change_weights)
        else (zero, zero, zero)
    )
    spatial = shell_score(decoded, target, start.geometry, reduce) if shell_weight else zero
    initial_v = reduce(r0.motion) if model.cfg.motion_size else zero
    step_v = reduce(torch.stack([r.motion for r in rates], 1)) if model.cfg.motion_size else zero
    loss = (
        rec
        + score.mean()
        + warm * (beta.state * rs + beta.environment * rc + op)
        + distribution_weight * extra
        + correlation_weight * corr
        + 0.1 * trace
        + 0.05 * tempo
        + change_weights[0] * ds
        + change_weights[1] * ac
        + change_weights[2] * cc
        + shell_weight * spatial
        + slow_weight * slow_error
    )
    if coherence_weight is None:
        coherence_weight = 0.35 if model.cfg.coherence_loss else 0.0
    if coherence_weight:
        loss = loss + coherence_weight * spatial_coherence_score(target, decoded, start.geometry, reduce)
    if trajectory_weight is None:
        trajectory_weight = float(model.cfg.trajectory_loss)
    if trajectory_weight:
        trajectory = trajectory_scores(target, decoded, start.geometry, reduce)
        loss = loss + trajectory_weight * sum(trajectory)
    return torch.stack(
        (
            loss,
            rec,
            score.mean(),
            rs,
            rc,
            ro,
            reduce(r0.memory),
            rm,
            trace,
            tempo,
            corr,
            extra,
            ds,
            ac,
            cc,
            initial_v,
            step_v,
            spatial,
            slow_error,
            price_state,
            price_env,
        )
    )


def training_panels(paths, device, loader=load):
    groups = {}
    specs = []
    seen = set()
    for path in sorted(map(Path, paths)):
        x, a, _ = loader(path, training=True)
        if a["seed"] in seen:
            raise ValueError(f"Duplicate training parent {a['seed']}")
        seen.add(a["seed"])
        specs.append(a)
        key = a["side"]
        tensor = torch.from_numpy(x).to(device)
        groups.setdefault(key, []).append((tensor, a["pitch_r0"]))
    if not specs or len({(a["history_fields"], a["target_pitch"]) for a in specs}) != 1:
        raise ValueError("Require one history and one resolution policy")
    return specs, groups


def train(
    paths,
    output,
    *,
    cfg=Config(),
    beta=Beta(),
    plan=((16, 240), (80, 80)),
    batch=4,
    seed=42,
    device="cuda",
    lr=0.002,
    log_every=10,
    distribution_weight=0.0,
    correlation_weight=0.0,
    loader=load,
    change_weights=(0.0, 0.0, 0.0),
    epoch_steps=(),
    monitor=None,
    cosine_lr=False,
    mixed=False,
    balanced=False,
    shell_weight=0.0,
    coupling=None,
    stop_epoch=None,
    replay_updates=(),
):
    if not math.isfinite(shell_weight) or shell_weight < 0:
        raise ValueError("Invalid spatial loss weight")
    if cfg.unified and coupling is not None:
        raise ValueError("The unified field evolves without a separate slow model")
    if mixed and not epoch_steps or balanced and not mixed:
        raise ValueError("Mixed training requires full epoch passes, balancing requires mixing")
    if len(change_weights) != 3 or any(not math.isfinite(a) or a < 0 for a in change_weights):
        raise ValueError("Invalid change weights")
    if not math.isfinite(correlation_weight) or correlation_weight < 0:
        raise ValueError("Invalid correlation weight")
    if not math.isfinite(distribution_weight) or distribution_weight < 0:
        raise ValueError("Invalid distribution weight")
    if not plan or min(min(p) for p in plan) < 1 or min(batch, log_every) < 1 or not 0 < lr < 1:
        raise ValueError("Invalid training schedule")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    specs, groups = training_panels(paths, device, loader)
    atom_counts = {}
    if cfg.conserve_mass:
        for spec in specs:
            atom_counts.setdefault(spec["side"], []).append(spec.get("n_atoms") or 0)
    h = specs[0]["history_fields"]
    if epoch_steps:
        layouts = {k: epoch_windows(groups, h, k) for k in set(epoch_steps)}
        plan = tuple(
            (k, sum(math.ceil(len(part) / batch) for part in layouts[k].values()))
            for k in epoch_steps
        )
    unit = "tau" if "step_tau" in specs[0] else "ps"
    for spec in specs:
        if any(spec[k] != v for k, v in timing(h, spec["forecast_steps"], unit=unit).items()):
            raise ValueError("Mismatched training clocks")
    if any(max(s for s, _ in plan) > a["forecast_steps"] for a in specs):
        raise ValueError("Shorter training window than requested horizon")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    model = WorldModel(cfg).to(device)
    model.calibrate(
        (x for items in groups.values() for x, _ in items), increments=any(change_weights)
    )
    optimizer_groups = [dict(params=model.parameters(), lr=lr)]
    network = model
    if coupling is not None:
        if coupling.meta["time_unit"] != unit or coupling.meta["seed"] != seed:
            raise ValueError("Incompatible slow pretraining")
        network = torch.nn.ModuleList([model, coupling.slow])
        optimizer_groups.append(dict(params=coupling.slow.parameters(), lr=lr * coupling.lr_ratio))
    opt = torch.optim.AdamW(optimizer_groups, lr=lr, weight_decay=0.0001)
    mix = MixedBatches(plan, layouts, groups, specs, h, batch, rng, balanced) if mixed else None

    dual = torch.tensor(float(beta.operator), device=device) if cfg.allocation == "dual" else None
    dual_lr = 2.0e-5

    def backward(packed, warm):
        pitch = packed[:, -1]
        weight = packed[:, -2] if balanced else None
        tail_width = 1 + int(balanced) + int(bool(atom_counts))
        atoms = packed[:, -tail_width] if atom_counts else None
        x = packed[:, :-tail_width].view(
            len(packed), h + steps, side**3, SCALES, WIDTH
        )
        stats = objective(
            model,
            x,
            pitch,
            h,
            beta,
            warm,
            distribution_weight,
            correlation_weight,
            dual,
            change_weights,
            sample_weight=weight,
            atoms=atoms,
            shell_weight=shell_weight,
            slow=slow,
            slow_weight=coupling.weight if coupling and coupling.phase == "joint" else 0.0,
        )
        stats[0].backward()
        return stats.detach()

    runners = {}
    used = set()
    schedule = stage_schedule(plan, lr) if cosine_lr else None
    meta = dict(
        format=FORMAT if unit == "ps" else FORMAT + ".tau",
        time_unit=unit,
        config=asdict(cfg),
        beta=asdict(beta),
        distribution_weight=distribution_weight,
        trace_weight=0.1 if cfg.adaptive_memory else 0.0,
        tempo_weight=0.05 if cfg.local_clock else 0.0,
        correlation_weight=correlation_weight,
        change_weights=list(change_weights),
        mixed=mixed,
        balanced=balanced,
        mixed_updates=mix.counts if mixed else None,
        balance_audit=mix.audit if mixed else None,
        coupling=coupling.settings if coupling else None,
        shell_weight=shell_weight,
        shell_radii_r0=[cfg.interaction_r0 * 2 / 3, cfg.interaction_r0] if shell_weight else [],
        shell_lags=[
            dict(steps=k, **{unit: STEP_PS * k}) for k in SPACE_LAGS if k < max(s for s, _ in plan)
        ]
        if shell_weight
        else [],
        history_lags=[{"steps": k, unit: STEP_PS * k} for k in
                      ((1, 4, 8, 15) if cfg.lagged_env else MOTION_LAGS)]
        if cfg.motion_size or cfg.lagged_env
        else [],
        change_lags=[
            {"steps": k, unit: STEP_PS * k} for k in (1, 2, 4, 8, 16) if k < max(s for s, _ in plan)
        ]
        if any(change_weights)
        else [],
        correlation_lags=[
            {"steps": k, unit: STEP_PS * k} for k in LAGS if k <= max(s for s, _ in plan)
        ]
        if correlation_weight
        else [],
        dual_lr=dual_lr if dual is not None else None,
        batch=batch,
        lr=lr,
        lr_schedule="stage_cosine" if cosine_lr else "constant",
        seed=seed,
        sources=specs,
        plan=[dict(updates=n, **timing(h, k, unit=unit)) for k, n in plan],
        epochs=len(epoch_steps) if epoch_steps else None,
        samples_per_epoch=mix.samples
        if mixed
        else [sum(map(len, layouts[k].values())) for k in epoch_steps]
        if epoch_steps
        else None,
        **timing(h, max(k for k, _ in plan), unit=unit),
    )
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    tic = time.monotonic()
    keys = sorted(groups)
    total = sum(n for _, n in plan)
    if stop_epoch is not None and (not epoch_steps or not 1 <= stop_epoch <= len(plan)):
        raise ValueError("Invalid pilot length")
    update = 0
    with (out / "metrics.jsonl").open("x") as stream:
        if monitor is not None:
            monitor.prepare(groups, meta)
        previous_phase = None
        max_trained = 0
        for epoch, (steps, n) in enumerate(plan, 1):
            slow = coupling.begin(epoch) if coupling else None
            phase = coupling.phase if coupling else "local"
            if phase != previous_phase:
                runners.clear()
                runner = None
                previous_phase = phase
            if mixed:
                n = len(mix.epochs[epoch - 1])
            elif epoch_steps:
                batches = epoch_batches(layouts[steps], batch, rng)
            for j in range(n):
                if epoch_steps:
                    if mixed:
                        steps, side, triples, weights = mix.epochs[epoch - 1][j]
                    else:
                        side, triples = next(batches)
                    candidates = groups[side]
                    windows = [candidates[i][0][r, t : t + h + steps] for i, r, t in triples]
                    spacings = [candidates[i][1] for i, _, _ in triples]
                    if atom_counts:
                        counts = [atom_counts[side][i] for i, _, _ in triples]
                else:
                    # Bucket by volume. Each sample still has its own pitch in r0 units.
                    side = keys[update % len(keys)]
                    candidates = groups[side]
                    windows = []
                    spacings = []
                    counts = []
                    for idx in rng.integers(len(candidates), size=batch):
                        x, p = candidates[idx]
                        i = rng.integers(len(x))
                        t = rng.integers(x.shape[1] - h - steps + 1)
                        windows.append(x[i, t : t + h + steps])
                        spacings.append(p)
                        if atom_counts:
                            counts.append(atom_counts[side][idx])
                data = torch.stack(windows).flatten(1).float()
                tail = [data.new_tensor(spacings)[:, None]]
                if balanced:
                    tail.insert(0, data.new_tensor(weights)[:, None])
                if atom_counts:
                    tail.insert(0, data.new_tensor(counts)[:, None])
                packed = torch.cat([data, *tail], -1)
                max_trained = max(max_trained, steps)
                update += 1
                if update in replay_updates:
                    torch.save(dict(update=update, model=model.state_dict(), optimizer=opt.state_dict(),
                                    cpu_rng=torch.get_rng_state(), steps=steps, metadata=meta,
                                    cuda_rng=torch.cuda.get_rng_state(data.device) if data.is_cuda else None,
                                    batch_indices=np.asarray(triples).tolist() if epoch_steps else None,
                                    side=side, warmup_steps=max(1, min(50, total // 5))),
                               out / f"before-{update}.pt")
                warm = min(1.0, update / max(1, min(50, total // 5)))
                opt.zero_grad(set_to_none=True)
                key = (side, steps)
                if len(windows) < batch:
                    runner = GraphStep(network, backward, supported=False)
                else:
                    if key not in runners:
                        runners[key] = GraphStep(network, backward)
                    runner = runners[key]
                stats = runner(packed, warm, steps)
                used.update(runner.used)
                norm = clip_gradients(network.parameters())
                if not torch.isfinite(stats).all():
                    raise FloatingPointError(f"Invalid objective at update {update}")
                if schedule is not None:
                    opt.param_groups[0]["lr"] = next(schedule)
                if coupling:
                    opt.param_groups[1]["lr"] = opt.param_groups[0]["lr"] * coupling.lr_ratio
                    if phase == "joint":
                        coupling.tuned += 1
                opt.step()
                if dual is not None:
                    dual.add_(dual_lr * (stats[5] / cfg.bits - 1)).clamp_(min=0.0)
                # Preserve the regular log cadence and record otherwise invisible spikes.
                spike = float(norm) > 2.5
                if j == 0 or (j + 1) % log_every == 0 or j + 1 == n or spike:
                    record = dict(
                        update=update,
                        epoch=epoch if epoch_steps else None,
                        lr=opt.param_groups[0]["lr"],
                        batch=len(windows),
                        phase=phase,
                        slow_lr=opt.param_groups[1]["lr"] if phase == "joint" else 0.0,
                        epoch_update=j + 1,
                        epoch_updates=n,
                        **timing(h, steps, unit=unit),
                        side=side,
                        warm=warm,
                        price_after_step=float(dual) if dual is not None else beta.operator,
                        graph=runner.active,
                        elapsed=round(time.monotonic() - tic, 2),
                        grad=float(norm),
                        **dict(zip(METRICS, stats.tolist())),
                    )
                    if spike:
                        # Clipping scales all components equally, preserving their relative norms.
                        active = [(k, p.grad) for k, p in network.named_parameters() if p.grad is not None]
                        sizes = torch.stack([torch.linalg.vector_norm(g) for _, g in active])
                        index = int(sizes.argmax())
                        record["dominant_parameter"] = active[index][0]
                        record["dominant_grad_share"] = float(
                            sizes[index].square() / sizes.square().sum().clamp_min(1e-20)
                        )
                    print(json.dumps(record, allow_nan=False), file=stream, flush=True)
                    print(
                        update,
                        steps,
                        round(record["loss"], 5),
                        round(record["op_bpc_step"], 2),
                        record["elapsed"],
                        flush=True,
                    )
                if monitor is not None and (
                    update in (100, 400, 520)
                    or j + 1 == n
                    or (not mixed and steps >= 80 and (j + 1) in {n // 4, n // 2, 3 * n // 4})
                ):
                    with torch.random.fork_rng(
                        devices=[model.center.device] if model.center.is_cuda else []
                    ):
                        model.eval()
                        monitor.record(model, update, epoch, j + 1, n, steps)
                        model.train()
            tmp = out / "weights.tmp"
            torch.save(
                dict(
                    **meta,
                    updates=update,
                    epochs_completed=epoch if epoch_steps else None,
                    trained_steps=max_trained,
                    phase=phase,
                    operator_price=float(dual) if dual is not None else beta.operator,
                    **{f"trained_{unit}": max_trained * STEP_PS},
                    graph_steps=sorted(used),
                    model=model.state_dict(),
                ),
                tmp,
            )
            tmp.replace(out / "weights.pt")
            if epoch_steps:
                (out / f"epoch-{epoch}.pt").hardlink_to(out / "weights.pt")
            if epoch == stop_epoch:
                return model
            if coupling:
                with torch.random.fork_rng(
                    devices=[model.center.device] if model.center.is_cuda else []
                ):
                    model.eval()
                    coupling.slow.eval()
                    coupling.save(
                        model, groups, h, epoch, out / "weights.pt", [s["seed"] for s in specs]
                    )
                    if monitor is not None:
                        monitor.deployment(model, coupling.slow, update, epoch, phase)
                    model.train()
    if update != total:
        raise RuntimeError("Training budget changed")
    return model


def restore(path, device="cpu", *, unit="ps"):
    ck = torch.load(path, map_location=device, weights_only=True)
    if (
        ck["format"] != (FORMAT if unit == "ps" else FORMAT + ".tau")
        or ck.get("time_unit", "ps") != unit
        or any(
            ck[k] != v
            for k, v in timing(ck["history_fields"], ck["forecast_steps"], unit=unit).items()
        )
    ):
        raise ValueError("Mismatched checkpoint clock or format")
    model = WorldModel(Config(**ck["config"])).to(device)
    model.load_state_dict(ck.pop("model"), strict=True)
    return model.eval(), ck
