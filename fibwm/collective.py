"""A low-rank process for collective modes of the same spherical field.

The only private messages are Gaussian draws at initialization. The transition
integrates the sampled velocities, just as a free coordinate integrates momentum.
The unit-normal innovations are public noise. No trajectory libraries at inference.
"""

from typing import NamedTuple
from pathlib import Path
import hashlib
import torch
from torch import nn
from . import STEP_PS
from .codes import DIMS, gaussian, network
from .schedule import cosine
from .data import FORMAT
from . import timing

CHANNELS = 2 * (4 + len(DIMS))


def restore_collective(path, device, local_path=None, *, unit="ps"):
    ck = torch.load(path, map_location=device, weights_only=True)
    if (
        ck["format"] != (FORMAT if unit == "ps" else FORMAT + ".tau")
        or ck.get("time_unit", "ps") != unit
        or any(
            ck[k] != v
            for k, v in timing(ck["history_fields"], ck["forecast_steps"], unit=unit).items()
        )
    ):
        raise ValueError("Invalid collective format or frame spacing")
    model = Collective(**ck["config"]).to(device)
    model.load_state_dict(ck.pop("model"))
    if "feedback" in ck:
        if (
            local_path is None
            or hashlib.sha256(Path(local_path).read_bytes()).hexdigest() != ck["local_sha256"]
        ):
            raise ValueError("Feedback was identified with different local weights")
        model.bind(ck["feedback"])
    return model.eval(), ck


def components(x):
    return torch.cat(
        (x[..., :4], torch.stack([t.norm(dim=-1) for t in x[..., 4:].split(DIMS, -1)], -1)), -1
    )


def measure(x):
    values = components(x.float()).flatten(-2)
    var, mean = torch.var_mean(values, dim=-2, unbiased=False)
    return torch.cat((mean, var.clamp_min(1.0e-16).sqrt()), -1)


def realize(x, statistics):
    """Match collective moments while retaining the local ranks and directions."""
    u = components(x)
    mean, std = statistics.unflatten(-1, (2, 2, 10)).unbind(-3)
    v, m = torch.var_mean(u, dim=-3, keepdim=True, unbiased=False)
    y = (u - m) * torch.rsqrt(v.clamp_min(1e-14)) * std.clamp_min(0).unsqueeze(-3) + mean.unsqueeze(
        -3
    )
    # The compact and broad observables are physical magnitudes except for
    # shifted coordination in channel zero.
    magnitude = y[..., 4:].clamp_min(0) / u[..., 4:].clamp_min(1.0e-8)
    angles = [a * s for a, s in zip(x[..., 4:].split(DIMS, -1), magnitude.split(1, -1))]
    return torch.cat((y[..., :1], y[..., 1:4].clamp_min(0), *angles), -1)


class Modes(NamedTuple):
    base: torch.Tensor
    origin: torch.Tensor
    position: torch.Tensor
    velocity: torch.Tensor


class Collective(nn.Module):
    """Learn a few moving coordinates from the prefix, with a shared nonlinear observation map."""

    def __init__(self, modes=2, context=8, width=32, scalar_control=False):
        super().__init__()
        self.register_buffer("center", torch.zeros(2 * CHANNELS))
        self.register_buffer("scale", torch.ones(2 * CHANNELS))
        self.register_buffer("delta", torch.ones(2 * CHANNELS))
        self.scalar_control = scalar_control
        self.encoder = network(8 if scalar_control else 2 * CHANNELS, width, 2 * context)
        self.dynamics = network(context, width, 2 * modes)
        self.axes = nn.Parameter(torch.randn(modes, 2 * CHANNELS) * 0.1)
        self.feedback = None

    def bind(self, tensors):
        self.feedback = tensors

    def drive(self, y):
        a = self.feedback
        target = (y - a["center"]) / a["scale"] @ a["linear"] + a["offset"]
        return torch.minimum(torch.maximum(target, a["lo"]), a["hi"])

    @torch.no_grad()
    def calibrate(self, y, mask, h):
        prefix = y[:, :h].mean(1)
        self.center.copy_(prefix.mean(0))
        self.scale.copy_(prefix.std(0).clamp_min(1.0e-7))
        residual = (y - prefix[:, None, :])[mask]
        self.delta.copy_(residual.square().mean(0).sqrt().clamp_min(1.0e-7))
        # A basis of changes within trajectories, not of differences across melts.
        v = residual / self.delta
        lam, basis = torch.linalg.eigh((v.T @ v) / len(v))
        basis = basis.T.flip(0)[: len(self.axes)]
        sign = torch.sign((v @ basis.T).mean(0))
        self.axes.copy_(
            basis * sign[:, None] * lam.flip(0)[: len(basis), None].clamp_min(0.01).sqrt() * 1.5
        )

    def initialize(self, prefix, sample=True):
        normalized = (prefix.mean(1) - self.center) / self.scale
        s, rs = gaussian(normalized, torch.full_like(normalized, -3), sample)
        base = s * self.scale + self.center
        features = normalized
        if self.scalar_control:
            features = normalized[..., :CHANNELS].unflatten(-1, (2, 10))[..., :4].flatten(-2)
        mu, log = self.encoder(features).chunk(2, -1)
        context, rc = gaussian(mu, -1.8 + 1.6 * log.tanh(), sample)
        a, b = self.dynamics(context).chunk(2, -1)
        q = -3.0 + 2 * a
        velocity = 0.04 * torch.nn.functional.softplus(1.0 + b)
        return Modes(base, q.sigmoid(), q, velocity), rs, rc

    def advance(self, state, steps, sample=True):
        """Vectorized scan of all 0.1 ps steps. Each position depends on past innovations."""
        increments = state.velocity[:, None, :].expand(-1, steps, -1) * STEP_PS
        if sample:
            increments = increments + 0.025 * (STEP_PS**0.5) * torch.randn_like(increments)
        q = state.position[:, None, :] + increments.cumsum(1)
        drift = (q.sigmoid() - state.origin[:, None, :]) @ self.axes
        y = state.base[:, None, :] + drift * self.delta
        return y, state._replace(position=q[:, -1])


def origin_windows(y, lengths, h, starts):
    """Gather a shifted history and score only the observed suffix of each trajectory."""
    index = starts[:, None] + torch.arange(y.shape[1], device=y.device)
    window = y.gather(1, index.clamp_max(y.shape[1] - 1).unsqueeze(-1).expand_as(y))
    available = index[:, h:] < lengths[:, None]
    weights = available / available.sum(1, keepdim=True).clamp_min(1)
    return window[:, :h], window[:, h:], weights


def train_collective(
    y,
    lengths,
    h,
    model,
    *,
    updates=1000,
    beta=1.0e-4,
    draws=6,
    resample=False,
    rolling_min_steps=0,
    unit="ps",
    epochs=0,
    monitor=None,
    batch=None,
    cosine_lr=False,
):
    """Energy score on every real future frame. The mask only excludes padding."""
    if h < 1 or (lengths <= h).any() or (lengths > y.shape[1]).any() or draws % 2 or draws < 2:
        raise ValueError("Invalid training clocks or draw count")
    if rolling_min_steps < 0 or (lengths < h + rolling_min_steps).any():
        raise ValueError("Insufficient future for rolling origins")
    observed = torch.arange(y.shape[1], device=y.device)[None, :] < lengths[:, None]
    model.calibrate(y, observed, h)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.005)
    prefix = y[:, :h].repeat_interleave(draws, 0)
    target = y[:, h:]
    weights = observed[:, h:] / (lengths[:, None] - h)
    logs = []
    if epochs:
        if epochs < 1 or rolling_min_steps < 1:
            raise ValueError("Full epochs require positive forecast length and epoch count")
        indices = torch.nonzero(
            torch.arange(y.shape[1], device=y.device)[None]
            <= (lengths - h - rolling_min_steps)[:, None]
        )
        batch_size = len(y) if batch is None else batch
        if batch_size < 1:
            raise ValueError("Invalid collective batch size")
        per_epoch = (len(indices) + batch_size - 1) // batch_size
        updates = epochs * per_epoch
    for i in range(updates):
        if epochs:
            batch_index = i % per_epoch
            if batch_index == 0:
                order = indices[torch.randperm(len(indices), device=y.device)]
            rows, starts = order[batch_index * batch_size : (batch_index + 1) * batch_size].unbind(
                1
            )
            first, target, weights = origin_windows(y[rows], lengths[rows], h, starts)
            prefix = first.repeat_interleave(draws, 0)
        elif rolling_min_steps:
            # One origin per parent shared by its draws. Preserve initial melt starts
            # as well as late dynamics, without selecting on any phase label.
            span = lengths - h - rolling_min_steps
            offset = torch.rand(len(y), device=y.device)
            starts = torch.where(offset < 0.5, 0, (2 * offset - 1) * (span + 1)).long()
            first, target, weights = origin_windows(y, lengths, h, starts)
            prefix = first.repeat_interleave(draws, 0)
        history = prefix
        if resample:
            # Bootstrap the observed context, always before the forecast origin.
            index = torch.randint(h, (*prefix.shape[:2], 1), device=y.device)
            history = torch.gather(prefix, 1, index.expand_as(prefix))
        state, rs, rc = model.initialize(history)
        output, _ = model.advance(state, target.shape[1])
        g = output.unflatten(0, (len(target), draws))

        def norm(t):
            return ((t / model.delta).square().mean(-1) + 1.0e-6).sqrt()

        score = norm(g - target[:, None]).mean(1) - 0.5 * norm(g[:, ::2] - g[:, 1::2]).mean(1)
        distortion = (score * weights).sum(1).mean()
        loss = distortion + beta * rc.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        if cosine_lr:
            opt.param_groups[0]["lr"] = cosine(0.004, i, updates)
        opt.step()
        end_epoch = bool(epochs and batch_index + 1 == per_epoch)
        if (i + 1) % 100 == 0 or i == 0 or end_epoch:
            row = dict(
                update=i + 1,
                lr=opt.param_groups[0]["lr"],
                batch=len(target),
                loss=loss.item(),
                distortion=distortion.item(),
                state_bits=rs.mean().item(),
                env_bits=rc.mean().item(),
            )
            if rolling_min_steps:
                row.update(
                    shifted=int((starts > 0).sum()),
                    mean_start_steps=starts.float().mean().item(),
                    **{f"mean_start_{unit}": starts.float().mean().item() * STEP_PS},
                )
            if epochs:
                row.update(epoch=i // per_epoch + 1, samples_per_epoch=len(indices))
            logs.append(row)
            print(row, flush=True)
        if epochs and monitor is not None and (end_epoch or i + 1 in (100, 1000)):
            with torch.random.fork_rng(devices=[y.device] if y.is_cuda else []):
                monitor(model, i + 1, i // per_epoch + 1, batch_index + 1, per_epoch)
    return logs
