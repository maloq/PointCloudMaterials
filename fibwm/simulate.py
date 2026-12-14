"""Streaming free dynamics. A simulation takes a prefix plus public geometry only."""

from pathlib import Path
import numpy as np
import torch
from . import timing, STEP_PS
from .data import FORMAT, load
from .train import restore
from .collective import measure, realize, restore_collective


def rate_vector(r):
    # Bits per center. Two angular families have separate diagnostics.
    return torch.stack(list(r), -1).mean(-2)


def simulate(
    model,
    history,
    pitch_r0,
    steps,
    *,
    draws=1,
    chunk=16,
    sample=True,
    collective=None,
    collective_rates=None,
    collective_seed=None,
    atoms=None,
):
    """Yields decoded fields [B,draws,T,P,2,44] and conditional KL diagnostics.
    Inputs must already end at the forecast origin. RNG is owned by the caller.
    """
    if min(draws, steps, chunk) < 1:
        raise ValueError("Nonpositive horizon, draws or chunk")
    if collective is not None and getattr(model, "model", model).cfg.unified:
        raise ValueError("External collective channels are disabled for the unified field")
    b = len(history)
    if torch.is_tensor(atoms):
        atoms = atoms.repeat_interleave(draws)
    kwargs = {} if atoms is None else {"atoms": atoms}
    state, r0, env = model.initialize(
        history.repeat_interleave(draws, 0), pitch_r0.repeat_interleave(draws), sample=sample, **kwargs
    )
    first = rate_vector(r0).view(b, draws, -1)
    context = env.view(b, draws)
    coupled = collective is not None and collective.feedback is not None
    if collective is not None:
        # A separate seed stream preserves identical local trajectories for
        # paired controls. The slow process observes the same prefix only.
        with torch.random.fork_rng(
            devices=[history.device] if history.is_cuda else [], enabled=collective_seed is not None
        ):
            if history.is_cuda and collective_seed is not None:
                with torch.cuda.device(history.device):
                    torch.cuda.manual_seed(collective_seed)
            elif collective_seed is not None:
                torch.random.default_generator.manual_seed(collective_seed)
            summary = measure(history).repeat_interleave(draws, 0)
            slow, global_state, global_env = collective.initialize(summary, sample)
            moments, _ = collective.advance(slow, steps, sample)
            if coupled:
                targets = collective.drive(moments)
            if collective_rates is not None:
                collective_rates.update(
                    global_state_bits=global_state.view(b, draws),
                    global_env_bits=global_env.view(b, draws),
                )
    for begin in range(0, steps, chunk):
        codes = []
        rates = []
        for i in range(min(steps - begin, chunk)):
            state, r = model.step(
                state, sample=sample, driving=targets[:, begin + i] if coupled else None
            )
            codes.append(state.z)
            rates.append(rate_vector(r))
        y = model.decode(state._replace(z=torch.stack(codes, 1)))
        if collective is not None and not coupled:
            y = realize(y, moments[:, begin : begin + len(codes)])
        bits = torch.stack(rates, 1)
        yield y.unflatten(0, (b, draws)), first, context, bits.unflatten(0, (b, draws))


def validate_test(a, ck):
    if (
        a["history_fields"] != ck["history_fields"]
        or a["target_pitch"] != ck["sources"][0]["target_pitch"]
    ):
        raise ValueError("Mismatched history or spatial convention")
    if a["split"] != "test" or a["seed"] in {s["seed"] for s in ck["sources"]}:
        raise ValueError("Evaluation requires a held-out trajectory")


@torch.inference_mode()
def predict(
    weights, cache, out, *, steps, window=0, draws=1, seed=42, device="cpu", collective_path=None
):
    model, ck = restore(weights, device)
    x, a, ticks = load(cache)
    validate_test(a, ck)
    collective = None
    global_rates = {}
    if collective_path:
        collective, slow_ck = restore_collective(collective_path, device, weights)
        if slow_ck["history_fields"] != a["history_fields"] or any(
            s["seed"] == a["seed"] for s in slow_ck["sources"]
        ):
            raise ValueError("Collective training overlap or mismatched history")
    h = a["history_fields"]
    if not 0 <= window < len(x):
        raise IndexError(window)
    prefix = torch.as_tensor(x[window : window + 1, :h], device=device)
    pitch = torch.tensor([a["pitch_r0"]], device=device)
    torch.manual_seed(seed)
    fields = []
    rates = []
    for y, r, c, bits in simulate(
        model,
        prefix,
        pitch,
        steps,
        draws=draws,
        collective=collective,
        collective_rates=global_rates,
        collective_seed=seed ^ 0x5854,
        atoms=a["n_atoms"] if model.cfg.conserved_atoms else None,
    ):
        if not (torch.isfinite(y).all() and torch.isfinite(bits).all()):
            raise FloatingPointError("Nonfinite simulation")
        fields.append(y[0].cpu())
        rates.append(bits[0].cpu())
    meta = dict(a)
    meta.update(timing(h, steps))
    with Path(out).open("xb") as file:
        np.savez(
            file,
            **meta,
            **{k: v[0].cpu().numpy() for k, v in global_rates.items()},
            collective=str(collective_path or ""),
            format=FORMAT,
            fields=torch.cat(fields, 1).numpy(),
            draws=draws,
            draw_seed=seed,
            window=window,
            history_ticks=ticks[window, : h + 1],
            time_ps=STEP_PS * np.arange(1, steps + 1),
            state_bpc=r[0].cpu().numpy(),
            env_bits=c[0].cpu().numpy(),
            op_bpc_step=torch.cat(rates, 1).numpy(),
            rate_components=["scalar", "angular", "memory"]
            + (["motion"] if model.cfg.motion_size else []),
        )
