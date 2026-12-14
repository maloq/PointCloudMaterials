"""Source-only, equal-capacity reconstruction of the original spatial signal.

Collect sufficient statistics for predicting the *centered* initial wide l=6
map on a single stochastic path. The probe never conditions the simulator.
"""

from pathlib import Path
import numpy as np
import torch
from fibwm import timing, STEP_PS
from fibwm.codes import DIMS
from fibwm.simulate import simulate
from tools.kinetics.simulate import histories
from tools.spatial.replay import load_fit, DRAWS, SEED, output

TRACE = Path("retention")
L6 = sum(DIMS[:4])
ANG = slice(L6, L6 + DIMS[4])
OBS = slice(4 + L6, 4 + L6 + DIMS[4])
RIDGE = 1.0e-3


class Tap:
    """Observe exactly the state used for each decode, including t=0."""

    def __init__(self, model):
        self.model = model
        self.step = model.step

    def initialize(self, *args, **kwargs):
        self.first, r, c = self.model.initialize(*args, **kwargs)
        return self.first, r, c

    def decode(self, state):
        self.latest = state
        return self.model.decode(state)


def trajectory(model, slow, x, pitch, horizon, chunk, seed, draws=DRAWS):
    tap = Tap(model)
    for i, (y, rs, env, rates) in enumerate(
        simulate(
            tap, x, pitch, horizon, draws=draws, chunk=chunk, collective=slow, collective_seed=seed
        )
    ):
        if not i:
            origin = tap.first._replace(z=tap.first.z.unsqueeze(1))
            yield origin, model.decode(origin), rs.unsqueeze(2), env
        yield tap.latest, y.flatten(0, 1), rates, env


def blocks(model, state, decoded):
    _, fast, memory = state.z.split(model.cfg.layout, -1)
    # Matched capacity and receptive field. Both probes use two local l=6
    # vectors plus their radial averages. No site or temperature features.
    fields = (fast[..., ANG], memory[..., ANG], decoded[..., 0, OBS], decoded[..., 1, OBS])
    near = state.geometry.neighbors(torch.cat(fields, -1)).split(DIMS[4], -1)
    return (torch.stack((*fields[:2], *near[:2]), -3), torch.stack((*fields[2:], *near[2:]), -3))


def gram(features, target):
    # features: [paths, time, 4, sites, m], target: [paths, sites, m].
    combined = torch.cat(
        (features, target[:, None, None].expand(-1, features.shape[1], 1, -1, -1)), 2
    )
    result = []
    for f in (combined, combined.norm(dim=-1, keepdim=True)):
        local = (f - f.mean(-2, keepdim=True)).flatten(-2)
        result.append((local @ local.transpose(-1, -2)) / local.shape[-1])
    return torch.stack(result, -3)


def statistics(pair, target):
    return torch.stack([gram(v, target) for v in pair], dim=2)


def solve(grams, ridge=RIDGE):
    """Ridge with equal penalty in units of each feature's RMS, no intercept."""
    a = grams[..., :4, :4]
    b = grams[..., :4, 4]
    scale = torch.diagonal(a, dim1=-2, dim2=-1).clamp_min(1.0e-14)
    return torch.linalg.solve(a + ridge * torch.diag_embed(scale), b[..., None]).squeeze(-1)


def relative_error(grams, w):
    residual = grams[..., -1, -1] - 2 * (w * grams[..., :4, -1]).sum(-1)
    residual = residual + (w * (grams[..., :4, :4] @ w.unsqueeze(-1)).squeeze(-1)).sum(-1)
    return residual.clamp_min(0) / grams[..., -1, -1].clamp_min(1.0e-14)


def batch_tensors(cases):
    x = torch.tensor(np.stack([v for v, a, t in cases]), device="cuda").float()
    pitch = torch.tensor([a["pitch_r0"] for v, a, t in cases], device="cuda")
    return x, pitch


@torch.inference_mode()
def fit_probes(fit):
    """Use only the 58 training prefixes. The sole target is in the observed prefix."""
    model, ck, slow, sc, _, _ = load_fit(fit)
    train = {s["seed"] for s in sc["sources"]}
    assert len(train) == 58 and {s["seed"] for s in ck["sources"]} <= train
    parents = []
    horizon = 1984
    draws = 4
    total = torch.zeros((horizon + 1, 2, 2, 5, 5), device="cuda", dtype=torch.float64)
    clean = total[0].clone()
    counts = torch.zeros(horizon + 1, device="cuda")
    for mat, n in (("Ni", 1984), ("Al", 984)):
        cases = histories(mat, ck, "alltrain")
        assert all(
            a["seed"] in train and a["split"] == "train" and len(t) == 17 for v, a, t in cases
        )
        parents.extend(a["seed"] for _, a, _ in cases)
        torch.manual_seed(9000 + fit + n)
        for start in range(0, len(cases), 16):
            batch = cases[start : start + 16]
            x, pitch = batch_tensors(batch)
            q = x[..., 1, OBS].mean(1)
            state, _, _ = model.initialize(x, pitch, sample=False)
            state = state._replace(z=state.z[:, None])
            clean += statistics(blocks(model, state, model.decode(state)), q).double().sum((0, 1))
            k = 0
            for st, y, _, _ in trajectory(
                model, slow, x, pitch, n, 16, SEED + fit + start + n, draws
            ):
                g = statistics(blocks(model, st, y), q.repeat_interleave(draws, 0))
                end = k + y.shape[1]
                total[k:end] += g.double().sum(0)
                counts[k:end] += g.shape[0]
                k = end
            assert k == n + 1
            print(fit, mat, start, len(batch), flush=True)
    assert len(parents) == 58 and set(parents) == train
    weights = solve(total)
    center = solve(clean)
    assert (counts > 0).all() and torch.isfinite(weights).all() and torch.isfinite(center).all()
    output(
        TRACE / "probes" / f"{fit}.npz",
        **timing(16, horizon),
        parents=parents,
        fit=fit,
        draws=draws,
        counts=counts.cpu().numpy(),
        weights=weights.cpu().numpy(),
        center=center.cpu().numpy(),
        ridge=RIDGE,
        methods=["latent", "decoded"],
        observables=["vector", "norm"],
        time_ps=np.arange(horizon + 1) * STEP_PS,
        Ni_steps=1984,
        Al_steps=984,
        Ni_ps=198.4,
        Al_ps=98.4,
    )
    print("fitted", fit, flush=True)


if __name__ == "__main__":
    import sys

    torch.cuda.set_per_process_memory_fraction(0.29)
    for key in sys.argv[1:]:
        fit_probes(int(key))
