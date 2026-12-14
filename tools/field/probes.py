"""Interventions use the same initial and transition randomness in every arm."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from fibwm import timing
from tools.information.noise import batch, scalar


@torch.no_grad()
def interventions(model, x, pitch, key):
    history = x[:, :16]
    # Keep both endpoints and the multiset of history fields fixed.
    perm = torch.randperm(14, generator=torch.Generator().manual_seed(key)) + 1
    order = [0, *perm.tolist(), 15]
    scores = []
    baseline = {}
    for kind in ("intact", "order", "zero_a", "zero_b", "shuffle_a", "shuffle_b"):
        torch.manual_seed(key)
        h = history[:, order] if kind == "order" else history
        state = model.initialize(h, pitch)[0]
        if "_" in kind:
            z = state.z.clone()
            block = z[..., 8:48] if kind.endswith("_a") else z[..., 48:88]
            # Permute entire irreps together, never individual m components.
            if kind.startswith("shuffle"):
                idx = torch.randperm(z.shape[1], generator=torch.Generator().manual_seed(key))
                block.copy_(block[:, idx])
            else:
                block.zero_()
            state = state._replace(z=z)
        for t, (state, _) in enumerate(model.rollout(state, 80), 1):
            if t not in (1, 16, 80):
                continue
            y = model.decode(state)
            truth = x[:, 15 + t]
            if kind == "intact":
                baseline[t] = y

            def rms(u):
                return u.flatten(1).square().mean(1).sqrt()

            values = torch.stack(
                (
                    rms((y - truth) / model.scale),
                    rms((y - baseline[t]) / model.scale),
                    rms(scalar(y)[..., 0] - scalar(truth)[..., 0]),
                ),
                1,
            )
            if not torch.isfinite(values).all():
                raise FloatingPointError(f"Unstable intervention {kind} at {t}")
            for i, (err, change, q6) in enumerate(values.tolist()):
                scores.append(
                    dict(
                        index=i,
                        intervention=kind,
                        steps=t,
                        rmse=err,
                        displacement=change,
                        q6_rmse=q6,
                    )
                )
    return scores


def local_spectrum(model, x, pitch, center):
    # Diagonal site block of the deterministic mean map, not the global propagator.
    with torch.no_grad():
        state = model.initialize(x[:, :16], pitch, sample=False)[0]
    z = state.z

    def advance(v):
        full = torch.cat((z[:, :center], v[None, None], z[:, center + 1 :]), dim=1)
        return model.step(state._replace(z=full), sample=False)[0].z[0, center]

    jac = torch.autograd.functional.jacobian(advance, z[0, center]).double().cpu()
    eig = torch.linalg.eigvals(jac).numpy()
    return pd.DataFrame(dict(center=center, real=eig.real, imag=eig.imag, modulus=np.abs(eig)))


def probes(model, group):
    files = {int(p.stem): p for p in Path("information/check").glob("*.npz")}
    eligible = group[group.blind & group.parent.isin(files)]
    assert set(eligible.material) == set(group.material)
    rows, spectra = [], []
    for material, g in eligible.groupby("material"):
        chosen = g.iloc[np.linspace(0, len(g) - 1, 4, dtype=int)]
        assert chosen.parent.nunique() == 4
        x, pitch, _, meta = batch([files[p] for p in chosen.parent])
        unit = "tau" if material == "LJ" else "ps"
        for score in interventions(model, x, pitch, 7712):
            rows.append(
                dict(**meta[score.pop("index")], **score, **timing(16, score["steps"], unit=unit))
            )
        for i, m in enumerate(meta):
            spec = local_spectrum(
                model, x[i : i + 1], pitch[i : i + 1], (37 + i * 121) % x.shape[2]
            )
            spectra.append(spec.assign(**m, **timing(16, 1, unit=unit)))
    return pd.DataFrame(rows), pd.concat(spectra, ignore_index=True)
