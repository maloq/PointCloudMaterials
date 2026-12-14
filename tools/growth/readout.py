"""Source-only structural readout for small clusters, growth and five-frame survival."""

import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fibwm.data import check_clock, load
from fibwm.geometry import geometry
from tools.growth.reference import ROOT, COLUMNS, N


def descriptors(x, geo):
    """Rotation invariants of the two l=4,6 fields, with a causal five-frame window.

    x includes four context fields. There is no temperature, phase label, elapsed
    time, velocity, system identifier or measured cluster input.
    """
    assert x.ndim == 5 and x.shape[1] >= 5 and x.shape[-2:] == (2, 44)
    parts = []
    for q in (x[..., 19:28], x[..., 28:41]):
        norms = q.norm(dim=-1)
        u = F.normalize(q, dim=-1, eps=1e-6)
        ring = geo.inner_neighbors(u[:, 4:].flatten(-2)).unflatten(-1, q.shape[-2:])
        mean = u.unfold(1, 5, 1).mean(-1)
        current = u[:, 4:]
        parts.extend([
            norms[:, 4:],
            (current * ring).sum(-1),
            ring.norm(dim=-1),
            (current[..., 0, :] * current[..., 1, :]).sum(-1, keepdim=True),
            mean.norm(dim=-1),
            (current * mean).sum(-1),
        ])
    return torch.cat(parts, dim=-1)


class GrowthMeter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(22))
        self.register_buffer("scale", torch.ones(22))
        self.local = nn.Sequential(nn.Linear(22, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU())
        self.counts = nn.Sequential(nn.Linear(72, 48), nn.SiLU(), nn.Linear(48, 7))

    def forward(self, x):
        h = self.local(((x - self.center) / self.scale).clamp(-8, 8))
        moments = torch.cat((h.mean(-2), h.amax(-2), h.square().mean(-2)), -1)
        y = self.counts(moments)
        _, tiny, small, large = (N * y[..., :4].softmax(-1)).unbind(-1)
        total = small + large
        biggest, surviving, shared = y[..., 4:].sigmoid().unbind(-1)
        biggest, surviving = total * biggest, total * surviving
        shared = torch.minimum(biggest, surviving) * shared
        return torch.stack((total, tiny, small, large, biggest, surviving, shared), -1)


def model_path():
    return Path("growth/structural.pt")


def restore(device, sources):
    ck = torch.load(model_path(), weights_only=True, map_location=device)
    assert ck["sources"] == sorted(int(s["seed"]) for s in sources)
    assert ck["columns"] == COLUMNS and ck["step_ps"] == 0.1 and ck["context_fields"] == 5
    meter = GrowthMeter().to(device)
    meter.load_state_dict(ck["model"])
    return meter.eval().requires_grad_(False)


@torch.no_grad()
def training_bank(device):
    parents, tables, targets, dev = [], [], [], []
    for path in sorted(Path("dense").glob("*/train/*/fields.npz")):
        x, a, steps = load(path, training=True)
        parent = int(a["seed"])
        assert parent not in parents and len(x) == 1
        parents.append(parent)
        with np.load(ROOT / "train" / f"{parent}.npz") as r:
            assert r["split"] == "train" and r["parent"] == parent and r["source"] == a["source"]
            assert tuple(r["columns"]) == COLUMNS
            np.testing.assert_array_equal(steps[0], r["ticks"])
            check_clock(r["ticks"], r["md_step_ps"])
            target = torch.tensor(r["targets"][16:], device=device).float()
        g = geometry(8, torch.tensor([float(a["pitch_r0"])], device=device), 3.6, 2.8, 0.75)
        inputs = torch.tensor(x, device=device).float()
        f = torch.cat([descriptors(inputs[:, i-4:i+128], g)[0]
                       for i in range(16, x.shape[1], 128)])
        assert len(f) == len(target) and torch.isfinite(f).all()
        tables.append(f)
        targets.append(target)
        dev.append(str(a["source"]).endswith("02"))
        print("SOURCE", parent, a["source"], len(f), "dev" if dev[-1] else "fit", flush=True)
    assert len(parents) == 18 and sum(dev) == 6
    return parents, tables, targets, dev


def score(y, target):
    return F.smooth_l1_loss(y.log1p(), target.log1p(), beta=0.4, reduction="none").mean(-1)


def fit():
    if model_path().exists():
        raise FileExistsError("Use a new run directory for a new readout")
    device = "cuda"
    parents, xs, ys, dev = training_bank(device)
    grid = []
    for final in [False, True]:
        torch.manual_seed(25371)
        meter = GrowthMeter().to(device)
        idx = [j for j in range(len(xs)) if final or not dev[j]]
        x = torch.cat([xs[j] for j in idx])
        y = torch.cat([ys[j] for j in idx])
        meter.center.copy_(x.mean((0, 1)))
        meter.scale.copy_(x.std((0, 1)).clamp_min(1e-4))
        opt = torch.optim.AdamW(meter.parameters(), lr=0.003)
        budget = min(grid, key=lambda a: a[1])[0] if final else 2000
        for i in range(1, budget + 1):
            j = torch.randint(len(x), (48,), device=device)
            loss = score(meter(x[j]), y[j]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(meter.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            if not final and i % 100 == 0:
                with torch.no_grad():
                    errors = []
                    for h in range(len(xs)):
                        if dev[h]:
                            pred = torch.cat([meter(u) for u in xs[h].split(128)])
                            errors.append(score(pred, ys[h]).mean().item())
                    assert np.isfinite(errors).all()
                    grid.append((i, float(np.mean(errors))))
                    print("SOURCE VALIDATION", grid[-1], flush=True)
        assert all(torch.isfinite(p).all() for p in meter.parameters())
        del x, y, opt
    metadata = dict(sources=sorted(parents), selection_parents=[p for p, d in zip(parents, dev) if d],
                    selection=grid, updates=budget, columns=COLUMNS, step_ps=0.1,
                    context_fields=5, context_span_ps=0.4, seed=25371)
    model_path().with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    tmp = model_path().with_suffix(".tmp")
    torch.save(dict(**metadata, model=meter.state_dict()), tmp)
    tmp.replace(model_path())
    print("READY", budget, len(parents), flush=True)


if __name__ == "__main__":
    fit()
