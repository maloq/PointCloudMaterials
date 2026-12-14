"""An external measurement fitted on source MD after training the world model."""

from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fibwm.codes import Irreps, network
from fibwm.data import load, FORMAT
from fibwm.geometry import geometry
from fibwm.fields import SUPPORT
from .observations import CATEGORIES


def panel_file(path, training):
    x, a, ticks = load(path, training=training)
    with np.load(Path(path).with_name("labels.npz")) as data:
        if any(data[k].item() != v for k, v in a.items()):
            raise ValueError(f"Different origin or geometry for labels at {path}")
        np.testing.assert_array_equal(ticks, data["md_steps"])
        if tuple(data["categories"].tolist()) != CATEGORIES or data["support"] != SUPPORT:
            raise ValueError("Incompatible phase map")
        y = data["mass"].astype(np.float32, copy=False)
        material = str(data["material"])
    if y.shape != (*x.shape[:3], 4) or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Invalid projected mass")
    if (y[..., 2:] > y[..., 1:2] + 1e-5).any():
        raise ValueError("Subcategories exceed bulk mass")
    return x, y, a, material


def occupancy(x, n):
    # q[...,1] is the local number density on the compact support.
    rho = x[..., 0, 1].clamp_min(0)
    total = rho.sum(-1, keepdim=True)
    return (
        torch.where(
            total > 0, rho / total.clamp_min(1.0e-12), torch.full_like(rho, 1 / rho.shape[-1])
        )
        * n
    )


class Meter(Irreps):
    def __init__(self, spatial=False):
        super().__init__()
        self.spatial = spatial
        # Eight scalars and all inner products of compact/broad local and neighboring multipoles.
        width = 68 if spatial else 26
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = network(width, 48, 5)

    def features(self, x, geo=None):
        short, wide = x[..., 4:].unbind(-2)
        terms = (short, wide)
        if self.spatial:
            if geo is None:
                raise ValueError("Spatial meter requires the prefix geometry")
            near = geo.neighbors(x[..., 4:].flatten(-2))
            terms += near.chunk(2, -1)
        return torch.cat((x[..., :4].flatten(-2), self.invariants(terms)), -1)

    def logits(self, features):
        return self.net(((features - self.center) / self.scale).clamp(-12.0, 12.0))

    def forward(self, x, n, geo=None):
        out = self.logits(self.features(x.float(), geo))
        groups = out[..., :3].softmax(-1)[..., 1:]
        frac = torch.cat((groups, groups[..., 1:] * out[..., 3:].sigmoid()), -1)
        return frac * occupancy(x, n).unsqueeze(-1)


def fit(paths, output, *, device, iterations=600, seed=42, spatial=False, panel=panel_file):
    torch.manual_seed(seed)
    meter = Meter(spatial).to(device)
    data = []
    sources = []
    for path in sorted(map(Path, paths)):
        x, y, a, mat = panel(path, training=True)
        if a["seed"] in sources:
            raise ValueError("Repeated source")
        sources.append(a["seed"])
        v = torch.as_tensor(x, device=device).float()
        mass = torch.as_tensor(y, device=device)
        count = occupancy(v, a["n_atoms"])
        rest = (count - mass[..., :2].sum(-1)).clamp_min(0)
        geo = None
        if spatial:
            pitch = v.new_full((len(v),), float(a["pitch_r0"]))
            geo = geometry(a["side"], pitch, 3.6, 2.8, 0.75)
        data.append(torch.cat((meter.features(v, geo), rest[..., None], mass), -1).flatten(0, -2))
    if not data or iterations < 1:
        raise ValueError("Missing source or update budget")
    bank = torch.cat(data, 0)
    d = meter.center.numel()
    meter.center.copy_(bank[:, :d].mean(0))
    meter.scale.copy_(bank[:, :d].std(0).clamp_min(1e-5))
    opt = torch.optim.AdamW(meter.parameters(), lr=0.004)
    for _ in range(iterations):
        batch = bank[torch.randint(len(bank), (8192,), device=device)]
        scores = meter.logits(batch[:, :d])
        counts = batch[:, d:]
        cls = -(counts[:, :3] * F.log_softmax(scores[:, :3], -1)).sum(-1)
        cond = (counts[:, 2:3] * F.softplus(scores[:, 3:]) - counts[:, 3:] * scores[:, 3:]).sum(-1)
        loss = (cls + cond).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("Invalid meter")
    with Path(output).open("xb") as f:
        torch.save(
            dict(
                format=FORMAT,
                sources=sorted(sources),
                seed=seed,
                iterations=iterations,
                spatial=spatial,
                model=meter.state_dict(),
            ),
            f,
        )
    return meter.eval()


def restore_meter(path, model_sources, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    if ck["format"] != FORMAT or ck["sources"] != sorted(s["seed"] for s in model_sources):
        raise ValueError("The readout and world model must use identical training parents")
    m = Meter(ck.get("spatial", False)).to(device)
    m.load_state_dict(ck["model"])
    return m.eval()
