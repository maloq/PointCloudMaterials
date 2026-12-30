"""Passive structural readout and metadata for archived evaluation checkpoints."""
from contextlib import nullcontext
from dataclasses import dataclass, fields
import math
import os
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from ._velocity import COLLECTIVE_WIDTH, MODES
from .edges import device_neighbors

HARD = ("channel", "space", "time")


@dataclass(frozen=True)
class Config:
    scalars: int = 8
    environment: int = 8
    width: int = 64
    interaction_r0: float = 3.6
    noise_r0: float = 2.8
    noise_mix: float = 0.75
    rate_ps: float = 1.0
    reference: str = "persistence"
    allocation: str = "none"
    bits: float | None = None
    cap_only: bool = False
    innovation: bool = False
    lagged_env: bool = False
    conditional_prior: bool = False
    products: bool = False
    directed: bool = False
    physical: bool = False
    micro_noise: bool = False
    conserve_mass: bool = False
    cage_env: bool = False
    coherence_loss: bool = False
    trajectory_loss: bool = False
    multi_rate: bool = False
    velocity: str = "none"
    drift_free_kl: bool = False
    cauchy_tau: float = 0.35
    chem_fields: bool = False
    dynamics: str = "multirate"
    free_energy_width: int = 64
    flow_stride: int = 1
    flow_ode_steps: int = 4
    flow_loss_weight: float = 0.5
    dist_loss_weight: float = 0.0
    quiet_phase_prior: bool = False
    vel_fields: bool = False
    law_ib: bool = False
    path_loss_weight: float = 0.0
    cagrad_phi: float = 0.0
    eps_net_cells: int = 0
    kl_floor: float = 0.05
    dopt_weight: float = 0.0
    mz_modes: int = 0
    psr_loss_weight: float = 0.0
    psr_unbiased: bool = False
    psr_local: bool = False
    balanced_drift_kl: bool = False
    steerable_shells: bool = False
    mz_steady_init: bool = False
    spatial_weight_floor: float = 0.0

    @property
    def obs_scalars(self):
        return 4 + 2 * self.chem_fields + COLLECTIVE_WIDTH * self.vel_fields

    def __post_init__(self):
        if self.dynamics not in ("multirate", "free_energy", "fe_hybrid", "flow_step"):
            raise ValueError("Unknown dynamics")
        if self.dynamics != "multirate" and self.allocation != "none":
            raise ValueError("Free energy and flow require allocation='none'")
        for key in ("free_energy_width", "flow_stride", "flow_ode_steps"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("eps_net_cells", "mz_modes"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if not 0 <= self.kl_floor <= 1:
            raise ValueError("kl_floor must be in [0, 1]")
        if not 0 <= self.spatial_weight_floor <= 1:
            raise ValueError("spatial_weight_floor must be in [0, 1]")
        if self.balanced_drift_kl and self.allocation != "none":
            raise ValueError("Hard budgets require the whitened drift KL")
        uses_multirate = self.dynamics == "fe_hybrid" or (self.dynamics == "multirate" and self.multi_rate)
        if self.steerable_shells and not uses_multirate:
            raise ValueError("steerable_shells requires MultiRate")
        for key in ("flow_loss_weight", "dist_loss_weight", "path_loss_weight", "cagrad_phi",
                    "dopt_weight", "psr_loss_weight"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if not (math.isfinite(self.cauchy_tau) and self.cauchy_tau > 0):
            raise ValueError("cauchy_tau must be finite and positive")
        if self.chem_fields and self.scalars < 12:
            raise ValueError("chem_fields requires scalars >= 12")
        if self.vel_fields and self.scalars < 16 + 2 * self.chem_fields:
            raise ValueError("vel_fields requires scalars >= 16 (18 with chemistry)")
        if self.drift_free_kl and self.allocation != "none":
            raise ValueError("drift_free_kl requires allocation='none'")
        if self.velocity not in MODES:
            raise ValueError("Unknown velocity mode")
        if self.conserve_mass and not self.physical:
            raise ValueError("Mass conservation requires a physical decoder")
        scales = (self.interaction_r0, self.noise_r0, self.rate_ps)
        dims = (self.scalars, self.environment, self.width)
        if not all(isinstance(d, int) and d > 0 for d in dims) or not 0 <= self.noise_mix < 1:
            raise ValueError("Invalid dimensions or noise mix")
        if not all(math.isfinite(x) and x > 0 for x in scales):
            raise ValueError("Invalid time or distance scale")
        if self.reference not in ("independent", "persistence"):
            raise ValueError("Unknown reference process")
        if (
            self.allocation not in ("none", *HARD)
            or (self.bits is None and self.allocation != "none")
            or (self.bits is not None and (not math.isfinite(self.bits) or self.bits <= 0))
        ):
            raise ValueError("Invalid allocation or rate")
        if self.allocation != "none" and self.reference != "persistence":
            raise ValueError("Rate comparisons require the common persistence prior")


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


class Geometry(NamedTuple):
    side: int
    inner: torch.Tensor

    def apply(self, x, kernel):
        """Apply the same real, periodic scalar convolution to every component."""
        return self._filter(x, self._spectrum(x), kernel)

    def _spectrum(self, x):
        grid = x.float().unflatten(-2, (self.side,) * 3)
        return torch.fft.rfftn(grid, dim=(-4, -3, -2))

    def _filter(self, x, spec, kernel):
        # The spatial axis precedes the component axis, with optional time axes.
        shape = (len(x),) + (1,) * (x.ndim - 3) + kernel.shape[1:]
        return self._inverse(spec * kernel.view(shape))

    def _inverse(self, spec):
        # The forward transform accepts only FP32 here, hence complex64 spectra.
        return torch.fft.irfftn(spec, s=(self.side,) * 3, dim=(-4, -3, -2)).flatten(-4, -2)

    def inner_neighbors(self, x):
        return self.apply(x, self.inner)


def geometry(side, pitch, interaction, noise_radius, mix):
    """Build the inner shell used by the meter, with one pitch per history."""
    if side < 5 or pitch.ndim != 1 or min(interaction, noise_radius) <= 0 or not 0 <= mix < 1:
        raise ValueError("Invalid spatial operator")
    axis = torch.arange(side, device=pitch.device, dtype=torch.float32)
    axis = torch.minimum(axis, side - axis).square()
    d2 = (axis[:, None, None] + axis[None, :, None] + axis[None, None, :]) * pitch[
        :, None, None, None
    ].float().square()

    def shell(radius):
        w = (1 - d2 / (radius**2)).clamp_min(0).square() * (d2 > 0)
        return w / w.sum((1, 2, 3), keepdim=True).clamp_min(1.0e-12)

    def spectrum(w):
        return torch.fft.rfftn(w, dim=(1, 2, 3)).real.contiguous().unsqueeze(-1)

    return Geometry(side, spectrum(shell(interaction * 2 / 3)))


def descriptors(x, geo, *, return_q6=False):
    """Rotation invariants of the two l=4,6 fields, with a causal five-frame window.

    x includes four context fields. There is no temperature, phase label, elapsed
    time, velocity, system identifier or measured cluster input.
    """
    if x.size(-1) >= 44:
        off = x.size(-1) - 44
        x = x[..., 19 + off:41 + off]
    assert x.ndim == 5 and x.shape[1] >= 5 and x.shape[-2:] == (2, 22)
    angular = x.split((9, 13), -1)
    norms = [q.norm(dim=-1) for q in angular]
    unit = [q / n.clamp_min(1e-6).unsqueeze(-1) for q, n in zip(angular, norms)]
    current_pair = torch.cat([u[:, 4:] for u in unit], -1)
    rings = geo.inner_neighbors(current_pair.flatten(-2)).unflatten(-1, (2, 22))
    parts = []
    for n, u, ring in zip(norms, unit, rings.split((9, 13), -1)):
        mean = u.unfold(1, 5, 1).mean(-1)
        current = u[:, 4:]
        parts.extend([
            n[:, 4:],
            (current * ring).sum(-1),
            ring.norm(dim=-1),
            (current[..., 0, :] * current[..., 1, :]).sum(-1, keepdim=True),
            mean.norm(dim=-1),
            (current * mean).sum(-1),
        ])
    features = torch.cat(parts, dim=-1)
    return (features, unit[1][:, 4:, :, 0].contiguous()) if return_q6 else features


def _side(n):
    side = round(n ** (1/3))
    if side**3 != n:
        raise ValueError("Expected a cubic grid")
    return side


class Meter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(22))
        self.register_buffer("scale", torch.ones(22))
        self.node = nn.Sequential(nn.Linear(22, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU())
        self.mass = nn.Linear(16, 3)
        self.edge = nn.Sequential(nn.Linear(33, 16), nn.SiLU(), nn.Linear(16, 1))

    def _edges(self, a, b, cosine):
        pair = torch.cat((a + b, (a - b).abs(), cosine[..., None]), -1)
        return self.edge(pair).squeeze(-1)

    def forward(self, features, *, q6=None):
        h = self.node(((features[..., :22] - self.center) / self.scale).clamp(-8, 8))
        occupancy, count, survive = self.mass(h).unbind(-1)
        nbr = device_neighbors(_side(h.size(-2)), h.device)
        if self.training:
            edges = self._edges(h.unsqueeze(-2), h[..., nbr, :], features[..., 22:])
        else:
            active = (occupancy >= 0).reshape(-1, len(nbr))
            nodes = h.reshape(*active.shape, -1)
            source = (features if q6 is None else q6).reshape(*active.shape, -1)
            edges = h.new_empty(*active.shape, nbr.size(1))
            # Fixed-size dense slices avoid a host read of the active edge count.
            width = max(1, min(256, 131072 // len(nbr)))
            for start in range(0, len(active), width):
                sl = slice(start, start + width)
                valid = active[sl, :, None] & active[sl][:, nbr]
                u = source[sl]
                cosine = u[..., 22:] if q6 is None else (u[:, :, None] * u[:, nbr]).sum(-1)
                logits = self._edges(nodes[sl, :, None], nodes[sl][:, nbr], cosine)
                edges[sl] = torch.where(valid, logits, torch.finfo(h.dtype).min)
            edges = edges.view(*occupancy.shape, -1)
        return occupancy, 1 + F.softplus(count), survive, edges

    def inputs(self, x, geo, *, features=None):
        if features is None:
            f, u = descriptors(x, geo, return_q6=True)
        else:
            f = features
            if x.size(-1) >= 44:
                off = x.size(-1) - 44
                x = x[..., 28 + off:41 + off]
            else:
                x = x[..., 9:]
            u = F.normalize(x[:, 4:, :, 0], dim=-1, eps=1e-6)
        nbr = device_neighbors(geo.side, x.device)
        pair = (u.unsqueeze(-2) * u[:, :, nbr]).sum(-1)
        return torch.cat((f, pair), -1)

    def observe(self, x, geo):
        if not self.training:
            return self.observe_features(*descriptors(x, geo, return_q6=True))
        return self.observe_features(self.inputs(x, geo))

    def observe_features(self, features, q6=None):
        active, size, shared, edges = self(features, q6=q6)
        mass = active.sigmoid() * size
        return mass, torch.cat((mass[..., None], (mass * shared.sigmoid())[..., None],
                                (active >= 0)[..., None], edges >= 0), -1)


class ObserveGraph:
    def __init__(self, model, reader):
        self.model, self.reader = model, reader

    def measure(self, x, geo):
        mass = self.reader.observe(x, geo)[0][:, 0].float()
        return mass.half().sum(1, dtype=torch.float32), mass.unflatten(1, (geo.side,)*3).sum((1, 2))
