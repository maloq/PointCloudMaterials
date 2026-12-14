"""One model and one transition for training, free simulation and evaluation."""

from dataclasses import dataclass
from typing import NamedTuple
import math
import torch
from torch import nn
from .codes import ANGULAR, DIMS
from .encoders import HistoryEncoder, Decoder
from .fields import SCALES, WIDTH
from .geometry import Geometry, geometry
from .operator import Operator
from .budget import HARD
from .motion import SCALARS, increment_variance, increment_scale


@dataclass(frozen=True)
class Config:
    scalars: int = 8
    environment: int = 8
    width: int = 64
    interaction_r0: float = 3.6
    noise_r0: float = 2.8
    noise_mix: float = 0.75
    rate_ps: float = 1.0
    memory_ps: float = 4.0
    memory: bool = True
    reference: str = "independent"
    allocation: str = "none"
    bits: float | None = 16.0
    motion: str = "none"
    thermal: float = 0.0
    emphasis: str = "none"
    spatial_decode: bool = False
    adaptive_memory: bool = False
    local_clock: bool = False
    uniform_retention: bool = False
    forcing_share: float = 0.0
    forcing_ps: float = 0.0
    unified: bool = False
    cap_only: bool = False
    innovation: bool = False
    lagged_env: bool = False
    conditional_prior: bool = False
    products: bool = False
    directed: bool = False
    physical: bool = False
    micro_noise: bool = False
    conserved_atoms: int = 0
    cage_env: bool = False
    kinetic_gate: bool = False
    bistable: bool = False
    coherence_loss: bool = False
    trajectory_loss: bool = False
    multi_rate: bool = False

    def __post_init__(self):
        if self.conserved_atoms < 0 or (self.conserved_atoms and not self.physical):
            raise ValueError("Mass projection requires a physical decoder and a positive atom count")
        if any((self.cap_only, self.innovation, self.lagged_env, self.conditional_prior,
                self.products, self.directed, self.physical, self.micro_noise,
                self.cage_env, self.kinetic_gate, self.bistable, self.coherence_loss,
                self.trajectory_loss, self.multi_rate)):
            if (not self.unified or self.allocation not in ("channel", "space")
                    or self.reference != "persistence"):
                raise ValueError("Liquid variants require the unified conditional Gaussian transition")
        if self.multi_rate and (self.kinetic_gate or self.bistable):
            raise ValueError("Multi-rate dynamics use an environment-only or fixed reference and no order heads")
        if (self.innovation or self.conditional_prior or self.kinetic_gate) and not self.cap_only:
            raise ValueError("Normalized innovations and conditional priors need an upper limit")
        if self.unified and (
            self.memory
            or self.scalars != 8
            or self.local_clock
            or self.adaptive_memory
            or self.motion != "none"
            or self.forcing_share
            or self.spatial_decode
            or self.emphasis != "none"
            or self.thermal
            or self.allocation == "time"
        ):
            raise ValueError("The unified field has no dedicated trace, driver or external bank")
        if self.motion not in ("none", "control", "signed", "equivariant"):
            raise ValueError("Invalid motion memory")
        if self.motion != "none" and self.allocation in HARD:
            raise ValueError("Motion code requires an unprojected transition")
        if self.uniform_retention and not self.adaptive_memory:
            raise ValueError("The uniform control requires the learned retention head")
        if not (
            0 <= self.forcing_share < 1 and math.isfinite(self.forcing_ps) and self.forcing_ps >= 0
        ):
            raise ValueError("Invalid driving variance or correlation time")
        if self.forcing_share and self.allocation == "time":
            raise ValueError("Temporal forcing and time-bank allocation use separate state types")
        if self.forcing_ps and not self.forcing_share:
            raise ValueError("Missing external forcing fraction")
        if self.adaptive_memory and not self.memory:
            raise ValueError("Adaptive orientation requires a memory code")
        scales = (self.interaction_r0, self.noise_r0, self.rate_ps, self.memory_ps)
        if self.scalars < 8 or min(self.environment, self.width) < 1 or not 0 <= self.noise_mix < 1:
            raise ValueError("Invalid dimensions or noise mix")
        if not all(math.isfinite(x) and x > 0 for x in scales):
            raise ValueError("Invalid time or distance scale")
        if self.reference not in ("independent", "persistence"):
            raise ValueError("Unknown reference process")
        if (
            self.allocation not in ("none", "dual", *HARD)
            or (self.bits is None and self.allocation != "none")
            or (self.bits is not None and (not math.isfinite(self.bits) or self.bits <= 0))
        ):
            raise ValueError("Invalid allocation or rate")
        if self.allocation != "none" and self.reference != "persistence":
            raise ValueError("Rate comparisons require the common persistence prior")
        if self.emphasis not in ("fast", "memory", "none") or (
            self.emphasis != "none" and (not self.memory or self.allocation != "flat")
        ):
            raise ValueError("Invalid fixed block emphasis")
        if not 0 <= self.thermal < 1 or (self.thermal and self.allocation not in HARD):
            raise ValueError("Invalid thermal fraction")
        # Older curricula compare vars(cfg) verbatim with their resume metadata.
        if not (self.trajectory_loss or self.multi_rate):
            for name in ("trajectory_loss", "multi_rate"):
                object.__delattr__(self, name)
        if not (self.cage_env or self.kinetic_gate or self.bistable or self.coherence_loss
                or self.trajectory_loss or self.multi_rate):
            for name in ("cage_env", "kinetic_gate", "bistable", "coherence_loss"):
                object.__delattr__(self, name)

    @property
    def motion_size(self):
        return (
            0
            if self.motion == "none"
            else SCALARS + (ANGULAR if self.motion == "equivariant" else 0)
        )

    @property
    def layout(self):
        return self.core_layout + ((self.motion_size,) if self.motion_size else ())

    @property
    def core_layout(self):
        return (self.scalars, ANGULAR) + ((ANGULAR,) if self.memory or self.unified else ())


class State(NamedTuple):
    z: torch.Tensor
    env: torch.Tensor
    geometry: Geometry


class TimeState(NamedTuple):
    z: torch.Tensor
    env: torch.Tensor
    geometry: Geometry
    bank: torch.Tensor


class DrivenState(NamedTuple):
    z: torch.Tensor
    env: torch.Tensor
    geometry: Geometry
    driver: torch.Tensor


class WorldModel(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        if cfg.unified:
            from .recurrent import Prefix, Transition, Readout

            self.encoder = Prefix(cfg)
            self.operator = Transition(cfg)
            self.decoder = Readout(cfg)
        else:
            self.encoder = HistoryEncoder(cfg)
            self.operator = Operator(cfg)
            self.decoder = Decoder(cfg)
        self.register_buffer("center", torch.zeros(SCALES, WIDTH))
        self.register_buffer("scale", torch.ones(SCALES, WIDTH))

    @torch.no_grad()
    def calibrate(self, sources, *, increments=False):
        """One fixed normalization per training set. Equal weight per source.
        Group RMS, never separate statistics for different m of an irrep.
        """
        means = []
        seconds = []
        changes = []
        for x in sources:
            if increments or self.cfg.motion_size:
                changes.append(increment_variance(x))
            y = x.reshape(-1, SCALES, WIDTH).float()
            means.append(y.mean(0))
            seconds.append(y.square().mean(0))
        avg = torch.stack(means).mean(0)
        power = torch.stack(seconds).mean(0)
        self.center[:, :4].copy_(avg[:, :4])
        self.scale[:, :4].copy_((power[:, :4] - avg[:, :4].square()).clamp_min(1e-8).sqrt())
        start = 4
        for n in DIMS:
            self.scale[:, start : start + n].copy_(
                power[:, start : start + n].mean(1, keepdim=True).clamp_min(1e-8).sqrt()
            )
            start += n

        if changes:
            self.encoder.delta_scale.copy_(
                increment_scale(torch.stack(changes).mean(0)) / self.scale
            )

    def normalize(self, x):
        return (x.float() - self.center) / self.scale

    def initialize(self, history, pitch_r0, *, sample=True, atoms=None):
        if history.ndim != 5 or history.shape[-2:] != (SCALES, WIDTH) or not history.shape[1]:
            raise ValueError("Expected [batch, history, centers, scales, channels]")
        g = round(history.shape[2] ** (1 / 3))
        if g**3 != history.shape[2] or pitch_r0.shape != (len(history),):
            raise ValueError("Inconsistent cube geometry")
        cfg = self.cfg
        geo = geometry(g, pitch_r0, cfg.interaction_r0, cfg.noise_r0, cfg.noise_mix, atoms=atoms)
        if cfg.conserved_atoms:
            from .liquid import density_kernel
            geo = geo._replace(density_kernel=density_kernel(geo))
        z, c, r, b = self.encoder(self.normalize(history), sample)
        if cfg.forcing_share:
            # Stationary, public random field. Never updated from the encoded input.
            field = torch.randn_like(z) if sample else torch.zeros_like(z)
            return DrivenState(z, c, geo, field), r, b
        if cfg.allocation == "time":
            return TimeState(z, c, geo, z.new_zeros(len(z), 1)), r, b
        return State(z, c, geo), r, b

    def step(self, state, *, sample=True, driving=None):
        if self.cfg.forcing_share:
            z, r = self.operator(
                state.z,
                state.env,
                state.geometry,
                sample=sample,
                driving=driving,
                driver=state.driver,
            )
            field = self.operator.advance_driver(state.driver, sample)
            return state._replace(z=z, driver=field), r
        if self.cfg.allocation == "time":
            z, r, bank = self.operator(
                state.z, state.env, state.geometry, sample=sample, driving=driving, bank=state.bank
            )
            return state._replace(z=z, bank=bank), r
        z, r = self.operator(*state, sample=sample, driving=driving)
        return State(z, state.env, state.geometry), r

    def rollout(self, state, steps, *, sample=True, driving=None):
        if driving is not None and driving.shape[:2] != (len(state.z), steps):
            raise ValueError("Driving must cover each sample and forecast step")
        for i in range(steps):
            drive = None if driving is None else driving[:, i]
            state, rate = self.step(state, sample=sample, driving=drive)
            yield state, rate

    def decode_latent(self, z, geometry, *, noise=True):
        x = self.decoder(z, geometry)
        if self.cfg.micro_noise and noise:
            x = self.decoder.observe(x, z)
        if self.cfg.physical:
            from .liquid import physical_moments
            atoms = self.cfg.conserved_atoms
            if atoms:
                # Grid rounding loses the true volume and NPT changes density.
                # Only use a constant occupancy estimate for unknown counts.
                if geometry.atoms is not None:
                    atoms = geometry.atoms
                elif geometry.side != 8:
                    atoms = round(atoms * (geometry.side / 8) ** 3)
            x = self.normalize(physical_moments(x * self.scale + self.center, geometry, atoms))
        return x

    def decode(self, state):
        return self.decode_latent(state.z, state.geometry) * self.scale + self.center
