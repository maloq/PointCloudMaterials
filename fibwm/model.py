"""One model and one transition for training, free simulation and evaluation."""

from dataclasses import dataclass
from typing import NamedTuple
import math
import torch
from torch import nn
from .codes import DIMS
from .recurrent import Prefix, Transition, Readout
from .fields import SCALES, WIDTH
from .geometry import Geometry, geometry
from .budget import HARD
from .velocity import MODES, VelocityLift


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

    def __post_init__(self):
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


class State(NamedTuple):
    z: torch.Tensor
    env: torch.Tensor
    geometry: Geometry


class TimeState(NamedTuple):
    z: torch.Tensor
    env: torch.Tensor
    geometry: Geometry
    bank: torch.Tensor


class WorldModel(nn.Module):
    center: torch.Tensor
    scale: torch.Tensor

    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        self.encoder = Prefix(cfg)
        self.operator = Transition(cfg)
        self.decoder = Readout(cfg)
        self.register_buffer("center", torch.zeros(SCALES, WIDTH))
        self.register_buffer("scale", torch.ones(SCALES, WIDTH))
        self.velocity_lift = VelocityLift(cfg.velocity) if cfg.velocity != "none" else None

    @torch.no_grad()
    def calibrate(self, sources):
        """One fixed normalization per training set. Equal weight per source.
        Group RMS, never separate statistics for different m of an irrep.
        """
        means = []
        seconds = []
        for x in sources:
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

    def normalize(self, x):
        return (x.float() - self.center) / self.scale

    def initialize(self, history, pitch_r0, *, sample=True, atoms=None, velocity=None):
        if history.ndim != 5 or history.shape[-2:] != (SCALES, WIDTH) or not history.shape[1]:
            raise ValueError("Expected [batch, history, centers, scales, channels]")
        g = round(history.shape[2] ** (1 / 3))
        if g**3 != history.shape[2] or pitch_r0.shape != (len(history),):
            raise ValueError("Inconsistent cube geometry")
        cfg = self.cfg
        geo = geometry(g, pitch_r0, cfg.interaction_r0, cfg.noise_r0, cfg.noise_mix, atoms=atoms)
        if cfg.conserve_mass:
            from .liquid import density_kernel
            geo = geo._replace(density_kernel=density_kernel(geo))
        observed = self.normalize(history)
        if self.velocity_lift is not None:
            observed = self.velocity_lift(observed, velocity)
        elif velocity is not None:
            raise ValueError("Unexpected velocities in a baseline model")
        z, c, r, b = self.encoder(observed, sample)
        if cfg.allocation == "time":
            return TimeState(z, c, geo, z.new_zeros(len(z), 1)), r, b
        return State(z, c, geo), r, b

    def step(self, state, *, sample=True, constants=None):
        if isinstance(state, TimeState):
            z, rate, bank = self.operator(state.z, state.env, state.geometry, sample,
                                          bank=state.bank, constants=constants)
            return state._replace(z=z, bank=bank), rate
        z, rate = self.operator(*state, sample=sample, constants=constants)
        return state._replace(z=z), rate

    def rollout(self, state, steps, *, sample=True):
        constants = self.operator.reference_constants(state.env)
        for _ in range(steps):
            state, rate = self.step(state, sample=sample, constants=constants)
            yield state, rate

    def _observation(self, z, geometry, noise, observation_noise):
        x = self.decoder(z, geometry).float()
        if self.cfg.micro_noise and noise:
            x = self.decoder.observe(x, z, observation_noise)
        return x

    def decode_eval(self, state, *, observation_noise=None):
        """Return angular fields and first-frame compact displacement for a rollout block."""
        x = self._observation(state.z, state.geometry, True, observation_noise)

        def physical(v, scale, center):
            y = v * scale + center
            # physical_moments only changes channels 0:4. Preserve decode's
            # normalization round trip on the untouched channels as well.
            if self.cfg.physical:
                y = ((y - center) / scale) * scale + center
            return y

        first = x[:, 0] if x.ndim == 5 else x
        return (physical(x[..., 19:41], self.scale[:, 19:41], self.center[:, 19:41]),
                physical(first[..., 0, 41:44], self.scale[0, 41:44], self.center[0, 41:44]))

    def decode_latent(self, z, geometry, *, noise=True, observation_noise=None):
        x = self._observation(z, geometry, noise, observation_noise)
        if self.cfg.physical:
            from .liquid import physical_moments
            geo = geometry if self.cfg.conserve_mass else None
            x = self.normalize(physical_moments(x * self.scale + self.center, geo))
        return x

    def decode(self, state, *, observation_noise=None):
        x = self.decode_latent(state.z, state.geometry, observation_noise=observation_noise)
        return x * self.scale + self.center
