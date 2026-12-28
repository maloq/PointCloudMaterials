"""One model and one transition for training, free simulation and evaluation."""

from dataclasses import dataclass
from typing import NamedTuple
import math
import torch
from torch import nn
from . import STEP_PS
from .codes import ANGULAR, DIMS, GROUPS, Rate
from .measure import local_features, pooled_features
from .recurrent import Prefix, Transition, Readout
from .fields import SCALES
from .geometry import Geometry, geometry
from .budget import HARD
from .velocity import COLLECTIVE_WIDTH, MODES, VelocityLift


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


class State(NamedTuple):
    z: torch.Tensor
    env: torch.Tensor
    geometry: Geometry


class TimeState(NamedTuple):
    z: torch.Tensor
    env: torch.Tensor
    geometry: Geometry
    bank: torch.Tensor
    mz: torch.Tensor | None = None


class WorldModel(nn.Module):
    center: torch.Tensor
    scale: torch.Tensor

    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        self.encoder = Prefix(cfg)
        self.operator = Transition(cfg)
        self.decoder = Readout(cfg)
        self.obs_scalars = cfg.obs_scalars
        self.obs_width = ANGULAR + self.obs_scalars
        self.register_buffer("center", torch.zeros(SCALES, self.obs_width))
        self.register_buffer("scale", torch.ones(SCALES, self.obs_width))
        self.velocity_lift = VelocityLift(cfg.velocity) if cfg.velocity != "none" else None
        channels = 4 * cfg.mz_modes
        if channels or cfg.psr_loss_weight:
            # The latent field has two angular families. Only invariants may
            # enter scalar memory or predictive probes, even for narrow MLPs.
            self.state_features = nn.Linear(cfg.scalars + 3 * GROUPS, cfg.width)
        if channels:
            self.mz_in = nn.Linear(cfg.width, channels)
            tau = .4 * 4. ** torch.arange(cfg.mz_modes, dtype=torch.float32)
            self.register_buffer("mz_decay", (-STEP_PS / tau).exp().repeat_interleave(4))
        if cfg.psr_loss_weight:
            rng = torch.Generator().manual_seed(6001)
            dim = 2 * SCALES * (self.obs_scalars + GROUPS)
            self.register_buffer("psr_omega", torch.randn(dim, 32, generator=rng))
            self.register_buffer("psr_phase", 2 * math.pi * torch.rand(32, generator=rng))
            self.psr_head = nn.Sequential(nn.Linear(cfg.width + channels, 64), nn.SiLU(),
                                          nn.Linear(64, 64))

    @property
    def mz_out(self):
        return self.operator.mz_out

    def _invariants(self, z):
        s, a, b = z.split(self.operator.update.layout, -1)
        return torch.cat((s, self.encoder.invariants((a, b))), -1)

    def _memory_step(self, mz, z):
        drive = self.mz_in(self.state_features(self._invariants(z))).float()
        if mz is None:
            return drive
        return self.mz_decay * mz + (1 - self.mz_decay) * drive

    def psr_features(self, state):
        pooled = self.state_features(self._invariants(state.z).mean(-2)).float()
        if self.cfg.mz_modes:
            pooled = torch.cat((pooled, state.mz.mean(-2)), -1)
        return pooled

    def rff_probes(self, x, geo=None):
        if self.cfg.psr_local and geo is None:
            raise ValueError("Local PSR probes require the history geometry")
        with torch.amp.autocast(x.device.type, enabled=False):
            features = local_features(x, geo) if self.cfg.psr_local else pooled_features(x)
            angle = features @ self.psr_omega + self.psr_phase
            probes = torch.cat((angle.cos(), angle.sin()), -1)
            return probes.mean(-2) if self.cfg.psr_local else probes

    @torch.no_grad()
    def calibrate(self, sources):
        """One fixed normalization per training set. Equal weight per source.
        Group RMS, never separate statistics for different m of an irrep.
        """
        means = []
        seconds = []
        for x in sources:
            if x.shape[-2:] != (SCALES, self.obs_width):
                raise ValueError("Calibration fields do not match model observation layout")
            y = x.reshape(-1, SCALES, self.obs_width).float()
            means.append(y.mean(0))
            seconds.append(y.square().mean(0))
        avg = torch.stack(means).mean(0)
        power = torch.stack(seconds).mean(0)
        s_obs = self.obs_scalars
        self.center[:, :s_obs].copy_(avg[:, :s_obs])
        variance = (power[:, :s_obs] - avg[:, :s_obs].square()).clamp_min(1e-8)
        variance[:, 4:].clamp_min_(1e-4)
        self.scale[:, :s_obs].copy_(variance.sqrt())
        start = s_obs
        for n in DIMS:
            self.scale[:, start : start + n].copy_(
                power[:, start : start + n].mean(1, keepdim=True).clamp_min(1e-8).sqrt()
            )
            start += n

    def normalize(self, x):
        return (x.float() - self.center) / self.scale

    def initialize(self, history, pitch_r0, *, sample=True, atoms=None, velocity=None):
        if history.ndim != 5 or history.shape[-2:] != (SCALES, self.obs_width) or not history.shape[1]:
            raise ValueError("Expected [batch, history, centers, scales, channels]")
        g = round(history.shape[2] ** (1 / 3))
        if g**3 != history.shape[2] or pitch_r0.shape != (len(history),):
            raise ValueError("Inconsistent cube geometry")
        cfg = self.cfg
        geo = geometry(g, pitch_r0, cfg.interaction_r0, cfg.noise_r0, cfg.noise_mix,
                       atoms=atoms, steerable_shells=cfg.steerable_shells)
        if cfg.conserve_mass:
            from .liquid import density_kernel
            geo = geo._replace(density_kernel=density_kernel(geo))
        observed = self.normalize(history)
        if self.velocity_lift is not None:
            observed = self.velocity_lift(observed, velocity)
        elif velocity is not None:
            raise ValueError("Unexpected velocities in a baseline model")
        if cfg.mz_modes:
            z, c, r, b, mz = self.encoder(observed, sample, memory_step=self._memory_step)
            return TimeState(z, c, geo, z.new_zeros(len(z), 1), mz), r, b
        z, c, r, b = self.encoder(observed, sample)
        if cfg.allocation == "time":
            return TimeState(z, c, geo, z.new_zeros(len(z), 1)), r, b
        return State(z, c, geo), r, b

    def step(self, state, *, sample=True, constants=None):
        if isinstance(state, TimeState):
            bank = state.bank if self.cfg.allocation == "time" else None
            result = self.operator(state.z, state.env, state.geometry, sample,
                                   bank=bank, constants=constants, mz=state.mz)
            z, rate, *carry = result
            mz = self._memory_step(state.mz, state.z) if state.mz is not None else None
            return state._replace(z=z, bank=carry[0] if carry else state.bank, mz=mz), rate
        z, rate = self.operator(*state, sample=sample, constants=constants)
        return state._replace(z=z), rate

    def rollout(self, state, steps, *, sample=True, constants=None):
        if constants is None:
            constants = self.operator.reference_constants(state.env)
        stride = self.cfg.flow_stride
        if self.cfg.dynamics == "flow_step" and stride > 1:
            for offset in range(0, steps, stride):
                prev = state.z
                state, rate = self.step(state, sample=sample, constants=constants)
                sub = Rate(rate.scalar / stride, rate.angular / stride)
                for j in range(1, min(stride, steps - offset) + 1):
                    yield state._replace(z=torch.lerp(prev, state.z, j / stride)), sub
            return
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
        off = self.obs_scalars - 4
        angular, disp = slice(19 + off, 41 + off), slice(41 + off, 44 + off)
        return (physical(x[..., angular], self.scale[:, angular], self.center[:, angular]),
                physical(first[..., 0, disp], self.scale[0, disp], self.center[0, disp]))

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
