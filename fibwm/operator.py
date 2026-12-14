"""The complete next state, including slow orientation, is an Operator-IB draw."""

import math
import torch
from torch import nn
from . import STEP_PS
from .motion import MotionStep
from .budget import Allocation, HARD
from .codes import GROUPS, Irreps, gaussian, network


class Operator(Irreps):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n = 4 if cfg.memory else 2
        d = cfg.scalars
        self.outputs = (d, self.n * GROUPS, d + GROUPS, d + GROUPS * (1 + int(cfg.memory)))
        size = 2 * d + cfg.environment + self.n * (self.n + 1) // 2 * GROUPS
        self.controls = network(size, cfg.width, sum(self.outputs))
        with torch.random.fork_rng(devices=[]):
            self.motion = MotionStep(cfg, size) if cfg.motion_size else None
            self.allocation = Allocation(cfg, size) if cfg.allocation in HARD else None
            # Start at the original dynamics. These heads use only paid local codes.
            self.clock = nn.Linear(d + GROUPS, 1) if cfg.local_clock else None
            self.retention = nn.Linear(size, GROUPS) if cfg.adaptive_memory else None
            for head in (self.clock, self.retention):
                if head is not None:
                    nn.init.zeros_(head.weight)
                    nn.init.zeros_(head.bias)
        # A fixed, public OU reference may condition only on the last PAID sample.
        # Neither the environment nor any posterior parameter enters this prior.
        dt = torch.full((sum(cfg.layout),), STEP_PS * cfg.rate_ps)
        if cfg.memory:
            dt[cfg.scalars + cfg.core_layout[1] : sum(cfg.core_layout)] = STEP_PS / (
                1 / cfg.rate_ps + cfg.memory_ps
            )
        self.register_buffer("keep", torch.exp(-dt), persistent=False)
        self.register_buffer(
            "log_reference_std", 0.5 * torch.log(-torch.expm1(-2 * dt)), persistent=False
        )

    def log_tempo(self, z):
        if self.clock is None:
            return z.new_zeros((*z.shape[:-1], 1))
        s, e, *_ = z.split(self.cfg.layout, -1)
        return math.log(4.0) * self.clock(torch.cat((s, self.power(e)), -1)).tanh()

    def advance_driver(self, field, sample):
        # OU law shared by prior and posterior, independent of all observations.
        t = self.cfg.forcing_ps
        rho = math.exp(-STEP_PS / t) if t else 0.0
        if not sample:
            return rho * field
        return rho * field + math.sqrt(1.0 - rho * rho) * torch.randn_like(field)

    def memory_time(self, features):
        if self.retention is None:
            return self.cfg.memory_ps
        logits = self.retention.bias if self.cfg.uniform_retention else self.retention(features)
        return self.cfg.memory_ps * torch.exp(3 * logits.tanh())

    def forward(self, z, env, geo, sample, driving=None, bank=None, driver=None):
        cfg = self.cfg
        n = sum(cfg.core_layout)
        neighbors = geo.neighbors(z)
        core = z[..., :n]
        s, e, *m = core.split(cfg.core_layout, -1)
        a, b, *near_m = neighbors[..., :n].split(cfg.core_layout, -1)
        terms = (e, b, *m, *near_m)
        features = torch.cat(
            (s, a, self.invariants(terms), env[:, None].expand(-1, z.shape[1], -1)), -1
        )
        force, weights, log_speed, amp = self.controls(features).split(self.outputs, -1)
        # All coefficients are scalars shared within an angular representation.
        # Allow amplification, but avoid runaway angular targets in free simulation.
        proposal = self.combine(weights.tanh(), terms)
        proposal = proposal * self.expand(torch.rsqrt(1 + self.power(proposal) / 16.0))
        rate = cfg.rate_ps * torch.exp(2 * log_speed.tanh())
        scalar_rate, e_rate = rate.split((cfg.scalars, GROUPS), -1)
        rates = [scalar_rate, self.expand(e_rate)]
        target = [3 * torch.tanh(force), proposal]
        if cfg.memory:
            # Relax toward the instantaneous multipole, more slowly than its
            # own relaxation. This field is re-sampled and charged every step.
            tau = self.memory_time(features)
            rates.append(self.expand(e_rate / (1 + tau * e_rate)))
            target.append(e)
        dt = STEP_PS * torch.cat(rates, -1)
        tempo = None
        if self.clock is not None:
            tempo = self.log_tempo(z).exp()
            dt = dt * tempo
        mu = core + (-torch.expm1(-dt)) * (torch.cat(target, -1) - core)
        if driving is not None:
            mu = self.feedback(mu, b, driving, tempo)
        ls, le = amp.split((cfg.scalars, amp.shape[-1] - cfg.scalars), -1)
        gain = torch.cat((ls, self.expand(le.unflatten(-1, (-1, GROUPS))).flatten(-2)), -1)
        log_std = 0.5 * torch.log(-torch.expm1(-2 * dt)) - 0.85 + 1.6 * gain.tanh()
        if self.motion is not None:
            mu, lv = self.motion(z[..., n:], neighbors[..., n:], e, b, features, mu)
            log_std = torch.cat((log_std, lv), -1)
        if cfg.forcing_share:
            if driver is None:
                raise ValueError("Missing OU driver")
            # Condition on the random field. Its entire shift and the reduced
            # conditional variance enter the KL or hard projection BEFORE sampling.
            mu = mu + geo.color_noise(math.sqrt(cfg.forcing_share) * log_std.exp() * driver)
            log_std = log_std + 0.5 * math.log1p(-cfg.forcing_share)
        ref = (self.keep * z, self.log_reference_std) if cfg.reference == "persistence" else None
        if self.allocation is not None:
            out = self.allocation(mu, log_std, features, geo, ref, bank, sample)
            return out if cfg.allocation == "time" else out[:2]
        return gaussian(
            mu,
            log_std,
            sample,
            n_scalar=cfg.scalars,
            color=geo,
            prior=ref,
            motion_size=cfg.motion_size,
        )

    def coarse(self, z):
        """Scalar mean and rotationally invariant RMS of the fast angular state."""
        s, e, *_ = z[..., : sum(self.cfg.core_layout)].split(self.cfg.core_layout, -1)
        return torch.cat((s.mean(-2), self.power(e).mean(-2).clamp_min(1.0e-8).sqrt()), -1)

    def feedback(self, mu, neighbor, driving, tempo=None):
        # Relax the proposal toward the slow manifold over 0.5 ps. Apply before
        # sampling, so all induced drift enters the operator KL. Amplification
        # follows a local direction shared with nearby centers.
        amount = (
            1.0 - math.exp(-STEP_PS / 0.5)
            if tempo is None
            else -torch.expm1(-tempo * (STEP_PS / 0.5))
        )
        s, e, *memory = mu.split(self.cfg.core_layout, -1)
        current = self.coarse(mu)
        shift, amplitude = (driving - current).split((self.cfg.scalars, GROUPS), -1)
        s = s + amount * shift.unsqueeze(-2)
        direction = torch.where(self.expand(amplitude).unsqueeze(-2) > 0, 0.5 * (e + neighbor), e)
        rms = self.power(direction).mean(-2).clamp_min(1.0e-6).sqrt()
        e = e + amount * direction * self.expand((amplitude / rms).clamp(-1.0, 4.0)).unsqueeze(-2)
        return torch.cat((s, e, *memory), -1)
