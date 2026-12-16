"""A stochastic field with two angular families and configurable scalar width."""

import math

import torch
from torch import nn

from . import STEP_PS
from .budget import Allocation, HARD, invert_variance
from .codes import ANGULAR, DIMS, GROUPS, Irreps, gaussian, network
from .liquid import history_features

SCALAR = 8
BLOCKS = SCALAR + 2 * GROUPS


def scalar_map(inputs, outputs):
    return nn.Identity() if inputs == outputs else nn.Linear(inputs, outputs)


class FieldBlocks(Irreps):
    def __init__(self, cfg):
        super().__init__()
        self.scalars = cfg.scalars
        self.layout = (cfg.scalars, ANGULAR, ANGULAR)
        self.n_blocks = cfg.scalars + 2 * GROUPS

    def init_interactions(self, cfg):
        if cfg.products:
            self.product = nn.Linear(self.scalars, self.n_blocks)
        if cfg.directed:
            self.transport = nn.Linear(self.scalars, self.n_blocks, bias=False)

    def interactions(self, z):
        """Scalar products and directed edge potentials shared by both dynamics."""
        s = z[..., :self.scalars]
        product = self.lift(self.product(s).float().tanh()) * z if hasattr(self, "product") else 0.
        potential = self.lift(self.transport(s).float().tanh()) if hasattr(self, "transport") else None
        return product, potential

    def lift(self, x):
        a, b = x[..., self.scalars:].split(GROUPS, -1)
        return torch.cat((x[..., :self.scalars], self.expand(a), self.expand(b)), -1)

    def bounded(self, x):
        s, a, b = x.split(self.layout, -1)

        def limit(t):
            return t * self.expand(torch.rsqrt(1 + self.power(t) / 16.0))

        return torch.cat((4 * (s / 4).tanh(), limit(a), limit(b)), -1)


class Mixing(FieldBlocks):
    """Two copies per degree, four copies for l=1 (both end blocks of DIMS).

    Mix any copies of the same degree, with a single coefficient for every m.
    The two inputs can be state + observation or state + neighborhood.
    """

    def __init__(self, cfg, *, context=0, gates=0):
        super().__init__(cfg)
        assert DIMS[0] == DIMS[-1] == 3
        self.splits = [self.scalars, 2 * 4 * (GROUPS + 2), gates]
        # Include dot products between the two distinct l=1 blocks.
        self.net = network(2 * self.scalars + 10 * GROUPS + 4 + context, cfg.width, sum(self.splits))
        groups = torch.eye(GROUPS + 2).repeat_interleave(torch.tensor((*DIMS, 3, 3)), dim=0)
        self.register_buffer("expand_mix", groups.T.contiguous(), persistent=False)

    def forward(self, h, message, context=None):
        s, a, b = h.split(self.layout, -1)
        v, c, d = message.split(self.layout, -1)
        terms = a, b, c, d
        q = torch.stack(terms, -2)
        first, last = q[..., :3], q[..., -3:]
        parts = [s, v, self._gram(q), (first * last).mean(-1)]
        if context is not None:
            parts.append(context)
        features = torch.cat(parts, -1)
        raw, w, gates = self.net(features).split(self.splits, -1)
        w = w.unflatten(-1, (2, 4, GROUPS + 2)).tanh() @ self.expand_mix
        inputs = torch.cat((q, last, first), -1)
        mixed = (w * inputs.unsqueeze(-3)).sum(-2)
        lo, rest, hi, cross_lo, cross_hi = mixed.split((3, ANGULAR - 6, 3, 3, 3), -1)
        angular = torch.cat((lo + cross_lo, rest, hi + cross_hi), -1)
        return torch.cat((raw, angular.flatten(-2)), -1), gates, features


class MultiRate(FieldBlocks):
    """Local relaxation and residual drift in the same paid field."""

    def __init__(self, cfg):
        super().__init__(cfg)
        # Six angular inputs per degree. Include the diagonal of their Gram matrix.
        inputs = 3 * self.scalars + 21 * GROUPS + 2 * self.n_blocks + cfg.environment
        self.mix_size = self.scalars + 2 * 6 * GROUPS
        self.net = network(inputs, cfg.width, 2 * (self.mix_size + self.n_blocks))
        with torch.no_grad():
            rate = self.net[-1].bias[:self.n_blocks]
            rate[self.scalars:self.scalars + GROUPS].add_(.7)
            rate[self.scalars + GROUPS:].sub_(1.5)
        self.init_interactions(cfg)

    def powers(self, z):
        s, a, b = z.split(self.layout, -1)
        return torch.cat((s.square(), self.power(a), self.power(b)), -1)

    def mix(self, raw, angular):
        s, w = raw.split((self.scalars, self.mix_size - self.scalars), -1)
        w = self.expand(w.unflatten(-1, (2, 6, GROUPS)).tanh())
        y = (w * angular.unsqueeze(-3)).sum(-2)
        return torch.cat((s, y.flatten(-2)), -1)

    def forward(self, z, geo, env):
        residual, potential = self.interactions(z)
        fields = [z, self.powers(z)]
        if potential is not None:
            fields.append(potential * z)
        # Fields, second moments and optional flux share one forward FFT.
        shells = geo.shells(torch.cat(fields, -1))
        views, variance = [z], []
        for shell in shells:
            near, second, *flux = shell.split([v.size(-1) for v in fields], -1)
            views.append(near)
            variance.append((second - self.powers(near)).clamp_min(0))
            if flux:
                # Directed edge weight p_j - p_i is a scalar for each whole block.
                residual = residual + (flux[0] - potential * near) / geo.pitch[:, None, None]
        return self._relax(z, env, views, variance, residual)

    def _relax(self, z, env, views, variance, residual):
        """Deterministic controls and integration, downstream of both FFTs."""
        terms = [v for field in views for v in field[..., self.scalars:].chunk(2, -1)]
        angular = torch.stack(terms, -2)
        features = torch.cat([*(v[..., :self.scalars] for v in views), self._gram(angular),
                              *variance, env[:, None].expand(-1, z.size(1), -1)], -1)
        rates, log, target, drift = self.net(features).split(
            (self.n_blocks, self.n_blocks, self.mix_size, self.mix_size), -1)
        # The projection returns FP32 controls, including the slow rates.
        gamma = (math.log(0.001) + math.log(6500.0) * rates.sigmoid()).exp()
        fraction = self.lift(-torch.expm1(-STEP_PS * gamma))
        mu = torch.lerp(z, self.bounded(self.mix(target, angular)), fraction)
        mu = mu + STEP_PS * (0.1 + 0.9 * fraction) * self.bounded(self.mix(drift, angular) + residual)
        return mu, log, features


class Prefix(Irreps):
    """Causal scan. The working accumulator is discarded after the two initial draws."""

    def __init__(self, cfg):
        super().__init__()
        self.scalars = cfg.scalars
        self.encode_scalars = scalar_map(SCALAR, cfg.scalars)
        self.update = Mixing(cfg, gates=cfg.scalars + 2 * GROUPS)
        summary_size = SCALAR + 3 * GROUPS
        self.noise = network(summary_size, cfg.width, self.update.n_blocks)
        self.environment = network(2 * summary_size, cfg.width, 2 * cfg.environment)
        observed = 2 * (4 + GROUPS)
        if cfg.lagged_env:
            self.lags = nn.Linear(8 * observed, 2 * cfg.environment, bias=False)
            nn.init.zeros_(self.lags.weight)
        if cfg.cage_env:
            self.cage = nn.Linear(3 * observed, 2 * cfg.environment, bias=False)
            nn.init.zeros_(self.cage.weight)

    def forward(self, x, sample):
        a, b = x[..., 4:].unbind(-2)
        summary = torch.cat((x[..., :4].flatten(-2), self.invariants((a, b))), -1)
        var, mean = torch.var_mean(summary, dim=(1, 2), unbiased=False)
        stats = torch.cat((mean, (var + 1e-6).sqrt()), -1)
        encoded = self.environment(stats)
        if hasattr(self, "lags"):
            encoded = encoded + self.lags(history_features(x, cage=False)).float()
        if hasattr(self, "cage"):
            encoded = encoded + self.cage(history_features(x, cage=True)).float()
        mu, ls = encoded.chunk(2, -1)
        env, env_cost = gaussian(mu, -1.5 + 2.5 * ls.tanh(), sample)

        scalars = self.encode_scalars(x[..., :4].flatten(-2))
        obs = torch.cat((scalars, a, b), -1)
        h = torch.zeros_like(obs[:, 0])
        for frame in obs.unbind(1):
            delta, gate, _ = self.update(h, frame)
            h = torch.lerp(h, self.update.bounded(frame + delta), self.update.lift(gate.sigmoid()))
        log = -2.0 + 2.5 * self.noise(summary[:, -1]).tanh()
        z, cost = gaussian(h, self.update.lift(log), sample, n_scalar=self.scalars)
        return z, env, cost, env_cost


class Transition(nn.Module):
    """No clock, prescribed trace, cumulative velocity, or separate global trajectory."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.scalars = cfg.scalars
        blocks = cfg.scalars + 2 * GROUPS
        self.update = (MultiRate(cfg) if cfg.multi_rate else
                       Mixing(cfg, context=cfg.environment + cfg.scalars, gates=2 * blocks))
        self.allocation = (
            Allocation(cfg, self.update.net[0].in_features) if cfg.allocation in HARD else None
        )
        # Fixed OU law, also used to price conditional proposals for diagnostics.
        dt = STEP_PS * cfg.rate_ps
        self.register_buffer("keep", torch.tensor(math.exp(-dt)), persistent=False)
        self.register_buffer(
            "log_reference_std",
            torch.tensor(0.5 * math.log(-math.expm1(-2 * dt))),
            persistent=False,
        )
        if cfg.conditional_prior and cfg.reference == "persistence":
            self.speed = nn.Linear(cfg.environment, blocks)
            nn.init.zeros_(self.speed.weight)
            nn.init.zeros_(self.speed.bias)
            if cfg.multi_rate:
                with torch.no_grad():
                    self.speed.bias[self.scalars + GROUPS:].fill_(-1.5)
        if not cfg.multi_rate:
            self.update.init_interactions(cfg)

    def reference_constants(self, env):
        if self.cfg.reference == "independent":
            return None, env.new_zeros(())
        if not self.cfg.conditional_prior:
            return self.keep, self.log_reference_std
        # One positive rate per irrep, shared across space. Same F for q and p.
        rate = self.cfg.rate_ps * torch.exp(4.0 * (self.speed(env).float() / 2).tanh())
        dt = STEP_PS * self.update.lift(rate)[:, None]
        return torch.exp(-dt), 0.5 * torch.log(-torch.expm1(-2 * dt))

    def reference(self, z, env, geo=None, *, constants=None):
        decay, log_std = self.reference_constants(env) if constants is None else constants
        return (torch.zeros_like(z) if decay is None else decay * z), log_std

    def parameters_at(self, z, env, geo, prior=None):
        if self.cfg.multi_rate:
            mu, log, features = self.update(z, geo, env)
        else:
            context = torch.cat((env, z[..., :self.scalars].mean(-2)), -1)
            context = context[:, None].expand(-1, z.shape[1], -1)
            near = geo.neighbors(z)
            change, heads, features = self.update(z, near, context)
            product, potential = self.update.interactions(z)
            if potential is not None:
                flux = geo.neighbors(potential * z) - potential * near
                change = change + flux / geo.pitch[:, None, None]
            gates, log = heads.chunk(2, -1)
            gate = self.update.lift((gates - 2.0).sigmoid())
            change = change + product
            if self.cfg.innovation:
                # Preserve a zero correction up to the per-block norm bound.
                target = z + gate * self.update.bounded(change)
                scalar, a, b = target.split(self.update.layout, -1)
                power = torch.cat((scalar.square(), a.square() @ self.update.blocks,
                                   b.square() @ self.update.blocks), -1)
                mu = target * self.update.lift(4.0 * power.clamp_min(16.).rsqrt())
            else:
                mu = torch.lerp(z, self.update.bounded(z + change), gate)
        if self.cfg.innovation:
            center, ls = self.reference(z, env, geo) if prior is None else prior
            amp = 2.0 * log.tanh()
            if self.allocation is None:
                return mu, ls + self.update.lift(invert_variance(amp)), features
            return geo.whiten(mu - center) * (-ls).exp(), amp, features
        return mu, self.update.lift(-2.0 + 2.5 * log.tanh()), features

    @torch.no_grad()
    def fixed_price(self, z, env, geo, bank=None):
        """Diagnostic KL per site to the original, environment-independent OU law."""
        from .budget import NATS
        a = self.allocation
        center, ls = self.reference(z, env, geo)
        u, h, features = self.parameters_at(z, env, geo, (center, ls))
        if a is None:
            return gaussian(u, h, False, color=geo, prior=(self.keep * z, self.log_reference_std))[1]
        u, h = a.coordinates(u, h, geo, center, ls, innovation=self.cfg.innovation)
        shift, ratio = a.limit(u, h, a.grants(features, bank)[0])
        diff = ls - self.log_reference_std
        offset = geo.whiten(center - self.keep * z) * (-self.log_reference_std).exp()
        delta = offset + shift * diff.exp()
        log_ratio = diff + ratio @ a.blocks.T
        return (delta.square() + torch.expm1(2 * log_ratio) - 2 * log_ratio).sum(-1) / NATS

    def forward(self, z, env, geo, sample, bank=None, *, constants=None):
        prior = self.reference(z, env, geo, constants=constants)
        mu, log, features = self.parameters_at(z, env, geo, prior)
        if self.allocation is None:
            return gaussian(mu, log, sample, n_scalar=self.scalars, color=geo, prior=prior)
        # Budget projection and the recomputed KL must share FP32 coordinates.
        with torch.amp.autocast(z.device.type, enabled=False):
            draw, cost, carry = self.allocation(
                mu, log, features, geo, prior, bank, sample, innovation=self.cfg.innovation
            )
        return (draw, cost, carry) if self.cfg.allocation == "time" else (draw, cost)


class Readout(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.scalars = cfg.scalars
        self.decode_scalars = scalar_map(cfg.scalars, SCALAR)
        self.mix = Mixing(cfg)
        if cfg.micro_noise:
            with torch.random.fork_rng(devices=[]):
                self.micro = nn.Linear(self.scalars, 2 * (4 + GROUPS))
                nn.init.zeros_(self.micro.weight)
                nn.init.constant_(self.micro.bias, -3.0)

    def observe(self, x, z, noise=None):
        logits = self.micro(z[..., :self.scalars]).float().unflatten(-1, (2, 4 + GROUPS))
        s = torch.cat((logits[..., :4], self.mix.expand(logits[..., 4:])), -1)
        return x + s.sigmoid() * (torch.randn_like(x) if noise is None else noise)

    def forward(self, z, geo):
        delta, _, _ = self.mix(z, geo.neighbors(z))
        s, a, b = (z + delta).split(self.mix.layout, -1)
        s = self.decode_scalars(s)
        return torch.cat((s.unflatten(-1, (2, 4)), torch.stack((a, b), -2)), -1)
