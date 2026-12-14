"""An 88-component stochastic field. Only a sampled field and context survive a step."""

import math

import torch
from torch import nn

from . import STEP_PS
from .budget import Allocation, HARD
from .codes import ANGULAR, DIMS, GROUPS, Irreps, Rate, gaussian, network
from .motion import LAGS

SCALAR = 8
LAYOUT = (SCALAR, ANGULAR, ANGULAR)
BLOCKS = SCALAR + 2 * GROUPS


def pack(x):
    return torch.cat((x[..., :4].flatten(-2), x[..., 4:].flatten(-2)), -1)


def field_rate(cost):
    # The two angular families are peers. No dedicated memory channel.
    return Rate(cost.scalar, cost.angular + cost.memory, torch.zeros_like(cost.scalar))


class FieldBlocks(Irreps):
    def lift(self, x):
        a, b = x[..., SCALAR:].split(GROUPS, -1)
        return torch.cat((x[..., :SCALAR], self.expand(a), self.expand(b)), -1)

    def bounded(self, x):
        s, a, b = x.split(LAYOUT, -1)

        def limit(t):
            return t * self.expand(torch.rsqrt(1 + self.power(t) / 16.0))

        return torch.cat((4 * (s / 4).tanh(), limit(a), limit(b)), -1)


class Mixing(FieldBlocks):
    """Two copies per degree, four copies for l=1 (both end blocks of DIMS).

    Mix any copies of the same degree, with a single coefficient for every m.
    The two inputs can be state + observation or state + neighborhood.
    """

    def __init__(self, cfg, *, context=0, gates=0):
        super().__init__()
        assert DIMS[0] == DIMS[-1] == 3
        self.splits = [SCALAR, 2 * 4 * (GROUPS + 2), gates]
        # Include dot products between the two distinct l=1 blocks.
        self.net = network(2 * SCALAR + 10 * GROUPS + 4 + context, cfg.width, sum(self.splits))
        groups = torch.eye(GROUPS + 2).repeat_interleave(torch.tensor((*DIMS, 3, 3)), dim=0)
        self.register_buffer("expand_mix", groups.T.contiguous(), persistent=False)

    def forward(self, h, message, context=None):
        s, a, b = h.split(LAYOUT, -1)
        v, c, d = message.split(LAYOUT, -1)
        terms = a, b, c, d
        q = torch.stack(terms, -2)
        first, last = q[..., :3], q[..., -3:]
        parts = [s, v, self.invariants(terms), (first * last).mean(-1)]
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
        super().__init__()
        # Six angular inputs per degree. Include the diagonal of their Gram matrix.
        inputs = 3 * SCALAR + 21 * GROUPS + 2 * BLOCKS + cfg.environment
        self.mix_size = SCALAR + 2 * 6 * GROUPS
        self.net = network(inputs, cfg.width, 2 * (self.mix_size + BLOCKS))
        with torch.no_grad():
            rate = self.net[-1].bias[:BLOCKS]
            rate[SCALAR:SCALAR + GROUPS].add_(.7)
            rate[SCALAR + GROUPS:].sub_(.7)
        if cfg.products:
            self.product = nn.Linear(SCALAR, BLOCKS)
        if cfg.directed:
            self.transport = nn.Linear(SCALAR, BLOCKS, bias=False)

    def powers(self, z):
        s, a, b = z.split(LAYOUT, -1)
        return torch.cat((s.square(), self.power(a), self.power(b)), -1)

    def mix(self, raw, angular):
        s, w = raw.split((SCALAR, self.mix_size - SCALAR), -1)
        w = self.expand(w.unflatten(-1, (2, 6, GROUPS)).tanh())
        y = (w * angular.unsqueeze(-3)).sum(-2)
        return torch.cat((s, y.flatten(-2)), -1)

    def forward(self, z, geo, env):
        s = z[..., :SCALAR]
        fields = [z, self.powers(z)]
        if hasattr(self, "transport"):
            potential = self.lift(self.transport(s).tanh())
            fields.append(potential * z)
        # Fields, second moments and optional flux share one forward FFT.
        shells = geo.shells(torch.cat(fields, -1))
        views, variance = [z], []
        residual = 0.
        for shell in shells:
            near, second, *flux = shell.split([v.size(-1) for v in fields], -1)
            views.append(near)
            variance.append((second - self.powers(near)).clamp_min(0))
            if flux:
                # Directed edge weight p_j - p_i is a scalar for each whole block.
                residual = residual + (flux[0] - potential * near) / geo.pitch[:, None, None]
        if hasattr(self, "product"):
            residual = residual + self.lift(self.product(s).tanh()) * z
        terms = [v for field in views for v in field[..., SCALAR:].chunk(2, -1)]
        features = torch.cat([*(v[..., :SCALAR] for v in views), self.invariants(terms),
                              *variance, env[:, None].expand(-1, z.size(1), -1)], -1)
        rates, log, target, drift = self.net(features).split(
            (BLOCKS, BLOCKS, self.mix_size, self.mix_size), -1)
        gamma = (math.log(.01) + math.log(650.) * rates.sigmoid()).exp()
        fraction = self.lift(-torch.expm1(-STEP_PS * gamma))
        angular = torch.stack(terms, -2)
        mu = torch.lerp(z, self.bounded(self.mix(target, angular)), fraction)
        mu = mu + STEP_PS * self.bounded(self.mix(drift, angular) + residual)
        return mu, log, features


class Prefix(Irreps):
    """Causal scan. The working accumulator is discarded after the two initial draws."""

    def __init__(self, cfg):
        super().__init__()
        self.update = Mixing(cfg, gates=BLOCKS)
        self.noise = network(SCALAR + 3 * GROUPS, cfg.width, BLOCKS)
        self.environment = network(2 * (SCALAR + 3 * GROUPS), cfg.width, 2 * cfg.environment)
        self.general = cfg.multi_rate
        observed = 2 * (4 + GROUPS)
        if cfg.lagged_env:
            with torch.random.fork_rng(devices=[]):
                self.lags = nn.Linear(8 * observed if self.general else 4 * 2 * 5,
                                      2 * cfg.environment, bias=False)
                nn.init.zeros_(self.lags.weight)
        if cfg.cage_env:
            from .liquid import CAGE_DIM
            with torch.random.fork_rng(devices=[]):
                self.cage = nn.Linear(3 * observed if self.general else CAGE_DIM,
                                      2 * cfg.environment, bias=False)
                nn.init.zeros_(self.cage.weight)
        self.register_buffer("delta_scale", torch.ones(len(LAGS), 2, 4 + ANGULAR), persistent=False)

    def forward(self, x, sample):
        a, b = x[..., 4:].unbind(-2)
        summary = torch.cat((x[..., :4].flatten(-2), self.invariants((a, b))), -1)
        var, mean = torch.var_mean(summary, dim=(1, 2), unbiased=False)
        stats = torch.cat((mean, (var + 1e-6).sqrt()), -1)
        encoded = self.environment(stats)
        if hasattr(self, "lags"):
            from .liquid import history_features, lag_features
            encoded = encoded + self.lags(history_features(x, cage=False) if self.general else lag_features(x))
        if hasattr(self, "cage"):
            from .liquid import cage_features, history_features
            encoded = encoded + self.cage(history_features(x, cage=True) if self.general else cage_features(x))
        mu, ls = encoded.chunk(2, -1)
        env, env_cost = gaussian(mu, -1.5 + 2.5 * ls.tanh(), sample)

        obs = pack(x)
        h = torch.zeros_like(obs[:, 0])
        for frame in obs.unbind(1):
            delta, gate, _ = self.update(h, frame)
            h = torch.lerp(h, self.update.bounded(frame + delta), self.update.lift(gate.sigmoid()))
        log = -2.0 + 2.5 * self.noise(summary[:, -1]).tanh()
        z, cost = gaussian(h, self.update.lift(log), sample, n_scalar=SCALAR)
        return z, env, field_rate(cost), env_cost


class Transition(nn.Module):
    """No clock, prescribed trace, cumulative velocity, or separate global trajectory."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.update = (MultiRate(cfg) if cfg.multi_rate else
                       Mixing(cfg, context=cfg.environment + SCALAR, gates=2 * BLOCKS))
        self.allocation = (
            Allocation(cfg, self.update.net[0].in_features) if cfg.allocation in HARD else None
        )
        # The same public persistence prior for all 88 components.
        dt = STEP_PS * cfg.rate_ps
        self.register_buffer("keep", torch.tensor(math.exp(-dt)), persistent=False)
        self.register_buffer(
            "log_reference_std",
            torch.tensor(0.5 * math.log(-math.expm1(-2 * dt))),
            persistent=False,
        )
        with torch.random.fork_rng(devices=[]):
            if cfg.conditional_prior or cfg.kinetic_gate:
                self.speed = nn.Linear(cfg.environment, BLOCKS)
                nn.init.zeros_(self.speed.weight)
                nn.init.zeros_(self.speed.bias)
            if cfg.kinetic_gate:
                self.solid_head = nn.Linear(3 * 4, BLOCKS)
                nn.init.zeros_(self.solid_head.weight)
                nn.init.zeros_(self.solid_head.bias)
            if not cfg.multi_rate and (cfg.products or cfg.directed or cfg.bistable):
                from .liquid import Couplings
                self.couplings = Couplings(cfg)

    def mobility(self, env):
        return torch.sigmoid(self.speed(env) + math.log(2.0))

    def reference(self, z, env, geo=None):
        if self.cfg.kinetic_gate:
            rate = self.cfg.rate_ps * (0.015 + 1.485 * self.mobility(env))
            local = rate[:, None]
            if geo is not None:
                from .liquid import order_views
                _, inv = order_views(z, geo)
                local = local * (0.04 + 0.96 * torch.sigmoid(2.5 + self.solid_head(inv)))
            dt = STEP_PS * self.update.lift(local)
            return torch.exp(-dt) * z, 0.5 * torch.log(-torch.expm1(-2 * dt).clamp_max(-1e-7))
        if not self.cfg.conditional_prior:
            return self.keep * z, self.log_reference_std
        # One positive rate per irrep, shared across space. Same F for q and p.
        rate = self.cfg.rate_ps * torch.exp(4.0 * (self.speed(env) / 2).tanh())
        dt = STEP_PS * self.update.lift(rate)[:, None]
        return torch.exp(-dt) * z, 0.5 * torch.log(-torch.expm1(-2 * dt))

    def parameters_at(self, z, env, geo):
        if self.cfg.multi_rate:
            mu, log, features = self.update(z, geo, env)
            if self.cfg.innovation:
                center, ls = self.reference(z, env, geo)
                return geo.whiten(mu - center) * (-ls).exp(), 2.0 * log.tanh(), features
            return mu, self.update.lift(-2.0 + 2.5 * log.tanh()), features
        # The global message is recomputed from the paid field on every step.
        context = torch.cat((env, z[..., :SCALAR].mean(-2)), -1)
        context = context[:, None].expand(-1, z.shape[1], -1)
        change, heads, features = self.update(z, geo.neighbors(z), context)
        if hasattr(self, "couplings"):
            change = change + self.couplings(z, geo, env)
        gates, log = heads.chunk(2, -1)
        gate = self.update.lift((gates - 2.0).sigmoid())
        if self.cfg.kinetic_gate:
            gate = gate * self.update.lift(self.mobility(env))[:, None]
        if self.cfg.innovation:
            # A zero correction proposes persistence. Charge the OU compensation
            # to the same KL budget, including the spatial whitening transform.
            target = z + gate * self.update.bounded(change)
            blocks = self.allocation.blocks
            power = target.square() @ blocks
            target = target * ((4.0 * power.clamp_min(16.).rsqrt()) @ blocks.T)
            center, ls = self.reference(z, env, geo)
            residual = geo.whiten(target - center) * (-ls).exp()
            return residual, 2.0 * log.tanh(), features
        mu = torch.lerp(z, self.update.bounded(z + change), gate)
        return mu, self.update.lift(-2.0 + 2.5 * log.tanh()), features

    @torch.no_grad()
    def fixed_price(self, z, env, geo):
        """Diagnostic KL per site to the original, environment-independent OU law."""
        from .budget import NATS
        a = self.allocation
        center, ls = self.reference(z, env, geo)
        u, h, features = self.parameters_at(z, env, geo)
        if a is None:
            return gaussian(u, h, False, color=geo, prior=(self.keep * z, self.log_reference_std))[1]
        if not self.cfg.innovation:
            u, h, _ = a.coordinates(u, h, geo, center, ls)
        shift, ratio = a.limit(u, h, a.grants(features, None)[0])
        diff = ls - self.log_reference_std
        offset = geo.whiten(center - self.keep * z) * (-self.log_reference_std).exp()
        delta = offset + shift * diff.exp()
        log_ratio = diff + ratio @ a.blocks.T
        return (delta.square() + torch.expm1(2 * log_ratio) - 2 * log_ratio).sum(-1) / NATS

    def forward(self, z, env, geo, sample, driving=None):
        if driving is not None:
            raise ValueError("The unified transition cannot consume a slow driver")
        mu, log, features = self.parameters_at(z, env, geo)
        prior = self.reference(z, env, geo) if self.cfg.reference == "persistence" else None
        if self.cfg.innovation:
            center, ls = prior
            grant, carry = self.allocation.grants(features, None)
            draw, cost, _ = self.allocation.project(
                mu, log, grant, carry, geo, center, ls, ls, sample
            )
            return draw, field_rate(cost)
        if self.allocation is None:
            draw, cost = gaussian(mu, log, sample, n_scalar=SCALAR, color=geo, prior=prior)
        else:
            draw, cost, _ = self.allocation(mu, log, features, geo, prior, None, sample)
        return draw, field_rate(cost)


class Readout(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mix = Mixing(cfg)
        if cfg.micro_noise:
            with torch.random.fork_rng(devices=[]):
                self.micro = nn.Linear(SCALAR, 2 * (4 + GROUPS))
                nn.init.zeros_(self.micro.weight)
                nn.init.constant_(self.micro.bias, -3.0)

    def observe(self, x, z):
        logits = self.micro(z[..., :SCALAR]).unflatten(-1, (2, 4 + GROUPS))
        s = torch.cat((logits[..., :4], self.mix.expand(logits[..., 4:])), -1)
        return x + s.sigmoid() * torch.randn_like(x)

    def forward(self, z, geo):
        delta, _, _ = self.mix(z, geo.neighbors(z))
        s, a, b = (z + delta).split(LAYOUT, -1)
        return torch.cat((s.unflatten(-1, (2, 4)), torch.stack((a, b), -2)), -1)
