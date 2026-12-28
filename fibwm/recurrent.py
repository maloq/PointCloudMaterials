"""A stochastic field with two angular families and configurable scalar width."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from . import STEP_PS
from .budget import Allocation, HARD, invert_variance
from .codes import ANGULAR, DIMS, GROUPS, Irreps, Rate, gaussian, network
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
        lead = h.shape[:-1]
        if context is not None:
            context = context.flatten(0, -2)
        out, gates, features = self._mix(h.flatten(0, -2), message.flatten(0, -2), context)
        return out.view(*lead, -1), gates.view(*lead, self.splits[-1]), features.view(*lead, -1)

    def _mix(self, h, message, context):
        # Only matrices enter the compiled region, including for time-batched readout.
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
        weights = w.tanh().view(-1, GROUPS + 2) @ self.expand_mix
        inputs = torch.cat((q, last, first), -1)
        left, right = weights.view(len(h), 8, -1).chunk(2, 1)
        mixed = torch.stack(((left * inputs).sum(1), (right * inputs).sum(1)), 1)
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
        if cfg.steerable_shells:
            # Share the spectral transform between the two angular families.
            self.steer_in = nn.Linear(self.scalars, GROUPS, bias=False)
            self.steer_out = nn.Linear(GROUPS, self.scalars, bias=False)
            self.steer_mix = nn.Parameter(torch.full((4, GROUPS), .5))

    def _steer(self, z, geo):
        scalar, a, b = z.split(self.layout, -1)
        ia, ib, oa, ob = self.expand(self.steer_mix).unbind()
        div, grad = geo.steer(self.steer_in(scalar).float(), ia * a + ib * b)
        return torch.cat((self.steer_out(div).float(), oa * grad, ob * grad), -1)

    def powers(self, z):
        s, a, b = z.split(self.layout, -1)
        return torch.cat((s.square(), self.power(a), self.power(b)), -1)

    def mix(self, raw, angular):
        s, w = raw.split((self.scalars, self.mix_size - self.scalars), -1)
        weights = self.expand(w.tanh().view(-1, GROUPS))
        left, right = weights.view(len(raw), 12, ANGULAR).chunk(2, 1)
        return torch.cat((s, (left * angular).sum(1), (right * angular).sum(1)), -1)

    def _fields(self, z):
        residual, potential = self.interactions(z)
        fields = [z, self.powers(z)]
        if potential is not None:
            fields.append(potential * z)
        return residual, potential, torch.cat(fields, -1)

    def forward(self, z, geo, env):
        # Fields, second moments and optional flux share one forward FFT.
        residual, potential, fields = self._fields(z)
        if hasattr(self, "steer_in"):
            residual = residual + self._steer(z, geo)
        shells = geo.shells(fields)
        widths = [z.size(-1), self.n_blocks]
        if potential is not None:
            widths.append(z.size(-1))
        views, variance = [z], []
        for shell in shells:
            near, second, *flux = shell.split(widths, -1)
            views.append(near)
            variance.append((second - self.powers(near)).clamp_min(0))
            if flux:
                # Directed edge weight p_j - p_i is a scalar for each whole block.
                residual = residual + (flux[0] - potential * near) / geo.pitch[:, None, None]
        return self._relax(z, env, views, variance, residual)

    def _relax(self, z, env, views, variance, residual):
        """Deterministic controls and integration, downstream of both FFTs."""
        lead = z.shape[:-1]
        env = env[:, None].expand(-1, z.size(1), -1).flatten(0, -2)
        views = [v.flatten(0, -2) for v in views]
        variance = [v.flatten(0, -2) for v in variance]
        z = views[0]
        if torch.is_tensor(residual):
            residual = residual.flatten(0, -2)
        terms = [v for field in views for v in field[..., self.scalars:].chunk(2, -1)]
        angular = torch.stack(terms, -2)
        features = torch.cat([*(v[..., :self.scalars] for v in views), self._gram(angular),
                              *variance, env], -1)
        rates, log, target, drift = self.net(features).split(
            (self.n_blocks, self.n_blocks, self.mix_size, self.mix_size), -1)
        # The projection returns FP32 controls, including the slow rates.
        gamma = (math.log(0.001) + math.log(6500.0) * rates.sigmoid()).exp()
        fraction = self.lift(-torch.expm1(-STEP_PS * gamma))
        mu = torch.lerp(z, self.bounded(self.mix(target, angular)), fraction)
        mu = mu + STEP_PS * (0.1 + 0.9 * fraction) * self.bounded(self.mix(drift, angular) + residual)
        return mu.view(*lead, -1), log.view(*lead, -1), features.view(*lead, -1)


class FreeEnergyLangevin(FieldBlocks):
    """Local neural potential, isotropic surface tension and stochastic kinetics."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.inv_dim = self.scalars + 3 * GROUPS
        h = cfg.free_energy_width
        self.w1 = nn.Linear(self.inv_dim + cfg.environment, h)
        self.w2 = nn.Linear(h, h)
        self.w3 = nn.Linear(h, 1, bias=False)
        nn.init.normal_(self.w3.weight, std=.05 / math.sqrt(h))
        self.kappa_net = network(cfg.environment, cfg.width, 2 * self.n_blocks)
        self.kin_net = network(self.inv_dim + self.n_blocks + cfg.environment,
                               cfg.width, 2 * self.n_blocks)
        self.aux = MultiRate(cfg) if cfg.dynamics == "fe_hybrid" else None

    def _local(self, z):
        s, a, b = z.split(self.layout, -1)
        ra = (self.power(a) + 1e-4).sqrt()
        rb = (self.power(b) + 1e-4).sqrt()
        return torch.cat((s, ra, rb, (a * b) @ self.mean), -1)

    def _hidden(self, u, env):
        if env.ndim < u.ndim:
            env = env.unsqueeze(-2)
        x = self.w1(torch.cat((u, env.expand(*u.shape[:-1], -1)), -1))
        return x, self.w2(F.silu(x))

    def local_potential(self, z, env):
        """Scalar density at each site, excluding the nonlocal shell energy."""
        with torch.amp.autocast(z.device.type, enabled=False):
            _, y = self._hidden(self._local(z), env)
            wall = (.001 / 256) * z.square().sum(-1).square()
            return self.w3(F.silu(y)).squeeze(-1) + wall

    def _potential_grad(self, z, env, u=None):
        def dsilu(x):
            sig = x.sigmoid()
            return sig * (1 + x * (1 - sig))

        # Keep the analytic derivative and its parameter gradients in FP32.
        with torch.amp.autocast(z.device.type, enabled=False):
            if u is None:
                u = self._local(z)
            x, y = self._hidden(u, env)
            gy = dsilu(y) * self.w3.weight[0]
            gx = dsilu(x) * (gy @ self.w2.weight)
            gu = gx @ self.w1.weight[:, :self.inv_dim]
            gs, ga, gb, gc = gu.split((self.scalars, GROUPS, GROUPS, GROUPS), -1)
            ra, rb, _ = u[..., self.scalars:].chunk(3, -1)
            _, a, b = z.split(self.layout, -1)
            # mean.T both broadcasts and divides by 2l+1, unlike expand().
            cross = gc @ self.mean.T
            da = a * ((ga / ra) @ self.mean.T) + b * cross
            db = b * ((gb / rb) @ self.mean.T) + a * cross
            wall = (.004 / 256) * z.square().sum(-1, keepdim=True) * z
            return torch.cat((gs, da, db), -1) + wall

    def _limit_force(self, force):
        # A componentwise nonlinearity would rotate angular blocks incorrectly.
        def limit(v):
            r = (self.power(v) / 400).clamp_min(1e-12).sqrt()
            return v * self.expand(r.tanh() / r)

        s, a, b = force.split(self.layout, -1)
        return torch.cat((20 * (s / 20).tanh(), limit(a), limit(b)), -1)

    def _step_core(self, z, env, near1, near2):
        with torch.amp.autocast(z.device.type, enabled=False):
            u = self._local(z)
        grad = self._potential_grad(z, env, u)
        k1, k2 = F.softplus(self.kappa_net(env) - .5).chunk(2, -1)
        diff = near1 - z
        surface = self.lift(k1)[:, None] * diff + self.lift(k2)[:, None] * (near2 - z)
        s, a, b = diff.split(self.layout, -1)
        features = torch.cat((u, s.abs(), (self.power(a) + 1e-4).sqrt(),
                              (self.power(b) + 1e-4).sqrt(),
                              env[:, None].expand(-1, z.size(1), -1)), -1)
        mob, log = self.kin_net(features).chunk(2, -1)
        mobility = self.lift((-1.5 + 4 * mob.sigmoid()).exp())
        delta = self._limit_force(mobility * (surface - grad))
        return delta, self.lift(-3 + 2.5 * log.tanh()), features

    def forward(self, z, geo, env):
        delta, log, features = self._step_core(z, env, *geo.shells(z))
        if self.aux is not None:
            # MultiRate returns an integrated mean. Convert it back to drift per ps.
            mu, _, _ = self.aux(z, geo, env)
            delta = delta + .25 * (mu - z) / STEP_PS
        return self.bounded(z + STEP_PS * delta), log, features


class FlowStepOperator(FieldBlocks):
    """Conditional rectified flow on one macro interval with frozen context."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.steps = cfg.flow_ode_steps
        inputs = 4 * self.scalars + 36 * GROUPS + 4 + cfg.environment
        self.net = network(inputs, cfg.width, self.scalars + 2 * 8 * GROUPS)

    def _velocity_core(self, x, tau, z, near1, near2, env):
        views = (x, z, near1, near2)
        angular = torch.stack([v for field in views
                               for v in field[..., self.scalars:].chunk(2, -1)], -2)
        angle = math.pi * tau
        time = torch.cat((tau, angle.sin(), angle.cos(), (2 * angle).sin()), -1)
        features = torch.cat([*(v[..., :self.scalars] for v in views), self._gram(angular),
                              time.expand(-1, z.size(1), -1),
                              env[:, None].expand(-1, z.size(1), -1)], -1)
        raw = self.net(features)
        weights = self.expand(raw[..., self.scalars:].unflatten(-1, (2, 8, GROUPS)).tanh())
        mixed = (weights * angular.unsqueeze(-3)).sum(-2).flatten(-2)
        return self.bounded(torch.cat((raw[..., :self.scalars], mixed), -1))

    def velocity(self, x_tau, tau, z_t, near1, near2, env):
        if not torch.is_tensor(tau):
            tau = z_t.new_full((len(z_t), 1, 1), tau)
        else:
            tau = tau.reshape(-1, 1, 1).expand(len(z_t), 1, 1)
        return self._velocity_core(x_tau, tau, z_t, near1, near2, env)

    @staticmethod
    def _noisy_start(z, geo):
        return z + geo.color_noise(.35 * torch.randn_like(z))

    def forward(self, z, geo, env, sample=True):
        near1, near2 = geo.shells(z)
        x = self._noisy_start(z, geo) if sample else z
        for k in range(self.steps):
            x = x + self.velocity(x, k / self.steps, z, near1, near2, env) / self.steps
        zeros = z.new_zeros(z.shape[:-1])
        return self.bounded(x), Rate(zeros, zeros)

    def flow_matching_loss(self, z_pairs_start, z_pairs_target, geo, env):
        z, target = z_pairs_start, z_pairs_target
        tau = torch.rand(len(z), 1, 1, device=z.device, dtype=z.dtype)
        x0 = self._noisy_start(z, geo)
        x = torch.lerp(x0, target, tau)
        v = self.velocity(x, tau, z, *geo.shells(z), env)
        return (v - (target - x0)).square().mean()


class Prefix(Irreps):
    """Causal scan. The working accumulator is discarded after the two initial draws."""

    def __init__(self, cfg):
        super().__init__()
        self.scalars = cfg.scalars
        self.obs_scalars = cfg.obs_scalars
        self.mz_steady_init = cfg.mz_steady_init
        self.encode_scalars = scalar_map(2 * self.obs_scalars, cfg.scalars)
        self.update = Mixing(cfg, gates=cfg.scalars + 2 * GROUPS)
        summary_size = 2 * self.obs_scalars + 3 * GROUPS
        self.noise = network(summary_size, cfg.width, self.update.n_blocks)
        self.environment = network(2 * summary_size, cfg.width, 2 * cfg.environment)
        observed = 2 * (self.obs_scalars + GROUPS)
        if cfg.lagged_env:
            self.lags = nn.Linear(8 * observed, 2 * cfg.environment, bias=False)
            nn.init.zeros_(self.lags.weight)
        if cfg.cage_env:
            self.cage = nn.Linear(3 * observed, 2 * cfg.environment, bias=False)
            nn.init.zeros_(self.cage.weight)

    def forward(self, x, sample, *, memory_step=None):
        a, b = x[..., self.obs_scalars:].unbind(-2)
        observed = x[..., :self.obs_scalars].flatten(-2)
        summary = torch.cat((observed, self.invariants((a, b))), -1)
        var, mean = torch.var_mean(summary, dim=(1, 2), unbiased=False)
        stats = torch.cat((mean, (var + 1e-6).sqrt()), -1)
        encoded = self.environment(stats)
        if hasattr(self, "lags"):
            encoded = encoded + self.lags(history_features(x, cage=False)).float()
        if hasattr(self, "cage"):
            encoded = encoded + self.cage(history_features(x, cage=True)).float()
        mu, ls = encoded.chunk(2, -1)
        env, env_cost = gaussian(mu, -1.5 + 2.5 * ls.tanh(), sample, cauchy_tau=None)

        scalars = self.encode_scalars(observed)
        obs = torch.cat((scalars, a, b), -1)
        h = torch.zeros_like(obs[:, 0])
        mz = None if self.mz_steady_init else 0.
        for frame in obs.unbind(1):
            delta, gate, _ = self.update(h, frame)
            h = torch.lerp(h, self.update.bounded(frame + delta), self.update.lift(gate.sigmoid()))
            if memory_step is not None:
                mz = memory_step(mz, h)
        log = -2.0 + 2.5 * self.noise(summary[:, -1]).tanh()
        z, cost = gaussian(h, self.update.lift(log), sample, n_scalar=self.scalars, cauchy_tau=None)
        if memory_step is not None:
            return z, env, cost, env_cost, mz
        return z, env, cost, env_cost


class Transition(nn.Module):
    """No clock, prescribed trace, cumulative velocity, or separate global trajectory."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.scalars = cfg.scalars
        blocks = cfg.scalars + 2 * GROUPS
        if cfg.dynamics == "flow_step":
            self.update = FlowStepOperator(cfg)
        elif cfg.dynamics in ("free_energy", "fe_hybrid"):
            self.update = FreeEnergyLangevin(cfg)
        elif cfg.multi_rate:
            self.update = MultiRate(cfg)
        else:
            self.update = Mixing(cfg, context=cfg.environment + cfg.scalars, gates=2 * blocks)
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
        if cfg.dynamics != "flow_step" and cfg.conditional_prior and cfg.reference == "persistence":
            self.speed = nn.Linear(cfg.environment, blocks)
            nn.init.zeros_(self.speed.weight)
            nn.init.zeros_(self.speed.bias)
            if cfg.multi_rate:
                with torch.no_grad():
                    self.speed.bias[self.scalars + GROUPS:].fill_(-1.5)
        if cfg.dynamics == "multirate" and not cfg.multi_rate:
            self.update.init_interactions(cfg)
        if cfg.quiet_phase_prior and cfg.dynamics == "multirate" and not cfg.drift_free_kl:
            with torch.random.fork_rng(devices=[]):
                self.quiet_gate = nn.Linear(blocks, blocks)
                nn.init.zeros_(self.quiet_gate.weight)
                nn.init.zeros_(self.quiet_gate.bias)
        if cfg.mz_modes:
            # Keep the downstream readout identical for same-seed comparisons.
            with torch.random.fork_rng(devices=[]):
                self.mz_out = nn.Linear(4 * cfg.mz_modes, cfg.width)
                nn.init.zeros_(self.mz_out.weight)
                nn.init.zeros_(self.mz_out.bias)
                self.mz_scalar = nn.Linear(cfg.width, cfg.scalars, bias=False)

    def _condition(self, z, mz):
        if mz is None:
            return z
        # Condition the proposal only. The reference law still prices the
        # full change from the original paid state, including memory effects.
        delta = self.mz_scalar(self.mz_out(mz)).float()
        return torch.cat((z[..., :self.scalars] + delta, z[..., self.scalars:]), -1)

    def reference_constants(self, env):
        if self.cfg.reference == "independent":
            return None, env.new_zeros(())
        if not self.cfg.conditional_prior or self.cfg.dynamics == "flow_step":
            return self.keep, self.log_reference_std
        # One positive rate per irrep, shared across space. Same F for q and p.
        rate = self.cfg.rate_ps * torch.exp(4.0 * (self.speed(env).float() / 2).tanh())
        dt = STEP_PS * self.update.lift(rate)[:, None]
        return torch.exp(-dt), 0.5 * torch.log(-torch.expm1(-2 * dt))

    def reference(self, z, env, geo=None, *, constants=None):
        decay, log_std = self.reference_constants(env) if constants is None else constants
        if self.cfg.drift_free_kl:
            return z, log_std
        if hasattr(self, "quiet_gate"):
            s, a, b = z.detach().split(self.update.layout, -1)
            act = torch.cat((s.abs(), (self.update.power(a) + 1e-6).sqrt(),
                             (self.update.power(b) + 1e-6).sqrt()), -1)
            log_std = log_std + self.update.lift(1.5 * self.quiet_gate(act).float().tanh())
        return (torch.zeros_like(z) if decay is None else decay * z), log_std

    def parameters_at(self, z, env, geo, prior=None):
        if self.cfg.dynamics in ("free_energy", "fe_hybrid"):
            return self.update(z, geo, env)
        if self.cfg.dynamics == "flow_step":
            raise ValueError("A flow transition has no Gaussian proposal parameters")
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
    def fixed_price(self, z, env, geo, bank=None, mz=None):
        """Price the proposal against the original, environment-independent OU law."""
        from .budget import NATS
        if self.cfg.dynamics == "flow_step":
            return z.new_zeros(z.shape[:-1])
        a = self.allocation
        center, ls = self.reference(z, env, geo)
        u, h, features = self.parameters_at(self._condition(z, mz), env, geo, (center, ls))
        if a is None:
            return gaussian(u, h, False, color=geo, prior=(self.keep * z, self.log_reference_std),
                            balanced_drift_kl=self.cfg.balanced_drift_kl,
                            cauchy_tau=self.cfg.cauchy_tau if self.cfg.drift_free_kl else None)[1]
        u, h = a.coordinates(u, h, geo, center, ls, innovation=self.cfg.innovation)
        shift, ratio = a.limit(u, h, a.grants(features, bank)[0])
        diff = ls - self.log_reference_std
        offset = geo.whiten(center - self.keep * z) * (-self.log_reference_std).exp()
        delta = offset + shift * diff.exp()
        log_ratio = diff + ratio @ a.blocks.T
        return (delta.square() + torch.expm1(2 * log_ratio) - 2 * log_ratio).sum(-1) / NATS

    def forward(self, z, env, geo, sample, bank=None, *, constants=None, mz=None):
        if self.cfg.dynamics == "flow_step":
            return self.update(self._condition(z, mz), geo, env, sample)
        prior = self.reference(z, env, geo, constants=constants)
        mu, log, features = self.parameters_at(self._condition(z, mz), env, geo, prior)
        if self.allocation is None:
            return gaussian(mu, log, sample, n_scalar=self.scalars, color=geo, prior=prior,
                            balanced_drift_kl=self.cfg.balanced_drift_kl,
                            cauchy_tau=self.cfg.cauchy_tau if self.cfg.drift_free_kl else None)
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
        self.obs_scalars = cfg.obs_scalars
        self.decode_scalars = scalar_map(cfg.scalars, 2 * self.obs_scalars)
        self.mix = Mixing(cfg)
        if cfg.micro_noise:
            with torch.random.fork_rng(devices=[]):
                self.micro = nn.Linear(self.scalars, 2 * (self.obs_scalars + GROUPS))
                nn.init.zeros_(self.micro.weight)
                nn.init.constant_(self.micro.bias, -3.0)

    def observe(self, x, z, noise=None):
        n = self.obs_scalars
        logits = self.micro(z[..., :self.scalars]).float().unflatten(-1, (2, n + GROUPS))
        s = torch.cat((logits[..., :n], self.mix.expand(logits[..., n:])), -1)
        return x + s.sigmoid() * (torch.randn_like(x) if noise is None else noise)

    def forward(self, z, geo):
        delta, _, _ = self.mix(z, geo.neighbors(z))
        s, a, b = (z + delta).split(self.mix.layout, -1)
        s = self.decode_scalars(s)
        return torch.cat((s.unflatten(-1, (2, self.obs_scalars)), torch.stack((a, b), -2)), -1)
