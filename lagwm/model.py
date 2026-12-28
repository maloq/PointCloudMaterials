"""Archive-clock Lagrangian transition. Every learned Cartesian map mixes polar channels."""
import math
from typing import NamedTuple
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from atomwm.equivariant import gram, mix, pack, split
from atomwm.model import mlp
from atomwm.order import RadialFiltersN
from atomwm.multiscale import SCALES
from . import STEP_PS, HISTORY, VERSION
from .config import LagConfig
from .state import (ParticleState, compute_prefix_species_sig, dimensionless_context, lengths,
                    reduced_history, type_batch, zero_momentum)
from .neighbors import checked_graph
from .geometry import (csro, geometry_and_weights, order_features_and_entropy,
                       order_messages, weighted_gather, local_invariants)
from .memory import CoMovingMemory, EquivariantOUIB

BOX_ALPHA = -math.expm1(-STEP_PS / 1.6)


def _zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)


class OrderInteraction(nn.Module):
    def __init__(self, cfg=LagConfig(), observation=False):
        super().__init__()
        self.cfg, self.observation = cfg, observation
        self.steer_log_scale = nn.Parameter(torch.zeros(3))
        self.register_buffer("s2_grid", torch.linspace(.55, 1.28, 24))
        self.register_buffer("v_step_ref", torch.tensor(.2))
        self.register_buffer("strain_ref", torch.tensor(.02))
        self.register_buffer("dl_drift_ref", torch.tensor(.001))
        self.register_buffer("order_rms", torch.ones(10))
        if observation:
            self.embed = mlp(4, 48, 40)
            self.motion = nn.Linear(2, 8, bias=False)
        self.send = nn.Sequential(nn.LayerNorm(140), nn.Linear(140, 16))
        self.vector_send = nn.Linear(10, 2, bias=False)
        self.filter = RadialFiltersN(18)
        self.unlike_filter = RadialFiltersN(18)
        _zero(self.unlike_filter.read[-1])
        self.inv_norm = nn.LayerNorm(14)
        self.node_norm = nn.LayerNorm(18)
        self.combine = nn.Linear(32, 8, bias=False)
        self.tangent = nn.Linear(24, 8, bias=False)
        self.fuse = nn.Sequential(nn.LayerNorm(515), mlp(515, 128, 40 + 18*8))
        # Add chemistry after normalization, so zero-initialized columns are truly silent.
        self.send_species = nn.Linear(7, 16, bias=False)
        self.fuse_species = nn.Linear(7, 128, bias=False)
        nn.init.zeros_(self.send_species.weight)
        nn.init.zeros_(self.fuse_species.weight)

    def context(self, state):
        return dimensionless_context(state, self.v_step_ref, self.strain_ref, self.dl_drift_ref)

    def forward(self, q, v, d, h, context, types=None, species_sig=None, *, temporal=False):
        fast = self.cfg.fast_kernels
        if self.observation:
            motion = torch.stack((v, d), -2)
            h = pack(self.embed(gram(motion)), mix(self.motion, motion))
        scalar, memory = split(h)
        local = torch.cat((memory, v.unsqueeze(-2), d.unsqueeze(-2)), -2)
        idx = checked_graph(q, fast, self.cfg.graph_capacity)
        with torch.autocast(q.device.type, enabled=False):
            dr, r, w, wn = geometry_and_weights(q, idx, fast)
            obs = order_features_and_entropy(q, v, d, idx, dr, r, w, wn, fast,
                                             grid=self.s2_grid, return_raw=False)
            unlike, chem = csro(types, idx, r, wn, fast)
        sent = self.send(torch.cat((scalar, gram(local)), -1))
        if types is not None:
            if species_sig is None:
                species_sig = q.new_zeros(*q.shape[:2], 4)
            species = torch.cat((species_sig, chem), -1)
            sent = sent + self.send_species(species)
        transport = mix(self.vector_send, local)
        def messages(filt, weight):
            return order_messages(filt, self.inv_norm, self.steer_log_scale.exp(),
                                  dr, r, weight, idx, v, sent.float(), transport, obs, fast)
        result = messages(self.filter, w)
        if unlike is not None:
            result = result + messages(self.unlike_filter, w * unlike)
        vectors = mix(self.combine, result[..., 16:28].reshape(*q.shape[:2], 32, 3))
        vectors = vectors + mix(self.tangent, result[..., 28:].reshape(*q.shape[:2], 24, 3))
        basis = torch.cat((local, vectors), -2)
        inv = torch.cat((scalar, self.node_norm(obs.node_inv), result[..., :16].flatten(-2),
                         gram(basis), context.expand(-1, q.size(1), -1)), -1)
        first, act, last = self.fuse[1]
        hidden = first(self.fuse[0](inv))
        if types is not None:
            hidden = hidden + self.fuse_species(species)
        a, coeff = last(act(hidden)).float().split((40, 144), -1)
        vec = (coeff.unflatten(-1, (8, 18)) @ basis).float()
        drive = pack(a, vec * torch.rsqrt(1 + vec.square().mean((-1, -2), keepdim=True)))
        if temporal:
            kernel = torch.cat((wn, wn*r, wn*r.square(), wn*r.pow(3)), -1)
            return drive, kernel.transpose(-1, -2) @ dr, obs.node_inv[..., [0, 1, 2, 6]]
        return drive, idx, wn, torch.cat((obs.local_inv, chem), -1)


class LagrangianPrefix(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal = nn.Linear(6*(HISTORY+1), 16, bias=False)
        width = 16**2 + 5*(HISTORY+1)
        self.encode = nn.Sequential(nn.LayerNorm(width), *mlp(width, 152, 40+8*16))
        _zero(self.encode[-1])

    def forward(self, state, current, memory):
        b, t, n, _ = state.q.shape
        flat = ParticleState(*(None if x is None else x.flatten(0, 1) for x in state))
        ctx = current.context(flat)
        chunks = []
        size = max(1, (16384 if flat.q.is_cuda else 2048) // n)
        for start in range(0, b*t, size):
            sl = slice(start, start+size)
            chunks.append(current(flat.q[sl], flat.v[sl], flat.dx[sl], None, ctx[sl],
                                  None if flat.types is None else flat.types[sl],
                                  flat.species_sig[sl], temporal=True))
        u, dirs, norms = [torch.cat(a).unflatten(0, (b, t)) for a in zip(*chunks)]
        strain = (state.length / state.length[:, -1:]).log().expand(-1, -1, n, -1)
        motion = torch.cat((state.v.unsqueeze(-2), state.dx.unsqueeze(-2), dirs), -2)
        basis = mix(self.temporal, motion.transpose(1, 2).flatten(2, 3))
        scalar = torch.cat((norms, strain), -1).transpose(1, 2).flatten(2)
        a, c = self.encode(torch.cat((scalar, gram(basis)), -1)).float().split((40, 128), -1)
        return memory.init_from_drives(u) + pack(a, c.unflatten(-1, (8, 16)) @ basis)


class CorrelatedEquivariantTransport(nn.Module):
    def __init__(self, cfg=LagConfig()):
        super().__init__()
        self.cfg = cfg
        self.gate = nn.Linear(64, 2)
        self.weights = nn.Sequential(nn.LayerNorm(323), *mlp(323, 116, 32))
        self.log_noise_scale = nn.Parameter(torch.tensor([.1, .2]).log())
        # Give each calibrated unit a unit-variance innovation at initialization.
        # The RK2 source already includes these two independent polar vectors.
        with torch.no_grad():
            self.weights[-1].weight.mul_(.05)
            self.weights[-1].bias.zero_()
            if cfg.stochastic_mode == "correlated_mixture":
                self.weights[-1].bias.view(2, 16)[:, 8:10].copy_(torch.eye(2))

    def forward(self, scalar, basis, idx, w_norm, eps_vec, eps_jump, species_sig=None):
        def smooth(x):
            return weighted_gather(x, idx, w_norm, self.cfg.fast_kernels)
        corr = smooth(eps_vec.flatten(-2)).unflatten(-1, (4, 3))
        xi = smooth(eps_jump)
        a, b = self.gate(scalar).chunk(2, -1)
        m = F.softplus(a + b*xi) / F.softplus(a).clamp_min(1e-8)
        def field(vec):
            frame = torch.cat((basis, vec, corr), -2)
            inv = torch.cat((scalar, gram(frame), eps_jump, xi, m), -1)
            return (self.weights(inv).unflatten(-1, (2, 16)) @ frame).float()
        y = field(eps_vec)
        if self.cfg.stochastic_mode == "rk2_flow":
            # Midpoint integration from the first two independent source vectors.
            y = eps_vec[..., :2, :] + field(torch.cat((eps_vec[..., :2, :] + .5*y,
                                                        eps_vec[..., 2:, :]), -2))
        y = y * m.unsqueeze(-1) * self.log_noise_scale.exp()[:, None]
        return tuple(zero_momentum(x, species_sig) for x in y.unbind(-2))


class ExtensiveBarostat(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = mlp(165, 64, 2)
        self.a_box = nn.Parameter(torch.zeros(()))
        self.register_buffer("s_L_drift", torch.tensor(.0002))
        self.register_buffer("s_L_fluct", torch.tensor(.005))

    def moments(self, node_feat, ctx):
        n = node_feat.size(1)
        feat = torch.cat((node_feat, ctx.expand(-1, n, -1)), -1)
        mu, log_sig = self.head(feat).float().chunk(2, -1)
        return mu.mean(1, keepdim=True), (F.softplus(log_sig).square().mean(1, keepdim=True)/n).sqrt()

    def forward(self, node_feat, ctx, s, eps_box):
        mu, sigma = self.moments(node_feat, ctx)
        # sigma already contains the extensive 1/sqrt(N) factor.
        dl = self.s_L_drift * mu + .85*self.a_box.tanh()*s.dl_ema + self.s_L_fluct*sigma*eps_box
        return dl, torch.lerp(s.dl_ema, dl, BOX_ALPHA)


class LocalPSRHead(nn.Module):
    def __init__(self, cfg=LagConfig()):
        super().__init__()
        m = cfg.psr_rff_pairs
        self.lags = cfg.psr_lags
        self.net = nn.Sequential(nn.LayerNorm(67), *mlp(67, 64, len(self.lags)*2*m))
        rng = torch.Generator().manual_seed(7001)
        self.register_buffer("psr_omega", torch.randn(19, m, generator=rng) / math.sqrt(19))
        self.register_buffer("psr_phase", torch.rand(m, generator=rng) * (2*math.pi))
        self.register_buffer("psr_mean", torch.zeros(19))
        self.register_buffer("psr_std", torch.ones(19))

    def phi(self, x):
        z = (x - self.psr_mean) / self.psr_std.clamp_min(1e-5)
        angles = z @ self.psr_omega + self.psr_phase
        return torch.cat((angles.cos(), angles.sin()), -1) / math.sqrt(len(self.psr_phase))

    def forward(self, h, local_inv):
        a, v = split(h)
        features = torch.cat((a, v.norm(dim=-1), local_inv), -1)
        return self.net(features).unflatten(-1, (len(self.lags), -1))


class Rollout(NamedTuple):
    state: ParticleState
    path: Tensor
    kl: Tensor
    rate: Tensor
    psr: Tensor | None
    obs: Tensor | None


class LagrangianWorldModel(nn.Module):
    version = VERSION
    noise_width = 90

    def __init__(self, cfg=LagConfig()):
        super().__init__()
        self.cfg, self.fast = cfg, cfg.fast_kernels
        self.noise_width = 13*cfg.substeps + 64
        self.prefix = LagrangianPrefix()
        self.current = OrderInteraction(cfg, True)
        self.proposed = OrderInteraction(cfg)
        self.memory = CoMovingMemory(cfg)
        self.prefix_ib = EquivariantOUIB(cfg)
        self.step_ib = EquivariantOUIB(cfg)
        self.draft = nn.Sequential(nn.LayerNorm(85), *mlp(85, 96, 36))
        self.condition = nn.Sequential(nn.LayerNorm(165), *mlp(165, 96, 64))
        self.basis = nn.Linear(26, 8, bias=False)
        self.drift = nn.Linear(64, 16)
        self.velocity_retention = nn.Parameter(torch.tensor(.98))
        self.transport = CorrelatedEquivariantTransport(cfg)
        self.barostat = ExtensiveBarostat()
        self.psr_head = LocalPSRHead(cfg)
        rng = torch.Generator().manual_seed(7002)
        def projection(dim):
            return F.normalize(torch.randn(dim, 32, generator=rng), dim=0)
        self.register_buffer("joint_proj", projection(27))
        self.register_buffer("sw_proj", torch.cat((torch.eye(27), projection(27)), 1))
        self.register_buffer("atom_mean", torch.zeros(27))
        self.register_buffer("atom_rms", torch.ones(27))
        self.register_buffer("cloud_rms", torch.ones(271))
        self.register_buffer("slow_basis", torch.eye(271, 8))
        self.register_buffer("slow_rms", torch.ones(8))
        self.register_buffer("slow_delta_rms", torch.ones(len(SCALES), 8))
        self.register_buffer("units", torch.ones(2))
        with torch.no_grad():
            for last in (self.draft[-1], self.drift):
                last.weight.mul_(.025)
                last.bias.zero_()

    def context(self, s):
        return self.current.context(s)

    def initialize(self, q_hist, v_hist, L_hist, types=None, noise=None):
        if q_hist.ndim != 4 or q_hist.shape != v_hist.shape or q_hist.shape[1::2] != (17, 3):
            raise ValueError("Expected 17 aligned physical frames [B,17,N,3]")
        b, t, n, _ = q_hist.shape
        L = lengths(L_hist)
        tags = type_batch(types, q_hist)
        if tags is not None and (tags == tags[:, :1]).all():
            tags = None
        active = tags if self.cfg.relational_species else None
        sig = compute_prefix_species_sig(q_hist, v_hist, L, active, fast=self.fast)
        q, v, d, rms = reduced_history(q_hist, v_hist, L, sig)
        dl = torch.cat((torch.zeros_like(L[:, :1]), (L[:, 1:]/L[:, :-1]).log()), 1)
        ema = [dl[:, 0]]
        for x in dl[:, 1:].unbind(1):
            ema.append(torch.lerp(ema[-1], x, BOX_ALPHA))
        def repeat(x):
            return None if x is None else x[:, None].expand(-1, t, *x.shape[1:])
        seq = ParticleState(q, v, None, d, L, dl, torch.stack(ema, 1), repeat(rms),
                            repeat(L[:, 0]), repeat(active), repeat(sig))
        mean = self.prefix(seq, self.current, self.memory)
        eps = torch.randn_like(mean) if noise is None else noise[:, :n, -64:]
        h, kl, rate = self.prefix_ib.init_ib(mean, eps)
        s = ParticleState(q[:, -1], v[:, -1], h, d[:, -1], L[:, -1], dl[:, -1],
                          ema[-1], rms, L[:, 0], tags, sig)
        return s, kl, rate

    def step(self, s, noise, return_psr=False):
        n = s.q.size(1)
        if noise.shape != (len(s.q), n+1, self.noise_width):
            raise ValueError("Expected one noise record per particle plus the box")
        ctx = self.context(s)
        bath = ctx.expand(-1, n, -1)
        tags = s.types if self.cfg.relational_species else None
        sig = s.species_sig
        q, v, d = s.q, s.v, s.dx
        a0, v0 = split(s.h)
        scale = s.rms*STEP_PS / s.length
        dt = 1 / self.cfg.substeps
        total = torch.zeros_like(q)
        nodes = []
        for j in range(self.cfg.substeps):
            a, _, _, obs = self.current(q, v, d, None, ctx, tags, sig)
            if j == 0:
                # The innovation sees only the observed state, never a memory-conditioned draft.
                drive, initial_obs = a, obs
            sa, va = split(a)
            motion = torch.stack((v, d), -2)
            frame = torch.cat((v0, va, motion), -2)
            coeff = self.draft(torch.cat((a0, sa, bath), -1)).unflatten(-1, (2, 18))
            x, y = (coeff @ frame).float().unbind(-2)
            mid_d = zero_momentum(v + x, sig)
            mid_q = (q + .5*dt*scale*mid_d).remainder(1)
            mid_v = zero_momentum(v + .5*dt*y, sig)
            p, idx, wn, _ = self.proposed(mid_q, mid_v, mid_d, a, ctx, tags, sig)
            sp, vp = split(p)
            node = torch.cat((a0, sa, sp, (sa-sp).square()), -1)
            nodes.append(node)
            cond = self.condition(torch.cat((node, bath), -1))
            basis = mix(self.basis, torch.cat((frame, vp), -2))
            basis = basis * torch.rsqrt(1 + basis.square().mean(-1, keepdim=True))
            force = (self.drift(cond).unflatten(-1, (2, 8)) @ basis).float()
            eps = noise[:, :-1, 13*j:13*(j+1)]
            sx, sv = self.transport(cond, basis, idx, wn, eps[..., :12].unflatten(-1, (4, 3)),
                                    eps[..., 12:], sig)
            d = zero_momentum(mid_d + force[..., 0, :] + sx, sig)
            v = zero_momentum(self.velocity_retention*v + dt*(y + force[..., 1, :]) + sv, sig)
            total = total + dt*d
            q = (q + dt*scale*d).remainder(1)
        h, kl, rate = self.step_ib(s.h, drive, *self.memory.gates(drive), noise[:, :-1, -64:])
        dl, ema = self.barostat(torch.stack(nodes).mean(0), ctx, s, noise[:, -1:, :1])
        length = s.length * dl.exp()
        nxt = s._replace(q=q, v=v, h=h, dx=total*s.length/length, length=length, dl=dl, dl_ema=ema)
        psr = self.psr_head(s.h, initial_obs) if return_psr else None
        return nxt, kl, rate, psr, initial_obs if return_psr else None

    def unroll(self, s0, horizon, noise, return_psr=False, *, detach_geom=True, anchors=None,
               observe=None):
        """Return physical increments and optional sparse anchor predictions / future observations.

        Index t of obs is the result after step t+1. PSR predictions are made before stepping.
        """
        if horizon < 1 or len(noise) != horizon:
            raise ValueError("Expected exactly one noise field per step")
        state = s0
        paths, kls, rates, psrs, observations = [], [], [], [], []
        for t, eps in enumerate(noise):
            anchor = return_psr and (anchors is None or t in anchors)
            end, kl, rate, pred, _ = self.step(state, eps, anchor)
            paths.append(torch.cat((end.dx*end.rms*STEP_PS, end.v*end.rms,
                                    end.dl.expand(-1, end.q.size(1), -1)), -1))
            kls.append(kl)
            rates.append(rate)
            if anchor:
                psrs.append(pred)
            if return_psr and (observe is None or t in observe):
                observations.append(local_invariants(end.q, end.v, end.dx,
                    end.types if self.cfg.relational_species else None, self.fast, self.cfg.graph_capacity))
            state = end.detach()._replace(h=end.h) if detach_geom else end
        def stack(values):
            return torch.stack(values, 1) if values else None
        return Rollout(end, stack(paths), stack(kls), stack(rates), stack(psrs), stack(observations))
