"""Single-frame, dimensionless landed-graph operator."""
import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from atomwm.equivariant import gram, mix
from atomwm.order import RadialFiltersN
from lagwm.geometry import (csro, geometry_and_weights, order_features_and_entropy,
                            order_messages, weighted_gather)
from lagwm.neighbors import radius_graph
from .config import HypoConfig
from .modulation import ModulatedLinear
from .state import PhaseState, batch_value, make_state, zero_momentum


class Transition(NamedTuple):
    state: PhaseState
    dx_phys: Tensor
    dl: Tensor
    u_coh: Tensor


def environment(q, v, types, cfg, *, only_node=False):
    fast = cfg.fast_kernels and q.is_cuda
    cap = cfg.graph_capacity if fast else min(cfg.graph_capacity, q.size(1))
    idx = radius_graph(q, fast, cap)[0]
    geo = geometry_and_weights(q, idx, fast)
    # The legacy helper's distance channels are unused.
    obs = order_features_and_entropy(q, v, v, idx, *geo, fast,
                                     only_node=only_node, return_raw=False)
    unlike, chem = csro(types, idx, geo[1], geo[3], fast)
    speed = v.norm(dim=-1, keepdim=True)
    local = torch.cat((obs.node_inv, obs.geom_order, speed, chem), -1)
    return local, idx, geo, obs, unlike


def local_features(s, model):
    return environment(s.q, s.v, s.types, model.cfg, only_node=True)[0]


@torch.no_grad()
def calibrate_operator(model, states):
    """Equal mass per frame, even when atom counts differ."""
    stats = []
    for s in states:
        x = local_features(s, model)
        stats.append(torch.cat((s.ell.flatten(1).log(), s.rms.flatten(1).log(),
                                x.mean(1), x.square().mean(1)), -1))
    logs, mean, second = torch.cat(stats).mean(0).split((2, 32, 32))
    model.ell_ref.copy_(logs[0].exp())
    model.rms_ref.copy_(logs[1].exp())
    model.order_mean.copy_(mean)
    model.order_std.copy_((second - mean.square()).clamp_min(1e-4).sqrt())
    return model


def linear(cfg, i, o, **kwargs):
    return ModulatedLinear(i, o, cfg.code_dim, cfg.rank, **kwargs)


class Head(nn.Module):
    def __init__(self, cfg, i, o, gain=1.):
        super().__init__()
        self.norm = nn.LayerNorm(i)
        self.first = linear(cfg, i, cfg.hidden)
        self.last = linear(cfg, cfg.hidden, o, gain=gain)
        with torch.no_grad():
            self.last.weight.mul_(gain)
            self.last.bias.zero_()

    def forward(self, x, z):
        return self.last(F.silu(self.first(self.norm(x), z)), z)


class OrderInteraction(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.send = linear(cfg, 32, 16)
        self.transport = nn.Linear(1, 2, bias=False)
        self.radial = RadialFiltersN(18)
        self.unlike = RadialFiltersN(18)
        self.edge_norm = nn.LayerNorm(14)
        self.log_scale = nn.Parameter(torch.zeros(3))
        self.combine = nn.Linear(56, 8, bias=False)
        self.fuse = Head(cfg, 32 + 128 + 9**2, 40 + 8*9)

    def forward(self, q, v, types, z, mean, std):
        fast = q.is_cuda and self.cfg.fast_kernels
        with torch.autocast(q.device.type, enabled=False):
            local, idx, (dr, r, w, wn), obs, unlike = environment(q, v, types, self.cfg)
        x = (local-mean)/std
        sent = self.send(x, z).float()
        motion = v.unsqueeze(-2)
        transport = mix(self.transport, motion)

        def messages(radial, weights):
            return order_messages(radial, self.edge_norm, self.log_scale.exp(), dr, r,
                                  weights, idx, v, sent, transport, obs, fast)
        result = messages(self.radial, w)
        if unlike is not None:
            result = result + messages(self.unlike, w*unlike)
        vectors = mix(self.combine, result[..., 16:].reshape(*q.shape[:2], 56, 3))
        basis = torch.cat((motion, vectors), -2)
        inv = torch.cat((x, result[..., :16].flatten(-2), gram(basis)), -1)
        sa, coeff = self.fuse(inv, z).float().split((40, 72), -1)
        va = (coeff.unflatten(-1, (8, 9)) @ basis).float()
        va = va * torch.rsqrt(1 + va.square().mean((-1, -2), keepdim=True))
        return sa, va, idx, wn


class CorrelatedEquivariantTransport(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fast = cfg.fast_kernels
        self.weights = Head(cfg, 64 + 16**2 + 2, 32, gain=.1)
        self.log_scale = nn.Parameter(torch.tensor([.15, 1.]).log())
        with torch.no_grad():
            self.weights.last.bias.view(2, 16)[:, 8:10].copy_(torch.eye(2))

    def forward(self, h, basis, idx, wn, eps, sig, u, z):
        corr = torch.cat([weighted_gather(x, idx, wn, self.fast and eps.is_cuda)
                          for x in eps.split((12, 1), -1)], -1)
        frame = torch.cat((basis, eps[..., :12].unflatten(-1, (4, 3)),
                           corr[..., :12].unflatten(-1, (4, 3))), -2)
        inv = torch.cat((h, gram(frame), eps[..., 12:], corr[..., 12:]), -1)
        coeff = self.weights(inv, z).unflatten(-1, (2, 16))
        y = (coeff @ frame).float() * self.log_scale.exp()[:, None]
        sx, sv = (zero_momentum(a, sig) for a in y.unbind(-2))
        return sx, sv


class CoherentPhaseOperator(nn.Module):
    noise_width = 13
    initialize = staticmethod(make_state)

    def __init__(self, cfg=HypoConfig()):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("ell_ref", torch.ones(()))
        self.register_buffer("rms_ref", torch.ones(()))
        self.register_buffer("order_mean", torch.zeros(32))
        self.register_buffer("order_std", torch.ones(32))
        self.current = OrderInteraction(cfg)
        self.proposed = OrderInteraction(cfg)
        self.coh_head = Head(cfg, 4*40 + 2, 1)
        self.draft = Head(cfg, 48, 18, gain=.05)
        self.condition = Head(cfg, 128, 64)
        self.basis = nn.Linear(17, 8, bias=False)
        self.drift = linear(cfg, 64, 17, gain=.1)
        self.transport = CorrelatedEquivariantTransport(cfg)
        self.box = Head(cfg, 64, 2, gain=.02)
        with torch.no_grad():
            self.drift.weight.mul_(.1)
            self.drift.bias.zero_()
            self.box.last.bias[1] = -4.

    def absorb_code_(self, z_bar):
        for layer in self.modules():
            if isinstance(layer, ModulatedLinear):
                layer.absorb_code_(z_bar)
        return self

    def context(self, state, u, bath_xi=None):
        u = batch_value(state, u)[:, None, None]
        n = state.q.size(1)
        bath = u.new_zeros(len(u), 1, 2) if bath_xi is None else bath_xi.reshape(len(u), 1, 2)
        return torch.cat((u, u.clamp_min(1e-4).log(), u.tanh(), (state.ell/self.ell_ref).log(),
                          (state.rms/self.rms_ref).log(), state.v.square().mean((1, 2), True).sqrt()-1,
                          bath/math.sqrt(3*n)), -1)

    def _coherence(self, sa, ctx, z):
        mean = sa.mean(1)
        ordered = sa.sort(1).values
        k = round(.05*(sa.size(1)-1))
        pooled = torch.cat((mean, sa.std(1, correction=0), ordered[:, -1-k]-mean,
                            ordered[:, k]-mean, ctx[:, 0, 3:5]), -1)
        f = self.coh_head(pooled, z).flatten().sigmoid()
        return self.cfg.u_min + (self.cfg.u_max-self.cfg.u_min)*f

    def predict_coherence(self, state, z=None):
        sa = self.current(state.q, state.v, state.types, z, self.order_mean, self.order_std)[0]
        return self._coherence(sa, self.context(state, 0), z)

    def forward(self, state, u, noise=None, z=None):
        q, v, L, rms, tags, sig = state
        b, n, _ = q.shape
        if noise is None:
            noise = torch.randn(b, n+1, self.noise_width, device=q.device)
        if noise.shape != (b, n+1, self.noise_width):
            raise ValueError("Expected [B,N+1,13] innovations")
        ctx = self.context(state, u, noise[:, -1, 1:3])
        u = ctx[..., :1]
        torch._assert_async(((u >= 0) & (u <= self.cfg.u_max)).all(), "Step outside reduced clock")
        bath = ctx.expand(-1, n, -1)
        args = tags, z, self.order_mean, self.order_std
        sa, va, _, _ = self.current(q, v, *args)
        horizon = self._coherence(sa, ctx, z)
        frame = torch.cat((va, v.unsqueeze(-2)), -2)
        coeff = self.draft(torch.cat((sa, bath), -1), z).unflatten(-1, (2, 9))
        d, a = (coeff @ frame).float().unbind(-2)
        mid = v + .5*u*d
        qd = (q + u*(state.ell/L)*mid).remainder(1)
        vd = zero_momentum(v + .5*u*a, sig)
        sp, vp, idx, wn = self.proposed(qd, vd, *args)
        h = self.condition(torch.cat((sa, sp, (sa-sp).square(), bath), -1), z)
        basis = mix(self.basis, torch.cat((frame, vp), -2))
        drift, rate = self.drift(h, z).float().split((16, 1), -1)
        fx, fv = (drift.unflatten(-1, (2, 8)) @ basis).float().unbind(-2)
        sx, sv = self.transport(h, basis, idx, wn, noise[:, :-1], sig, u, z)
        pos_env = (u.pow(3)/(.04 + u.square()))*torch.rsqrt(1. + u)
        dx = state.ell * (u*zero_momentum(mid + u.tanh()*fx, sig) + pos_env*sx)
        mu, raw = self.box(h.mean(1, True), z).float().chunk(2, -1)
        u_sqrt = u.masked_fill(u <= 0, 1.).sqrt().masked_fill(u <= 0, 0.)
        dl = .15*(u*mu).tanh() + (u_sqrt/math.sqrt(n)*F.softplus(raw)*noise[:, -1:, :1]).clamp(-.15, .15)
        length = L*dl.exp()
        g = -torch.expm1(-(u*F.softplus(rate)).square())
        variance = (g*(2-g)).clamp_min(0)
        # Avoid an infinite sqrt derivative on inactive rows of a mixed batch.
        scale_v = variance.masked_fill(variance == 0, 1).sqrt().masked_fill(variance == 0, 0)
        vel = rms*zero_momentum((1-g)*v + u*(a+fv) + scale_v*sv, sig)
        scale = vel.square().mean((-2, -1), True).clamp_min(1e-12).sqrt()
        nxt = PhaseState((q + dx/length).remainder(1), torch.where(u == 0, v, vel/scale),
                         length, torch.where(u == 0, rms, scale), tags, sig)
        return Transition(nxt, dx, dl, horizon)
