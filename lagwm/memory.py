"""Diagonal co-moving relaxation with an isotropic OU innovation channel."""
import math
import torch
from torch import nn
from atomwm.equivariant import gram, mix, pack, split
from . import STEP_PS
from .config import LagConfig


def expand_channels(x):
    return torch.cat((x[..., :40], x[..., 40:, None].expand(*x.shape[:-1], 8, 3).flatten(-2)), -1)


class CoMovingMemory(nn.Module):
    def __init__(self, cfg=LagConfig()):
        super().__init__()
        self.cfg = cfg
        lo, hi = math.log(cfg.tau_min_ps), math.log(cfg.tau_max_ps)
        self.log_tau_s = nn.Parameter(torch.linspace(lo, hi, 40))
        self.log_tau_v = nn.Parameter(torch.linspace(lo, hi, 8))
        self.gate_net = nn.Sequential(nn.LayerNorm(104), nn.Linear(104, 96), nn.SiLU(),
                                      nn.Linear(96, 48))
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

    def base_retention(self, dt=STEP_PS):
        log_tau = torch.cat((self.log_tau_s, self.log_tau_v))
        tau = log_tau.clamp(math.log(self.cfg.tau_min_ps), math.log(200.)).exp()
        return (-dt / tau).exp(), -torch.expm1(-dt / tau)

    def gates(self, u):
        s, v = split(u)
        _, base = self.base_retention()
        mod = self.gate_net(torch.cat((s, gram(v)), -1)).float().tanh()
        return (base.logit() + self.cfg.gate_mod_max * mod).sigmoid(), base

    def init_from_drives(self, u_hist):
        retention = expand_channels(self.base_retention()[0])
        ages = torch.arange(u_hist.size(1)-1, -1, -1, device=u_hist.device)
        w = retention ** ages[:, None]
        w = w / w.sum(0)
        # Accumulate about the first value so a constant history is exactly fixed.
        return u_hist[:, 0] + ((u_hist - u_hist[:, :1]) * w[:, None]).sum(1)

    def forward(self, h, u):
        return torch.lerp(h, u, expand_channels(self.gates(u)[0]))


class EquivariantOUIB(nn.Module):
    def __init__(self, cfg=LagConfig()):
        super().__init__()
        self.cfg = cfg
        self.w_scalar = nn.Linear(40, 40)
        self.w_vector = nn.Linear(8, 8, bias=False)
        self.r_scalar = nn.Linear(48, 40)
        self.r_vector = nn.Linear(48, 8)
        nn.init.eye_(self.w_scalar.weight)
        nn.init.zeros_(self.w_scalar.bias)
        nn.init.eye_(self.w_vector.weight)
        for layer in (self.r_scalar, self.r_vector):
            nn.init.zeros_(layer.weight)
            nn.init.constant_(layer.bias, -1.5)
        self.register_buffer("dof", torch.tensor([1.] * 40 + [3.] * 8))

    def _channel(self, h, u, g, g0, eps, initial):
        s, v = split(u.float())
        w_s, w_v = self.w_scalar(s), mix(self.w_vector, v)
        feat = torch.cat((s, v.norm(dim=-1)), -1)
        r = torch.cat((self.r_scalar(feat), self.r_vector(feat)), -1).clamp(-3.5, 1.5)
        ref = (g * (2 - g) + 1e-8).sqrt()
        mean = torch.lerp(h.float(), pack(w_s, w_v), expand_channels(g))
        sample = mean + expand_channels(ref * r.exp()) * eps.float()
        z = torch.cat((w_s.square(), w_v.square().sum(-1)), -1)
        var = self.dof * ((2*r).expm1() - 2*r)
        ratio = g / (2 - g + 1e-8)
        exact = .5 * (ratio*z + var)
        if initial:
            cost = exact
        else:
            tau = self.cfg.ib_cauchy_tau
            psi = tau**2 * torch.log1p(z / tau**2) if tau > 0 else z
            freq = g0.detach() if self.cfg.ib_balance_freq else 1.
            cost = .5 * (ratio*psi + freq*var)
        if self.cfg.ib_balance_dof:
            cost = cost / self.dof
        return sample, exact.sum(-1), cost.sum(-1)

    def init_ib(self, h0_mean, eps):
        with torch.autocast(h0_mean.device.type, enabled=False):
            one = self.dof.new_ones(48)
            return self._channel(torch.zeros_like(h0_mean), h0_mean, one, one, eps, True)

    def step_ib(self, h_old, u_obs, g, g0, eps):
        with torch.autocast(h_old.device.type, enabled=False):
            return self._channel(h_old, u_obs, g.float(), g0.float(), eps, False)

    forward = step_ib
