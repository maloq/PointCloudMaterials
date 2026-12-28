"""Atom 2.1-IB. An O(3)-equivariant Gaussian channel for atomic memory."""

import math

import torch
from torch import nn

from .equivariant import SCALAR, VECTOR, mix, pack, split
from .flow import KNOTS
from .model import norm2
from .order import UniversalOrderAtom


class EquivariantIB(nn.Module):
    """Diagonal scalar noise and one isotropic Gaussian per polar vector."""

    def __init__(self):
        super().__init__()
        self.scalar_head = nn.Linear(SCALAR, 2 * SCALAR)
        self.vector_mean = nn.Linear(VECTOR, VECTOR, bias=False)
        self.vector_logstd = nn.Linear(SCALAR + VECTOR, VECTOR)
        with torch.no_grad():
            nn.init.eye_(self.scalar_head.weight)
            self.scalar_head.bias[:SCALAR].zero_()
            self.scalar_head.bias[SCALAR:].fill_(-3.0)
            nn.init.eye_(self.vector_mean.weight)
            self.vector_logstd.weight.zero_()
            self.vector_logstd.bias.fill_(-3.0)

    def forward(self, h, eps, *, return_channels=False):
        with torch.autocast(h.device.type, enabled=False):
            u, v = split(h.float())
            eps_s, eps_v = split(eps.float())
            mu_s, log_s = self.scalar_head(u).chunk(2, -1)
            log_s = log_s.clamp(-6.0, 2.0)
            std_s = log_s.exp()
            z_s = mu_s + std_s * eps_s
            kl_s_ch = 0.5 * (mu_s.square() + std_s.square() - 1.0 - 2.0 * log_s)

            mu_v = mix(self.vector_mean, v)
            v_norms = (norm2(v) + 1e-8).sqrt().squeeze(-1)
            log_v = self.vector_logstd(torch.cat((u, v_norms), -1)).clamp(-6.0, 2.0)
            std_v = log_v.exp()
            z_v = mu_v + std_v.unsqueeze(-1) * eps_v
            kl_v_ch = 0.5 * (mu_v.square().sum(-1) + 3.0 * std_v.square() - 3.0 - 6.0 * log_v)

            kl_total = (kl_s_ch.sum(-1) + kl_v_ch.sum(-1)).mean()
            z = pack(z_s, z_v)
            if return_channels:
                return z, kl_total, kl_s_ch.mean((0, 1)), kl_v_ch.mean((0, 1))
            return z, kl_total


class IBOrderAtom(UniversalOrderAtom):
    version = "2.1-ib"
    transition = "atom.order.ib.1"
    noise_width = KNOTS * 6 + SCALAR + 3 * VECTOR

    def __init__(self, width=64, fast=True, sweeps=2, floor=0.67, ib_beta=0.0):
        # Translate the generic Atom defaults to 2.1's projection-free settings.
        if sweeps == 2 and floor in (0.67, None):
            sweeps, floor = 0, None
        super().__init__(width, fast=fast, sweeps=sweeps, floor=floor)
        self.ib_beta = float(ib_beta)

    def _build_decoder(self):
        super()._build_decoder()
        self.prefix_ib = EquivariantIB()
        self.ib = EquivariantIB()

    def initialize(self, history, species, *, ib_noise=None):
        s = super().initialize(history, species)
        eps = torch.randn_like(s.h) if ib_noise is None else ib_noise
        z_h, self._last_init_kl = self.prefix_ib(s.h, eps)
        return s._replace(h=z_h)

    @staticmethod
    def source(noise):
        # MD fork matching calls source directly with the full noise field.
        return UniversalOrderAtom.source(noise[..., : KNOTS * 6])

    def step(self, s, noise=None, *, residual=None, return_residual=False, return_kl=False):
        if noise is None:
            noise = s.q.new_empty(s.q.size(0), s.q.size(1) + 1, self.noise_width).normal_()
        out = super().step(
            s, noise[..., : KNOTS * 6], residual=residual, return_residual=return_residual
        )
        nxt, bad = out[:2]
        z_h, kl_step = self.ib(nxt.h, noise[:, :-1, KNOTS * 6 :])
        result = (nxt._replace(h=z_h), bad, *out[2:])
        return (*result, kl_step) if return_kl else result

    @torch.no_grad()
    def ib_diagnostics(self, h):
        """Report KL per atom, with a bit count for each scalar and vector channel."""
        _, kl, scalar, vector = self.ib(h, torch.zeros_like(h), return_channels=True)
        return dict(
            kl_total_nats=kl.item(),
            kl_total_bits=kl.item() / math.log(2),
            kl_scalar_bits=(scalar / math.log(2)).tolist(),
            kl_vector_bits=(vector / math.log(2)).tolist(),
            active_scalar_dims=(scalar > 0.1).sum().item(),
            active_vector_dims=(vector > 0.1).sum().item(),
        )
