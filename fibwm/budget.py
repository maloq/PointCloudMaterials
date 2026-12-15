"""Causal KL allocation in the common whitened coordinates of the Gaussian pair."""

import math
import torch
from torch import nn
from .codes import DIMS, Rate

HARD = ("flat", "channel", "space", "time")
NATS = 2 * math.log(2.0)


def invert_variance(u):
    """Solve expm1(w) - w = u^2 for w=log(variance ratio) on the signed branch.

    At zero use the power series. The other branch of torch.where must also have
    finite derivatives. Newton starts outside the root on either side.
    """
    x = u.square().clamp_min(1.0e-5)
    upper = x + (2 * x).sqrt()
    w = torch.where(u < 0, -upper, torch.log1p(upper))
    for _ in range(4):
        slope = torch.expm1(w)
        w = w - (slope - w - x) / slope
    return 0.5 * torch.where(u.square() < 1.0e-5, math.sqrt(2.0) * u - u.square() / 3, w)


class Allocation(nn.Module):
    """A fixed total per system, then per-center and per-irrep shares.

    Only previously sampled fields, paid context and fixed geometry enter the
    policy. Each carry is reproducible from this past, never from a future frame.
    """

    def __init__(self, cfg, inputs):
        super().__init__()
        self.cfg = cfg
        dims = [1] * cfg.scalars + list(DIMS) * (len(cfg.core_layout) - 1)
        groups = torch.eye(len(dims)).repeat_interleave(torch.tensor(dims), dim=0)
        self.register_buffer("blocks", groups, persistent=False)
        self.register_buffer("size", torch.tensor(dims, dtype=torch.float), persistent=False)
        self.policy = nn.Linear(inputs, len(dims) + 2) if cfg.allocation != "flat" else None
        if self.policy is not None:
            nn.init.normal_(self.policy.weight, std=0.005)
            nn.init.zeros_(self.policy.bias)
        bias = torch.ones(len(dims))
        if cfg.emphasis == "memory":
            bias[-len(DIMS) :] = 2.0
        if cfg.emphasis == "fast":
            bias[cfg.scalars : cfg.scalars + len(DIMS)] = 2.0
        self.register_buffer("bias", bias, persistent=False)

    def grants(self, features, bank):
        budget = self.cfg.bits
        level = self.cfg.allocation
        carry = None
        mass = self.size * self.bias
        if self.policy is not None:
            logits = 2.5 * self.policy(features).tanh()
            mass = mass * torch.exp(logits[..., 2:])
            if level == "time":
                available = budget if bank is None else budget + bank
                carry = (
                    available * torch.sigmoid(logits[..., 0].mean(1, keepdim=True) - 1.0)
                ).clamp_max(8 * budget)
                budget = (available - carry).unsqueeze(-1)
            if level in ("space", "time"):
                shares = logits[..., 1:2].softmax(1) * features.shape[1]
                budget = budget * shares
        return budget * (mass / mass.sum(-1, keepdim=True)), carry

    def coordinates(self, mu, log_std, geo, center, ls, *, innovation=False):
        """White mean and one shared amplitude per irrep, before projection."""
        # Both posterior and reference include the same public thermal noise.
        # Charge the conditional KL before adding that noise. The prior after
        # convolution still has the original persistence covariance.
        log_ref = ls + 0.5 * math.log1p(-self.cfg.thermal)
        if innovation:
            # The proposal is already whitened against the full reference.
            return mu / math.sqrt(1 - self.cfg.thermal), log_std, log_ref
        residual = geo.whiten(mu - center) * torch.exp(-log_ref)
        amp = math.sqrt(2.0) * ((log_std - ls) @ self.blocks / self.size)
        return residual, amp, log_ref

    def forward(self, mu, log_std, features, geo, prior, bank, sample, *, innovation=False):
        grant, carry = self.grants(features, bank)
        center, ls = prior
        residual, amp, log_ref = self.coordinates(
            mu, log_std, geo, center, ls, innovation=innovation
        )
        return self.project(residual, amp, grant, carry, geo, center, ls, log_ref, sample)

    def limit(self, residual, amp, grant):
        """One joint limit for mean and variance in twice-KL coordinates."""
        power = residual.square() @ self.blocks + self.size * amp.square()
        # Assign in units of twice KL in nats. Epsilon never increases spend.
        if self.cfg.cap_only:
            cap = NATS * grant
            gain = (cap / torch.maximum(cap, power).clamp_min(1e-30)).sqrt()
        else:
            gain = (NATS * grant / (power + 1.0e-6)).sqrt()
        shift = residual * (gain @ self.blocks.T)
        log_ratio = invert_variance(amp * gain).clamp(min=-12.0, max=3.0)
        return shift, log_ratio

    def project(self, residual, amp, grant, carry, geo, center, ls, log_ref, sample):
        thermal = self.cfg.thermal
        shift, log_ratio = self.limit(residual, amp, grant)
        # Recompute actual KL after all numerical safeguards.
        var_cost = self.size * (torch.expm1(2 * log_ratio) - 2 * log_ratio)
        cost = (shift.square() @ self.blocks + var_cost) / NATS
        ns = self.cfg.scalars
        rates = Rate(
            *(
                t.sum(-1)
                for t in (
                    cost[..., :ns],
                    cost[..., ns : ns + len(DIMS)],
                    cost[..., ns + len(DIMS) :],
                )
            )
        )
        white = shift * log_ref.exp()
        if sample:
            white = white + torch.randn_like(white) * (log_ref + log_ratio @ self.blocks.T).exp()
            if thermal:
                white = white + math.sqrt(thermal) * ls.exp() * torch.randn_like(white)
        return center + geo.color_noise(white), rates, carry
