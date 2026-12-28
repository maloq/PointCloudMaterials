"""Atom. One periodic graph transition for training and autonomous sampling."""

from typing import NamedTuple

import torch
from torch import nn

from . import STEP_PS, HISTORY
from .neighbors import CUTOFF, gather, image, radius_graph, spacing


class State(NamedTuple):
    q: torch.Tensor  # fractional positions, [B,N,3]
    v: torch.Tensor  # velocities in units of observed per-axis RMS
    h: torch.Tensor  # memory carried with each particle
    dx: torch.Tensor  # previous non-affine step in units of RMS * step_ps
    length: torch.Tensor  # isotropic box length in angstroms [B,1,1]
    dl: torch.Tensor  # previous logarithmic box change
    rms: torch.Tensor  # observed velocity unit (angstrom/ps)
    l0: torch.Tensor  # initial length
    species: torch.Tensor  # 0 Al, 1 Ni

    def detach(self):
        return State(*(v.detach() for v in self))


def center(x):
    return x - x.mean(-2, keepdim=True)


def norm2(x):
    return x.square().sum(-1, keepdim=True)


def limit(x, mx):
    return x * torch.rsqrt(1 + norm2(x) / (mx * mx))


def feasible_move(q, idx, move, floor):
    """Keep the projected separation of each original pair at least min(r, floor).

    Both particles receive a common upper bound on the fraction of the proposed
    inward motion. Taking the smallest such bound at each particle is sufficient
    simultaneously for every edge. Outward components cannot worsen that bound.
    """
    # A distant pair outside the 1.32 list can close by at most 2 * .26.
    move = move * (0.26 * torch.rsqrt(norm2(move).clamp_min(0.26**2)))
    pair = gather(torch.cat((q, move), -1), idx)
    dr = image(pair[..., :3] - q[:, :, None]) / spacing(q.size(1))
    r = norm2(dr).clamp_min(1.0e-12).sqrt()
    u = dr / r
    a = (u * move[:, :, None]).sum(-1, keepdim=True).relu()
    b = -(u * pair[..., 3:]).sum(-1, keepdim=True).clamp_max(0)
    # Padding and motion apart never constrain this particle.
    fraction = torch.where(a > 0, (r - floor).relu() / (a + b).clamp_min(0.01), 1.0)
    return move * fraction.amin(-2).clamp_max(1.0)


def contact_step(q, idx, drift, fast=True, sweeps=2, floor=0.67):
    """Symmetric soft contact corrections on proposed positions, in spacing units.

    The .26 bound on each displacement keeps all prospective contacts below .80
    inside the 1.32 graph before the first sweep. This is a soft prior, not a
    minimum-distance guarantee. Padded self edges contribute exactly zero.
    """
    scale = spacing(q.size(1))
    move = limit(drift, 0.26)
    for _ in range(sweeps):
        trial = q + move * scale
        if fast and trial.is_cuda and q.size(1) % 8 == 0:
            from .triton_graph import Contact

            correction = Contact.apply(trial.contiguous(), idx, scale)
        else:
            edge = image(gather(trial, idx) - trial[:, :, None]) / scale
            length = (norm2(edge) + 1.0e-6).sqrt()
            # Use a regularized direction even if a trial move nearly swaps two particles.
            correction = (edge * ((0.80 - length).relu() / length.clamp_min(0.15))).sum(-2)
        move = move - 0.40 * correction
    if floor is not None:
        move = feasible_move(q, idx, move, floor)
    return center(move) * scale


def physical(s):
    return s.q * s.length, s.v * s.rms, s.length.flatten(1).expand(-1, 3)


def mlp(n, width, out):
    return nn.Sequential(nn.Linear(n, width), nn.SiLU(), nn.Linear(width, out))


class Atom(nn.Module):
    """No crystallinity inputs, future observations, temperature label or KL penalty."""

    version = "1.0"
    noise_width = 6
    transition = "atom.contact.1"

    def __init__(self, width=64, fast=True, sweeps=2, floor=0.67):
        super().__init__()
        self.width = width
        self.fast = fast
        self.sweeps = sweeps
        self.floor = floor
        self.prefix = mlp(HISTORY * 4, width, width)
        self.send = nn.Linear(width, 4)
        self.edge = mlp(8, 16, 16)
        self.update = mlp(width + 32, width, 2 * width)
        self.read = nn.Linear(width, 16)
        self.barostat = mlp(width + 8, 32, 4)
        with torch.no_grad():
            for last in (self.read, self.barostat[-1]):
                last.weight.mul_(0.1)
                last.bias.zero_()

    def initialize(self, history, species):
        if history.ndim != 4 or history.shape[1] != HISTORY + 1 or history.shape[-1] != 6:
            raise ValueError("Expected 17 raw frames, including the previous frame")
        if species.shape != (len(history),):
            raise ValueError("One species indicator per monatomic simulation")
        length = history[:, :, -1:, :1]
        q = history[:, :, :-1, :3] / length
        v = center(history[:, :, :-1, 3:])
        rms = v.square().mean((1, 2, 3)).clamp_min(1e-8).sqrt()[:, None, None]
        v = v / rms[:, None]
        d = center(image(q[:, 1:] - q[:, :-1])) * length[:, 1:] / (rms[:, None] * STEP_PS)
        stats = torch.cat(
            (
                norm2(d),
                norm2(v[:, 1:]) / 3,
                (d * v[:, 1:]).sum(-1, keepdim=True),
                norm2(v[:, 1:] - v[:, :-1]) / 6,
            ),
            -1,
        )
        h = self.prefix(stats.transpose(1, 2).flatten(2)).float().tanh()
        last = length[:, -1]
        return State(
            q[:, -1].remainder(1).contiguous(),
            v[:, -1].contiguous(),
            h,
            d[:, -1].contiguous(),
            last,
            (last / length[:, -2]).log(),
            rms,
            last,
            species.float()[:, None, None],
        )

    def messages(self, s):
        q, v = s.q, s.v
        idx, over = radius_graph(q, self.fast)
        send = torch.cat((q, v, self.send(s.h).float()), -1)
        other = gather(send, idx)
        dr = image(other[..., :3] - q[:, :, None]) / spacing(q.size(1))
        dv = other[..., 3:6] - v[:, :, None]
        r = (norm2(dr) + 1e-8).sqrt()
        u = dr / r
        valid = idx != torch.arange(q.size(1), device=q.device, dtype=idx.dtype)[None, :, None]
        envelope = ((CUTOFF - r) * 4.0).clamp(0, 1)
        w = (valid[..., None] * envelope.square()) * (3 - 2 * envelope)
        radial = (r.clamp_min(0.75) - 1) * 5
        inputs = torch.cat(
            (
                radial,
                radial.square(),
                (dv * u).sum(-1, keepdim=True) * 0.5,
                norm2(dv) / 6,
                other[..., 6:],
            ),
            -1,
        )
        edge = self.edge(inputs).float() * w
        # Coefficients depend on invariants only. One scalar and two vector sums per node.
        scalar = edge[..., :8].sum(-2) / 8
        a, b = edge[..., 8:].chunk(2, -1)
        vectors = (a.transpose(-2, -1) @ u + b.transpose(-2, -1) @ dv).float() * 0.25
        return scalar, vectors, self.extra(w, r, u, edge), over, idx

    def extra(self, w, r, u, edge):
        return -(w * (0.86 - r).relu() * u).sum(-2)

    def context(self, s):
        n = s.q.size(1)
        # 8 invariant global controls. No future box or kinetic temperature is supplied.
        return torch.cat(
            (
                s.species,
                s.rms * 0.25,
                (s.length / s.l0).log() * 50,
                s.dl * 1000,
                s.length * spacing(n) - 2.5,
                s.v.square().mean((1, 2), keepdim=True),
                s.dx.square().mean((1, 2), keepdim=True),
                (s.dx * s.v).mean((1, 2), keepdim=True),
            ),
            -1,
        )

    def step(self, s, noise=None):
        b, n, _ = s.q.shape
        msg, vectors, aux, overflow, indices = self.messages(s)
        if noise is None:
            noise = torch.randn((b, n + 1, 6), device=s.q.device)
        global_x = self.context(s)
        basis = torch.cat((s.v.unsqueeze(-2), s.dx.unsqueeze(-2), vectors), -2)
        inv = torch.cat(
            (
                basis.square().sum(-1),
                (vectors * s.v.unsqueeze(-2)).sum(-1),
                (vectors * s.dx.unsqueeze(-2)).sum(-1),
                norm2(aux),
                (s.v * s.dx).sum(-1, keepdim=True),
            ),
            -1,
        )
        x = torch.cat((s.h, msg, inv, global_x.expand(-1, n, -1)), -1)
        proposal, gate = self.update(x).float().chunk(2, -1)
        h = torch.lerp(s.h, proposal.tanh(), (gate - 1).sigmoid())
        # Keep a direct path from present interactions into the response.
        y = self.read(proposal + h).float()
        coeff = y[..., :12].view(b, n, 2, 6).tanh()
        means = (coeff @ basis).float()
        box = self.barostat(torch.cat((proposal.mean(1, keepdim=True), global_x), -1)).float()
        delta, v, length = self.sample(s, means, y, box, noise, aux)
        dl = (length / s.length).log()
        dq = contact_step(
            s.q, indices, delta / (length * spacing(n)), self.fast, self.sweeps, self.floor
        )
        q = (s.q + dq).remainder(1)
        return State(
            q, v, h, dq * length / (s.rms * STEP_PS), length, dl, s.rms, s.l0, s.species
        ), overflow

    def sample(self, s, means, y, box, noise, push):
        n = s.q.size(1)
        dq, vel = means.unbind(-2)
        scale_q, scale_v, corr, mobility = y[..., 12:].split(1, -1)
        eta, xi = noise[:, :-1].chunk(2, -1)
        rho = (0.5 + corr).tanh() * 0.995
        stochastic_v = rho * eta + (1 - rho.square()).sqrt() * xi
        raw_v = vel + 0.25 * s.v + (scale_v - 1).sigmoid() * 2.5 * stochastic_v
        # Learn isotropic NPT volume and kinetic fluctuations with bounded feedback.
        force, jitter, kinetic, temp_jitter = box.split(1, -1)
        dl = 0.75 * s.dl + 0.0015 * force.tanh() + 0.0007 * jitter.sigmoid() * noise[:, -1:, :1]
        log_l = ((s.length / s.l0).log() + dl).clamp(-0.12, 0.12)
        length = s.l0 * log_l.exp()
        raw_v = center(limit(raw_v, 7.0))
        relative_temp = (
            1 + 0.16 * kinetic.tanh() + 0.02 * temp_jitter.sigmoid() * noise[:, -1:, 1:2]
        )
        v = raw_v * (relative_temp * torch.rsqrt(raw_v.square().mean((1, 2), keepdim=True) + 1e-7))
        motion = 0.3 * s.v + dq + 0.85 * (scale_q - 0.5).sigmoid() * eta
        step = s.rms * STEP_PS
        delta = motion * step * (1 + 0.75 * mobility.tanh()) + 0.43 * push * length * spacing(n)
        return delta, v, length

    def rollout(self, s, steps, noise=None):
        if noise is not None and len(noise) != steps:
            raise ValueError("Expected exactly one noise field per step")
        for i in range(steps):
            s, bad = self.step(s, None if noise is None else noise[i])
            yield s, bad
