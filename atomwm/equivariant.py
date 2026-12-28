"""Atom 1.4. Causal space-time encoder and two equivariant graph interactions.

The 64 memory entries carry 40 invariant channels and eight polar vectors.
No physical threshold, contact projection or thermostat is applied to a sample.
"""

import math

import torch
from torch import nn

from . import HISTORY, HORIZON, STEP_PS
from .model import State, center, mlp, norm2
from .multiscale import MemoryAtom, SCALES
from .neighbors import CUTOFF, gather, image, radius_graph
from .triton_messages import FusedGeometry


SCALAR, VECTOR = 40, 8


def mix(layer, vectors):
    """The same channel mixing on each Cartesian component. Never a Cartesian bias."""
    return layer(vectors.transpose(-1, -2)).transpose(-1, -2).float()


def gram(vectors):
    return (vectors @ vectors.transpose(-1, -2)).float().flatten(-2)


def split(h):
    return h[..., :SCALAR], h[..., SCALAR:].unflatten(-1, (VECTOR, 3))


def pack(scalars, vectors):
    return torch.cat((scalars, vectors.flatten(-2)), -1)


def geometry(q, idx):
    # The graph and smooth envelope use the same local support as Atom 1.3.
    return FusedGeometry.apply(q, idx)


class History(nn.Module):
    """Learned filters over every observed neighborhood and ordered motion vector."""

    def __init__(self):
        super().__init__()
        self.radial = mlp(2, 8, 4)
        channels = (HISTORY + 1) * 5 + HISTORY
        self.temporal = nn.Linear(channels, 16, bias=False)
        self.encode = nn.Sequential(
            nn.LayerNorm(4 * (HISTORY + 1) + 16 * 16),
            mlp(4 * (HISTORY + 1) + 16 * 16, 96, SCALAR + 16 * VECTOR),
        )

    def forward(self, q, v, d, fast):
        b, t, n, _ = q.shape
        xy = q.flatten(0, 1)
        idx, over = radius_graph(xy, fast)
        if over:
            raise FloatingPointError("Incomplete history graph")
        dr, r, weight = geometry(xy, idx)
        # Learn radial functions; vector sums preserve orientation at each frame.
        filt = self.radial(torch.cat((r, r.square()), -1)).float() * weight
        scalars = filt.sum(-2).view(b, t, n, 4).transpose(1, 2).flatten(2)
        directions = (filt.transpose(-1, -2) @ dr).float()
        directions = directions.view(b, t, n, 4, 3).transpose(1, 2).flatten(2, 3)
        motion = torch.cat((v.transpose(1, 2), d.transpose(1, 2), directions), -2)
        basis = mix(self.temporal, motion)
        read = self.encode(torch.cat((scalars, gram(basis)), -1)).float()
        scalars, coeff = read.split((SCALAR, VECTOR * 16), -1)
        vec = (coeff.unflatten(-1, (VECTOR, 16)) @ basis).float()
        return pack(scalars, vec)


class Interaction(nn.Module):
    """Context-dependent radial filters and angular contractions on a periodic graph."""

    def __init__(self):
        super().__init__()
        # Invariant node context and vector messages travel together on each edge.
        self.send = nn.Sequential(nn.LayerNorm(SCALAR + 10 * 10), nn.Linear(SCALAR + 100, 16))
        self.vector_send = nn.Linear(10, 2, bias=False)
        self.filter = mlp(4, 16, 8)
        self.combine = nn.Linear(8 * 4, VECTOR, bias=False)
        # All pairwise scalar products of local vectors and learned sums.
        channels = SCALAR + 8 * 16 + 18 * 18 + 8
        self.fuse = nn.Sequential(nn.LayerNorm(channels), mlp(channels, 128, SCALAR + 18 * VECTOR))

    def forward(self, q, v, d, h, context, fast):
        scalar, memory = split(h)
        local = torch.cat((memory, v.unsqueeze(-2), d.unsqueeze(-2)), -2)
        sent = self.send(torch.cat((scalar, gram(local)), -1)).float()
        transport = mix(self.vector_send, local)
        idx, over = radius_graph(q, fast)
        dr, r, w = geometry(q, idx)
        fields = gather(torch.cat((v, sent, transport.flatten(-2)), -1), idx)
        dv = fields[..., :3] - v[:, :, None]
        features = torch.cat((r, r.square(), (dr * dv).sum(-1, keepdim=True), norm2(dv)), -1)
        filt = self.filter(features).float() * w
        # Eight independent banks of 16 scalar and four vector sums per node.
        summed = (filt.transpose(-1, -2) @ torch.cat((fields[..., 3:], dr, dv), -1)).float()
        scalar_msg = summed[..., :16].flatten(-2)
        vec_msg = mix(self.combine, summed[..., 16:].reshape(*q.shape[:2], 32, 3))
        basis = torch.cat((local, vec_msg), -2)
        invariants = torch.cat(
            (scalar, scalar_msg, gram(basis), context.expand(-1, q.size(1), -1)), -1
        )
        out = self.fuse(invariants).float()
        s, c = out.split((SCALAR, VECTOR * 18), -1)
        vector = (c.unflatten(-1, (VECTOR, 18)) @ basis).float()
        # Precondition hidden features only. Physical predictions stay unbounded.
        vector = vector * torch.rsqrt(1 + vector.square().mean((-1, -2), keepdim=True))
        return pack(s, vector), over


class EquivariantAtom(MemoryAtom):
    """Learn a stochastic proposal, then predict the joint motion at its new geometry."""

    version = "1.4"
    transition = "atom.equivariant.1"

    def __init__(self, width=64, fast=True, sweeps=0, floor=None):
        # Reuse the trajectory interface and calibration, none of the old transition heads.
        nn.Module.__init__(self)
        if width != SCALAR + 3 * VECTOR or sweeps != 0 or floor is not None:
            raise ValueError("Expected 40 scalars, eight vectors and no projection")
        self.width, self.fast = width, fast
        self.sweeps, self.floor = sweeps, floor
        self.register_buffer("units", torch.ones(3))
        self.register_buffer("time_units", torch.ones(len(SCALES), 7))
        self.prefix = History()
        self.current = Interaction()
        self.proposed = Interaction()
        # One scalar gate per scalar channel and one per entire vector triplet.
        self.gate = mlp(3 * SCALAR, 96, SCALAR + VECTOR)
        self._build_decoder()
        with torch.no_grad():
            # Nominal time scales are only the initial biases. All rates are trainable.
            tau = torch.cat(
                [torch.linspace(0, math.log(HORIZON), k).exp() for k in (SCALAR, VECTOR)]
            )
            self.gate[-1].bias.copy_(torch.expm1(tau.reciprocal()).log())

    def _build_decoder(self):
        self.proposal = mlp(2 * SCALAR + 8, 96, 2 * (2 * VECTOR + 4))
        self.refine = mlp(3 * SCALAR + 8, 96, 2 * (3 * VECTOR + 6))
        self.cell = mlp(2 * SCALAR + 8, 64, 2)
        with torch.no_grad():
            for last in (self.proposal[-1], self.refine[-1], self.cell[-1]):
                last.weight.mul_(1 / math.sqrt(last.in_features))
                last.bias.zero_()
            self.proposal[-1].bias.view(2, -1)[:, -2:].copy_(torch.eye(2))
            self.cell[-1].bias[1] = 1

    def initialize(self, history, species):
        if history.ndim != 4 or history.size(1) != HISTORY + 1 or history.size(-1) != 6:
            raise ValueError("Expected 17 input frames")
        length = history[:, :, -1:, :1]
        q = history[:, :, :-1, :3] / length
        velocity = center(history[:, :, :-1, 3:])
        rms = velocity.square().mean((1, 2, 3)).clamp_min(1e-8).sqrt()[:, None, None]
        v = velocity / rms[:, None]
        d = center(image(q[:, 1:] - q[:, :-1])) * length[:, 1:] / (rms[:, None] * STEP_PS)
        h = self.prefix(q, v, d, self.fast)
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

    def memory(self, old, first, second):
        h0, v0 = split(old)
        h1, _ = split(first)
        h2, v2 = split(second)
        node = torch.cat((h0, h1, h2), -1)
        gs, gv = self.gate(node).float().sigmoid().split((SCALAR, VECTOR), -1)
        return pack(torch.lerp(h0, h2, gs), torch.lerp(v0, v2, gv.unsqueeze(-1)))

    @staticmethod
    def read_basis(vectors):
        return vectors

    def step(self, s, noise=None):
        b, n, _ = s.q.shape
        if noise is None:
            noise = torch.randn((b, n + 1, 6), device=s.q.device)
        eps = noise[:, :-1].reshape(b, n, 2, 3)
        context = self.context(s)
        globals_at_sites = context.expand(-1, n, -1)
        h0, v0 = split(s.h)
        first, bad = self.current(s.q, s.v, s.dx, s.h, context, self.fast)
        h1, v1 = split(first)
        physical = torch.cat((v0, v1, s.v.unsqueeze(-2), s.dx.unsqueeze(-2)), -2)
        base = torch.cat((self.read_basis(physical), eps), -2)
        c = self.proposal(torch.cat((h0, h1, globals_at_sites), -1)).float()
        draft = (c.view(b, n, 2, -1) @ base).float()
        sx, sv, sl = self.units.unbind()
        unit = s.rms * (sx / sv)
        d0, u0 = draft.unbind(-2)
        trial = (s.q + center(d0) * unit / s.length).remainder(1)
        second, bad2 = self.proposed(
            trial, center(u0), center(d0) * unit / (s.rms * STEP_PS), first, context, self.fast
        )
        h2, v2 = split(second)
        node = torch.cat((h0, h1, h2), -1)
        h = self.memory(s.h, first, second)
        basis = torch.cat((base, v2, self.read_basis(draft)), -2)
        weights = self.refine(torch.cat((node, globals_at_sites), -1)).float()
        motion = draft + (weights.view(b, n, 2, -1) @ basis).float()
        delta, velocity = motion.unbind(-2)
        sample = self.cell(
            torch.cat((h1.mean(1, keepdim=True), h2.mean(1, keepdim=True), context), -1)
        )
        mu, sigma = sample.float().chunk(2, -1)
        dl = sl * (mu + sigma * noise[:, -1:, :1])
        length = s.length * dl.exp()
        move = center(delta) * unit
        q = (s.q + move / length).remainder(1)
        return State(
            q, center(velocity), h, move / (s.rms * STEP_PS), length, dl, s.rms, s.l0, s.species
        ), bad | bad2


class StableAtom(EquivariantAtom):
    """Precondition decoder inputs. Learn response through memory across physical steps."""

    version = "1.4.1"
    transition = "atom.equivariant.2"

    def _build_decoder(self):
        super()._build_decoder()
        for name in ("proposal", "refine", "cell"):
            head = getattr(self, name)
            setattr(self, name, nn.Sequential(nn.LayerNorm(head[0].in_features), *head))

    @staticmethod
    def read_basis(vectors):
        # Scale the latent basis separately for every polar vector. Output coefficients
        # can grow freely. No bound on a sampled velocity, displacement or box.
        return vectors * torch.rsqrt(1 + vectors.square().mean(-1, keepdim=True))

    def rollout(self, s, steps, noise=None, *, residuals=None, return_residuals=False, return_kl=False):
        if noise is not None and len(noise) != steps:
            raise ValueError("Expected exactly one noise field per step")
        for i in range(steps):
            eps = None if noise is None else noise[i]
            if residuals is None and not return_residuals and not return_kl:
                result = self.step(s, eps)
            else:
                residual = None if residuals is None else residuals[i]
                kwargs = dict(residual=residual, return_residual=return_residuals)
                if return_kl:
                    kwargs["return_kl"] = True
                result = self.step(s, eps, **kwargs)
            yield result
            z = result[0]
            # Keep all predictions in the loss and all recurrent memory derivatives.
            # Stop the chaotic geometric Jacobian only. No observation replaces z.
            s = z.detach()._replace(h=z.h)


class RadialFilters(nn.Module):
    """Learn a finer distance dependence on the existing graph, including its sign."""

    def __init__(self, bands=12):
        super().__init__()
        self.centers = nn.Parameter(torch.linspace(0, CUTOFF, bands))
        self.precision = nn.Parameter(torch.full((bands,), math.log((bands - 1) / CUTOFF)))
        self.read = mlp(bands + 4, 24, 8)

    def forward(self, features):
        delta = (features[..., :1] - self.centers) * self.precision.exp()
        return self.read(torch.cat((features, (-delta.square()).exp()), -1))


class Observation(Interaction):
    """This write candidate uses only the current physical state, never the old memory."""

    def __init__(self):
        super().__init__()
        self.filter = RadialFilters()
        self.embedding = mlp(4, 48, SCALAR)
        self.mix = nn.Linear(2, VECTOR, bias=False)

    def forward(self, q, v, d, h, context, fast):
        physical = torch.stack((v, d), -2)
        observation = pack(self.embedding(gram(physical)).float(), mix(self.mix, physical))
        return super().forward(q, v, d, observation, context, fast)


class SelectiveAtom(StableAtom):
    """Input-dependent linear memory. Keep the two-pass stochastic decoder nonlinear."""

    version = "1.4.2"
    transition = "atom.equivariant.3"

    def _build_decoder(self):
        super()._build_decoder()
        self._init_memory()

    def _init_memory(self):
        self.current = Observation()
        self.proposed.filter = RadialFilters()
        self.gate = mlp(SCALAR + VECTOR**2, 96, SCALAR + VECTOR)

    def memory(self, old, first, second):
        # The second graph observes the proposal, so only the first may set the write.
        # For a fixed physical trajectory, dh_new / dh_old is diagonal with entries
        # 1 - gate. Its product through any number of steps cannot amplify gradients.
        u, v = split(first)
        a, b = split(old)
        gate = self.gate(torch.cat((u, gram(v)), -1)).float().sigmoid()
        gs, gv = gate.split((SCALAR, VECTOR), -1)
        return pack(torch.lerp(a, u, gs), torch.lerp(b, v, gv.unsqueeze(-1)))
