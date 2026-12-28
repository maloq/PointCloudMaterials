"""Atom 2.0. Symmetric bond tensors and tangential messages on the periodic graph."""

import torch
from torch import nn

from . import HISTORY
from .balanced import BalancedAtom
from .coupled import CoupledHistory, _monomials
from .equivariant import SCALAR, VECTOR, Interaction, geometry, gram, mix, pack, split
from .model import mlp, norm2
from .neighbors import gather, radius_graph
from .universal import _isotropic

DEGREES = (2, 3, 4)


def _weights(w):
    wn = w.squeeze(-1)
    return wn / (wn.sum(-1, keepdim=True) + 1e-6)


def _norm(y):
    return (norm2(y) + 1e-8).sqrt()


def _monomial_tensors(u, wn):
    """The multinomial metric makes each edge inner product equal to (u.v)^degree."""
    one = torch.ones_like(wn)
    powers = [[one, coord] for coord in u.unbind(-1)]
    for p in powers:
        for _ in range(2, 5):
            p.append(p[-1] * p[1])
    x, y, z = powers
    mass = wn.sum(-1, keepdim=True)
    edges, nodes = [], []
    for degree in DEGREES:
        terms = list(_monomials(degree))
        edge = torch.stack([x[a] * y[b] * z[c] * k for a, b, c, k in terms], -1)
        # Scalar constants avoid host-to-device tensor copies during graph capture.
        baseline = torch.cat([mass * _isotropic(*term) for term in terms], -1)
        nodes.append((wn.unsqueeze(-1) * edge).sum(-2) - baseline)
        edges.append(edge)
    return edges, nodes, torch.cat([_norm(node) for node in nodes], -1), powers


def _edge_tensor_coupling(u, idx, wn, M_list, Y_list, powers):
    """Differentiate the bond polynomial with the neighboring tensor held fixed."""
    x, y, z = powers
    coherence, alignment, steers, coarse = [], [], [], []
    for degree, edge, node in zip(DEGREES, M_list, Y_list, strict=True):
        nbr = gather(node, idx)
        align = (nbr * edge).sum(-1, keepdim=True)
        coherence.append((node.unsqueeze(-2) * nbr).sum(-1, keepdim=True))
        alignment.append(align)
        coarse.append(_norm((wn.unsqueeze(-1) * nbr).sum(-2)))
        # Never divide by coordinates, including on axes and padded edges.
        gx, gy, gz = [], [], []
        for value, (a, b, c, k) in zip(nbr.unbind(-1), _monomials(degree), strict=True):
            if a:
                gx.append(value * (a * k) * x[a - 1] * y[b] * z[c])
            if b:
                gy.append(value * (b * k) * x[a] * y[b - 1] * z[c])
            if c:
                gz.append(value * (c * k) * x[a] * y[b] * z[c - 1])
        grad = torch.stack((sum(gx), sum(gy), sum(gz)), -1)
        steers.append(grad - (degree * align) * u)
    return torch.cat(coherence + alignment, -1), torch.cat(steers, -1), torch.cat(coarse, -1)


class TensorHistory(CoupledHistory):
    def __init__(self):
        super().__init__()
        width = 7 * (HISTORY + 1) + 16**2 + 2 * HISTORY
        self.encode = nn.Sequential(nn.LayerNorm(width), mlp(width, 96, SCALAR + 16 * VECTOR))

    def _spatial(self, xy, fast):
        idx, over = radius_graph(xy, fast)
        dr, r, w = geometry(xy, idx)
        filt = self.radial(torch.cat((r, r.square()), -1)).float() * w
        norms = _monomial_tensors(dr / r, _weights(w))[2]
        return filt.sum(-2), (filt.transpose(-1, -2) @ dr).float(), norms, over

    def forward(self, q, v, d, length, sl, fast):
        b, t, n, _ = q.shape
        # Bound edge temporaries independently of the number of input frames.
        blocks = [self._spatial(x, fast) for x in q.flatten(0, 1).split(max(1, 32768 // n))]
        scalars, directions, norms, errors = zip(*blocks, strict=True)
        overflow = torch.stack(errors).any()
        if q.is_cuda and torch.cuda.is_current_stream_capturing():
            torch._assert_async(~overflow, "Incomplete history graph")
        elif overflow:
            raise FloatingPointError("Incomplete history graph")
        scalars = torch.cat(scalars).view(b, t, n, 4).transpose(1, 2).flatten(2)
        norms = torch.cat(norms).view(b, t, n, 3).transpose(1, 2).flatten(2)
        directions = torch.cat(directions).view(b, t, n, 4, 3).transpose(1, 2).flatten(2, 3)
        basis = mix(
            self.temporal, torch.cat((v.transpose(1, 2), d.transpose(1, 2), directions), -2)
        )
        dl = (length[:, 1:] / length[:, :-1]).log()
        relative = (length[:, :-1] / length[:, -1:]).log()
        strain = torch.cat((dl, relative), 1).flatten(1) / sl
        inputs = torch.cat((scalars, gram(basis), strain[:, None].expand(-1, n, -1), norms), -1)
        read = self.encode(inputs).float()
        scalar, coeff = read.split((SCALAR, VECTOR * 16), -1)
        return pack(scalar, (coeff.unflatten(-1, (VECTOR, 16)) @ basis).float())


class TensorInteraction(Interaction):
    def __init__(self, *, observation=False):
        super().__init__()
        self.observation = observation
        if observation:
            # As in SelectiveAtom, the write and gate must be independent of old h.
            self.embedding = mlp(4, 48, SCALAR)
            self.mix = nn.Linear(2, VECTOR, bias=False)
        self.filter = mlp(10, 24, 8)
        self.combine = nn.Linear(8 * 7, VECTOR, bias=False)
        channels = SCALAR + 6 + 8 * 16 + 18 * 18 + 8
        self.fuse = nn.Sequential(nn.LayerNorm(channels), mlp(channels, 128, SCALAR + 18 * VECTOR))

    def forward(self, q, v, d, h, context, fast):
        if self.observation:
            physical = torch.stack((v, d), -2)
            h = pack(self.embedding(gram(physical)).float(), mix(self.mix, physical))
        scalar, memory = split(h)
        local = torch.cat((memory, v.unsqueeze(-2), d.unsqueeze(-2)), -2)
        sent = self.send(torch.cat((scalar, gram(local)), -1)).float()
        transport = mix(self.vector_send, local)
        idx, over = radius_graph(q, fast)
        dr, r, w = geometry(q, idx)
        u, wn = dr / r, _weights(w)
        edges, nodes, norms, powers = _monomial_tensors(u, wn)
        inv, steers, coarse = _edge_tensor_coupling(u, idx, wn, edges, nodes, powers)
        fields = gather(torch.cat((v, sent, transport.flatten(-2)), -1), idx)
        dv = fields[..., :3] - v[:, :, None]
        features = torch.cat((r, r.square(), (dr * dv).sum(-1, keepdim=True), norm2(dv), inv), -1)
        filt = self.filter(features).float() * w
        payload = torch.cat((fields[..., 3:], dr, dv, steers), -1)
        summed = (filt.transpose(-1, -2) @ payload).float()
        scalar_msg = summed[..., :16].flatten(-2)
        vec_msg = mix(self.combine, summed[..., 16:].reshape(*q.shape[:2], 8 * 7, 3))
        basis = torch.cat((local, vec_msg), -2)
        invariants = torch.cat(
            (scalar, norms, coarse, scalar_msg, gram(basis), context.expand(-1, q.size(1), -1)), -1
        )
        s, c = self.fuse(invariants).float().split((SCALAR, VECTOR * 18), -1)
        vector = (c.unflatten(-1, (VECTOR, 18)) @ basis).float()
        vector = vector * torch.rsqrt(1 + vector.square().mean((-1, -2), keepdim=True))
        return pack(s, vector), over


class TensorAtom(BalancedAtom):
    version = "2.0"
    transition = "atom.tensor.1"

    def _build_decoder(self):
        super()._build_decoder()
        self.prefix = TensorHistory()
        self.current = TensorInteraction(observation=True)
        self.proposed = TensorInteraction()
