"""Sparse stochastic evolution. Scalar controls are [z, barostat_active]."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn.functional import softplus

from .spatial import metric_grad_sq, metric_laplacian, radial_spectral

STRIDE, DT_PS, BOX_SCALE = 8, .8, .02
MEMORY_PS = (.8, 1.6, 3.2, 6.4, 12.8)
HYPOTHESIS_LADDER = {
    "H1_CNT_Markov": (1, False), "H2_1Field_MZ": (1, True),
    "H3_2Step_Markov": (2, False), "H4_2Step_MZ": (2, True), "H5_3Field_MZ": (3, True),
}


class EmergentState(NamedTuple):
    rho: torch.Tensor
    thermal: torch.Tensor
    c: torch.Tensor
    memory: torch.Tensor
    log_length: torch.Tensor
    control: torch.Tensor
    n_atoms: int
    l_ref: torch.Tensor

    @property
    def fields(self):
        return torch.cat(self[:3], -1)


def mdl_equation_bits(coefficients, step=.01):
    """Fixed dictionary. Gamma(k+1), combinadic index, sign + gamma(|integer|)."""
    q = (torch.as_tensor(coefficients).detach().double() / step).round().abs()
    k = int(q.count_nonzero())
    return (2*(k+1).bit_length()-1 + (math.comb(q.numel(), k)-1).bit_length()
            + int((2 + 2*q[q > 0].log2().floor()).sum()))


def _names(rank, memory):
    cs = [f"c{i+1}" for i in range(rank)]
    local = ["1", "rho", "th", *cs, "ell/0.02", "z", "z^2", "u^2", "u^3", "z*u"]
    if rank >= 2:
        local += ["c1*c2", "c1*(1-c2)"]
    local += ["lap(u)", "|grad(u)|^2", "fft_low(u)", "fft_mid(u)", "fft_high(u)"]
    if memory:
        local += [f"mem({i+1})" for i in range(rank)]
    glob = ["1", *[f"<{c}>" for c in cs], *[f"<{c}^2>" for c in cs], "<th>", "ell/0.02", "z", "z*ell/0.02"]
    return ["rho", "th", *cs], local, glob


def build_library(state, use_memory=True):
    """One named design per field and one global box design, term axis last."""
    x, c, ell, z = state.fields, state.c, state.log_length, state.control[:, :1]
    h = state.n_atoms**(1/3) / x.size(1)
    one = torch.ones_like(z)
    ell_s = ell / BOX_SCALE
    e, t = (a[:, None, None, None] for a in (ell_s, z))
    terms = [torch.ones_like(e), *x.split(1, -1), e, t, t*t, x*x, x**3, t*x]
    if c.size(-1) >= 2:
        terms += [c[..., :1]*c[..., 1:2], c[..., :1]*(1-c[..., 1:2])]
    terms += [metric_laplacian(x, h), metric_grad_sq(x, h), *radial_spectral(x, state.n_atoms)]
    if use_memory:
        terms.extend((state.memory-c).split(1, -1))
    stats = torch.cat((c, c*c, state.thermal), -1).mean((1, 2, 3))
    return torch.stack(torch.broadcast_tensors(*terms), -1), torch.cat((one, stats, ell_s, z, z*ell_s), -1)


def _bound(x, radius):
    excess = (x.abs()-radius).relu()
    return torch.where(excess > 0, x.sign()*radius*(1 + .25*torch.tanh(4*excess/radius)), x)


class ExplicitSPDE(nn.Module):
    def __init__(self, rank=1, use_memory=False, memory_ps=1.6):
        super().__init__()
        self.rank, self.use_memory = rank, use_memory
        self.fields, self.terms, self.box_terms = _names(rank, use_memory)
        times = torch.as_tensor(memory_ps, dtype=torch.float).expand(rank).clone()
        if rank not in (1, 2, 3) or not torch.isin(times, torch.tensor(MEMORY_PS)).all():
            raise ValueError("Invalid rank or memory scale")
        self.register_buffer("memory_ps", times)
        self.W = nn.Parameter(torch.zeros(rank+2, len(self.terms)))
        self.box_W = nn.Parameter(torch.zeros(len(self.box_terms)))
        self.b = nn.Parameter(torch.zeros(rank+3, 3))
        with torch.no_grad():
            self.b[:, 0] = -4
            self.b[-1, 0] = -7

    def remember(self, memory, c):
        return c + torch.exp(-DT_PS / self.memory_ps)*(memory-c) if self.use_memory else c

    def initialize(self, rho, thermal, c, length, control, n_atoms):
        """Prefix at saved indices [0,8,16]. Intensive lengths have shape [B,3,1]."""
        m = self.remember(c[:, 0], c[:, 1])
        return EmergentState(rho[:, 2], thermal[:, 2], c[:, 2], m,
                             (length[:, 2]/length[:, 0]).log(), control, n_atoms, length[:, 0])

    def innovations(self, state):
        """Standard deviations per step, before applying the flux divergence."""
        z = state.control[:, :1]
        b0, b1, b2 = self.b[:-1].unbind(1)
        sigma = softplus(b0 + state.fields*b1 + z[:, None, None, None]*b2)
        a, b, d = self.b[-1]
        box = softplus(a + b*state.log_length + d*z)
        return DT_PS**.5*_bound(sigma, 1.), DT_PS**.5*_bound(box, .02)*state.control[:, 1:2]

    def forward(self, state, stochastic=True, *, generator=None, library=None):
        x, ell = state.fields, state.log_length
        h = state.n_atoms**(1/3) / x.size(1)
        phi, glob = build_library(state, self.use_memory) if library is None else library
        drift = (phi*self.W).sum(-1)
        potential = _bound(drift[..., :1], 2.)
        dr = DT_PS*metric_laplacian(potential, h)
        u = x[..., 1:] + DT_PS*drift[..., 1:]
        de = DT_PS*BOX_SCALE*(glob @ self.box_W[:, None])
        if stochastic:
            def normal(a):
                return torch.randn(a.shape, device=x.device, dtype=x.dtype, generator=generator)

            scale, box_scale = self.innovations(state)
            flux = scale[..., :1] * normal(x[..., :3])
            dr = dr + sum(f-f.roll(1, i+1) for i, f in enumerate(flux.split(1, -1))) / h
            u = u + scale[..., 1:]*normal(u)
            de = de + box_scale*normal(ell)
        rho = state.rho + dr
        rho = rho - rho.mean((1, 2, 3), True)
        length = torch.where(state.control[:, 1:2].bool(), _bound(ell+de, .16), ell)
        return state._replace(rho=rho, thermal=_bound(u[..., :1], 8.), c=_bound(u[..., 1:], 4.),
                              log_length=length, memory=self.remember(state.memory, state.c))

    def rollout(self, state, steps=120, **kwargs):
        for _ in range(steps):
            state = self(state, **kwargs)
            yield state

    def structural_bits(self):
        # Five possible model IDs and five possible time scales per memory channel.
        return (3 + 3*self.rank*self.use_memory + mdl_equation_bits(self.box_W)
                + sum(mdl_equation_bits(w) for w in (*self.W, *self.b)))

    def format_equations(self):
        def rhs(w, terms):
            return " ".join(f"{a:+.5g}" + ("" if t == "1" else " "+t)
                            for a, t in zip(w.detach().tolist(), terms) if a) or "0"

        lines = [f"dt = {DT_PS} ps. B(x,r) = x for |x| <= r, else "
                 "sign(x) r [1 + tanh(4(|x|/r - 1))/4]"]
        for name, w, b in zip(self.fields+["ell"], [*self.W, self.box_W], self.b):
            terms = self.box_terms if name == "ell" else [s.replace("u", name) for s in self.terms]
            expr, noise = rhs(w, terms), f"sigma_{name} sqrt(dt) xi"
            if name == "rho":
                expr, noise = f"lap(B({expr},2))", f"div({noise})"
            gate = " [NPT]" if name == "ell" else ""
            scale_prefix = f"{BOX_SCALE:g} " if name == "ell" else ""
            lines += [f"delta {name}{gate} = {scale_prefix}dt ({expr}) + {noise}",
                      f"sigma_{name} = B(softplus({rhs(b, ['1', name, 'z'])}),{.02 if gate else 1})"]
        lines.append("Apply B after each update: r(th)=8, r(c)=4, r(ell)=0.16 under NPT.")
        if self.use_memory:
            for i, t in enumerate(self.memory_ps, 1):
                lines.append(f"mem({i}) = m{i}-c{i}, m{i}' = c{i}+exp(-dt/{float(t):g} ps) mem({i})")
        active = sum(int(w.count_nonzero()) for w in self.parameters())
        return "\n".join(lines + [f"# active terms = {active}, B_struct = {self.structural_bits()} bits"])
