"""One geometry field, midpoint dissipation and drift-kick-drift integration."""
import math
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import STEP_PS, PhaseConfig, PhaseState, controls, relative_controls, side
from .graph import gather, geometry, image, radial_basis
from .mdl import ModulatedLinear, bounded_code


def center(x):
    return x-x.mean(1, keepdim=True)


def bound(x):
    return x*torch.rsqrt(1+x.square().sum(-1, keepdim=True))


def advance_box(s, dl, p):
    strain = (s.length/s.l_ref).log()
    increment = (strain+dl).clamp(-.10, .10)-strain
    return s.length*(increment*p[:, 2:3, None]).exp()


def mlp(a, h, b):
    return nn.Sequential(nn.Linear(a, h), nn.SiLU(), nn.Linear(h, b))


def mod(cfg, a, b):
    return ModulatedLinear(a, b, cfg.z_law_dim if cfg.multi_law else 0, cfg.rank)


class LawEncoder(nn.Module):
    """Infer a single time-independent code using only the observed prefix."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.temporal = nn.GRU(17+4+9, cfg.hidden, batch_first=True)
        self.project = nn.Linear(cfg.hidden, cfg.z_law_dim)

    def forward(self, q, v, length, protocol):
        b, t, n, _ = q.shape
        pooled = []
        for x in (q/length).flatten(0, 1).split(max(1, 16384//n)):
            _, _, r, w = geometry(x, self.cfg)
            pooled.append((w*radial_basis(r, self.cfg.cutoff)).sum(2).mean(1))
        rms = v.square().mean((2, 3)).clamp_min(1e-12).sqrt()
        u = v/rms[:, :1, None, None]
        lag = torch.cat((u[:, :1], u[:, :-1]), 1)
        p = controls(protocol, q)
        stats = torch.stack(((rms/p[:, 4:5].sqrt()).log(), (length.reshape(b, t)/n**(1/3)).log(),
                             (u*lag).mean((2, 3)), (u-lag).norm(dim=-1).mean(2)), -1)
        p = torch.cat((relative_controls(p, p[:, 4:5]), p[:, 8:]), -1)[:, None].expand(-1, t, -1)
        _, h = self.temporal(torch.cat((torch.cat(pooled).view(b, t, -1), stats, p), -1))
        return bounded_code(self.project(h[-1]), self.cfg.z_max, self.cfg.code_step)


class Dynamics(NamedTuple):
    """Accelerations in units of v_ref per ps, diffusion in v_ref per sqrt(ps)."""
    conservative: torch.Tensor
    dissipative: torch.Tensor
    sigma_v: torch.Tensor
    memory: torch.Tensor
    pressure: torch.Tensor


class InteractionField(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.first_in, self.first = mod(cfg, 18, h), mod(cfg, h, 24+6)
        self.second_in, self.second = mod(cfg, 18+4*24+3*6+1, h), mod(cfg, h, h)
        self.read = mod(cfg, h, 1+6+6+24)
        self.embedding = mlp(24+24, h, h)
        self.energy = mod(cfg, h, 1)
        self.log_core = nn.Parameter(torch.tensor(-6.))
        # Gram matrix of one velocity and four polar memory vectors.
        memory_width = 16+16+4+4*5 if cfg.use_memory else 0
        self.local_in = mlp(h+8+16+5*5, 2*h, h)
        self.local = mod(cfg, h, 1+4+memory_width)
        self.sigma_v = mod(cfg, h+8, 1)
        with torch.no_grad():
            self.local.weight[:5].mul_(.02)
            self.local.bias[0] = -4.5
            self.local.bias[1:5].zero_()
            self.sigma_v.bias.fill_(-4.6)
            self.sigma_v.weight.mul_(.05)
            self.read.weight[:13].mul_(.05)
            self.read.bias[:13].zero_()

    def graph(self, q):
        idx, dr, r, w = geometry(q, self.cfg)
        return idx, dr, r, w, radial_basis(r, self.cfg.cutoff)

    def rates(self, v, m, context, z_law=None):
        """One-body rates before projecting the kick onto zero total momentum."""
        scalars, polar = m[..., :16], m[..., 16:].unflatten(-1, (4, 3))
        basis = torch.cat((bound(v).unsqueeze(-2), polar), -2)
        gram = basis @ basis.transpose(-1, -2)
        inputs = torch.cat((context, scalars, gram.flatten(-2)), -1)
        local = self.local(F.silu(self.local_in(inputs)), z_law)
        feedback = (local[..., 1:5].tanh()[..., None]*polar).sum(-2)
        diss = bound(feedback-F.softplus(local[..., :1])*v)
        if not self.cfg.use_memory:
            return diss, 0.
        h, gate, vgate, mix = local[..., 5:].split((16, 16, 4, 20), -1)
        target = bound(mix.unflatten(-1, (4, 5)) @ basis)
        ds = gate.sigmoid()*(h.tanh()-scalars)
        dp = vgate.sigmoid()[..., None]*(target-polar)
        return diss, torch.cat((ds, dp.flatten(-2)), -1)/STEP_PS

    def forward(self, s, env=None, z_law=None, graph=None):
        if self.cfg.multi_law and z_law is None:
            raise ValueError("Supply the inferred prefix code")
        n = s.q.size(1)
        idx, dr, r, w, basis = self.graph(s.q) if graph is None else graph
        unit = dr/r.clamp_min(1e-9)
        same = torch.zeros_like(r) if s.types is None else (
            gather(s.types, idx) == s.types[:, :, None]).to(r)[..., None]
        e = torch.cat((basis, same), -1)
        first = self.first(F.silu(self.first_in(e, z_law)), z_law)
        scalar, filt = (w*F.silu(first)).split((24, 6), -1)
        h = scalar.sum(2)
        vectors = filt.transpose(-1, -2) @ unit
        hj, vj = gather(h, idx), gather(vectors, idx)
        hi, vi = h[:, :, None].expand_as(hj), vectors[:, :, None]
        axis = unit.unsqueeze(-2)
        proj_i, proj_j = (vi*axis).sum(-1), (vj*axis).sum(-1)
        ell = s.length/n**(1/3)
        features = torch.cat((e, hi+hj, (hi-hj).abs(), hi, hj, (vi*vj).sum(-1),
                              proj_i, proj_j, ell.log()[:, None].expand_as(r)), -1)
        hidden = F.silu(self.second(F.silu(self.second_in(features, z_law)), z_law))
        tau, alpha_i, alpha_j, edge = self.read(hidden, z_law).split((1, 6, 6, 24), -1)
        node = (edge*w).sum(2)
        embedding = self.embedding(torch.cat((h, node), -1))
        # Each directed contribution acts with opposite signs at the two endpoints.
        tension = tau-F.softplus(self.log_core)*basis[..., -1:].square()
        vi_perp, vj_perp = vi-proj_i[..., None]*axis, vj-proj_j[..., None]*axis
        transverse = (alpha_i[..., None]*vi_perp+alpha_j[..., None]*vj_perp).sum(-2)
        pair_vec = (tension*unit+transverse)*w*(ell[:, None]/STEP_PS**2)
        incoming = torch.zeros_like(s.q).scatter_add(1, idx.flatten(1)[..., None].expand(-1, -1, 3),
                                                     pair_vec.flatten(1, 2))
        accel = pair_vec.sum(2)-incoming
        if env is None:
            potential = self.energy(embedding, z_law).squeeze(-1)
            virial = -(dr.flatten(1, 2).transpose(1, 2) @ pair_vec.flatten(1, 2))*ell
            return accel*s.force_scale, potential, virial*s.force_scale

        virial_trace = -(dr*pair_vec).sum((1, 2, 3))[:, None]*ell[:, 0]
        stress = virial_trace/(n*s.v_ref[:, 0].square().clamp_min(1e-12))
        pressure = torch.cat((node.mean(1), stress), -1)
        context = torch.cat((embedding, env[:, None].expand(-1, n, -1)), -1)
        sigma = F.softplus(self.sigma_v(context, z_law))
        dt = STEP_PS/self.cfg.substeps
        # Explicit midpoint for velocity-dependent rates on the SAME fixed graph.
        m = s.m if self.cfg.use_memory else torch.zeros_like(s.m)
        conservative = accel/s.v_ref
        diss, dm = self.rates(s.v, m, context, z_law)
        mid_v = s.v+.5*dt*(conservative+center(diss))
        diss, dm = self.rates(mid_v, m+.5*dt*dm, context, z_law)
        return Dynamics(conservative, center(diss), sigma, m+dt*dm, pressure)


class PhaseOperator(nn.Module):
    version = "v8.3-PhaseWM"

    def __init__(self, cfg=PhaseConfig()):
        super().__init__()
        self.cfg, self.noise_width = cfg, cfg.noise_width
        self.register_buffer("operator_step_ps", torch.tensor(STEP_PS, dtype=torch.float64))
        self.register_buffer("code_origin", torch.zeros(cfg.z_law_dim))
        self.register_buffer("s_dl", torch.tensor(5e-4))
        self.register_buffer("s_dl_fluct", torch.tensor(.02))
        self.register_buffer("s_dk", torch.tensor(.1))
        self.register_buffer("aleatoric_spread", torch.tensor(.015))
        self.register_buffer("macro_spread_target", torch.full((2,), .02))
        self.E_env = mlp(8, cfg.hidden, 8)
        if cfg.multi_law:
            self.E_law = LawEncoder(cfg)
        if cfg.use_memory:
            self.history = nn.Linear(2*cfg.history_frames, 4, bias=False)
            self.initial_scalars = mlp(3*cfg.history_frames+17, cfg.hidden, 16)
        self.field = InteractionField(cfg)
        self.box = mod(cfg, 16+24+1, 2)
        self.bath = mod(cfg, 16, 2)
        with torch.no_grad():
            for head in (self.bath, self.box):
                head.weight.mul_(.01)
                head.bias.zero_()

    @torch.no_grad()
    def calibrate_(self, train_prefix):
        from .objectives import calibrate_scales
        sx, sv, sl = calibrate_scales(train_prefix)
        kinetic = train_prefix.v.square().mean((2, 3))
        dk = kinetic.diff(dim=1)/kinetic[:, :1].clamp_min(1e-12)
        self.s_dk.copy_(dk.square().mean().sqrt().clamp_min(1e-4))
        self.s_dl.copy_(sl.clamp(1e-5, 5e-3))
        self.s_dl_fluct.copy_((sl*math.sqrt(train_prefix.q.size(2))).clamp(1e-4, .2))
        return sx, sv, sl

    def _prefix(self, q, v, box):
        if q.ndim == 3:
            return q[:, None], v[:, None], side(box, q)[:, None]
        t = self.cfg.history_frames
        if q.size(1) < t and q.size(1) != 1:
            raise ValueError("Incomplete history")
        if isinstance(box, torch.Tensor) and box.ndim >= 2 and box.shape[:2] == q.shape[:2]:
            box = box[:, :t]
        return q[:, :t], v[:, :t], side(box, q[:, :t])

    def initialize(self, q, v, box, types=None, force_scale=1., protocol=None):
        q, v, length = self._prefix(q, v, box)
        b, t, n, _ = q.shape
        x = (q/length).remainder(1)
        ref = v[:, 0].square().mean((1, 2), keepdim=True).clamp_min(1e-12).sqrt()
        t_ref = controls(protocol, q)[:, 4:5].clone()
        m = x.new_zeros(b, n, 28)
        if self.cfg.use_memory:
            # Use prefix velocities in thermal units and displacements in local spacings.
            u = v/ref[:, None]
            d = F.pad(image(x.diff(dim=1))*n**(1/3), (0, 0, 0, 0, 1, 0))
            past = torch.stack((u, d), -2).transpose(1, 2)
            past = F.pad(past, (0, 0, 0, 0, self.cfg.history_frames-t, 0))
            gram = (past @ past.transpose(-1, -2)).flatten(-2)[..., [0, 1, 3]]
            _, _, _, w, radial = self.field.graph(x[:, -1])
            summary = torch.cat((gram.flatten(2), (w*radial).sum(2)), -1)
            polar = bound(self.history(past.flatten(2, 3).transpose(-1, -2)).transpose(-1, -2))
            m = torch.cat((self.initial_scalars(summary).tanh(), polar.flatten(-2)), -1)
        tags = None if types is None else torch.as_tensor(types, device=q.device).expand(b, n)
        factor = torch.as_tensor(force_scale, device=q.device, dtype=q.dtype).reshape(-1, 1, 1).expand(b, 1, 1)
        return PhaseState(x[:, -1], v[:, -1]/ref, length[:, -1], ref, length[:, 0], t_ref, m,
                          (length[:, -1]/length[:, max(0, t-2)]).log(), factor, tags)

    def encode_law(self, q, v, box, protocol=None):
        if not self.cfg.multi_law:
            return q.new_zeros(len(q), self.cfg.z_law_dim)
        return self.E_law(*self._prefix(q, v, box), protocol)-self.code_origin

    @torch.no_grad()
    def absorb_code_(self, shift, codes=None):
        for layer in self.modules():
            if isinstance(layer, ModulatedLinear):
                layer.absorb_code_(shift)
        self.code_origin.add_(shift.flatten())
        if codes is not None:
            codes.sub_(shift)
        return self

    def predict_mechanics(self, state, z_law=None, *, full_virial=False):
        """Return force in external units, local energies and the extensive diagonal virial."""
        force, pe, virial = self.field(state, None, z_law)
        return force, pe, virial if full_virial else virial.diagonal(dim1=1, dim2=2)

    def _reservoirs(self, s, v, summary, p, z, global_noise, dt, noise_dt=None, *, calibrate_noise=False):
        """Two thermal half-flows, one midpoint pressure update and one full innovation."""
        def noise_scale(raw, factor=1.):
            scale = factor*F.softplus(raw)/math.log(2)
            return scale if calibrate_noise else scale.detach()

        span = dt if noise_dt is None else noise_dt
        n = v.size(1)
        rate, scale = self.bath(summary[:, :16], z).chunk(2, -1)
        k = center(v).square().mean((1, 2)).clamp_min(1e-12)[:, None]
        rate = F.softplus(rate)*(-p[:, 6:7]).exp()/(math.log(2)*STEP_PS)
        target_log_k = (p[:, 3:4]/s.t_ref).log()
        log_k = -torch.expm1(-dt*rate)*(target_log_k-k.log())
        if global_noise is not None:
            sigma = noise_scale(scale, (-2*torch.expm1(-2*span*rate)).sqrt())
            log_k = log_k+sigma*global_noise[:, :1]/math.sqrt(3*n)
        velocity = s.v.mean(1, True)+center(v)*(.5*log_k*(1-p[:, :1])).exp()[:, None]
        if global_noise is None:
            return velocity, s.length
        mu_box, scale = self.box(summary, z).chunk(2, -1)
        dl_drift = (span/STEP_PS)*self.s_dl*2.5*mu_box.tanh()
        delta = self.s_dl_fluct*noise_scale(scale)*math.sqrt(span/(STEP_PS*n))*global_noise[:, 1:2]
        return velocity, advance_box(s, (dl_drift+delta)[:, None], p)

    def step(self, state, protocol=None, noise=None, z_law=None, *, calibrate_noise=False):
        s = state
        b, n, _ = s.q.shape
        shape = (b, n+1, self.noise_width)
        if noise is None:
            noise = torch.randn(shape, device=s.q.device, dtype=s.q.dtype)
        if noise.shape != shape:
            raise ValueError(f"Expected noise shape {shape}")
        p = controls(protocol, s.q, s.t_ref)
        dt = STEP_PS/self.cfg.substeps
        env = self.E_env(relative_controls(p, s.t_ref))
        dl = s.dl/self.cfg.substeps
        for eps in noise.split(3, -1):
            mid = (s.q+.5*dt*s.v*s.v_ref/s.length).remainder(1)
            graph = self.field.graph(mid)
            # At fixed fractional positions the reduced graph is unchanged by both bath half-flows.
            _, _, _, w, basis = graph
            summary = torch.cat((env, (w*basis[..., :16:2]).sum(2).mean(1)), -1)
            v, _ = self._reservoirs(s, s.v, summary, p, z_law, None, dt/2)
            # Extrapolate the last log increment to evaluate pressure at mid-step.
            half = s._replace(q=mid, v=v, length=advance_box(s, .5*dl, p))
            conservative, dissipative, sigma, m, pressure = self.field(half, env, z_law, graph)
            v = v+dt*(conservative+dissipative)
            v, length = self._reservoirs(s, v, torch.cat((summary, pressure), -1), p, z_law, eps[:, -1],
                                         dt/2, dt, calibrate_noise=calibrate_noise)
            dl = (length/s.length).log()
            sigma_eff = sigma if calibrate_noise else sigma.detach()
            v = v+math.sqrt(dt)*center(sigma_eff*center(eps[:, :-1]))
            q = (mid+.5*dt*v*s.v_ref/length).remainder(1)
            s = s._replace(q=q, v=v, m=m, length=length)
        return s._replace(dl=(s.length/state.length).log())

    forward = step

    def rollout(self, s, steps, protocol=None, z_law=None, *, checkpointed=False, noise=None,
                calibrate_noise=False):
        for i in range(steps):
            args = (s, protocol, None if noise is None else noise[i], z_law)
            if checkpointed and torch.is_grad_enabled():
                s = checkpoint(self.step, *args, use_reentrant=False, calibrate_noise=calibrate_noise)
            else:
                s = self.step(*args, calibrate_noise=calibrate_noise)
            yield s
