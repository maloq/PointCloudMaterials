"""Causal spatial records, recurrent projected dynamics and conditional atomic paths."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import STEP_PS, PhaseConfig, controls, relative_controls, state_to_physical
from .graph import HAS_TRITON, gather, geometry, geometry_from_idx, image, radial_basis, radius_graph
from .model import PhaseOperator, bound, center, mlp, mod
from .objectives import physical_path, state_path
from .simulate import PhaseSimulator

MESO, MACRO = 16, 64


class Record(NamedTuple):
    """Fractional endpoint, unwrapped motion in spacing units and physical globals."""
    q: torch.Tensor
    D: torch.Tensor
    mu: torch.Tensor
    A: torch.Tensor
    length: torch.Tensor
    K: torch.Tensor
    dlogL: torch.Tensor

    def select(self, index):
        return Record(*(x[index] for x in self))


def stack_records(records):
    return Record(*(torch.stack(xs, 1) for xs in zip(*records, strict=True)))


def _kinetic(v):
    return (v-v.mean(-2, True)).square().mean((-2, -1), keepdim=True)


def _moments(h):
    left, right = h.tensor_split(2, dim=1)
    change = right.mean(1)-left.mean(1) if right.size(1) else torch.zeros_like(left[:, 0])
    return torch.cat((h.mean(1), change), -1)


class MZProjector(nn.Module):
    """Encode a completed block. Neither filter sees a subsequent block."""
    def __init__(self, cfg, level):
        super().__init__()
        self.cfg, self.level = cfg, level
        self.psi = mlp(17+(4 if level == 1 else 19), min(64, cfg.hidden), 8)

    def _field(self, q, features):
        b, t, n, _ = q.shape
        # Bound edge workspace during offline projection of long paths.
        pieces = []
        for frames in q.flatten(0, 1).split(max(1, 8192//n)):
            _, _, r, w = geometry(frames, self.cfg)
            pieces.append((w*radial_basis(r, self.cfg.cutoff)).sum(2))
        radial = torch.cat(pieces).view(b, t, n, 17)
        return _moments(self.psi(torch.cat((radial, features), -1)).tanh())

    def forward(self, path):
        if self.level == 1:
            if path.q.size(1) != MESO+1:
                raise ValueError("The first projection needs 17 consecutive physical frames")
            q, v, L = path
            dx = image(q.diff(dim=1))*q.size(2)**(1/3)
            u = (v-v.mean(2, True))/_kinetic(v).clamp_min(1e-12).sqrt()
            dist = dx.norm(dim=-1)
            inputs = torch.stack((dist, u[:, 1:].norm(dim=-1), (dx*u[:, 1:]).sum(-1),
                                  (u[:, 1:]*u[:, :-1]).sum(-1)), -1)
            mu = torch.stack((dist.sum(1), dist.square().sum(1)), -1)
            return Record(q[:, -1], dx.sum(1), mu, self._field(q[:, 1:], inputs),
                          L[:, -1], _kinetic(v[:, -1]), (L[:, -1]/L[:, 0]).log())
        if path.q.size(1) != MACRO//MESO:
            raise ValueError("The second projection needs four consecutive meso records")
        return self._aggregate(path)

    def _aggregate(self, w):
        x = torch.cat((w.A, w.mu, w.D.norm(dim=-1, keepdim=True)), -1)
        return Record(w.q[:, -1], w.D.sum(1), w.mu.sum(1), self._field(w.q, x),
                      w.length[:, -1], w.K[:, -1], w.dlogL.sum(1))

    def init_macro_from_prefix(self, w0):
        """One observed record at the initial boundary, no synthetic prehistory."""
        return self._aggregate(stack_records([w0]))


def _scalar(x, n):
    return x.expand(-1, n, -1)


class TemporalOperator(nn.Module):
    """Local Markov term, recurrent memory term and graph-correlated innovation."""
    def __init__(self, cfg, level):
        super().__init__()
        self.cfg, self.level = cfg, level
        self.width = 24 if level == 1 else 32
        h = max(16, min(cfg.hidden, 192))
        self.node = mod(cfg, 22+8, h)
        self.edge1, self.read1 = mod(cfg, 17+2*8, h), mod(cfg, h, 24+6)
        self.edge2, self.read2 = mod(cfg, 17+2*24+3*6, h), mod(cfg, h, 1+6+6+24)
        self.omega = mod(cfg, h+24, 24)
        self.gamma = mod(cfg, self.width+4, 24)
        self.filter = mod(cfg, 22+self.width+4, 2*self.width+4+20)
        self.register_buffer("scales", torch.ones(3))
        with torch.no_grad():
            self.read2.weight[:13].mul_(.05)
            self.read2.bias[:13].zero_()
            for head in (self.omega, self.gamma):
                head.weight.mul_(.05)
                head.bias.zero_()

    @torch.no_grad()
    def calibrate_(self, path):
        d = path.D[:, 1:].square().mean().sqrt()
        dl = path.dlogL[:, 1:].square().mean().sqrt()
        dk = path.K.clamp_min(1e-12).log().diff(dim=1).square().mean().sqrt()
        self.scales.copy_(torch.stack((d, dl, dk)).clamp_min(1e-5))

    def _features(self, w):
        n = w.q.size(1)
        return torch.cat((w.A, w.mu.log1p(), w.D.norm(dim=-1, keepdim=True),
                          _scalar(w.dlogL, n), _scalar(w.K.clamp_min(1e-12).log(), n),
                          _scalar((w.length/n**(1/3)).log(), n)), -1)

    def _memory(self, m):
        v = m[..., self.width:].unflatten(-1, (4, 3))
        return torch.cat((m[..., :self.width], v.norm(dim=-1)), -1), v

    def observe(self, w, m=None, z_law=None):
        """The same causal filter consumes observed or realized records."""
        if m is None:
            m = w.q.new_zeros(*w.q.shape[:2], self.width+12)
        context, vectors = self._memory(m)
        parts = self.filter(torch.cat((self._features(w), context), -1), z_law)
        h, gate, vg, mix = parts.split((self.width, self.width, 4, 20), -1)
        basis = torch.cat((bound(w.D).unsqueeze(-2), vectors), -2)
        target = bound(mix.unflatten(-1, (4, 5)) @ basis)
        return torch.cat((m[..., :self.width].lerp(h.tanh(), gate.sigmoid()),
                          vectors.lerp(target, vg.sigmoid()[..., None]).flatten(-2)), -1)

    def _interaction(self, q, idx, node, eta, z_law):
        """Two spatial passes. Only the edge networks use reduced precision."""
        dr, r, weight, radial = geometry_from_idx(q, idx, self.cfg.cutoff)
        unit = dr/r.clamp_min(1e-8)
        ni = node[..., :8]
        nj = gather(ni, idx)
        pair = torch.cat((radial, ni[:, :, None].expand_as(nj), nj), -1)
        amp = self.cfg.amp_bf16 and q.is_cuda and q.dtype == torch.float32
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
            first = F.silu(self.read1(F.silu(self.edge1(pair, z_law)), z_law)).to(q.dtype)
        scalar, filt = (weight*first).split((24, 6), -1)
        h1 = scalar.sum(2)
        vectors = filt.transpose(-1, -2) @ unit

        hj, vj = gather(h1, idx), gather(vectors, idx)
        vi, axis = vectors[:, :, None], unit.unsqueeze(-2)
        angular = torch.cat((radial, h1[:, :, None].expand_as(hj), hj, (vi*vj).sum(-1),
                             (vi*axis).sum(-1), (vj*axis).sum(-1)), -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
            readout = self.read2(F.silu(self.edge2(angular, z_law)), z_law).to(q.dtype)
        tau, alpha_i, alpha_j, edge_node = readout.split((1, 6, 6, 24), -1)
        moment = (alpha_i[..., None]*vi+alpha_j[..., None]*vj).sum(-2)
        pair_vec = weight*(moment+(tau-(moment*unit).sum(-1, True))*unit)
        # Every directed edge contributes equal and opposite displacements,
        # including when the neighbor list truncates one end of a pair.
        incoming = torch.zeros_like(q).scatter_add_(1, idx.flatten(1)[..., None].expand(-1, -1, 3),
                                                    pair_vec.flatten(1, 2))
        corr = (weight*gather(eta, idx)).sum(2)/weight.square().sum(2).clamp_min(1.).sqrt()
        return pair_vec.sum(2)-incoming, (edge_node*weight).sum(2), corr

    def forward(self, w, m, p, z_law=None, *, noise=None, guidance=None):
        q = w.q
        b, n, _ = q.shape
        if noise is None:
            noise = q.new_empty(b, n+1, 23).normal_()
        env = relative_controls(p, p[:, 4:5])
        node = F.silu(self.node(torch.cat((self._features(w), env[:, None].expand(-1, n, -1)), -1), z_law))
        idx = radius_graph(q, self.cfg.cutoff, self.cfg.max_neighbors)
        eta = noise[:, :-1, :3]
        if q.is_cuda and torch.is_grad_enabled():
            # Keep the discrete graph, recompute wide edge tensors during backward.
            pair, local, corr = checkpoint(self._interaction, q, idx, node, eta, z_law,
                                           use_reentrant=False, preserve_rng_state=False)
        else:
            pair, local, corr = self._interaction(q, idx, node, eta, z_law)
        omega = self.omega(torch.cat((node, local), -1), z_law)
        context, vectors = self._memory(m)
        gamma = self.gamma(context, z_law)
        mix, coupling, raw_sigma, delta, rates = (omega+gamma).split((4, 1, 1, 16, 2), -1)
        drift = pair+(mix.tanh()[..., None]*vectors).sum(-2)
        eta = eta+coupling.tanh()*corr
        sigma = F.softplus(raw_sigma)
        ds, dl, dk = self.scales.unbind()
        global_mu = rates.mean(1, True)
        if guidance is not None:
            shift, box, scale, da = guidance
            drift = drift+shift
            sigma = sigma*scale.exp()
            global_mu = global_mu+box
            delta = delta+da
        D = ds*center(drift+sigma*eta)
        aux = noise[:, :-1, 3:21]*sigma
        A = (w.A+delta+.1*aux[..., :16]).tanh()
        mu = (w.mu.log1p()+node[..., :2].tanh()+.1*aux[..., 16:]).clamp(0, 12).expm1()
        globals_ = global_mu+sigma.mean(1, True)*noise[:, -1:, :2]
        dlog = dl*globals_[..., :1]*p[:, None, 2:3]
        K = w.K*(dk*globals_[..., 1:]).clamp(-1., 1.).exp()
        return Record((q+D/n**(1/3)).remainder(1), D, mu, A, w.length*dlog.exp(), K, dlog)


class PlanBridge(nn.Module):
    """Zero residual transport conditioned on spatial plans and persistent memories."""
    def __init__(self, cfg, atomic):
        super().__init__()
        self.atomic = atomic
        h = min(cfg.hidden, 64)
        # Each plan contributes its local scalars, residual vector norm, two
        # box/kinetic coordinates and the invariant part of its memory.
        self.net = mlp(21+32+(21+24 if atomic else 0), h, 8 if atomic else 24)
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, q, plan2, m2, plan1=None, m1=None):
        n = q.size(1)
        def context(plan, m):
            r = image(plan.q-q)*n**(1/3)
            f = torch.cat((plan.A, plan.mu.log1p(), r.norm(dim=-1, keepdim=True),
                           _scalar(plan.dlogL, n), _scalar(plan.K.clamp_min(1e-12).log(), n),
                           m[..., :-12]), -1)
            return f, bound(r), m[..., -12:].unflatten(-1, (4, 3))

        x, r, v = context(plan2, m2)
        if self.atomic:
            y, s, u = context(plan1, m1)
            x = torch.cat((x, y), -1)
            basis = torch.cat((r[..., None, :], s[..., None, :], v+u), -2)
        else:
            basis = torch.cat((r[..., None, :], v), -2)
        out = self.net(x).tanh()
        nv = basis.size(-2)
        drift = center((out[..., :nv, None]*basis).sum(-2))
        if self.atomic:
            return drift/STEP_PS, out[..., 6:7].mean(1), out[..., 7:8]
        return drift, out[..., 5:7].mean(1, True), out[..., 7:8], out[..., 8:]


class HMZPhaseWM(nn.Module):
    version = "9.0-HMZ-PhaseWM"

    def __init__(self, cfg=PhaseConfig(), *, e0=None):
        super().__init__()
        self.cfg = cfg = e0.cfg if e0 is not None else cfg
        if cfg.history_frames != MESO+1:
            raise ValueError("HMZ requires 17 prefix frames at 0.1 ps")
        self.e0 = PhaseOperator(cfg) if e0 is None else e0
        self.pi1, self.pi2 = MZProjector(cfg, 1), MZProjector(cfg, 2)
        self.e1, self.e2 = TemporalOperator(cfg, 1), TemporalOperator(cfg, 2)
        self.b0, self.b1 = PlanBridge(cfg, True), PlanBridge(cfg, False)

    @property
    def code_origin(self):
        return self.e0.code_origin

    def init_macro_from_prefix(self, w0):
        return self.pi2.init_macro_from_prefix(w0)

    def guided_step(self, state, p, noise, z, plan1, m1, plan2, m2, *, checkpointed=False):
        guide = self.b0(state.q, plan2, m2, plan1, m1)
        return self.e0.step(state, p, noise, z, guidance=guide, calibrate_noise=True,
                            checkpointed=checkpointed)

    def atomic_block(self, s, p, z, plan1, m1, plan2, m2, *, steps=MESO, generator=None):
        """Keep the original atomic state across plan boundaries."""
        states = [s]
        for _ in range(steps):
            eps = s.q.new_empty(len(s.q), s.q.size(1)+1, self.e0.noise_width).normal_(generator=generator)
            s = self.guided_step(s, p, eps, z, plan1, m1, plan2, m2,
                                 checkpointed=torch.is_grad_enabled())
            states.append(s)
        return states

    def spacing_floor(self, origin):
        # [B,1,1] broadcasts over particles without mixing parent trajectories.
        nearest = _nearest(origin.q, self.cfg)[1].amin(1, True)
        return (.90*nearest).clamp_max(.77/origin.q.size(1)**(1/3))

    def polish(self, previous, proposal, l_ref, z, floor):
        """Relax with the learned field, then enforce a prefix-derived spacing bound."""
        q, L = proposal.q, proposal.length
        scale = q.size(1)**(1/3)
        idx = self.e0.field.skin_graph(q)
        # Recompute one large edge field at a time in a 15-step backward pass.
        def evaluate(fn, *args, **kwargs):
            if q.is_cuda and torch.is_grad_enabled():
                return checkpoint(fn, *args, **kwargs, use_reentrant=False, preserve_rng_state=False)
            return fn(*args, **kwargs)

        for _ in range(5):
            a = evaluate(self.e0.field.conservative_forces, q, L, l_ref, None, z, idx=idx)
            step_disp = .035*bound((.5*STEP_PS**2*a/L)*scale)/scale
            q = (q+center(step_disp)).remainder(1)
        D = evaluate(self._separate, previous.q, proposal.q, proposal.D, q, floor)
        return proposal._replace(q=(previous.q+D/scale).remainder(1), D=D)

    def _separate(self, previous, proposed, motion, q, floor):
        n = q.size(1)
        # Relax simultaneous contacts, reusing candidates within each sweep.
        # A small solver margin prevents roundoff from reactivating a constraint.
        for _ in range(3):
            # Request nearest ranks so an overflowing tile cannot discard close pairs.
            idx = radius_graph(q, self.cfg.cutoff, 32, min_neighbors=1)
            for _ in range(8):
                dr = image(gather(q, idx)-q[:, :, None])
                r = dr.norm(dim=-1, keepdim=True)
                # Exclude padded self edges before dividing. A zero displacement
                # multiplied by a large reciprocal would corrupt the backward pass.
                active = (r > 0) & (r < 1.01*floor[:, None])
                depth = (1.01*floor[:, None]-r).masked_fill(~active, 0)
                correction = dr*(depth/r.masked_fill(~active, 1))
                q = (q-.5*center(correction.sum(2))).remainder(1)
        # Limit only sites still in contact to half their previous clearance.
        atom_safe = _nearest(q, self.cfg)[1] >= floor
        corrected = motion+image(q-proposed)*n**(1/3)
        clearance = (_nearest(previous, self.cfg)[1]-floor).relu()*n**(1/3)
        scale = (.5*clearance/corrected.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1)
        limited = corrected*scale
        atom_safe = _resolve_contacts(q, previous+limited/n**(1/3), floor, atom_safe, self.cfg)
        return center(torch.where(atom_safe, corrected, limited))


def _nearest(q, cfg):
    idx = radius_graph(q, cfg.cutoff, 1, min_neighbors=1)
    dr = image(gather(q, idx).squeeze(2)-q)
    return dr, dr.norm(dim=-1, keepdim=True)


if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _contact_mask(Q, Backup, Floor, Safe, Out, N: tl.constexpr, WIDTH: tl.constexpr):
        # One program per parent. The usual all-safe path never enters the
        # loop and never reads the mask back to the host.
        b = tl.program_id(0)
        i = tl.arange(0, WIDTH)
        row = b*N+i
        keep = tl.load(Safe+row, i < N, other=0) != 0
        pending = (i < N) & ~keep
        radius = tl.load(Floor+b)
        j = tl.min(tl.where(pending, i, N), axis=0)
        while j < N:
            d2 = tl.full((WIDTH,), 0., tl.float32)
            for c in tl.static_range(3):
                dx = tl.load(Q+3*row+c, i < N, other=0.) - tl.load(Backup+3*(b*N+j)+c)
                dx -= tl.floor(dx+.5)
                d2 += dx*dx
            hit = keep & (d2 < radius*radius)
            pending = (pending & (i != j)) | hit
            keep = keep & ~hit
            j = tl.min(tl.where(pending, i, N), axis=0)
        tl.store(Out+row, keep, i < N)


@torch.no_grad()
def _resolve_contacts(q, backup, floor, safe, cfg):
    """A fallback can occupy another atom's destination. Only propagate actual conflicts."""
    b, n, _ = q.shape
    if HAS_TRITON and q.is_cuda and q.dtype == torch.float32 and n <= 8192:
        result = torch.empty_like(safe, memory_format=torch.contiguous_format)
        radius = floor.expand(b, 1, 1).contiguous()
        with torch.cuda.device(q.device):
            _contact_mask[(b,)](q.contiguous(), backup.contiguous(), radius,
                                safe.contiguous(), result, n, triton.next_power_of_2(n))
        return result
    # Fallback positions are mutually safe by the half-clearance bound.
    # Each iteration either finishes or removes at least one proposal.
    while not safe.all():
        mixed = torch.where(safe, q, backup)
        keep = safe & (_nearest(mixed, cfg)[1] >= floor)
        if torch.equal(keep, safe):
            break
        safe = keep
    return safe


class HierarchicalSimulator:
    """Steps count returned frames. Plans are replaced by observations after each block."""
    strides = dict(micro=1, meso=MESO, macro=MACRO, coupled=1)

    def __init__(self, model, mode="coupled", graphs=True):
        self.model = model.eval()
        if mode not in self.strides:
            raise ValueError(f"Unknown simulation mode {mode}")
        self.mode, self.step_ps = mode, self.strides[mode]*STEP_PS
        self.atomic = PhaseSimulator(model.e0, graphs)

    @torch.no_grad()
    def __call__(self, q, v, box, steps=None, draws=1, seed=0, protocol=None, *, z_law=None):
        if steps is None:
            steps = 960//self.strides[self.mode]
        if steps < 1 or draws < 1:
            raise ValueError("Expected positive steps and draws")
        if self.mode == "micro":
            return self.atomic(q, v, box, steps, draws, seed=seed, protocol=protocol, z_law=z_law)

        model = self.model
        p = controls(protocol, q)
        z = model.e0.encode_law(q, v, box, p) if z_law is None and model.cfg.multi_law else z_law
        if z is not None:
            z = torch.as_tensor(z, device=q.device, dtype=q.dtype).expand(len(q), model.cfg.z_law_dim)
            z = z.repeat_interleave(draws, 0)
        prefix = physical_path(q, v, box)
        w = model.pi1(prefix).select(torch.arange(len(q), device=q.device).repeat_interleave(draws))
        rng = torch.Generator(device=q.device).manual_seed(seed+int(self.mode == "coupled"))
        ref = prefix.length[:, 0].repeat_interleave(draws, 0)
        floor = model.spacing_floor(w)
        p = p.repeat_interleave(draws, 0)
        m1 = m2 = None
        frames = []

        def innovation():
            return q.new_empty(len(w.q), w.q.size(1)+1, 23).normal_(generator=rng)

        if self.mode in ("macro", "meso"):
            op, current = ((model.e2, model.init_macro_from_prefix(w)) if self.mode == "macro"
                           else (model.e1, w))
            memory = None
            for _ in range(steps):
                memory = op.observe(current, memory, z)
                proposed = op(current, memory, p, z, noise=innovation())
                current = model.polish(current, proposed, ref, z, floor)
                vel = center(torch.empty_like(current.q).normal_(generator=rng))
                vel = vel*(current.K/_kinetic(vel).clamp_min(1e-12)).sqrt()
                frames.append((current.q*current.length, vel, current.length[:, 0].expand(-1, 3)))
        else:
            s = model.e0.initialize(*(x.repeat_interleave(draws, 0) for x in (q, v, box)), protocol=p)
            # Coupled and micro modes use common atomic noise for the same seed.
            atomic_rng = torch.Generator(device=q.device).manual_seed(seed)
            c = model.init_macro_from_prefix(w)
            while len(frames) < steps:
                m2 = model.e2.observe(c, m2, z)
                plan2 = model.e2(c, m2, p, z, noise=innovation())
                plan2 = model.polish(c, plan2, ref, z, floor)
                realized = []
                for _ in range(MACRO//MESO):
                    m1 = model.e1.observe(w, m1, z)
                    plan1 = model.e1(w, m1, p, z, noise=innovation(),
                                     guidance=model.b1(w.q, plan2, m2))
                    plan1 = model.polish(w, plan1, ref, z, floor)
                    states = model.atomic_block(s, p, z, plan1, m1, plan2, m2,
                                                steps=min(MESO, steps-len(frames)), generator=atomic_rng)
                    s = states[-1]
                    frames.extend(map(state_to_physical, states[1:]))
                    if len(frames) == steps:
                        break
                    w = model.pi1(state_path(states))
                    realized.append(w)
                if len(frames) < steps:
                    c = model.pi2(stack_records(realized))
        result = tuple(torch.stack(items, 1) for items in zip(*frames))
        if not all(x.isfinite().all() for x in result):
            raise FloatingPointError("Nonfinite hierarchical trajectory")
        return result
