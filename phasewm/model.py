"""Two outer bath and memory evaluations around conservative velocity Verlet."""
import math
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import STEP_PS, PhaseConfig, PhaseState, controls, relative_controls, side
from .graph import gather, geometry, geometry_from_idx, image, radial_basis, radius_graph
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
    return ModulatedLinear(a, b, cfg.z_law_dim if cfg.multi_law else 0, cfg.rank, cfg.mod_gain)


def _mix(values, gate):
    if gate is None:
        return values
    experts = values.unflatten(-1, (gate.size(-1), -1))
    return (experts*gate.unsqueeze(-1)).sum(-2)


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


class SlowRates(NamedTuple):
    dissipative: torch.Tensor
    memory: torch.Tensor
    sigma_v: torch.Tensor
    pressure: torch.Tensor


class InteractionField(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.first_in, self.first = mod(cfg, 18, h), mod(cfg, h, 24+6)
        self.second_in, self.second = mod(cfg, 18+4*24+3*6+1, h), mod(cfg, h, h)
        e = cfg.experts
        self.read = mod(cfg, h, e*37)
        self.embedding = mlp(24+24, h, h)
        self.energy = mod(cfg, h, 1)
        self.log_core = nn.Parameter(torch.tensor(-6.))
        # Gram matrix of one velocity and four polar memory vectors.
        memory_width = 16+16+4+4*5 if cfg.use_memory else 0
        self.local_in = mlp(h+8+16+5*5, 2*h, h)
        self.local = mod(cfg, h, e*(5+memory_width))
        self.sigma_v = mod(cfg, h+8, e)
        if e > 1:
            self.pair_router = mlp(24+6, h, e)
            self.slow_router = mlp(h+8+16, h, e)
        with torch.no_grad():
            self.local.weight.view(e, -1, h)[:, :5].mul_(.02)
            self.local.bias.view(e, -1)[:, 0].fill_(-4.5)
            self.local.bias.view(e, -1)[:, 1:5].zero_()
            self.sigma_v.bias.fill_(-4.6)
            self.sigma_v.weight.mul_(.05)
            self.read.weight.view(e, 37, h)[:, :13].mul_(.05)
            self.read.bias.view(e, 37)[:, :13].zero_()

    def skin_graph(self, q):
        return radius_graph(q, self.cfg.cutoff+self.cfg.skin, self.cfg.max_neighbors)

    def _amp(self, q):
        enabled = self.cfg.amp_bf16 and q.is_cuda and q.dtype == torch.float32
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled, cache_enabled=False)

    def _slow_gate(self, context, m):
        if self.cfg.experts > 1:
            logits = self.slow_router(torch.cat((context, m[..., :16]), -1))
            return (logits/self.cfg.router_temp).softmax(-1)

    def rates(self, v, m, context, z_law=None, gate=None):
        """One-body rates before projecting the kick onto zero total momentum."""
        scalars, polar = m[..., :16], m[..., 16:].unflatten(-1, (4, 3))
        basis = torch.cat((bound(v).unsqueeze(-2), polar), -2)
        gram = basis @ basis.transpose(-1, -2)
        inputs = torch.cat((context, scalars, gram.flatten(-2)), -1)
        with self._amp(v):
            local = self.local(F.silu(self.local_in(inputs)), z_law).to(v.dtype)
        local = _mix(local, self._slow_gate(context, m) if gate is None else gate)
        feedback = (local[..., 1:5].tanh()[..., None]*polar).sum(-2)
        diss = bound(feedback-F.softplus(local[..., :1])*v)
        if not self.cfg.use_memory:
            return diss, 0.
        h, gate, vgate, mix = local[..., 5:].split((16, 16, 4, 20), -1)
        target = bound(mix.unflatten(-1, (4, 5)) @ basis)
        ds = gate.sigmoid()*(h.tanh()-scalars)
        dp = vgate.sigmoid()[..., None]*(target-polar)
        return diss, torch.cat((ds, dp.flatten(-2)), -1)/STEP_PS

    def conservative_forces(self, q, length, l_ref, types, z_law, *, idx=None, need_node=False,
                            full_virial=False, return_gate=False):
        """One shared pair field in physical acceleration units, independent of v and m."""
        if self.cfg.multi_law and z_law is None:
            raise ValueError("Supply the inferred prefix code")
        if idx is None:
            idx = self.skin_graph(q)
        scale = length/l_ref
        dr, r, w, basis = geometry_from_idx(q, idx, self.cfg.cutoff, scale)
        unit = dr/r.clamp_min(1e-9)
        same = torch.zeros_like(r) if types is None else (
            gather(types, idx) == types[:, :, None]).to(r)[..., None]
        e = torch.cat((basis, same), -1)
        with self._amp(q):
            first = self.first(F.silu(self.first_in(e, z_law)), z_law)
            first = F.silu(first).to(q.dtype)
        scalar, filt = (w*first).split((24, 6), -1)
        h = scalar.sum(2)
        vectors = filt.transpose(-1, -2) @ unit
        if self.cfg.experts > 1:
            logits = self.pair_router(torch.cat((h, vectors.norm(dim=-1)), -1))
            g = (logits/self.cfg.router_temp).softmax(-1)
        hj, vj = gather(h, idx), gather(vectors, idx)
        hi, vi = h[:, :, None].expand_as(hj), vectors[:, :, None]
        axis = unit.unsqueeze(-2)
        proj_i, proj_j = (vi*axis).sum(-1), (vj*axis).sum(-1)
        features = torch.cat((e, hi+hj, (hi-hj).abs(), hi, hj, (vi*vj).sum(-1),
                              proj_i, proj_j, (scale-1)[:, None].expand_as(r)), -1)
        with self._amp(q):
            hidden = F.silu(self.second(F.silu(self.second_in(features, z_law)), z_law))
            readout = self.read(hidden, z_law)
        if self.cfg.experts > 1:
            # The same gate weights both endpoints, irrespective of edge direction.
            readout = _mix(readout, .5*(g[:, :, None]+gather(g, idx)))
        tau, alpha_i, alpha_j = readout[..., :13].to(q.dtype).split((1, 6, 6), -1)
        # Project the combined moment once, then apply opposite endpoint impulses.
        moment = (alpha_i[..., None]*vi+alpha_j[..., None]*vj).sum(-2)
        tension = tau-F.softplus(self.log_core)*basis[..., -1:].square()
        ell = length/q.size(1)**(1/3)
        pair_vec = (moment+(tension-(moment*unit).sum(-1, True))*unit)*w*(ell[:, None]/STEP_PS**2)
        incoming = torch.zeros_like(q).scatter_add_(1, idx.flatten(1)[..., None].expand(-1, -1, 3),
                                                    pair_vec.flatten(1, 2))
        accel = pair_vec.sum(2)-incoming
        if not need_node:
            return accel
        node = (readout[..., 13:].to(q.dtype)*w).sum(2)
        with self._amp(q):
            embedding = self.embedding(torch.cat((h, node), -1)).to(q.dtype)
        if full_virial:
            virial = -(dr.flatten(1, 2).transpose(1, 2) @ pair_vec.flatten(1, 2))*ell
            return accel, self.energy(embedding, z_law).squeeze(-1), virial
        trace = -(dr*pair_vec).sum((1, 2, 3))[:, None]*ell[:, 0]
        result = (accel, node, embedding, trace)
        return (*result, g.mean((0, 1))) if return_gate and self.cfg.experts > 1 else result

    def slow_rates(self, s, env, node, embedding, virial_trace, z_law, *, return_gate=False):
        n = s.q.size(1)
        stress = virial_trace/(n*s.v_ref[:, 0].square().clamp_min(1e-12))
        pressure = torch.cat((node.mean(1), stress), -1)
        context = torch.cat((embedding, env[:, None].expand(-1, n, -1)), -1)
        m = s.m if self.cfg.use_memory else torch.zeros_like(s.m)
        gate = self._slow_gate(context, m)
        sigma = F.softplus(_mix(self.sigma_v(context, z_law), gate))
        diss, dm = self.rates(s.v, m, context, z_law, gate)
        result = SlowRates(center(diss), m+STEP_PS*dm, sigma, pressure)
        return (result, gate.mean((0, 1))) if return_gate and gate is not None else result

    def forward(self, s, env=None, z_law=None, idx=None, *, return_gates=False):
        return_gates = return_gates and self.cfg.experts > 1
        output = self.conservative_forces(s.q, s.length, s.l_ref, s.types, z_law, idx=idx,
                                          need_node=True, full_virial=env is None, return_gate=return_gates)
        if env is None:
            accel, potential, virial = output
            return accel*s.force_scale, potential, virial*s.force_scale
        accel, node, embedding, trace = output[:4]
        rates = self.slow_rates(s, env, node, embedding, trace, z_law, return_gate=return_gates)
        if return_gates:
            rates, slow = rates
        result = Dynamics(accel/s.v_ref, rates.dissipative, rates.sigma_v, rates.memory, rates.pressure)
        return (result, output[4], slow) if return_gates else result


class _SpreadModule(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *inputs):
        return self.model._noise_spread(PhaseState(*inputs[:-2]), *inputs[-2:])


class _SpreadGraph:
    """Capture a fixed-shape calibration forward and its vector-Jacobian product."""
    def __init__(self, model, inputs, key):
        self.key = key
        self.generation = 0
        self.inputs = tuple(None if t is None else t.detach().clone(
            memory_format=torch.contiguous_format).requires_grad_(t.requires_grad) for t in inputs)
        # Share parameter storage, but isolate the capture stream's autograd
        # leaves from the still-live trajectory losses on the default stream.
        module = _SpreadModule(model)
        params = {name: w.detach().requires_grad_(w.requires_grad) for name, w in module.named_parameters()}
        variables = tuple(t for t in (*self.inputs, *params.values()) if t is not None and t.requires_grad)

        def evaluate():
            return torch.func.functional_call(module, params, self.inputs)

        def differentiate(out, seeds):
            return torch.autograd.grad(out, variables, seeds, allow_unused=True)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                out = evaluate()
                self.seeds = tuple(torch.ones_like(x) for x in out)
                if torch.is_grad_enabled():
                    differentiate(out, self.seeds)
        torch.cuda.current_stream().wait_stream(stream)
        self.forward = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.forward, stream=stream):
            self.outputs = evaluate()
        if torch.is_grad_enabled():
            self.backward = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.backward, stream=stream):
                self.grads = differentiate(self.outputs, self.seeds)
        self.outputs = tuple(x.detach() for x in self.outputs)

    def replay(self, args):
        for dst, src in zip(self.inputs, args):
            if dst is not None:
                dst.copy_(src)
        self.forward.replay()
        self.generation += 1


class _SpreadReplay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, graph, *args):
        graph.replay(args)
        ctx.graph, ctx.generation = graph, graph.generation
        ctx.save_for_backward(*args)
        return tuple(x.detach().clone() for x in graph.outputs)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grads):
        graph, args = ctx.graph, ctx.saved_tensors
        # An archive and a live loss can share a shape before either backpropagates.
        if ctx.generation != graph.generation:
            graph.replay(args)
        for dst, src in zip(graph.seeds, grads):
            dst.copy_(src)
        graph.backward.replay()
        values = iter(None if g is None else g.clone() for g in graph.grads)
        return (None, *(next(values) if need else None for need in ctx.needs_input_grad[1:]))


class PhaseOperator(nn.Module):
    version = "v8.3-PhaseWM"

    def __init__(self, cfg=PhaseConfig()):
        super().__init__()
        self.cfg, self.noise_width = cfg, cfg.noise_width
        self._spread_graph = None
        self._compiled = False
        self._force_eager = False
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
        e = cfg.experts
        self.box = mod(cfg, 43 if e > 1 else 41, e*2)
        self.bath = mod(cfg, 16, e*2)
        if e > 1:
            self.macro_router = mlp(self.box.in_features, cfg.hidden, e)
        self._moe_gates = ()
        with torch.no_grad():
            for head in (self.bath, self.box):
                head.weight.mul_(.01)
                head.bias.zero_()

    def _load_from_state_dict(self, state_dict, prefix, *args):
        weight = state_dict.get(prefix+"box.weight")
        if self.cfg.experts == 1 and weight is not None and weight.shape == (2, 43):
            for key in (prefix+"box.weight", prefix+"box.b"):
                if key in state_dict:
                    state_dict[key] = state_dict[key][..., :41]
        super()._load_from_state_dict(state_dict, prefix, *args)

    def compile_(self):
        """Compile hot pair-force kernels on CUDA fp32 while keeping graph search eager."""
        if self._compiled or not next(self.parameters()).is_cuda:
            return self
        dynamo = getattr(torch, "_dynamo", None)
        if dynamo is not None:
            dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 64)
            dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
        raw_cf = self.field.conservative_forces
        fast_inner = torch.compile(
            lambda q, length, l_ref, types, z_law, idx: raw_cf(
                q, length, l_ref, types, z_law, idx=idx, need_node=False, full_virial=False),
            dynamic=False)
        fast_outer = torch.compile(
            lambda q, length, l_ref, types, z_law, idx: raw_cf(
                q, length, l_ref, types, z_law, idx=idx, need_node=True, full_virial=False,
                return_gate=self.cfg.experts > 1),
            dynamic=False)

        def compiled_cf(q, length, l_ref, types, z_law, *, idx=None, need_node=False, full_virial=False,
                        return_gate=False):
            if self._force_eager or full_virial or not (q.is_cuda and q.dtype == torch.float32):
                return raw_cf(q, length, l_ref, types, z_law, idx=idx,
                              need_node=need_node, full_virial=full_virial, return_gate=return_gate)
            if idx is None:
                idx = self.field.skin_graph(q)
            fn = fast_outer if need_node else fast_inner
            output = fn(q, length, l_ref, types, z_law, idx)
            return output[:4] if need_node and not return_gate else output

        self.field.conservative_forces = compiled_cf
        self._compiled = True
        return self

    @torch.no_grad()
    def update_spread_(self, observed):
        self.aleatoric_spread.lerp_(observed[0], .2)
        self.macro_spread_target.lerp_(observed[1:], .2)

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

    def initialize(self, q, v, box, types=None, force_scale=1., protocol=None, *, l_ref=None):
        q, v, length = self._prefix(q, v, box)
        b, t, n, _ = q.shape
        l_ref_side = length[:, 0] if l_ref is None else side(l_ref, q[:, 0])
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
            _, _, r, w = geometry(x[:, -1], self.cfg)
            radial = radial_basis(r*(length[:, -1]/l_ref_side)[:, None], self.cfg.cutoff)
            summary = torch.cat((gram.flatten(2), (w*radial).sum(2)), -1)
            polar = bound(self.history(past.flatten(2, 3).transpose(-1, -2)).transpose(-1, -2))
            m = torch.cat((self.initial_scalars(summary).tanh(), polar.flatten(-2)), -1)
        tags = None if types is None else torch.as_tensor(types, device=q.device).expand(b, n)
        factor = torch.as_tensor(force_scale, device=q.device, dtype=q.dtype).reshape(-1, 1, 1).expand(b, 1, 1)
        return PhaseState(x[:, -1], v[:, -1]/ref, length[:, -1], ref, l_ref_side, t_ref, m,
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

    def _summary(self, env, pressure, s=None, v=None):
        # MoE exposes two more bounded learned node coordinates to the global router.
        width = 10 if self.cfg.experts > 1 else 8
        return torch.cat((env, pressure[:, :width].tanh(), pressure), -1)

    def _macro_gate(self, summary):
        if self.cfg.experts > 1:
            return (self.macro_router(summary)/self.cfg.router_temp).softmax(-1)

    def moe_balance_loss(self):
        """Average squared expert load at both outer endpoints of the latest rollout."""
        if not self._moe_gates:
            return self.s_dl.new_tensor(float(self.cfg.experts > 1))
        return self.cfg.experts*torch.stack(self._moe_gates).square().sum(-1).mean()

    def _track_moe(self, q):
        return (self.cfg.experts > 1 and torch.is_grad_enabled()
                and not (q.is_cuda and torch.cuda.is_current_stream_capturing()))

    def _bath_params(self, s, summary, p, z, dt, gate=None):
        if gate is None and self.cfg.experts > 1:
            gate = self._macro_gate(summary)
        rate, scale = _mix(self.bath(summary[:, :16], z), gate).chunk(2, -1)
        rate = F.softplus(rate)*(-p[:, 6:7]).exp()/(math.log(2)*STEP_PS)
        std = (-2*torch.expm1(-2*dt*rate)/(3*s.q.size(1))).sqrt()
        return -torch.expm1(-dt*rate), std*F.softplus(scale)/math.log(2)

    def _box_params(self, summary, z, n, span, gate=None):
        if gate is None and self.cfg.experts > 1:
            gate = self._macro_gate(summary)
        mu, scale = _mix(self.box(summary, z), gate).chunk(2, -1)
        drift = (span/STEP_PS)*self.s_dl*2.5*mu.tanh()
        std = self.s_dl_fluct*(math.sqrt(span/(STEP_PS*n))/math.log(2))*F.softplus(scale)
        return drift, std

    def _reservoirs(self, s, v, summary, p, z, global_noise, dt, box_dt=None, *, calibrate_noise=False,
                    gate=None):
        """One thermal half-flow. Only the closing flow carries a box innovation."""
        relax, std = self._bath_params(s, summary, p, z, dt, gate)
        fluct = center(v)
        k = fluct.square().mean((1, 2)).clamp_min(1e-12)[:, None]
        log_k = relax*((p[:, 3:4]/s.t_ref).log()-k.log())
        log_k = log_k+(std if calibrate_noise else std.detach())*global_noise[:, :1]
        velocity = s.v.mean(1, True)+fluct*(.5*log_k*(1-p[:, :1])).exp()[:, None]
        if global_noise.size(1) == 1:
            return velocity, s.length
        drift, std = self._box_params(summary, z, v.size(1), dt if box_dt is None else box_dt, gate)
        dl = drift+(std if calibrate_noise else std.detach())*global_noise[:, 1:2]
        return velocity, advance_box(s, dl[:, None], p)

    def predict_noise_spread(self, state, protocol=None, z_law=None):
        """Paired RMS (dx, dv) and mean absolute (dK, dlogL), before loss scaling.

        Exact innovation moments with coefficients frozen at the origin. Local
        kicks propagate ballistically, and the two log-temperature half-flows
        compose analytically. Excludes force feedback and box safety clipping.
        """
        q = state.q
        p = controls(protocol, q, state.t_ref)
        # Bound the persistent capture pool. Large training batches already
        # saturate the device and benefit less from eliminating launch overhead.
        if (not self._force_eager and q.is_cuda and q.dtype == torch.float32 and q.numel() <= 3*2048
                and not torch.cuda.is_current_stream_capturing() and not torch.is_autocast_enabled()
                and self.field.sigma_v.bias.requires_grad and self.box.bias.requires_grad):
            inputs = (*state, p, z_law)
            params = tuple(self.parameters())
            key = (q.device, torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
                   tuple(None if t is None else (t.shape, t.dtype, t.requires_grad) for t in inputs),
                   tuple((w.data_ptr(), w.requires_grad) for w in params))
            with torch.cuda.device(q.device):
                if self._spread_graph is None or self._spread_graph.key != key:
                    self._spread_graph = _SpreadGraph(self, inputs, key)
                graph = self._spread_graph
                return _SpreadReplay.apply(graph, *inputs, *params)
        return self._noise_spread(state, p, z_law)

    def _noise_spread(self, s, p, z_law):
        t, n = STEP_PS, s.q.size(1)
        env = self.E_env(relative_controls(p, s.t_ref))
        fields = self.field(s, env, z_law)
        summary = self._summary(env, fields.pressure, s, s.v)
        # tr((P diag(sigma) P)^2)/N for P = I - 11^T/N, per component.
        sigma = fields.sigma_v
        var = (1-2/n)*sigma.square().mean(1)+sigma.mean(1).square()/n
        local = torch.cat((t**3*var, 2*t*var), -1)

        gate = self._macro_gate(summary)
        relax, beta = self._bath_params(s, summary, p, z_law, t/2, gate)
        a = 1-relax
        decay = torch.cat((a, a.square()), -1)
        std = torch.cat((beta, beta*(1+a.square()).sqrt()), -1)
        k0 = center(s.v.detach()).square().mean((1, 2))[:, None]
        target = p[:, 3:4]/s.t_ref
        median = (decay*k0.clamp_min(1e-12).log()+(1-decay)*target.log()).exp()
        median = median*(k0 > 0)*(1-p[:, :1])
        # Paired variance of sqrt(K) and mean absolute difference of two
        # independent lognormals. Only the first bath moves the positions.
        thermal = 2*median*(std.square()/4).exp()*torch.expm1(std.square()/4)
        thermal = torch.cat((t*t*thermal[:, :1], thermal[:, 1:]), -1)
        micro = (local+thermal).clamp_min(torch.finfo(s.q.dtype).tiny).sqrt()*s.v_ref[:, 0]
        dk = 2*median[:, 1:]*(std[:, 1:].square()/2).exp()*torch.erf(std[:, 1:]/2)
        _, box_std = self._box_params(summary, z_law, n, t, gate)
        return micro, torch.cat((dk, (2/math.sqrt(math.pi))*box_std*p[:, 2:3]), -1)

    def step(self, state, protocol=None, noise=None, z_law=None, *, substeps=None, full_step: bool = False,
             calibrate_noise=False, checkpointed=False):
        """Explicit substeps use the base tick for probes or span 0.1 ps with full_step."""
        s = state
        k = self.cfg.substeps if substeps is None else substeps
        if not isinstance(k, int) or not 1 <= k <= self.cfg.substeps:
            raise ValueError("Expected a positive substep count within one operator step")
        if substeps is None or full_step:
            dt, tau = STEP_PS/k, STEP_PS
        else:
            dt = STEP_PS/self.cfg.substeps
            tau = k*dt
        b, n, _ = s.q.shape
        shape = (b, n+1, self.noise_width)
        if noise is None:
            noise = s.q.new_empty(shape).normal_()
        if noise.shape != shape:
            raise ValueError(f"Expected noise shape {shape}")
        noise = noise.to(s.q)
        p = controls(protocol, s.q, s.t_ref)
        env = self.E_env(relative_controls(p, s.t_ref))
        local1, local2 = noise[:, :-1].chunk(2, -1)
        global_eps = noise[:, -1]

        def evaluate(fn, *args, **kwargs):
            # Recompute one field at a time in backward. A whole-step checkpoint
            # would rematerialize eleven edge MLPs for the doubled batch at once.
            if checkpointed and torch.is_grad_enabled():
                return checkpoint(fn, *args, **kwargs, use_reentrant=False, preserve_rng_state=False)
            return fn(*args, **kwargs)

        def kick(drift, eps):
            sigma = drift.sigma_v if calibrate_noise else drift.sigma_v.detach()
            return (.5*tau)*drift.dissipative+math.sqrt(.5*tau)*center(sigma*center(eps))

        q = s.q
        idx = self.field.skin_graph(q)
        track = self._track_moe(q)
        if self._moe_gates and not track and not (q.is_cuda and torch.cuda.is_current_stream_capturing()):
            self._moe_gates = ()
        start = evaluate(self.field, s, env, z_law, idx, return_gates=track)
        if track:
            start, pair0, slow0 = start
        summary = self._summary(env, start.pressure, s, s.v)
        macro0 = self._macro_gate(summary)
        v, _ = self._reservoirs(s, s.v, summary, p, z_law, global_eps[:, :1], tau/2,
                                calibrate_noise=calibrate_noise, gate=macro0)
        v = v+kick(start, local1)
        accel = start.conservative
        for j in range(1, k+1):
            v = v+(.5*dt)*accel
            q = (q+dt*v*s.v_ref/s.length).remainder(1)
            if j < k and j % self.cfg.skin_rebuild == 0:
                idx = self.field.skin_graph(q)
            accel = evaluate(self.field.conservative_forces, q, s.length, s.l_ref, s.types, z_law,
                             idx=idx, need_node=j == k, return_gate=track and j == k)
            if j == k:
                if track:
                    pair1 = accel[4]
                accel, node, emb, trace = accel[:4]
            accel = accel/s.v_ref
            v = v+(.5*dt)*accel

        end = self.field.slow_rates(s._replace(q=q, v=v), env, node, emb, trace, z_law, return_gate=track)
        if track:
            end, slow1 = end
        m = end.memory
        if self.cfg.use_memory and not full_step and k < self.cfg.substeps:
            m = s.m.lerp(m, k/self.cfg.substeps)
        summary = self._summary(env, end.pressure, s, v)
        macro1 = self._macro_gate(summary)
        v, length = self._reservoirs(s, v+kick(end, local2), summary, p, z_law, global_eps[:, 1:3],
                                     tau/2, tau, calibrate_noise=calibrate_noise, gate=macro1)
        if track:
            # Keep all bookkeeping outside compiled kernels and checkpoint recomputation.
            self._moe_gates = (pair0, slow0, macro0.mean(0), pair1, slow1, macro1.mean(0))
        return s._replace(q=q, v=v, m=m, length=length, dl=(length/s.length).log())

    forward = step

    def rollout(self, s, steps, protocol=None, z_law=None, *, checkpointed=False, noise=None,
                calibrate_noise=False, substeps=None):
        """Each forecast frame spans 0.1 ps at the requested integration resolution."""
        gates = [] if self._track_moe(s.q) else None
        for i in range(steps):
            s = self.step(s, protocol, None if noise is None else noise[i], z_law,
                          substeps=substeps, full_step=substeps is not None,
                          checkpointed=checkpointed, calibrate_noise=calibrate_noise)
            if gates is not None:
                gates.extend(self._moe_gates)
            yield s
        if gates is not None:
            self._moe_gates = tuple(gates)
