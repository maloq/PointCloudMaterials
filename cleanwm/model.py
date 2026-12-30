"""Two graph evaluations per internal step, with polar vector channels only."""
import math
import sys
from functools import lru_cache
from importlib.machinery import PathFinder
from importlib.util import find_spec, module_from_spec
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from atomwm.equivariant import gram, mix, pack, split
from atomwm.neighbors import gather
from atomwm.triton_messages import FusedGeometry

from .config import CleanConfig, STEP_PS
from .mdl import bounded_code
from .modulation import ModulatedLinear
from .state import image, init_state_from_frames, protocol_features, side


def _neighbor_module():
    """Load only the graph builders. The parent initializer eagerly loads a legacy model."""
    if "lagwm.neighbors" in sys.modules:
        return sys.modules["lagwm.neighbors"]
    package = find_spec("lagwm")
    if package is None:
        raise ImportError("Missing lagwm")
    spec = PathFinder.find_spec("lagwm.neighbors", package.submodule_search_locations)
    if spec is None or spec.loader is None:
        raise ImportError("Missing lagwm.neighbors")
    neighbors = module_from_spec(spec)
    spec.loader.exec_module(neighbors)
    return neighbors


_graphs = _neighbor_module()


@lru_cache(maxsize=16)
def _kernel_units(n):
    # Measure the legacy API on a known fractional separation once per atom
    # count. Only the displacement is reused. All radii and weights use L/N^(1/3).
    probe = torch.zeros(1, n, 3, device="cpu", dtype=torch.float64)
    probe[0, 1, 0] = .25
    idx = torch.ones(1, n, 1, device="cpu", dtype=torch.int32)
    dr, _, _ = FusedGeometry.apply(probe, idx)
    return .25*n**(1/3)/float(dr[0, 0, 0, 0])


def _fused_dr(q, idx):
    if q.size(1) == 1:
        return image(gather(q, idx)-q[:, :, None])
    dr, _, _ = FusedGeometry.apply(q, idx)
    return dr*_kernel_units(q.size(1))


def geometry(q, cfg):
    n = q.size(1)
    scale = n**(1/3)
    capacity = min(cfg.max_neighbors, n)
    while True:
        if (cfg.fast_kernels and q.is_cuda and q.dtype == torch.float32 and n > 1
                and capacity in (32, 64)):
            idx, over = _graphs.radius_graph(q, capacity=capacity, radius=cfg.cutoff/_kernel_units(n))
        else:
            idx, over = _graphs.cell_list_radius_graph(q, (cfg.cutoff+1e-5)/scale, capacity)
        if not over:
            break
        capacity = min(n, capacity*2)
    if q.is_cuda and cfg.fast_kernels:
        dr = _fused_dr(q, idx)
    else:
        dr = image(gather(q, idx)-q[:, :, None])*scale
    r = (dr.square().sum(-1, keepdim=True)+1e-12).sqrt()
    a = (1-r/cfg.cutoff).clamp(0, 1)
    valid = idx != torch.arange(n, device=q.device)[None, :, None]
    return idx, dr, r, valid[..., None]*a.square()*(3-2*a)


def invariants(dr, r, dv):
    return torch.cat((r, r.square(), (dr*dv).sum(-1, True), dv.square().sum(-1, True)), -1)


def edge_features(dr, r, dv, cutoff):
    centers = torch.linspace(.25, cutoff, 16, device=r.device, dtype=r.dtype)
    bands = torch.exp(-.5*((r-centers)/((cutoff-.25)/15)).square())
    inverse = (r.clamp_min(.22).reciprocal()-1/cutoff).clamp_min(0.)
    radial = ((dr/r.clamp_min(1e-4))*dv).sum(-1, keepdim=True)
    return torch.cat((bands, inverse, inverse.square(), radial,
                      dv.square().sum(-1, keepdim=True), r/cutoff), -1)


def center(x):
    return x-x.mean(1, keepdim=True)


def mlp(a, h, b):
    return nn.Sequential(nn.Linear(a, h), nn.SiLU(), nn.Linear(h, b))


def mod(cfg, a, b):
    return ModulatedLinear(a, b, cfg.z_law_dim, cfg.rank)


def state_context(s):
    rms = s.v.square().mean((1, 2)).clamp_min(1e-12).sqrt()
    return torch.stack((s.v_ref.flatten().log(), (s.length.flatten()/s.q.size(1)**(1/3)).log(),
                        rms.log(), (s.length/s.l_ref).flatten().log(), s.dl_ema.flatten()), -1)


class GenericInteraction(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.send = mlp(40+100, 32, 8)
        self.transport = nn.Linear(10, 2, bias=False)
        self.radial = mod(cfg, 22, 16)
        self.filters = mod(cfg, 16, 12)
        self.combine = nn.Linear(12*5, 8, bias=False)
        width = 40+12*8+16+18*18+8+cfg.z_env_dim
        self.fuse = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, cfg.hidden), nn.SiLU())
        self.read = mod(cfg, cfg.hidden, 40+8*18)

    def forward(self, s, env, z, noise=None):
        h, vectors = split(s.m)
        basis = torch.cat((vectors, s.v.unsqueeze(-2), s.d.unsqueeze(-2)), -2)
        sent = self.send(torch.cat((h, gram(basis)), -1))
        transport = mix(self.transport, basis)
        idx, dr, r, w = geometry(s.q, self.cfg)
        fields = gather(torch.cat((s.v, sent, transport.flatten(-2)), -1), idx)
        dv = fields[..., :3]-s.v[:, :, None]
        same = torch.zeros_like(r)
        if s.types is not None:
            same = (gather(s.types[..., None], idx) == s.types[:, :, None, None]).to(r)
        features = edge_features(dr, r, dv, self.cfg.cutoff)
        rho = (w*features[..., :16]).sum(-2)
        edge = torch.cat((features, same), -1)
        filt = self.filters(F.silu(self.radial(edge, z)), z)*w
        pooled = filt.transpose(-1, -2) @ torch.cat((fields[..., 3:], dr, dv, dr/r.clamp_min(1e-4)), -1)
        vec = mix(self.combine, pooled[..., 8:].unflatten(-1, (5, 3)).flatten(-3, -2))
        basis = torch.cat((basis, vec), -2)
        token = torch.cat((sent.mean(1), env), -1)[:, None].expand(-1, s.q.size(1), -1)
        inp = torch.cat((h, rho, pooled[..., :8].flatten(-2), gram(basis), token), -1)
        scalar, coeff = self.read(self.fuse(inp), z).split((40, 8*18), -1)
        vec = coeff.unflatten(-1, (8, 18)) @ basis
        vec = vec*torch.rsqrt(1+vec.square().mean(-1, keepdim=True))
        smoothed = None
        if noise is not None:
            smoothed = (noise+(w*gather(noise, idx)).sum(-2))/(1+w.sum(-2))
            smoothed = center(smoothed)
        return pack(scalar, vec), smoothed


class LawEncoder(nn.Module):
    """Pool each observed graph, then read the ordered prefix with a recurrent filter."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.edge = mlp(21, 16, 8)
        self.temporal = nn.GRU(9+5+4+8, cfg.hidden, batch_first=True)
        self.project = nn.Linear(cfg.hidden, cfg.z_law_dim)

    def forward(self, q, v, L, protocol):
        s = init_state_from_frames(q, v, L)
        frac = q/L
        d = image(frac[:, 1:]-frac[:, :-1])*L[:, 1:]/STEP_PS
        d = torch.cat((torch.zeros_like(v[:, :1]), d), 1)
        seq = gram(torch.stack((v, d), -2)/s.v_ref[:, None, :, None]).mean(2)
        # Bound edge temporaries for an entire batch of long, large-system prefixes.
        chunk = max(1, 65536//q.size(2))
        u = (v/s.v_ref[:, None]).flatten(0, 1)
        pooled = []
        for pos, vel in zip(frac.flatten(0, 1).split(chunk), u.split(chunk)):
            idx, dr, r, w = geometry(pos.remainder(1), self.cfg)
            dv = gather(vel, idx)-vel[:, :, None]
            pooled.append((w*self.edge(edge_features(dr, r, dv, self.cfg.cutoff))).sum(2).mean(1))
        graph = torch.cat(pooled)
        context = torch.cat((protocol_features(protocol, q), state_context(s)), -1)
        x = torch.cat((seq, graph.view(len(q), q.size(1), 8),
                       context[:, None].expand(-1, q.size(1), -1)), -1)
        _, hidden = self.temporal(x)
        return bounded_code(self.project(hidden[-1]), self.cfg.z_max, self.cfg.code_step)


class CleanPhaseOperator(nn.Module):
    version = "v8.2.1-Clean"

    def __init__(self, cfg=CleanConfig()):
        super().__init__()
        self.cfg = cfg
        self.noise_width = cfg.noise_width
        self.sub_width = cfg.noise_width//cfg.substeps
        self.register_buffer("s_dl", torch.tensor(5e-4))
        self.register_buffer("v_persist", torch.tensor(1.))
        self.register_buffer("v_innov", torch.tensor(0.))
        self.register_buffer("operator_step_ps", torch.tensor(STEP_PS, dtype=torch.float64))
        self.register_buffer("code_origin", torch.zeros(cfg.z_law_dim))
        self.E_env = mlp(9+5, cfg.hidden, cfg.z_env_dim)
        self.E_law = LawEncoder(cfg)
        if cfg.use_memory:
            self.history = nn.Linear(2*cfg.history_frames, 8, bias=False)
            self.encode = mlp(64, cfg.hidden, 40)
            self.gate = mlp(80, cfg.hidden, 48)
        self.current = GenericInteraction(cfg)
        self.proposed = GenericInteraction(cfg)
        self.motion = mod(cfg, 80+cfg.z_env_dim+self.sub_width-3, 2*18)
        self.box = mlp(80+cfg.z_env_dim, cfg.hidden, 2)
        self.bath = mlp(80+cfg.z_env_dim+self.sub_width, cfg.hidden, 1)
        self.mechanical = mod(cfg, 40, 8+1+3)
        with torch.no_grad():
            for head in (self.motion, self.box[-1], self.bath[-1]):
                head.weight.mul_(.05)
                head.bias.zero_()
            self.motion.bias.view(2, 18)[:, -1].copy_(torch.tensor([0., .02]))
            self.bath[-1].bias.zero_()

    @torch.no_grad()
    def calibrate_(self, train_path):
        from .objectives import calibrate_scales
        sx, sv, sl = calibrate_scales(train_path)
        self.s_dl.copy_(sl.clamp(1e-4, 5e-3))
        self.v_persist.fill_(1.)
        self.v_innov.fill_(0.)
        return sx, sv, sl

    def _prefix(self, q, v, box):
        t = self.cfg.history_frames
        if q.ndim == 3:
            return q[:, None], v[:, None], side(box, q, validate=True)[:, None]
        if q.size(1) < t and q.size(1) != 1:
            raise ValueError("Incomplete history")
        # Slice before validation so no unseen suffix can affect prefix selection.
        if isinstance(box, torch.Tensor) and box.ndim >= 3 and box.size(1) == q.size(1):
            box = box[:, :t]
        elif isinstance(box, torch.Tensor) and box.shape == q.shape[:2]:
            box = box[:, :t]
        return q[:, :t], v[:, :t], side(box, q[:, :t], validate=True)

    def initialize(self, q, v, box, types=None):
        q, v, L = self._prefix(q, v, box)
        s = init_state_from_frames(q, v, L, types)
        if not self.cfg.use_memory:
            return s
        frac = q/L
        d = image(frac[:, 1:]-frac[:, :-1])*L[:, 1:]/STEP_PS
        d = torch.cat((torch.zeros_like(v[:, :1]), d), 1)
        history = torch.cat((v, d), -1)/(s.v_ref[:, None])
        basis = history.transpose(1, 2).unflatten(-1, (2, 3)).flatten(2, 3)
        if q.size(1) == 1 and self.cfg.history_frames > 1:
            basis = F.pad(basis, (0, 0, 2*(self.cfg.history_frames-1), 0))
        vec = mix(self.history, basis)
        vec = vec*torch.rsqrt(1+vec.square().mean(-1, keepdim=True))
        return s._replace(m=pack(self.encode(gram(vec)), vec))

    def encode_law(self, q, v, box, protocol=None):
        q, v, L = self._prefix(q, v, box)
        if not self.cfg.multi_law:
            return q.new_zeros(len(q), self.cfg.z_law_dim)-self.code_origin
        return self.E_law(q, v, L, protocol)-self.code_origin

    def _effective(self, z):
        if z is None:
            if self.cfg.multi_law:
                raise ValueError("Supply the effective prefix code from encode_law")
            return None
        # Bound in the original coordinates, preserving exact recentering.
        return bounded_code(z+self.code_origin, self.cfg.z_max, self.cfg.code_step)-self.code_origin

    @torch.no_grad()
    def absorb_code_(self, z_bar, codes=None):
        for layer in self.modules():
            if isinstance(layer, ModulatedLinear):
                layer.absorb_code_(z_bar)
        self.code_origin.add_(z_bar.flatten())
        if codes is not None:
            codes.sub_(z_bar)
        return self

    def _memory(self, old, candidate):
        if not self.cfg.use_memory:
            return torch.zeros_like(old)
        h, v = split(old)
        x, y = split(candidate)
        a, b = self.gate(torch.cat((h, x), -1)).sigmoid().split((40, 8), -1)
        return pack(h.lerp(x, a), v.lerp(y, b.unsqueeze(-1)))

    def step(self, state, protocol=None, noise=None, z_law=None):
        b, n, _ = state.q.shape
        shape = (b, n+1, self.noise_width)
        if noise is None:
            noise = torch.randn(shape, device=state.q.device, dtype=state.q.dtype)
        if noise.shape != shape:
            raise ValueError(f"Expected noise {shape}")
        z = self._effective(z_law)
        controls = protocol_features(protocol, state.q)
        # Local channels 0:3 and 3:6 are independent polar vectors for two
        # substeps. Remaining local channels and the entire global row are scalar.
        steps = self.cfg.substeps
        vectors = noise[:, :-1, :3*steps].unflatten(-1, (steps, 3))
        scalars = noise[:, :-1, 3*steps:steps*self.sub_width].unflatten(-1, (steps, self.sub_width-3))
        baths = noise[:, -1, :steps*self.sub_width].unflatten(-1, (steps, self.sub_width))
        s = state if self.cfg.use_memory else state._replace(m=torch.zeros_like(state.m))
        dt = STEP_PS/self.cfg.substeps
        total = torch.zeros_like(s.dl)
        for i in range(steps):
            bath = baths[:, i]
            local = torch.cat((vectors[:, :, i], scalars[:, :, i]), -1)
            mid_q = (s.q + .5*dt*s.v_ref*s.v/s.length).remainder(1)
            env = self.E_env(torch.cat((controls, state_context(s)), -1))
            token = env[:, None].expand(-1, n, -1)
            inter = self.proposed if (i % 2) else self.current
            mid_node, eps = inter(s._replace(q=mid_q), env, z, local)
            a, va = split(mid_node)
            prev_a, prev_va = split(s.m)
            prev_va = prev_va*torch.rsqrt(1+prev_va.square().mean(-1, keepdim=True))
            v_dir = s.v*torch.rsqrt(1+s.v.square().mean(-1, keepdim=True))
            nodes = torch.cat((a, prev_a, token), -1)
            summary = nodes.mean(1)
            mu, sigma = self.box(summary).chunk(2, -1)
            delta = self.s_dl/steps*(2.5*mu.tanh()+F.softplus(sigma)*bath[:, :1]/math.sqrt(n))
            strain = ((state.length/state.l_ref).log()+total+delta[:, None]).clamp(-.10, .10)
            length = state.l_ref*strain.exp()
            total = (length/state.length).log()
            rate = self.bath(torch.cat((summary, bath), -1))[:, None]
            scale = (self.v_persist*(.4*rate.tanh()/steps).exp()).clamp(0., 1.25)
            basis = torch.cat((va, prev_va, v_dir.unsqueeze(-2), eps[..., None, :3]), -2)
            coef = self.motion(torch.cat((nodes, eps[..., 3:]), -1), z).unflatten(-1, (2, 18))
            move_raw, kick = (coef @ basis).unbind(-2)
            # Apply tanh to the vector magnitude to commute with every orthogonal map.
            radius = move_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            move = .15*move_raw*(radius.tanh()/radius)
            v = s.v.mean(1, True)+center(s.v)*scale+self.v_innov*center(eps[..., :3])+center(kick)
            q = (mid_q + .5*dt*s.v_ref*(v+center(move))/length).remainder(1)
            d_sub = image(q-s.q)*length/(s.v_ref*dt)
            s = s._replace(q=q, v=v, d=d_sub, m=self._memory(s.m, mid_node), length=length)
        d = image(s.q-state.q)*s.length/(s.v_ref*STEP_PS)
        return s._replace(d=d, dl=total, dl_ema=state.dl_ema.lerp(total, .1))

    forward = step

    def rollout(self, s, steps, protocol=None, z_law=None, *, checkpointed=False, noise=None):
        for i in range(steps):
            eps = None if noise is None else noise[i]
            if checkpointed and torch.is_grad_enabled():
                s = checkpoint(self.step, s, protocol, eps, z_law, use_reentrant=False)
            else:
                s = self.step(s, protocol, eps, z_law)
            yield s

    def predict_mechanics(self, state, z_law=None):
        # Conditional on the present geometry alone. W is the extensive diagonal virial.
        z_law = self._effective(z_law)
        s = state._replace(v=torch.zeros_like(state.v), d=torch.zeros_like(state.d),
                           m=torch.zeros_like(state.m))
        env = s.q.new_zeros(len(s.q), self.cfg.z_env_dim)
        node, _ = self.current(s, env, z_law)
        h, vectors = split(node)
        c, pe, w = self.mechanical(h, z_law).split((8, 1, 3), -1)
        force = center((c.unsqueeze(-2) @ vectors).squeeze(-2))
        return force, pe.squeeze(-1), w.sum(1)
