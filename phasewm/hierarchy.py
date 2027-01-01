"""Periodic Eulerian memory fields and conditional atomic paths."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils import _pytree as pytree

from .config import STEP_PS, PhaseConfig, box_sides, controls, relative_controls
from .graph import geometry, image, radial_basis
from .model import PhaseOperator, mlp, mod
from .objectives import Path, physical_path, state_path
from .simulate import PhaseSimulator

MESO, MACRO = 16, 64
GRID = 4
SPATIAL = (1, 2, 3)
LOG_SHIFT = 1e-3


def _corners(q, cells):
    """Flat periodic indices and trilinear weights shared by both CIC operations."""
    x = q*cells
    base = x.floor()
    frac = (x-base).unsqueeze(-2)
    i = torch.arange(8, device=q.device)
    offset = torch.stack((i//4, i//2 % 2, i % 2), -1)
    weights = torch.where(offset.bool(), frac, 1-frac).prod(-1)
    a, b, c = ((base.long().unsqueeze(-2)+offset) % cells).unbind(-1)
    return (a*cells+b)*cells+c, weights


def deposit_cic(q, values, cells=GRID):
    """Deposit an intensive particle field and the relative number density."""
    if cells < 1 or q.ndim != 3 or q.size(2) != 3 or not q.size(1):
        raise ValueError("Expected fractional coordinates [B,N,3] and a positive grid size")
    if values.ndim != 3 or values.shape[:2] != q.shape[:2]:
        raise ValueError("Expected values [B,N,C]")
    b, n, _ = q.shape
    idx, weights = _corners(q, cells)
    payload = torch.cat((values.to(q), torch.ones_like(q[..., :1])), -1)
    src = (weights[..., None]*payload[:, :, None]).flatten(1, 2)
    sums = q.new_zeros(b, cells**3, payload.size(-1))
    sums.scatter_add_(1, idx.flatten(1)[..., None].expand_as(src), src)
    sums = sums.view(b, cells, cells, cells, -1)
    mass = sums[..., -1:]
    return sums[..., :-1]/mass.clamp_min(1e-6), mass/(n/cells**3)-1.


def gather_cic(q, field):
    """Interpolate cell values at fractional particle locations on the same torus."""
    cells = field.size(1)
    if field.ndim != 5 or field.shape[:4] != (len(q), cells, cells, cells):
        raise ValueError("Expected a cubic field [B,G,G,G,C]")
    idx, weights = _corners(q, cells)
    samples = field.flatten(1, 3)[torch.arange(len(q), device=q.device)[:, None, None], idx]
    return (weights[..., None]*samples).sum(2)


def _pair(x, dim):
    return x.roll(1, dim)+x.roll(-1, dim)


def face_average(x):
    return (_pair(x, -4)+_pair(x, -3)+_pair(x, -2))/6


def shell_stencil(x):
    """Group all 27 offsets by squared length, factoring the periodic shifts."""
    a, b, c = (_pair(x, d) for d in (-4, -3, -2))
    ab = _pair(a, -3)
    return torch.cat((x, (a+b+c)/6, (ab+_pair(a+b, -2))/12, _pair(ab, -2)/8), -1)


class FieldRecord(NamedTuple):
    shells: torch.Tensor
    kin: torch.Tensor
    A: torch.Tensor
    length: torch.Tensor
    K: torch.Tensor
    dlogL: torch.Tensor

    def select(self, index):
        return FieldRecord(*(x[index] for x in self))

    def local(self):
        return torch.cat((self.shells, self.kin, self.A), -1)


def stack_records(records):
    return FieldRecord(*(torch.stack(xs, 1) for xs in zip(*records, strict=True)))


def _kinetic(v):
    return (v-v.mean(-2, True)).square().mean((-2, -1), keepdim=True)


def _squash(x):
    # Keep finite-precision saturation inside the open interval.
    limit = 1-max(1e-6, torch.finfo(x.dtype).eps)
    return x.tanh().clamp(-limit, limit)


def _moments(h):
    left, right = h.tensor_split(2, dim=1)
    change = right.mean(1)-left.mean(1) if right.size(1) else torch.zeros_like(left[:, 0])
    return _squash(torch.cat((h.mean(1), change), -1))


def _motion(displacement, start, end):
    d2 = displacement.square().sum(-1)
    persistence = (F.normalize(start, dim=-1)*F.normalize(end, dim=-1)).sum(-1)
    return torch.stack((displacement.norm(dim=-1), d2, persistence.clamp(-1, 1)), -1)


def block_kin(path):
    """Exact block observables when the physical history is available."""
    q = path.q
    d = image(q.diff(dim=1)).sum(1)*q.size(2)**(1/3)
    values, density = deposit_cic(q[:, -1], _motion(d, path.v[:, 0], path.v[:, -1]))
    return torch.cat((values, density), -1)


class MZProjector(nn.Module):
    """Encode completed blocks using only observations up to the endpoint."""
    def __init__(self, cfg, level):
        super().__init__()
        self.cfg, self.level = cfg, level
        self.psi = mlp(21 if level == 1 else 4*37, min(64, cfg.hidden), 8)
        if level == 2:
            self.prefix_psi = mlp(4*37, min(64, cfg.hidden), 16)

    def observations(self, path):
        """One field per 0.1 ps lag. Bound edge workspace independently of history."""
        q, v = path.q, path.v
        b, t, n, _ = q.shape
        d = image(q.diff(dim=1)).cumsum(1)*n**(1/3)
        motion = _motion(d, v[:, :1], v[:, 1:]).flatten(0, 1)
        size = max(1, 8192//n)
        fields = []
        for x, u in zip(q[:, 1:].flatten(0, 1).split(size), motion.split(size), strict=True):
            _, _, r, w = geometry(x, self.cfg)
            shells = (w*radial_basis(r, self.cfg.cutoff)).sum(2)/(1+w.sum(2))
            mean, density = deposit_cic(x, torch.cat((shells, u), -1))
            fields.append(torch.cat((mean, density), -1))
        return torch.cat(fields).unflatten(0, (b, t-1))

    def forward(self, path, *, kin=None):
        if self.level == 1:
            if path.q.size(1) != MESO+1:
                raise ValueError("Expected 17 consecutive physical frames")
            obs = self.observations(path)
            shells, motion = obs[:, -1].split((17, 4), -1)
            L = path.length
            return FieldRecord(shells, motion, _moments(self.psi(obs)), L[:, -1],
                               _kinetic(path.v[:, -1]), (L[:, -1]/L[:, 0]).log())
        if path.shells.size(1) != MACRO//MESO:
            raise ValueError("Expected four consecutive meso fields")
        return self._aggregate(path, kin)

    def _aggregate(self, w, kin=None):
        # A field-only history lacks cross-block displacement correlations.
        # Compose in quadrature to retain E[distance]^2 <= E[distance^2].
        # Physical and coupled histories supply exact unwrapped block moments.
        if kin is None:
            kin = torch.cat((w.kin[..., :1].norm(dim=1), w.kin[..., 1:2].sum(1),
                             w.kin[..., 2:3].mean(1),
                             w.kin[:, -1, ..., 3:]), -1)
        latent = _moments(self.psi(shell_stencil(w.local())))
        return FieldRecord(w.shells[:, -1], kin, latent, w.length[:, -1],
                           w.K[:, -1], w.dlogL.sum(1))

    def init_macro_from_prefix(self, w0):
        """Infer the initial macro state from a single observed meso interval."""
        ratio = MACRO/MESO
        kin0 = torch.cat((w0.kin[..., :1]*math.sqrt(ratio), w0.kin[..., 1:2]*ratio,
                          w0.kin[..., 2:]), -1)
        return w0._replace(kin=kin0, A=_squash(self.prefix_psi(shell_stencil(w0.local()))))


def field_channels(w):
    """Use the same shifted coordinates for dynamics, calibration and scoring."""
    positive = torch.cat((w.shells, w.kin[..., :2]), -1)
    return torch.cat(((positive+LOG_SHIFT).log(), w.kin[..., 2:], w.A), -1)


def _features(w):
    # Local scalar channels plus two global observables, broadcast over the grid.
    globals_ = torch.cat((w.dlogL, w.K.clamp_min(1e-12).log()), -1)
    return torch.cat((field_channels(w), globals_[:, None, None].expand(*w.A.shape[:-1], 2)), -1)


class TemporalFieldOperator(nn.Module):
    """Two isotropic periodic stencil layers and a gated local history integral."""
    noise_width = 39

    def __init__(self, cfg, level):
        super().__init__()
        self.cfg, self.level = cfg, level
        self.width = width = 32 if level == 1 else 48
        h = max(32, min(cfg.hidden, 192))
        self.filter = mod(cfg, 39+width, 2*width)
        self.first = mod(cfg, 4*(39+8), h)
        self.second = mod(cfg, 4*h, h)
        self.omega = mod(cfg, h, 2*self.noise_width)
        self.gamma = mod(cfg, 39+width, 2*self.noise_width)
        self.correlation = nn.Parameter(torch.full((self.noise_width,), .25))
        self.register_buffer("scales", torch.full((self.noise_width,), .05))
        with torch.no_grad():
            for head in (self.omega, self.gamma):
                head.weight.mul_(.05)
                head.bias.zero_()
            self.omega.bias[self.noise_width:].fill_(-2.2)

    @torch.no_grad()
    def calibrate_(self, path):
        x = field_channels(path)
        step = x.diff(dim=1).flatten(0, -2).square().mean(0).sqrt()
        dl = path.dlogL[:, 1:].square().mean().sqrt()
        dk = path.K.clamp_min(1e-12).log().diff(dim=1).square().mean().sqrt()
        self.scales.copy_(torch.cat((step, torch.stack((dl, dk)))).clamp(1e-5, 2.))

    def observe(self, w, m=None, z_law=None):
        if m is None:
            m = w.A.new_zeros(*w.A.shape[:-1], self.width)
        candidate, gate = self.filter(torch.cat((_features(w), m), -1), z_law).chunk(2, -1)
        return m.lerp(candidate.tanh(), gate.sigmoid())

    def forward(self, w, m, p, z_law=None, noise=None, guidance=None):
        x = _features(w)
        env = relative_controls(p, p[:, 4:5])[:, None, None, None].expand(*x.shape[:-1], 8)
        h = F.silu(self.first(shell_stencil(torch.cat((x, env), -1)), z_law))
        h = F.silu(self.second(shell_stencil(h), z_law))
        coeff = self.omega(h, z_law)+self.gamma(torch.cat((x, m), -1), z_law)
        drift, raw = coeff.chunk(2, -1)
        if guidance is not None:
            drift = drift+guidance
        if noise is None:
            noise = torch.randn_like(drift)
        corr = self.correlation.tanh()
        eta = (noise+corr*face_average(noise))*torch.rsqrt(1+corr.square()/6)
        mean, fluct = drift.tanh(), F.softplus(raw.clamp(-12., 4.))*eta
        delta = self.scales[:-2]*(mean[..., :-2]+fluct[..., :-2])
        # Average the global drift, retaining a unit-scale global innovation.
        rates = mean[..., -2:].mean(SPATIAL)+fluct[..., -2:].mean(SPATIAL)*x.size(1)**1.5
        dl, dk = (rates*self.scales[-2:]).unbind(-1)
        dl = (.05*(dl/.05).tanh()*p[:, 2])[:, None, None]
        dk = (.2*(dk/.2).tanh())[:, None, None]
        log_pos = (x[..., :19]+delta[..., :19]).clamp(math.log(LOG_SHIFT), 6.)
        positive = (log_pos.exp()-LOG_SHIFT).clamp_min(0.)
        persistence = (torch.atanh(w.kin[..., 2:3].clamp(-.999999, .999999))+delta[..., 19:20]).tanh()
        # A nonzero floor on each cell preserves total density even if all
        # softplus outputs underflow in the same realization.
        rho = F.softplus(1+w.kin[..., 3:4]+delta[..., 20:21], beta=16.)+1e-7
        contrast = rho/rho.mean(SPATIAL, keepdim=True)-1
        kin = torch.cat((positive[..., 17:], persistence, contrast), -1)
        A = _squash(torch.atanh(w.A.clamp(-.999999, .999999))+delta[..., 21:])
        return FieldRecord(positive[..., :17], kin, A, w.length*dl.exp(), w.K*dk.exp(), dl)


class PlanBridge(nn.Module):
    """Condition a finer transition on changes of scalar fields only."""
    def __init__(self, cfg, atomic):
        super().__init__()
        self.atomic = atomic
        h = max(32, min(cfg.hidden, 128))
        self.net = (mlp(37+32+21+48+2, h, 3) if atomic else
                    mlp(4*(37+48)+3, h, TemporalFieldOperator.noise_width))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, current, plan2, m2, *, state=None, w=None, plan1=None, m1=None, s_dl=None):
        if not self.atomic:
            context = torch.cat((plan2.local()-current.local(), m2), -1)
            global_delta = torch.cat(((plan2.length/current.length).log(),
                                      plan2.K.clamp_min(1e-12).log()-current.K.clamp_min(1e-12).log(),
                                      plan2.dlogL-current.dlogL), -1)
            global_delta = global_delta[:, None, None].expand(*context.shape[:-1], 3)
            return self.net(torch.cat((shell_stencil(context), global_delta), -1)).tanh()

        context = torch.cat((plan1.local()-w.local(), m1, plan2.shells-current.shells,
                             plan2.kin-current.kin, m2), -1)
        local = gather_cic(state.q, context)
        strain = (torch.cat((plan1.length, plan2.length), -1)/state.length).log()
        x = torch.cat((local, strain.expand(-1, local.size(1), -1)), -1)
        tilt, dl, sigma = _squash(self.net(x)).split(1, -1)
        return .12*tilt, (1.5*s_dl/STEP_PS)*dl.mean(1), .20*sigma


class HMZPhaseWM(nn.Module):
    version = "9.2-HMZ-PhaseWM"

    def __init__(self, cfg=PhaseConfig(), *, e0=None):
        super().__init__()
        self.cfg = cfg = e0.cfg if e0 is not None else cfg
        if cfg.history_frames != MESO+1:
            raise ValueError("HMZ requires 17 prefix frames at 0.1 ps")
        self.e0 = PhaseOperator(cfg) if e0 is None else e0
        self.pi1, self.pi2 = MZProjector(cfg, 1), MZProjector(cfg, 2)
        self.e1, self.e2 = TemporalFieldOperator(cfg, 1), TemporalFieldOperator(cfg, 2)
        self.b0, self.b1 = PlanBridge(cfg, True), PlanBridge(cfg, False)

    @property
    def code_origin(self):
        return self.e0.code_origin

    def init_macro_from_prefix(self, w0):
        return self.pi2.init_macro_from_prefix(w0)

    def atomic_guidance(self, state, w, plan1, m1, c, plan2, m2):
        return self.b0(c, plan2, m2, state=state, w=w, plan1=plan1, m1=m1, s_dl=self.e0.s_dl)

    def atomic_noise(self, s, steps, generator=None):
        noise = s.q.new_empty(steps, len(s.q), s.q.size(1)+1, self.e0.noise_width)
        if generator is None:
            return noise.normal_()
        # Match the per-frame RNG sequence of PhaseSimulator for every chunk size.
        for eps in noise:
            eps.normal_(generator=generator)
        return noise

    def atomic_block(self, s, p, z, w, plan1, m1, c, plan2, m2, *, steps=MESO, generator=None,
                     noise=None, return_trust=False):
        """Keep atomic memory across blocks. Re-interpolate the plan at every step."""
        if noise is None:
            noise = self.atomic_noise(s, steps, generator)
        elif noise.shape != (steps, len(s.q), s.q.size(1)+1, self.e0.noise_width):
            raise ValueError("Expected one atomic innovation per step and trajectory")
        # Tiny CPU windows can retain their edge activations more cheaply than
        # recomputing every inner force in backward. Always checkpoint GPU fits.
        b, n, _ = s.q.shape
        edges = steps*b*n*min(n, self.cfg.max_neighbors)
        checkpointed = torch.is_grad_enabled() and (s.q.is_cuda or edges > 32768)
        states, costs = [s], []
        for eps in noise:
            guide = self.atomic_guidance(s, w, plan1, m1, c, plan2, m2)
            if return_trust:
                tilt, dl, sigma = guide
                dl_norm = dl*STEP_PS/(1.5*self.e0.s_dl)
                costs.append((tilt.square()+sigma.square()).mean()+dl_norm.square().mean())
            s = self.e0.step(s, p, eps, z, guidance=guide, calibrate_noise=True, checkpointed=checkpointed)
            states.append(s)
        return (states, torch.stack(costs).mean()) if return_trust else states


class HierarchicalSimulator:
    """Return physical frames for micro/coupled and future FieldRecords for meso/macro."""
    strides = dict(micro=1, meso=MESO, macro=MACRO, coupled=1)

    def __init__(self, model, mode="coupled", graphs=True):
        self.model = model.eval()
        if mode not in self.strides:
            raise ValueError(f"Unknown simulation mode {mode}")
        self.mode, self.step_ps = mode, self.strides[mode]*STEP_PS
        self.atomic = PhaseSimulator(model.e0, graphs)
        self.graphs = graphs
        self._key = None

    def _run_block(self, noise, *args):
        states = self.model.atomic_block(*args, steps=len(noise), noise=noise)
        return states[-1], state_path(states)

    @torch.no_grad()
    def block(self, s, p, z, w, plan1, m1, c, plan2, m2, *, noise):
        """Replay a full guided block with fresh plans, memories and noise."""
        args = (noise, s, p, z, w, plan1, m1, c, plan2, m2)
        if not (self.graphs and s.q.is_cuda and s.q.size(1) <= 16384 and len(noise) == MESO):
            return self._run_block(*args)
        tensors, spec = pytree.tree_flatten(args)
        key = (torch.is_inference_mode_enabled(), s.q.device, spec,
               tuple(None if t is None else (t.shape, t.dtype) for t in tensors))
        with torch.cuda.device(s.q.device):
            if self._key != key:
                self._key = self._graph = self._out = None
                self._inputs = [None if t is None else t.clone(memory_format=torch.contiguous_format)
                                for t in tensors]
                static = pytree.tree_unflatten(self._inputs, spec)
                stream = torch.cuda.Stream(device=s.q.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self._run_block(*static)
                torch.cuda.current_stream().wait_stream(stream)
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph, stream=stream):
                    self._out = self._run_block(*static)
                self._key = key
            else:
                for dst, src in zip(self._inputs, tensors, strict=True):
                    if src is not None:
                        dst.copy_(src)
            self._graph.replay()
            # The next replay overwrites all static buffers, including state aliases.
            return pytree.tree_map_only(torch.Tensor, torch.clone, self._out)

    @torch.no_grad()
    def __call__(self, q, v, box, steps=None, draws=1, seed=0, protocol=None, *, z_law=None):
        if steps is None:
            steps = 960//self.strides[self.mode]
        if steps < 1 or draws < 1:
            raise ValueError("Expected positive steps and draws")
        if self.mode == "micro":
            return self.atomic(q, v, box, steps, draws, seed=seed, protocol=protocol, z_law=z_law)

        model = self.model
        if protocol is None:
            protocol = getattr(model.e0, "checkpoint_protocol", None)
        p = controls(protocol, q)
        box = box_sides(box, q)
        z = model.e0.encode_law(q, v, box, p) if z_law is None and model.cfg.multi_law else z_law
        if z is not None:
            z = torch.as_tensor(z, device=q.device, dtype=q.dtype).expand(len(q), model.cfg.z_law_dim)
            z = z.repeat_interleave(draws, 0)
        prefix = physical_path(q, v, box)
        w = model.pi1(prefix).select(torch.arange(len(q), device=q.device).repeat_interleave(draws))
        rng = torch.Generator(device=q.device).manual_seed(seed+int(self.mode == "coupled"))
        p = p.repeat_interleave(draws, 0)
        frames = []

        def innovation():
            return w.A.new_empty(*w.A.shape[:-1], TemporalFieldOperator.noise_width).normal_(generator=rng)

        if self.mode in ("macro", "meso"):
            op, current = ((model.e2, model.init_macro_from_prefix(w)) if self.mode == "macro"
                           else (model.e1, w))
            memory = None
            for _ in range(steps):
                memory = op.observe(current, memory, z)
                current = op(current, memory, p, z, noise=innovation())
                frames.append(current)
            result = stack_records(frames)
        else:
            s = model.e0.initialize(*(x.repeat_interleave(draws, 0) for x in (q, v, box)), protocol=p)
            atomic_rng = torch.Generator(device=q.device).manual_seed(seed)
            c = model.init_macro_from_prefix(w)
            m1 = m2 = None
            for start in range(0, steps, MACRO):
                m2 = model.e2.observe(c, m2, z)
                plan2 = model.e2(c, m2, p, z, noise=innovation())
                realized, history = [], []
                for j in range(start, min(start+MACRO, steps), MESO):
                    m1 = model.e1.observe(w, m1, z)
                    plan1 = model.e1(w, m1, p, z, noise=innovation(), guidance=model.b1(w, plan2, m2))
                    noise = model.atomic_noise(s, min(MESO, steps-j), atomic_rng)
                    s, path = self.block(s, p, z, w, plan1, m1, c, plan2, m2, noise=noise)
                    future = path.select((slice(None), slice(1, None)))
                    frames.append((future.q*future.length, future.v, future.length[..., 0].expand(-1, -1, 3)))
                    if j+MESO >= steps:
                        break
                    history.append(future if history else path)
                    w = model.pi1(path)
                    realized.append(w)
                if start+MACRO < steps:
                    full = Path(*(torch.cat(xs, 1) for xs in zip(*history, strict=True)))
                    c = model.pi2(stack_records(realized), kin=block_kin(full))
            result = tuple(torch.cat(items, 1) for items in zip(*frames, strict=True))
        if not all(x.isfinite().all() for x in result):
            raise FloatingPointError("Nonfinite hierarchical trajectory")
        return result
