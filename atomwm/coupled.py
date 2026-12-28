"""Atom 1.6. A physical midpoint, a centered fluctuation flow and a slow path score."""

import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import HISTORY, STEP_PS
from .equivariant import SCALAR, VECTOR, History, SelectiveAtom, geometry, gram, mix, pack, split
from .flow import KNOTS, encode_path, haar, inverse, zero_mean
from .model import State, center, mlp
from .multiscale import SCALES, scales
from .neighbors import CUTOFF, gather, image, radius_graph
from .trajectory import observed, patch_distance
from .triton_messages import FusedWeightedGather

RK2_STEPS = 2
BINS = 16
OBS = 47
K_SLOW = 8


class CoupledHistory(History):
    """Include both local strain rates and accumulated strain relative to the origin."""

    def __init__(self):
        super().__init__()
        width = 4 * (HISTORY + 1) + 16**2 + 2 * HISTORY
        self.encode = nn.Sequential(nn.LayerNorm(width), mlp(width, 96, SCALAR + 16 * VECTOR))

    def forward(self, q, v, d, length, sl, fast):
        b, t, n, _ = q.shape
        xy = q.flatten(0, 1)
        idx, over = radius_graph(xy, fast)
        if over:
            raise FloatingPointError("Incomplete history graph")
        dr, r, w = geometry(xy, idx)
        filt = self.radial(torch.cat((r, r.square()), -1)).float() * w
        scalars = filt.sum(-2).view(b, t, n, 4).transpose(1, 2).flatten(2)
        directions = (filt.transpose(-1, -2) @ dr).float()
        directions = directions.view(b, t, n, 4, 3).transpose(1, 2).flatten(2, 3)
        basis = mix(
            self.temporal, torch.cat((v.transpose(1, 2), d.transpose(1, 2), directions), -2)
        )
        dl = (length[:, 1:] / length[:, :-1]).log()
        relative = (length[:, :-1] / length[:, -1:]).log()
        strain = torch.cat((dl, relative), 1).flatten(1) / sl
        inputs = torch.cat((scalars, gram(basis), strain[:, None].expand(-1, n, -1)), -1)
        read = self.encode(inputs).float()
        scalar, coeff = read.split((SCALAR, VECTOR * 16), -1)
        return pack(scalar, (coeff.unflatten(-1, (VECTOR, 16)) @ basis).float())


class CoupledAtom(SelectiveAtom):
    version = "1.6"
    transition = "atom.coupled.1"
    noise_width = KNOTS * 6
    lock_noise = False

    def _build_decoder(self):
        self._init_memory()
        self.prefix = CoupledHistory()
        local, full = 2 * SCALAR + 8, 4 * SCALAR + 8
        self.draft = nn.Sequential(nn.LayerNorm(local), mlp(local, 96, 4 * 18))
        self.cond = nn.Sequential(nn.LayerNorm(full), mlp(full, 128, 96))
        self.base = nn.Linear(30, VECTOR, bias=False)
        self.common = nn.Sequential(nn.LayerNorm(96), mlp(96, 96, 2 * KNOTS * VECTOR))
        self.box_head = nn.Sequential(nn.LayerNorm(full), mlp(full, 64, 2))
        self.box_ar = nn.Parameter(torch.tensor(math.atanh(0.5 / 0.85)))

        # Four transported vectors mix all eight Haar channels before the gather.
        self.transport = nn.Linear(2 * KNOTS, 4, bias=False)
        channels = VECTOR + 2 * KNOTS + 4
        self.angular = nn.Sequential(nn.LayerNorm(channels**2), nn.Linear(channels**2, 64))
        self.flow = mlp(64 + 64 + 1, 96, 2 * KNOTS * channels)
        with torch.no_grad():
            for last in (
                self.draft[-1][-1],
                self.common[-1][-1],
                self.flow[-1],
                self.box_head[-1][-1],
            ):
                last.weight.mul_(last.in_features**-0.5)
                last.bias.zero_()
            self.box_head[-1][-1].bias[1] = math.log(math.expm1(0.35))
            # Seed both short increments and velocities with the last observed motion.
            draft = self.draft[-1][-1].bias.view(4, 18)
            draft[:2, -1] = 1 / KNOTS
            draft[2:, -2] = 1 / KNOTS

        self.register_buffer("fork_variance", torch.full((2 * KNOTS, 1), 1e-4))
        self.register_buffer("fork_updates", torch.zeros((), dtype=torch.int64))
        self.register_buffer("slow_basis", torch.eye(OBS, K_SLOW))
        self.register_buffer("obs_rms", torch.ones(OBS))
        self.register_buffer("slow_rms", torch.ones(K_SLOW))
        self.register_buffer("slow_delta_rms", torch.ones(len(SCALES), K_SLOW))
        self.register_buffer("mob_units", torch.ones(len(SCALES), 3))

    def initialize(self, history, species):
        if history.ndim != 4 or history.size(1) != HISTORY + 1 or history.size(-1) != 6:
            raise ValueError("Expected 17 input frames")
        length = history[:, :, -1:, :1]
        q = history[:, :, :-1, :3] / length
        velocity = center(history[:, :, :-1, 3:])
        rms = velocity.square().mean((1, 2, 3)).clamp_min(1e-8).sqrt()[:, None, None]
        v = velocity / rms[:, None]
        d = center(image(q.diff(dim=1))) * length[:, 1:] / (rms[:, None] * STEP_PS)
        h = self.prefix(q, v, d, length, self.units[2], self.fast)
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

    def _draft_motion(self, s, weights, base1):
        return zero_mean((weights.unflatten(-1, (4, 18)) @ base1).float())

    def condition(self, s):
        n = s.q.size(1)
        ctx = self.context(s)
        sites = ctx.expand(-1, n, -1)
        a, bad1 = self.current(s.q, s.v, s.dx, s.h, ctx, self.fast)
        u0, v0 = split(s.h)
        u1, v1 = split(a)
        motion = (s.v.unsqueeze(-2), s.dx.unsqueeze(-2))
        base1 = self.read_basis(torch.cat((v0, v1, *motion), -2))
        weights = self.draft(torch.cat((u0, u1, sites), -1)).float()
        draft = self._draft_motion(s, weights, base1)
        dx1, dx2, _, vel2 = draft.unbind(-2)
        sx, sv, _ = self.units.unbind()
        scale_q = s.rms * (sx / sv) / s.length
        mid = (s.q + dx1 * scale_q + dx2 * scale_q).remainder(1)
        d_mid = dx2 * ((sx / sv) / (STEP_PS / KNOTS))
        b, bad2 = self.proposed(mid, vel2 * KNOTS, d_mid, a, ctx, self.fast)
        h = self.memory(s.h, a, b)
        u2, v2 = split(b)
        um, vm = split(h)
        nodes = torch.cat((u0, u1, u2, um), -1)
        scalar = self.cond(torch.cat((nodes, sites), -1)).float()
        full = self.read_basis(torch.cat((vm, v1, v2, *motion, draft), -2))
        basis = self.read_basis(mix(self.base, full))
        common = self.common_motion(scalar, basis, draft)
        idx, over = radius_graph(mid, self.fast)
        _, _, w = geometry(mid, idx)
        w = w / w.sum(-2, keepdim=True).clamp_min(1e-12)
        box_feat = torch.cat((nodes.mean(1, keepdim=True), ctx), -1)
        cond = (scalar[..., :64], basis, idx, w, common, draft, box_feat)
        return cond, h, bad1 | bad2 | over

    def common_motion(self, scalar, basis, draft):
        dx, v = draft.chunk(2, -2)
        pair = torch.cat((dx, v), -1)
        knots = torch.cat((pair, pair[:, :, -1:].expand(-1, -1, 2, -1)), 2)
        baseline = haar(knots).unflatten(-1, (2, 3)).flatten(2, 3)
        weights = self.common(scalar).unflatten(-1, (2 * KNOTS, VECTOR))
        return zero_mean(baseline + (weights @ basis).float())

    def residual_parameters(self):
        for module in (self.transport, self.angular, self.flow):
            yield from module.parameters()

    def field_residual(self, cond_flow, y, t):
        scalar, basis, idx, weight = cond_flow
        if isinstance(t, float):
            t = torch.full_like(scalar[:, :1, :1], t)
        sent = mix(self.transport, y).flatten(-2)
        around = FusedWeightedGather.apply(sent, idx, weight).unflatten(-1, (4, 3))
        vec = torch.cat((basis, y, around), -2)
        angular = self.angular(gram(vec)).float()
        inputs = torch.cat((scalar, angular, t.expand(-1, y.size(1), -1)), -1)
        gates = self.flow(inputs).unflatten(-1, (2 * KNOTS, vec.size(-2)))
        return zero_mean((gates @ vec).float())

    @staticmethod
    def source(noise):
        return zero_mean(noise[:, :-1].unflatten(-1, (2 * KNOTS, 3)))

    def integrate_residual(self, cond_flow, noise):
        y = self.source(noise)
        dt = 1 / RK2_STEPS
        for i in range(RK2_STEPS):
            t = i * dt
            k1 = self.field_residual(cond_flow, y, t)
            k2 = self.field_residual(cond_flow, y + 0.5 * dt * k1, t + 0.5 * dt)
            y = y + dt * k2
        return y

    def step(self, s, noise=None, *, residual=None, return_residual=False):
        if noise is None:
            b, n = s.q.shape[:2]
            noise = s.q.new_empty(b, n + 1, self.noise_width).normal_()
        cond, h, bad = self.condition(s)
        if residual is None:
            with torch.no_grad() if self.lock_noise else nullcontext():
                residual = self.integrate_residual(cond[:4], noise)
        y = cond[4] + residual * self.fork_variance.sqrt()
        raw = inverse(y.reshape(*y.shape[:2], KNOTS, 6))
        sx, sv, sl = self.units.unbind()
        dq = zero_mean(raw[..., :3]) * (s.rms * (sx / sv) / s.length)[:, :, None]
        velocity = zero_mean(raw[:, :, -1, 3:]) * KNOTS
        mu, raw_sigma = self.box_head(cond[-1]).float().chunk(2, -1)
        ar = 0.85 * self.box_ar.tanh()
        dl = sl * (mu + ar * (s.dl / sl) + F.softplus(raw_sigma) * noise[:, -1:, :1])
        delta = dq.sum(2)
        length = s.length * dl.exp()
        end = State(
            (s.q + delta).remainder(1),
            velocity,
            h,
            delta * length / (s.rms * STEP_PS),
            length,
            dl,
            s.rms,
            s.l0,
            s.species,
        )
        return (end, bad, residual) if return_residual else (end, bad)

    def _match_replicas(self, s, path, noise, t, motion_only, replicas):
        if not motion_only or replicas is None or replicas < 2 or len(path) % replicas:
            raise ValueError("Expected grouped replicas and archive-only volume")
        cond, _, bad = self.condition(s)
        x, _ = encode_path(s, self.units, path)
        grouped = x.unflatten(0, (-1, replicas))
        avg = grouped.mean(1, keepdim=True)
        residual = ((grouped - avg) * math.sqrt(replicas / (replicas - 1))).flatten(0, 1)
        with torch.no_grad():
            moment = residual.square().mean((0, 1, 3)).unsqueeze(-1)
            self.fork_updates.add_(1)
            self.fork_variance.lerp_(moment, self.fork_updates.float().reciprocal()).clamp_min_(
                1e-8
            )
        target = residual / self.fork_variance.sqrt()
        y0 = self.source(noise)
        field = self.field_residual(cond[:4], torch.lerp(y0, target, t.unsqueeze(-1)), t)
        mean_path = avg.expand_as(grouped).flatten(0, 1)
        return cond, mean_path, (field - (target - y0)).square(), bad

    def match(self, s, path, noise, t, *, motion_only=True, replicas=None):
        cond, mean_path, flow_mse, bad = self._match_replicas(
            s, path, noise, t, motion_only, replicas
        )
        # Inverse Haar is linear, so these are the raw replica means at 25 and 50 fs.
        raw = inverse(mean_path.reshape(*mean_path.shape[:2], KNOTS, 6))[:, :, :2]
        pair = torch.cat(raw.chunk(2, -1), -2)
        draft_mse = (cond[5] - pair).square().mean()
        error = (cond[4] - mean_path).square() + flow_mse
        bands = error.unflatten(-2, (KNOTS, 2)).mean((0, 1, 3, 4)) + 0.25 * draft_mse
        return bands.mean(), bands.detach(), bad

    def _calibration_batches(self, training_bank):
        """Yield training frames while accumulating shared motion and box scales."""
        try:
            super().calibrate(training_bank)
            degenerate = False
        except ValueError as exc:
            # Constant-volume or static synthetic paths have zero training scales.
            if training_bank.size(1) != 1 and str(exc) != "Invalid training scales":
                raise
            degenerate = True

        mobility, fallback = [], []
        for batch in training_bank.split(2):
            x = batch[:, HISTORY:] if batch.size(1) > HISTORY + 1 else batch
            x = x.to(self.units.device, non_blocking=True)
            frames = x.size(1)
            length = x[:, :, -1:, :1]
            q = x[:, :, :-1, :3] / length
            v = center(x[:, :, :-1, 3:])
            yield q, v, length
            if frames == 1:
                # With no interval there is no measured displacement or log-box scale.
                continue
            dx, velocity, dl = observed(x)
            moments, units = [], []
            for length in SCALES:
                k = min(length, frames - 1)
                move, strain = _windows(dx, k), _windows(dl, k)
                moments.append(_mobility(move, strain).square().mean(1))
                if degenerate:
                    data = torch.cat(
                        (move, _windows(velocity, k), strain.expand_as(move[..., :1])), -1
                    )
                    units.append(data.square().mean((1, 2)))
            mobility.append(torch.stack(moments, 1))
            if degenerate:
                fallback.append(torch.stack(units, 1))

        if fallback:
            units = torch.cat(fallback).mean(0)
            for vec in (units[:, :3], units[:, 3:6]):
                vec.copy_(vec.mean(1, keepdim=True))
            self.time_units.copy_(units.sqrt().clamp_min(1e-6))
            self.units.copy_(self.time_units[0, [0, 3, 6]])
        if mobility:
            self.mob_units.copy_(torch.cat(mobility).mean(0).sqrt().clamp_min(1e-6))

    @torch.no_grad()
    def calibrate(self, training_bank):
        observations = []
        for q, v, length in self._calibration_batches(training_bank):
            obs, over = collective_descriptors(
                q.flatten(0, 1), v.flatten(0, 1), length.flatten(0, 1), self.fast
            )
            if over or not obs.isfinite().all():
                raise FloatingPointError("Invalid training observations")
            observations.append(obs.unflatten(0, q.shape[:2]))
        self._calibrate_slow(torch.cat(observations), self.obs_rms)

    def _calibrate_slow(self, obs, obs_rms):
        frames = obs.size(1)
        obs_rms.copy_(obs.square().mean((0, 1)).sqrt().clamp_min(1e-2))
        self.slow_basis.copy_(_fit_slow(obs, obs_rms, lag=min(16, frames - 1)))
        z = (obs / obs_rms) @ self.slow_basis
        self.slow_rms.copy_(_rms(z).clamp_min(0.05))
        for i, length in enumerate(SCALES):
            k = min(length, frames - 1)
            delta_rms = _rms(z[:, k:] - z[:, :-k]) if k else self.slow_rms
            self.slow_delta_rms[i].copy_(torch.maximum(delta_rms, 0.05 * self.slow_rms))


def _fit_slow(obs, obs_rms, lag):
    """Regularized training tICA in dimensionless descriptor coordinates."""
    # slow imports the checkpoint helpers in train. Keep this dependency local.
    from .slow import lag_pairs

    identity = torch.eye(obs.size(-1), K_SLOW, device=obs.device)
    if obs.size(1) <= 2:
        return identity
    x_norm = obs.double() / obs_rms.double()
    a, b = lag_pairs(x_norm, lag)
    if not len(a):
        return identity
    c = 0.5 * (a.T @ a + b.T @ b) / len(a)
    d = 0.5 * (a.T @ b + b.T @ a) / len(a)
    # Centering a constant empty-bin standard deviation can leave rounding noise.
    active = c.diag() > 1e-4
    if not active.any():
        return identity
    c_sub = c[active][:, active]
    d_sub = d[active][:, active]
    std_sub = c_sub.diag().sqrt()
    corr = c_sub / (std_sub[:, None] * std_sub[None, :])
    eye = torch.eye(len(corr), device=corr.device, dtype=corr.dtype)
    val, vec = torch.linalg.eigh(0.99 * corr + 0.01 * eye)
    keep = val > 1e-2 * val.max()
    white = (vec[:, keep] * val[keep].rsqrt()) / std_sub[:, None]
    _, proj = torch.linalg.eigh(white.T @ d_sub @ white)
    modes = white @ proj[:, -K_SLOW:].flip(1)
    basis = torch.zeros_like(identity)
    basis[active, : modes.size(1)] = modes.to(basis.dtype)
    return basis


def _rms(x):
    return x.square().mean((0, 1)).sqrt().clamp_min(1e-6)


def _windows(x, k):
    stop = x.size(1) // k * k
    return x[:, :stop].unflatten(1, (-1, k)).sum(2)


def _moments(vectors):
    norm2 = vectors.square().sum(-1)
    return torch.stack(
        (
            (norm2.mean(-1) + 1e-8).sqrt(),
            (norm2.square().mean(-1) + 1e-12).pow(0.25),
        ),
        -1,
    )


def _mobility(dx, dl):
    return torch.cat((_moments(dx), dl.squeeze(-1)), -1)


def _monomials(degree):
    for a in range(degree + 1):
        for b in range(degree - a + 1):
            c = degree - a - b
            yield a, b, c, math.sqrt(math.comb(degree, a) * math.comb(degree - a, b))


def _bond_order(u, idx, w):
    # The multinomial metric gives <phi_l(u), phi_l(v)> = (u.v)^l.
    # Reduce each monomial over bonds before stacking. No neighbor-pair matrix.
    one = torch.ones_like(w)
    powers = [[one, x] for x in u.unbind(-1)]
    for p in powers:
        for _ in range(2, 7):
            p.append(p[-1] * p[1])
    x, y, z = powers
    # Share products across degrees so autograd retains fewer edge tensors.
    wz = [w] + [w * power for power in z[1:]]
    xy = [[x[a] * y[b] for b in range(7 - a)] for a in range(7)]
    order = []
    for degree in (2, 4, 6):
        phi = torch.stack(
            [(xy[a][b] * wz[c]).sum(-1) * coeff for a, b, c, coeff in _monomials(degree)], -1
        )
        order.append(phi.square().sum(-1))
    # Average the sixth-order tensor itself before taking its squared norm.
    coarse = (gather(phi, idx) * w[..., None]).sum(-2)
    order.append(coarse.square().sum(-1))
    return torch.stack(order, -1)


def _describe_chunk(q, v, length, fast):
    n = q.size(1)
    idx, over = radius_graph(q, fast)
    dr, r, w = geometry(q, idx)
    valid = idx != torch.arange(n, device=q.device)[None, :, None]
    # Same linear binning as slow.fields, retaining each site's histogram.
    z = (r.squeeze(-1) / CUTOFF * BINS).clamp(0, BINS)
    low = z.long()
    fraction = (z - low) * valid
    counts = q.new_zeros(len(q), n, BINS + 2)
    counts.scatter_add_(2, low, valid.float() - fraction)
    counts.scatter_add_(2, low + 1, fraction)
    hist = counts[..., :BINS]
    weights = w / (w.sum(-2, keepdim=True) + 1e-6)
    order = _bond_order(dr / r, idx, weights.squeeze(-1))
    obs = torch.cat(
        (
            hist.mean(1),
            (hist.var(1, correction=0) + 1e-8).sqrt(),
            order.mean(1),
            (order.var(1, correction=0) + 1e-8).sqrt(),
            (order.square().square().mean(1) + 1e-12).pow(0.25),
            (n / length.flatten(1).pow(3)).log(),
            _moments(v),
        ),
        -1,
    )
    return obs, over


def collective_descriptors(q, v, length, fast=True):
    """Return 47 differentiable invariants per frame and a graph overflow flag."""
    values, errors = [], []
    for xyz, vel, cell in zip(q.split(32), v.split(32), length.split(32), strict=True):
        # Replay the expensive bond features one chunk at a time in the backward pass.
        if (
            torch.is_grad_enabled()
            and len(q) > 32
            and any(x.requires_grad for x in (xyz, vel, cell))
        ):
            obs, bad = checkpoint(
                _describe_chunk, xyz, vel, cell, fast, use_reentrant=False, preserve_rng_state=False
            )
        else:
            obs, bad = _describe_chunk(xyz, vel, cell, fast)
        values.append(obs)
        errors.append(bad)
    return torch.cat(values), torch.stack(errors).any()


def _step_positions(q0, dq):
    """Exact prefix sums forward, only the local spatial Jacobian backward."""
    q_bar = q0 + dq.cumsum(1)
    prev = torch.cat((q0, q_bar[:, :-1].detach()), 1)
    return (prev + dq).remainder(1)


def _differences(x):
    a, b, md = x.chunk(3)
    return torch.stack((a - md, b - md, a - b), -1)


def _distance2(x):
    # Keep starts independent until after taking the joint Euclidean norm.
    return _differences(x).square().mean((1, 2))


def _micro(model, path, dx, v, dl, idx):
    limit = min(8, path.size(1))
    md = torch.cat((dx[:, :limit], v[:, :limit], dl[:, :limit].expand(-1, -1, v.size(2), -1)), -1)
    weights = torch.exp(-torch.arange(limit, device=path.device) / 1.5)
    sx, sv, sl = model.units.unbind()
    units = torch.cat((sx.expand(3), sv.expand(3), sl.expand(1)))
    data = torch.cat((path[:, :limit], md))
    diff = _differences(data / units)
    d2 = (diff.square().mean(-2) * weights[None, :, None, None]).sum(1) / weights.sum()
    return torch.stack([patch_distance(d[None], i[None]) for d, i in zip(d2, idx, strict=True)])


def _scale_at(units, lag):
    # Subsampling a 960-frame path gives a 15-frame stride. Interpolate the
    # calibrated squared units at the actual physical lag, without rounding it.
    if lag in SCALES:
        return units[SCALES.index(lag)]
    i = next(i for i, k in enumerate(SCALES) if k > lag)
    alpha = (lag - SCALES[i - 1]) / (SCALES[i] - SCALES[i - 1])
    return torch.lerp(units[i - 1].square(), units[i].square(), alpha).sqrt()


def _selected_frames(path, truth, origin):
    steps = path.size(1)
    stride = max(1, steps // 64)
    sel = torch.arange(0, steps, stride, device=path.device)
    l0 = origin[:, None, -1:, :1]
    q0 = origin[:, None, :-1, :3] / l0
    length = l0.repeat(2, 1, 1, 1) * path[:, :, :1, 6:].cumsum(1).exp()
    q = _step_positions(q0.repeat(2, 1, 1, 1), path[..., :3] / length)
    real = truth[:, 1:].index_select(1, sel)
    cell = real[:, :, -1:, :1]
    positions = torch.cat((q.index_select(1, sel), real[:, :, :-1, :3] / cell))
    velocity = torch.cat((path[..., 3:6].index_select(1, sel), center(real[:, :, :-1, 3:])))
    lengths = torch.cat((length.index_select(1, sel), cell))
    return positions, velocity, lengths, stride


def _slow_distance2(model, path, truth, origin):
    positions, velocity, lengths, stride = _selected_frames(path, truth, origin)
    obs, over = collective_descriptors(
        positions.flatten(0, 1), velocity.flatten(0, 1), lengths.flatten(0, 1), model.fast
    )
    obs = obs.unflatten(0, positions.shape[:2])
    normalized = obs / model.obs_rms
    terms = _slow_terms(model, normalized, stride)
    return torch.stack(terms).mean(0), over


def _slow_terms(model, normalized, stride):
    z = normalized @ model.slow_basis
    terms = [_distance2(normalized), _distance2(z / model.slow_rms)]
    increments = []
    lag = 1
    while lag < z.size(1):
        delta = z[:, lag:] - z[:, :-lag]
        increments.append(_distance2(delta / _scale_at(model.slow_delta_rms, lag * stride)))
        lag *= 2
    if increments:
        terms.append(torch.stack(increments).mean(0))
    return terms


def coupled_score(model, path, truth, origin):
    """One energy score on local patches, transport and collective trajectories."""
    return _path_score(model, path, truth, origin, model.obs_rms[-2:], _slow_distance2)


def _path_score(model, path, truth, origin, speed_rms, collective_distance2):
    steps = path.size(1)
    idx, over = radius_graph(origin[:, :-1, :3] / origin[:, -1:, :1], model.fast)
    dx, v, dl = observed(truth)
    micro = _micro(model, path, dx, v, dl, idx)
    motion = torch.cat((path[..., :3], dx))
    strain = torch.cat((path[:, :, :1, 6:], dl))
    speed = _moments(torch.cat((path[..., 3:6], v))) / speed_rms
    kin = [_distance2(speed)]
    for k in scales(steps):
        mob = _mobility(_windows(motion, k), _windows(strain, k))
        kin.append(_distance2(mob / _scale_at(model.mob_units, k)))
    kin2 = torch.stack(kin).mean(0)
    slow2, bad = collective_distance2(model, path, truth, origin)
    total = min(1.0, 4.0 / steps) * micro.square() + kin2 + slow2
    d1, d2, spread = (total + 1e-10).sqrt().mean(0).unbind()
    fit = 0.5 * (d1 + d2)
    return torch.stack((fit - 0.5 * spread, fit, spread)), over | bad
