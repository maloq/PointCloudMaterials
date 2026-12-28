"""Atom 2.1. Shared half steps and continuous order, persistence and mobility."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from fibwm.gpu_fields import harmonics

from . import STEP_PS
from .balanced import (
    BalancedAtom,
    _balanced_van_hove2,
    _cloud_and_core2,
    _speed2,
    _windowed_selected_frames,
)
from .coupled import _distance2, _micro, _mobility, _moments, _scale_at, _windows
from .equivariant import SCALAR, VECTOR, Interaction, geometry, gram, mix, pack, split
from .flow import KNOTS, encode_path, haar, zero_mean
from .model import State, mlp, norm2
from .multiscale import scales
from .neighbors import CUTOFF, gather, radius_graph
from .tensor import _edge_tensor_coupling, _monomial_tensors, _norm, _weights
from .topological import _cage2, _link
from .trajectory import observed
from .triton_messages import FusedOrderMessages, FusedWeightedGather
from .triton_order import HAS_TRITON, FusedOrderFeatures, FusedPairEntropy, _pair_entropy_fwd_ref
from .universal import _atoms_from_geometry


def _pair_entropy(r, w, idx, grid):
    """Piaggi–Parrinello pair entropy in spacing units and its one-hop average."""
    with torch.autocast(r.device.type, enabled=False):
        r, w, grid = r.float(), w.float(), grid.float()
        if HAS_TRITON and r.is_cuda:
            s2 = FusedPairEntropy.apply(r, w, grid)
        else:
            s2 = _pair_entropy_fwd_ref(r, w, grid)
        s2_bar = FusedWeightedGather.apply(s2, idx, _weights(w).unsqueeze(-1))
        return s2, s2_bar


def _universal_order_features(dr, r, w, idx, grid, *, only_node=False):
    """Return edge scalars, tangent vectors, site scalars and the ten order coordinates."""
    with torch.autocast(dr.device.type, enabled=False):
        dr, r, w, grid = dr.float(), r.float(), w.float(), grid.float()
        if HAS_TRITON and dr.is_cuda:
            edge, steers, node = FusedOrderFeatures.apply(dr, r, w, idx, only_node)
            s2, s2_bar = _pair_entropy(r, w, idx, grid)
            order = torch.cat((-s2, -s2_bar, node[..., 3:6], node[..., 7:8], node[..., 12:]), -1)
            return edge, steers, torch.cat((node, s2, s2_bar), -1), order
        valid = w.squeeze(-1) > 0
        wn = _weights(w)
        zeros, ones = torch.zeros_like(r), torch.ones_like(r)
        z_dir = torch.cat((zeros, zeros, ones), -1)
        u = dr / torch.where(r > 0, r, ones)
        # harmonics normalizes its input again. Coincident atoms have no direction.
        directed = valid.unsqueeze(-1) & (norm2(dr) > 0)
        u_safe = torch.where(directed, u, z_dir)
        edges, nodes, norms, powers = _monomial_tensors(u, wn)
        inv, steers, coarse = _edge_tensor_coupling(u, idx, wn, edges, nodes, powers)
        y6_edge = harmonics(u_safe, degrees=(6,)).float() * directed
        q6 = (wn.unsqueeze(-1) * y6_edge).sum(-2)
        q6_norm = _norm(q6)
        coarse6 = _norm((wn.unsqueeze(-1) * gather(q6, idx)).sum(-2))

        unit = [node / _norm(node) for node in nodes] + [q6 / q6_norm]
        coh = torch.cat(
            [(y.unsqueeze(-2) * gather(y, idx)).sum(-1, keepdim=True) for y in unit], -1
        ) * valid.unsqueeze(-1)
        coh2 = coh.square()
        bar_c = (wn.unsqueeze(-1) * coh).sum(-2)
        bar_c2 = (wn.unsqueeze(-1) * coh2).sum(-2)
        s2, s2_bar = _pair_entropy(r, w, idx, grid)
        edge_inv = torch.cat((inv, coh, coh2), -1)
        node_inv = torch.cat((norms, coarse, q6_norm, coarse6, bar_c, bar_c2, s2, s2_bar), -1)
        order_vec = torch.cat((-s2, -s2_bar, coarse, coarse6, bar_c2), -1)
        return edge_inv, steers, node_inv, order_vec


class RadialFiltersN(nn.Module):
    def __init__(self, in_features, bands=12, width=32):
        super().__init__()
        self.centers = nn.Parameter(torch.linspace(0, CUTOFF, bands))
        self.precision = nn.Parameter(torch.full((bands,), math.log((bands - 1) / CUTOFF)))
        self.read = mlp(bands + in_features, width, 8)

    def forward(self, features):
        delta = (features[..., :1] - self.centers) * self.precision.exp()
        return self.read(torch.cat((features, (-delta.square()).exp()), -1))


class UniversalOrderInteraction(Interaction):
    def __init__(self, *, observation=False):
        super().__init__()
        self.observation = observation
        if observation:
            self.embedding = mlp(4, 48, SCALAR)
            self.mix = nn.Linear(2, VECTOR, bias=False)
        self.register_buffer("s2_grid", torch.linspace(0.55, 1.28, 24))
        self.filter = RadialFiltersN(in_features=4 + 14)
        self.inv_norm = nn.LayerNorm(14)
        self.node_norm = nn.LayerNorm(18)
        self.combine = nn.Linear(8 * 4, VECTOR, bias=False)
        self.combine_steer = nn.Linear(8 * 3, VECTOR, bias=False)
        nn.init.zeros_(self.combine_steer.weight)
        channels = SCALAR + 18 + 8 * 16 + 18 * 18 + 8
        self.fuse = nn.Sequential(nn.LayerNorm(channels), mlp(channels, 128, SCALAR + 18 * VECTOR))

    def _messages(self, dr, r, w, idx, v, sent, transport, edge_inv, steers):
        with torch.autocast(dr.device.type, enabled=False):
            steer_scale = torch.rsqrt(
                steers.unflatten(-1, (3, 3)).square().mean((0, 1, 2, 4)) + 1e-6
            ) * 0.5
        first, _, last = self.filter.read
        # A zero tile from geometry has zero envelope derivative at every slot.
        return FusedOrderMessages.apply(
            dr, r, w, idx, v, sent, transport, edge_inv, steers, steer_scale,
            self.inv_norm.weight, self.inv_norm.bias, self.filter.centers, self.filter.precision,
            first.weight, first.bias, last.weight, last.bias, skip_zero_w=True,
        )

    def forward(self, q, v, d, h, context, fast, return_geometry=False):
        if self.observation:
            physical = torch.stack((v, d), -2)
            h = pack(self.embedding(gram(physical)).float(), mix(self.mix, physical))
        scalar, memory = split(h)
        local = torch.cat((memory, v.unsqueeze(-2), d.unsqueeze(-2)), -2)
        sent = self.send(torch.cat((scalar, gram(local)), -1)).float()
        transport = mix(self.vector_send, local)
        idx, over = radius_graph(q, fast)
        with torch.autocast(q.device.type, enabled=False):
            dr, r, w = geometry(q.float(), idx)
            edge_inv, steers, node_inv, _ = _universal_order_features(dr, r, w, idx, self.s2_grid)
            node_msg = self.node_norm(node_inv)
        args = dr, r, w, idx, v, sent, transport, edge_inv, steers
        if q.is_cuda and not HAS_TRITON and torch.is_grad_enabled():
            # Only the PyTorch fallback materializes the per-edge activations.
            summed = checkpoint(self._messages, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            summed = self._messages(*args)
        scalar_msg = summed[..., :16].flatten(-2)
        vec_msg = mix(self.combine, summed[..., 16:28].reshape(*q.shape[:2], 8 * 4, 3))
        vec_msg = vec_msg + mix(self.combine_steer, summed[..., 28:].reshape(*q.shape[:2], 8 * 3, 3))
        basis = torch.cat((local, vec_msg), -2)
        invariants = torch.cat(
            (scalar, node_msg, scalar_msg, gram(basis), context.expand(-1, q.size(1), -1)), -1
        )
        s, c = self.fuse(invariants).float().split((SCALAR, VECTOR * 18), -1)
        vector = (c.unflatten(-1, (VECTOR, 18)) @ basis).float()
        with torch.autocast(q.device.type, enabled=False):
            vector = vector * torch.rsqrt(1 + vector.square().mean((-1, -2), keepdim=True))
        if return_geometry:
            return pack(s, vector), over, idx, w
        return pack(s, vector), over


class UniversalOrderAtom(BalancedAtom):
    version = "2.1"
    transition = "atom.order.1"

    def _build_decoder(self):
        super()._build_decoder()
        del self.draft, self.base, self.common
        self.current = UniversalOrderInteraction(observation=True)
        self.proposed = UniversalOrderInteraction()
        local = 2 * SCALAR + 8
        self.sub_draft = nn.Sequential(nn.LayerNorm(local), mlp(local, 96, 2 * 18))
        self.sub_base = nn.Linear(28, VECTOR, bias=False)
        self.sub_half = nn.Sequential(nn.LayerNorm(96), mlp(96, 96, 4 * VECTOR))
        with torch.no_grad():
            for last in (self.sub_draft[-1][-1], self.sub_half[-1][-1]):
                last.weight.mul_(last.in_features**-0.5)
                last.bias.zero_()

        self.register_buffer("s2_grid", torch.linspace(0.55, 1.28, 24))
        self.register_buffer("order_scale", torch.tensor([1.0] * 2 + [0.15] * 4 + [0.20] * 4))
        generator = torch.Generator(device="cpu").manual_seed(21021)
        projection = torch.randn(21, 32, generator=generator, device="cpu")
        self.register_buffer("joint_proj", F.normalize(projection, dim=0))

    def _substep_05ps(self, q, v, d, h_in, ctx, sites, scale_q):
        """Predict two 25 fs knots with one observation and one midpoint evaluation."""
        a, bad1 = self.current(q, v, d, h_in, ctx, self.fast)
        u0, v0 = split(h_in)
        u1, v1 = split(a)
        motion = (v.unsqueeze(-2), d.unsqueeze(-2))
        base1 = self.read_basis(torch.cat((v0, v1, *motion), -2))
        w_draft = self.sub_draft(torch.cat((u0, u1, sites), -1)).float()
        raw = zero_mean((w_draft.unflatten(-1, (2, 18)) @ base1).float())
        sx, sv, _ = self.units.unbind()
        v_in = zero_mean(v) / KNOTS
        dx_d = raw[:, :, 0] + v_in * (STEP_PS * sv / sx)
        v_d = raw[:, :, 1] + v_in
        q_25 = (q + dx_d * scale_q).remainder(1)
        scale_d = (sx / sv) / (STEP_PS / KNOTS)
        b, bad2, idx, w = self.proposed(
            q_25, v_d * KNOTS, dx_d * scale_d, a, ctx, self.fast, return_geometry=True
        )
        h_out = self.memory(h_in, a, b)
        u2, v2 = split(b)
        um, vm = split(h_out)
        nodes = torch.cat((u0, u1, u2, um), -1)
        scalar = self.cond(torch.cat((nodes, sites), -1)).float()
        full = self.read_basis(
            torch.cat((vm, v1, v2, *motion, dx_d.unsqueeze(-2), v_d.unsqueeze(-2)), -2)
        )
        basis = self.read_basis(mix(self.sub_base, full))
        delta = (self.sub_half(scalar).unflatten(-1, (4, VECTOR)) @ basis).float()
        dx_a, dx_b = zero_mean(dx_d.unsqueeze(-2) + delta[:, :, :2]).unbind(-2)
        v_a, v_b = zero_mean(v_d.unsqueeze(-2) + delta[:, :, 2:]).unbind(-2)
        q_next = (q + (dx_a + dx_b) * scale_q).remainder(1)
        state = (q_next, v_b * KNOTS, dx_b * scale_d, h_out)
        half = torch.stack((dx_a, dx_b, v_a, v_b), -2)
        return state, half, (scalar[..., :64], basis, idx, w), nodes, bad1 | bad2

    def condition(self, s):
        ctx = self.context(s)
        sites = ctx.expand(-1, s.q.size(1), -1)
        sx, sv, _ = self.units.unbind()
        scale_q = s.rms * (sx / sv) / s.length
        mid, half1, flow_mid, nodes1, bad1 = self._substep_05ps(
            s.q, s.v, s.dx, s.h, ctx, sites, scale_q
        )
        q, v, d, h = mid
        # Keep the direct memory Jacobian diagonal across both writes. The physical
        # midpoint is a new observation, while h and both knot losses remain live.
        end, half2, _, nodes2, bad2 = self._substep_05ps(
            q.detach(), v.detach(), d.detach(), h, ctx, sites, scale_q
        )
        dx1, v1 = half1.chunk(2, -2)
        dx2, v2 = half2.chunk(2, -2)
        knots = torch.cat((torch.cat((dx1, dx2), 2), torch.cat((v1, v2), 2)), -1)
        common = haar(knots).unflatten(-1, (2, 3)).flatten(2, 3)
        scalar, basis, idx, w = flow_mid
        w = w / w.sum(-2, keepdim=True).clamp_min(1e-12)
        box_feat = torch.cat(((nodes1 + nodes2).mean(1, keepdim=True) * 0.5, ctx), -1)
        cond = (scalar, basis, idx, w, common, half1, box_feat)
        return cond, end[3], bad1 | bad2

    def _match_replicas(self, s, path, noise, t, motion_only, replicas):
        if not motion_only or replicas is None or replicas < 2 or len(path) % replicas:
            raise ValueError("Expected grouped replicas and archive-only volume")
        starts = State(*(z[::replicas] for z in s))
        unique, _, bad = self.condition(starts)
        cond = tuple(z.repeat_interleave(replicas, dim=0) for z in unique)

        # Only the condition is shared. Keep each fork's target, noise and flow time.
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


def _order_chunk(q, v, length, fast, grid):
    idx, over = radius_graph(q, fast)
    dr, r, w = geometry(q, idx)
    atoms, density = _atoms_from_geometry(v, length, idx, dr, r, w, _link)
    order = _universal_order_features(dr, r, w, idx, grid, only_node=True)[-1]
    return atoms, density, order, over


def _joint_stability2(o, anchors, lag, projection):
    """Match order and its change on the same atoms as the unwrapped displacements."""
    initial = o[:, :-lag]
    dr2 = (anchors[:, lag:] - anchors[:, :-lag]).square().sum(-1)
    md_scale = dr2.chunk(3)[2].mean((-1, -2), keepdim=True).detach() + 0.05**2
    scale = md_scale.repeat(3, 1, 1)
    log_m = (dr2 / scale + 0.05).log() / 0.50

    s_score = initial.mean(-1)
    z = (s_score - s_score.mean(-1, keepdim=True)) / (
        s_score.std(-1, keepdim=True, unbiased=False) + 0.25
    )

    def mobility(weight):
        msd = (weight * dr2).sum(-1) / (weight.sum(-1) + 10.0)
        f = (msd / scale.squeeze(-1) + 0.05).log() / 0.35
        return _distance2(f.unsqueeze(-1))

    cond_mob = 0.5 * (mobility(torch.sigmoid(z - 0.5)) + mobility(torch.sigmoid(-(z + 0.5))))
    joint = torch.cat((initial, o[:, lag:] - initial, 2.0 * log_m.unsqueeze(-1)), -1)
    proj = (joint @ projection).sort(dim=-2).values
    jsw = _distance2(proj.flatten(-2))
    return 0.5 * (cond_mob + jsw)


def _environment_distances(model, path, truth, origin, disp):
    q, v, length, stride = _windowed_selected_frames(path, truth, origin)
    flat = [x.flatten(0, 1) for x in (q, v, length)]
    chunk = min(32, max(1, 65536 // q.size(2)))
    replay = torch.is_grad_enabled() and len(flat[0]) > chunk and any(x.requires_grad for x in flat)
    chunks = []
    for frames in zip(*(x.split(chunk) for x in flat), strict=True):
        args = (*frames, model.fast, model.s2_grid)
        if replay:
            result = checkpoint(_order_chunk, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            result = _order_chunk(*args)
        chunks.append(result)
    atoms, density, order, errors = zip(*chunks, strict=True)
    cloud, core = _cloud_and_core2(model, torch.cat(atoms), torch.cat(density), q.shape[:2], stride)
    o = torch.cat(order).unflatten(0, q.shape[:2]) / model.order_scale
    return cloud, core, _order_distance2(model, o, disp, stride), torch.stack(errors).any()


def _order_distance2(model, o, disp, stride):
    o_sorted = o.sort(dim=-2).values
    dist_ord = _distance2(o_sorted.flatten(-2))
    n = o.size(-2)
    growth = torch.cat(
        [o_sorted[..., -max(1, n // k) :, :].mean(-2) for k in (1, 4, 10, 40)], -1
    )
    growth_terms = [_distance2(growth * 1.5)]
    stab_terms = []
    anchors = disp[:, 1::stride]
    lag = 1
    while lag < o.size(1):
        growth_terms.append(_distance2((growth[:, lag:] - growth[:, :-lag]) * 2.5))
        stab_terms.append(_joint_stability2(o, anchors, lag, model.joint_proj))
        lag *= 2
    growth_ord = torch.stack(growth_terms).mean(0)
    joint_stab2 = torch.stack(stab_terms).mean(0) if stab_terms else torch.zeros_like(dist_ord)
    return dist_ord + growth_ord + joint_stab2


def universal_order_score(model, path, truth, origin):
    """One energy score on motion, local environments and order over time."""
    with torch.autocast(path.device.type, enabled=False):
        path, truth, origin = path.float(), truth.float(), origin.float()
        steps = path.size(1)
        idx, over = radius_graph(origin[:, :-1, :3] / origin[:, -1:, :1], model.fast)
        dx, v, dl = observed(truth)
        micro = _micro(model, path, dx, v, dl, idx)
        motion = torch.cat((path[..., :3], dx))
        strain = torch.cat((path[:, :, :1, 6:], dl))
        kin = [_distance2(_moments(torch.cat((path[..., 3:6], v))) / model.speed_rms)]
        for k in scales(steps):
            mob = _mobility(_windows(motion, k), _windows(strain, k))
            kin.append(_distance2(mob / _scale_at(model.mob_units, k)))
        kin2 = torch.stack(kin).mean(0)
        speed2 = _speed2(path, v)
        disp = F.pad(motion.cumsum(1), (0, 0, 0, 0, 1, 0))
        vh2 = _balanced_van_hove2(disp)
        cage2, over_cage = _cage2(disp, path, truth, origin, model.fast)
        transport2 = 0.5 * (vh2 + 0.5 * cage2)
        cloud2, core2, order2, over_cloud = _environment_distances(model, path, truth, origin, disp)
        total = (
            min(1.0, 4.0 / steps) * micro.square()
            + 0.35 * kin2
            + cloud2
            + 0.75 * speed2
            + core2
            + 0.75 * transport2
            + 2.00 * order2
        )
        d1, d2, spread = (total + 1e-10).sqrt().mean(0).unbind()
        fit = 0.5 * (d1 + d2)
        return torch.stack((fit - 0.5 * spread, fit, spread)), over | over_cloud | over_cage
