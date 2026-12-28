"""Atom 1.8. Ballistic motion, simplicial links and time-resolved transport."""

from functools import partial

import torch
from torch.nn import functional as F

from . import STEP_PS
from .coupled import (
    K_SLOW,
    CoupledAtom,
    _distance2,
    _micro,
    _mobility,
    _moments,
    _scale_at,
    _windows,
)
from .equivariant import geometry
from .flow import KNOTS, zero_mean
from .multiscale import scales
from .neighbors import CUTOFF, gather, radius_graph, spacing
from .trajectory import observed
from .universal import (
    D_ATOM,
    N_BANDS,
    UniversalAtom,
    _atom_chunk,
    _atom_chunks,
    _cloud_distance2,
    _mag_w2,
    _polar_loss,
)

K_LINK = 14
K_CAGE = 12
D_TOPO = 4
D_ATOM_18 = D_ATOM + D_TOPO
SW_SLICES_18 = D_ATOM_18 + 32
CLOUD_OBS_18 = N_BANDS * D_ATOM_18 + 1


def _nearest(dr, r, valid, limit):
    # A finite padding distance keeps powers and their derivatives finite.
    distances = r.squeeze(-1).masked_fill(~valid, CUTOFF * 4.0)
    rk, slots = distances.topk(min(limit, distances.size(-1)), dim=-1, largest=False)
    mask = valid.gather(-1, slots).float()
    vectors = dr.gather(-2, slots.unsqueeze(-1).expand(-1, -1, -1, 3))
    return rk, slots, mask, vectors


def _link(dr, r, w, valid):
    rk, slots, mask, uk = _nearest(dr, r, valid, K_LINK)
    wk = w.squeeze(-1).gather(-1, slots)
    scale = rk[..., :6].mean(-1, keepdim=True).clamp_min(0.25)
    nu = mask * wk / (1.0 + (rk / (1.30 * scale)).pow(6))
    dab = ((uk.unsqueeze(-2) - uk.unsqueeze(-3)).square().sum(-1) + 1e-8).sqrt()
    off_diag = 1.0 - torch.eye(rk.size(-1), device=dr.device, dtype=dab.dtype)
    root = (nu + 1e-12).sqrt() * mask
    a = off_diag * (root.unsqueeze(-1) * root.unsqueeze(-2)) / (
        1.0 + (dab / (1.25 * scale.unsqueeze(-1))).pow(6)
    )
    a2 = a @ a
    squared = a * a
    # Subtract walks that use the same intermediate vertex twice.
    distinct = (a2.square() - squared @ squared).clamp_min(0.0)
    vertices = nu.sum(-1) + 1e-4
    edges = 0.5 * a.sum((-1, -2))
    triangles = (a2 * a).sum((-1, -2)) / 6.0
    squares = (off_diag * (1.0 - a) * distinct).sum((-1, -2)) / (4.0 * vertices)
    return torch.stack(
        (2.0 * edges / vertices, triangles / vertices, squares, vertices - edges + triangles),
        -1,
    )


def topological_atoms(q, v, length, fast=True):
    """Compute both sets of invariants on one periodic graph per chunk."""
    return _atom_chunks(q, v, length, fast, partial(_atom_chunk, link=_link))


class TopologicalAtom(UniversalAtom):
    version = "1.8"
    transition = "atom.topological.1"
    _atoms = staticmethod(topological_atoms)

    def _build_decoder(self):
        super()._build_decoder()
        with torch.no_grad():
            self.draft[-1][-1].bias.zero_()
        generator = torch.Generator(device="cpu").manual_seed(1801)
        extra = torch.randn(D_ATOM_18, SW_SLICES_18 - D_ATOM_18, generator=generator, device="cpu")
        self.sw_proj = torch.cat((torch.eye(D_ATOM_18, device="cpu"), F.normalize(extra, dim=0)), 1)
        self.atom_mean = torch.zeros(D_ATOM_18)
        self.atom_rms = torch.ones(D_ATOM_18)
        self.cloud_rms = torch.ones(CLOUD_OBS_18)
        del self.slow_basis
        self.register_buffer("slow_basis", torch.eye(CLOUD_OBS_18, K_SLOW))

    def _draft_motion(self, s, weights, base1):
        raw = CoupledAtom._draft_motion(self, s, weights, base1)
        v_inertia = (zero_mean(s.v) / KNOTS).unsqueeze(-2)
        sx, sv, _ = self.units.unbind()
        # Decoding multiplies each increment by rms * (sx / sv) / length.
        dx_inertia = v_inertia * (STEP_PS * sv / sx)
        return torch.cat(
            (zero_mean(raw[:, :, :2] + dx_inertia), zero_mean(raw[:, :, 2:] + v_inertia)), -2
        )

    @staticmethod
    def _displacement_losses(common, mean_path, draft, true_raw):
        total = _polar_loss(common[:, :, 0], mean_path[:, :, 0]).mean((0, 1))
        details = (common[:, :, 2::2] - mean_path[:, :, 2::2]).square().mean((0, 1, 3))
        pred, target = draft[:, :, :2], true_raw[:, :, :2, :3]
        draft_dx = 0.5 * (
            _polar_loss(pred, target).mean() + _mag_w2(pred.sum(-2), target.sum(-2)).mean()
        )
        return torch.cat((total.unsqueeze(0), details)), draft_dx


def _van_hove2(disp):
    """Compare self-displacement distributions in linear and log distance."""
    steps = disp.size(1) - 1
    terms = []
    for k in scales(steps):
        stride = max(1, (steps - k) // 15)
        starts = torch.arange(0, steps - k + 1, stride, device=disp.device)[:16]
        dr = disp[:, starts + k] - disp[:, starts]
        radii = (dr.square().sum(-1) + 1e-6).sqrt().sort(dim=-1).values
        md = radii.chunk(3)[2].detach()
        sigma = (md.square().mean((-1, -2), keepdim=True) + 0.05**2).sqrt()
        linear = _distance2(radii / sigma.repeat(3, 1, 1))
        log = _distance2((radii + 0.1).log())
        terms.append(0.5 * (linear + log))
    return torch.stack(terms).mean(0)


@torch.no_grad()
def _initial_cages(path, truth, origin, anc, fast):
    """Freeze neighbor identities and physical bonds at all starting anchors."""
    l0 = origin[:, None, -1:, :1].repeat(2, 1, 1, 1)
    q0 = origin[:, None, :-1, :3].repeat(2, 1, 1, 1) / l0
    length = l0 * path[:, :, :1, 6:].cumsum(1).exp()
    dq = (path[..., :3] / length).cumsum(1)
    sim = (q0 + F.pad(dq, (0, 0, 0, 0, 1, 0))[:, anc]).remainder(1)
    md = truth[:, anc]
    cell = md[:, :, -1:, :1]
    q = torch.cat((sim, md[:, :, :-1, :3] / cell))
    lengths = torch.cat((torch.cat((l0, length), 1)[:, anc], cell))
    starts = q[:, :-1].flatten(0, 1)
    n = starts.size(1)
    idx, over = radius_graph(starts, fast)
    dr, r, _ = geometry(starts, idx)
    valid = idx != torch.arange(n, device=q.device)[None, :, None]
    _, slots, mask, bonds = _nearest(dr, r, valid, K_CAGE)
    shape = (len(q), len(anc) - 1)
    neighbors = idx.gather(-1, slots).unflatten(0, shape)
    mask = mask.unflatten(0, shape)
    r0 = bonds.unflatten(0, shape) * (spacing(n) * lengths[:, :-1].unsqueeze(-2))
    norm = (r0.square().sum(-1) + 1e-8).sqrt()
    scale = norm[..., :6].mean(-1, keepdim=True).clamp_min(0.5) * 1.25
    k0 = mask / (1.0 + (norm / scale).pow(4))
    return neighbors, mask, r0, scale, k0, over


def _cage2(disp, path, truth, origin, fast):
    steps = path.size(1)
    if steps <= 16:
        anc = torch.arange(steps + 1, device=path.device)
    else:
        anc = torch.linspace(0, steps, 17, device=path.device).round().long()
    neighbors, mask, r0, scale, k0, over = _initial_cages(path, truth, origin, anc, fast)
    mass = k0.sum(-1).clamp_min(1e-6)
    # Only the reference graph is frozen. Every increment inside a lag receives gradients.
    anchors = disp[:, anc]
    terms = []
    for lag in (1, 2, 4, 8, 16):
        if lag >= len(anc):
            break
        u = anchors[:, lag:] - anchors[:, :-lag]
        count = u.size(1)
        nbr = gather(u.flatten(0, 1), neighbors[:, :count].flatten(0, 1)).unflatten(0, u.shape[:2])
        rt = r0[:, :count] + (nbr - u.unsqueeze(-2))
        norm = (rt.square().sum(-1) + 1e-8).sqrt()
        kt = mask[:, :count] / (1.0 + (norm / scale[:, :count]).pow(4))
        overlap = (k0[:, :count] * kt).sum(-1) / mass[:, :count]
        terms.append(_distance2(overlap.sort(dim=-1).values / 0.15))
    return torch.stack(terms).mean(0), over


def topological_score(model, path, truth, origin):
    """Joint energy score with unwrapped transport inside each pairwise norm."""
    with torch.autocast(path.device.type, enabled=False):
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
        cloud2, over_cloud = _cloud_distance2(model, path, truth, origin)
        disp = F.pad(motion.cumsum(1), (0, 0, 0, 0, 1, 0))
        vh2 = _van_hove2(disp)
        cage2, over_cage = _cage2(disp, path, truth, origin, model.fast)
        transport2 = vh2 + 0.5 * cage2
        total = min(1.0, 4.0 / steps) * micro.square() + kin2 + cloud2 + transport2
        d1, d2, spread = (total + 1e-10).sqrt().mean(0).unbind()
        fit = 0.5 * (d1 + d2)
        return torch.stack((fit - 0.5 * spread, fit, spread)), over | over_cloud | over_cage
