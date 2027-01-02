"""Single-parent restarts. The engine owns its potential, units and restart RNG."""
import math
from typing import NamedTuple

import torch

from .spatial import deposit_tsc, gather_tsc, image, observe_frame, radius_graph, structural_descriptors

MODE_NVT = 1
GUIDANCE_ARMS = ("unguided_md", "liquid_target", "predicted_field", "true_future_field")


def _restart(md, q, v, box, types, seed=None):
    args = [x.detach().to("cpu", copy=True).unsqueeze(0) for x in (q, v, box)]
    if types is not None:
        args.append(torch.as_tensor(types).cpu())
    if seed is not None:
        try:
            md.set_state(*args, seed=int(seed))
            return
        except TypeError:
            pass
    md.set_state(*args)


def _nvt(temperature):
    return dict(mode=MODE_NVT, temp_start=float(temperature), tau_t=.1)


def cage_diffusivity(q, box):
    """Log reduced displacement over 16 saved intervals, unwrapped before summing."""
    if len(q) < 17 or len(box) < 17:
        raise ValueError("The complete 1.6 ps prefix is required")
    relative = q[:17] / box[:17, None]
    displacement = image(relative.diff(dim=0)).sum(0) * box[0]
    reduced = (displacement - displacement.mean(0)) / (box[0].prod() / q.size(1)).pow(1/3)
    return reduced.square().sum(-1).mean().clamp_min(1e-20).log()


def probe_softness(md, q, v, box, temperature, types=None):
    """Log kinetic energy / bulk stiffness energy. Pressures in bar, energies in eV."""
    x, u, sides = q[16], v[16], box[16]
    pressures = []
    for strain in (0., -.015, .015):
        length = sides * (1 + strain)
        _restart(md, x * (1 + strain), u, length, types)
        if not strain:
            kinetic = torch.as_tensor(md.get_state()["ke"]).to(x).mean()
        md.step_block(200, **_nvt(temperature))
        st = md.get_state()
        if "press_xyz" in st:
            pressure = torch.as_tensor(st["press_xyz"]).to(x).mean() / 1602176.634
        else:
            virial = torch.as_tensor(md.eval_forces()[2]).to(x).mean()
            pressure = (virial + 2 * torch.as_tensor(st["ke"]).to(x).mean() / 3) / length.prod()
        pressures.append(pressure)
    zero, compressed, expanded = pressures
    slope = ((compressed - zero) + (zero - expanded)) / .03
    return (kinetic / (slope.abs() * sides.prod()).clamp_min(1e-12)).log()


class ControlCalibration(NamedTuple):
    mean: torch.Tensor
    scale: torch.Tensor
    intercept: torch.Tensor
    slope: torch.Tensor

    @classmethod
    def fit(cls, probes, cages):
        mean, scale = probes.mean(), probes.std(unbiased=False).clamp_min(1e-6)
        x = cages - cages.mean()
        slope = (x * (probes - mean) / scale).sum() / x.square().sum().clamp_min(1e-12)
        return cls(mean, scale, -slope * cages.mean(), slope)

    def probe(self, probes):
        return (probes - self.mean) / self.scale

    def prefix(self, cages):
        return self.intercept + self.slope * cages


def _check_separation(x, sides):
    q = x / sides[:, None]
    cutoff = 1.3501 * x.size(1)**(1/3) / float(sides.min())
    # Fractional and physical nearest neighbors coincide only for a cubic box.
    index, valid = radius_graph(q, cutoff, 1 if sides.max() == sides.min() else 128)
    delta = image(q[0, index[0]] - q[0, :, None]) * sides
    if (valid[0] & (delta.norm(dim=-1) <= 1.35)).any():
        raise ValueError("Unsafe interatomic distance at MD block boundary")


@torch.enable_grad()
def _guide(x, v, sides, projector, goals, native):
    c, rho, profile = goals
    x = x.detach().requires_grad_()
    qf = x / sides[:, None]
    # Detach TSC stencil weights on s so forces act purely on translation-invariant pair bonds.
    cells_s, _ = deposit_tsc(qf.detach(), structural_descriptors(qf))
    s = (cells_s + .001).log()
    _, d = deposit_tsc(qf, qf.new_zeros(*qf.shape[:-1], 1))
    loss = (projector(s) - c).square().mean(-1) + .25 * (d - rho).square().squeeze(-1)
    loss = loss + .5 * ((s - profile) / projector.sigma_s.clamp_min(.08)).square().mean(-1)
    force = -torch.autograd.grad(.5 * loss.sum(), x)[0].detach().double()
    force = force - force.mean(1, keepdim=True)
    rms = torch.as_tensor(native).double().square().sum(-1).mean().sqrt().to(force)
    f_rms = force.square().sum(-1).mean().sqrt().clamp_min(1e-20)
    err = loss.detach().mean().sqrt().double()
    gain = (.14 * rms).clamp_max(.32) * torch.tanh(err)
    force = force * (gain / f_rms)
    cap = (.35 * rms).clamp_max(.8)
    return (force * (cap / force.norm(dim=-1, keepdim=True).clamp_min(1e-20)).clamp_max(1.)).cpu()


@torch.no_grad()
def guided_md_descent(md, q, v, box, temperature, projector, target=None,
                      arm="predicted_field", types=None, *, seed=None,
                      guided_blocks=160, block_steps=50, relax_steps=2000):
    """Run held pair-bond collective guides and free NVT relaxation from the prefix handoff."""
    if arm not in GUIDANCE_ARMS or (target is None and arm in GUIDANCE_ARMS[2:]):
        raise ValueError("Unknown arm or missing field target")
    x, u, sides = (a[16].to(projector.mu_s) for a in (q, v, box))
    if target is not None:
        length = (target.l_ref * target.log_length.exp()).to(x).reshape(()) * len(x)**(1/3)
        scale = length / sides.prod().pow(1/3)
        x, sides = x * scale, sides * scale
    goals = None
    if arm != "unguided_md":
        if arm == "liquid_target":
            s, rho, th, _ = observe_frame(x[None], u[None], sides[None])
            c = projector(s)
        else:
            c, rho, th = (a.to(x) for a in (target.c, target.rho, target.thermal))
        goals = c, rho, projector.decode(c, rho, th)
    _restart(md, x, u, sides, types, seed=seed)
    for i in range(guided_blocks + 1):
        state = md.get_state()
        pos, vel, lengths = (torch.as_tensor(state[k]).to(x) for k in ("q", "v", "box"))
        if i % 8 == 0 or i == guided_blocks:
            _check_separation(pos, lengths)
        if i < guided_blocks:
            guide = (torch.zeros_like(pos, device="cpu") if goals is None else
                     _guide(pos, vel, lengths, projector, goals, md.eval_forces()[0]))
            md.step_guided(block_steps, guide, **_nvt(temperature))
    md.step_block(relax_steps, **_nvt(temperature))
    state = md.get_state()
    _check_separation(torch.as_tensor(state["q"]).to(x), torch.as_tensor(state["box"]).to(x))
    return state


def rotate_velocities(v, index, angle=math.pi/2, generator=None):
    """Rotate a single species in its zero-momentum subspace."""
    out = v.clone()
    local = v[index].double()
    mean = local.mean(0)
    u = local - mean
    g = torch.randn(u.shape, device=u.device, dtype=u.dtype, generator=generator)
    g = g - g.mean(0)
    g = g - (g * u).sum() / u.square().sum().clamp_min(1e-30) * u
    rotated = u * math.cos(angle) + g * (u.norm() / g.norm().clamp_min(1e-30)) * math.sin(angle)
    out[index] = (mean + rotated).to(v)
    return out


def _patches(q, field):
    if len(q) < 64:
        raise ValueError("Two disjoint patches require at least 64 atoms")
    values = gather_tsc(q[None], field)[0]
    values = (values - values.mean(0)) / values.std(0).clamp_min(1e-8)
    order = values[:, 0].argsort()

    def candidates(anchors, exclude=None):
        dist = image(q[anchors, None] - q).square().sum(-1)
        if exclude is not None:
            dist[:, exclude] = torch.inf
        patches = dist.topk(32, largest=False).indices
        return patches, values[patches].mean(1)

    patches, stats = candidates(order[-128:])
    i = stats[:, 0].argmax()
    hot, ref = patches[i], stats[i]
    patches, stats = candidates(order[~torch.isin(order, hot)][:256], hot)
    low = stats[:, 0].argsort()[:max(1, len(stats)//5)]
    cost = (stats[low, 1:] - ref[1:]).square().sum(1)
    return hot, patches[low[cost.argmin()]], 1.


@torch.enable_grad()
def _patch_pulse(pos, sides, projector, patch_ids, sign, target_rms=None, native=None):
    xx = pos.detach().requires_grad_()
    qf = xx / sides[:, None]
    cells_s, _ = deposit_tsc(qf.detach(), structural_descriptors(qf))
    c1 = sign * projector((cells_s + .001).log())[..., :1]
    c1_atoms = gather_tsc(qf.detach(), c1 - c1.mean())[0, patch_ids, 0]
    loss = .5 * c1_atoms.relu().square().sum()
    grad = torch.autograd.grad(loss, xx)[0].detach().double()
    force = torch.zeros_like(grad)
    local = -grad[0, patch_ids]
    local = local - local.mean(0, keepdim=True)
    l_rms = local.square().sum(-1).mean().sqrt()
    if l_rms < 1e-16:
        local = torch.randn_like(local)
        local = local - local.mean(0, keepdim=True)
        l_rms = local.square().sum(-1).mean().sqrt().clamp_min(1e-20)
    if target_rms is None:
        rms = torch.as_tensor(native).double().square().sum(-1).mean().sqrt().to(force)
        target_rms = (.22 * rms).clamp_max(.5)
    local = local * (target_rms / l_rms)
    force[0, patch_ids] = local
    return force.cpu(), target_rms


@torch.no_grad()
def precursor_surgery(md, q, v, box, temperature, projector, types=None, *,
                      seed=0, protocol=None, forecast_frames=128, pulse_frames=4):
    """Paired structural-pulse and matched-work paths from a pre-nucleation state."""
    x, u, sides = (a.to(projector.mu_s) for a in (q, v, box))
    s, d, th, _ = observe_frame(x[None], u[None], sides[None])
    hot, cold, sign = _patches(x / sides, torch.cat((projector(s)[..., :2], d, th), -1))
    result = dict(hot_ids=hot, cold_ids=cold)
    hot_rmses = []
    sched = protocol or _nvt(temperature)
    for name, ids in (("control", None), ("hot", hot), ("cold", cold)):
        vel = v.double()
        if ids is not None:
            rng = torch.Generator(device=v.device).manual_seed(seed)
            ids_dev = ids.to(v.device)
            groups = ids_dev * 0 if types is None else torch.as_tensor(types, device=v.device).flatten()[ids_dev]
            for group in groups.unique():
                vel = rotate_velocities(vel, ids_dev[groups == group], generator=rng)
        _restart(md, q, vel, box, types, seed=seed)
        frames = []
        for step in range(forecast_frames):
            if ids is not None and step < pulse_frames:
                st = md.get_state()
                pos, lengths = (torch.as_tensor(st[k]).to(x) for k in ("q", "box"))
                if name == "hot":
                    guide, used_rms = _patch_pulse(pos, lengths, projector, hot, sign,
                                                   native=md.eval_forces()[0])
                    hot_rmses.append(used_rms)
                else:
                    # Matched-work perturbation on cold_ids with identical RMS force impulse.
                    guide, _ = _patch_pulse(pos, lengths, projector, cold, -sign,
                                            target_rms=hot_rmses[step])
                md.step_guided(100, guide, **sched)
            else:
                md.step_block(100, **sched)
            state = md.get_state()
            frames.append(tuple(torch.as_tensor(state[k])[0].clone() for k in ("q", "box")))
        result[name] = tuple(torch.stack(series).to(x) for series in zip(*frames))
    return result
