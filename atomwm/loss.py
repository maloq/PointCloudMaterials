"""Free paths with paired energy scores. Every saved frame contributes."""

import torch

from . import STEP_PS
from .model import State, center, norm2
from .neighbors import gather, image, radius_graph, spacing


METRICS = (
    "loss",
    "step",
    "velocity",
    "position",
    "structure",
    "transport",
    "box",
    "clash",
    "overflow",
)


def score(a, b, target):
    # U-statistic for two independent predictions, averaged later over atoms and time.
    def distance(x):
        return (x.square().mean(-1) + 1.0e-6).sqrt()

    return 0.5 * (distance(a - target) + distance(b - target) - distance(a - b))


def radial(q, fast):
    """Piecewise linear radial counts per atom. No PTM or order-parameter supervision."""
    b, n, _ = q.shape
    idx, over = radius_graph(q, fast)
    d = image(gather(q, idx) - q[:, :, None]) / spacing(n)
    r = (d.square().sum(-1) + 1.0e-8).sqrt()
    valid = idx != torch.arange(n, device=q.device, dtype=idx.dtype)[None, :, None]
    clash = ((0.78 - r).relu().square() * valid).sum(-1).mean(-1)
    # Bin 15 is a sink. The last visible bin goes continuously to zero at 1.32.
    loc = ((r - 0.72) * 25).clamp(0, 15)
    left = loc.long()
    fraction = (loc - left) * valid
    bins = torch.zeros((b, n, 17), device=q.device)
    bins.scatter_add_(2, left, valid.float() - fraction)
    bins.scatter_add_(2, left + 1, fraction)
    hist = bins[:, :, :15]
    descriptor = torch.cat((hist.mean(1), hist.square().mean(1) * 0.25), -1)
    return descriptor, clash, over


def loss_block(model, s, truth, origin, age, noise=None):
    """truth includes the previous frame solely to compute supervised displacements."""
    b, t = len(truth), truth.size(1) - 1
    if len(s.q) != 2 * b or age.shape != (t,):
        raise ValueError("Need two free draws and the exact step ages")
    sim = []
    failures = []
    for z, bad in model.rollout(s, t, noise):
        sim.append((z.q, z.v, z.dx, z.length))
        failures.append(bad)
    q, v, d, box_length = (torch.stack(part, dim=1) for part in zip(*sim))
    unit = s.rms[:b, None]
    length = truth[:, :, -1:, :1]
    ref_q = truth[:, :, :-1, :3] / length
    ref_v = center(truth[:, 1:, :-1, 3:]) / unit
    ref_d = center(image(ref_q[:, 1:] - ref_q[:, :-1])) * length[:, 1:] / (unit * STEP_PS)
    ref_l = length[:, 1:]
    ref_q = ref_q[:, 1:]
    all_q = torch.cat((q, ref_q), 0)
    all_d = torch.cat((d, ref_d), 0)
    all_v = torch.cat((v, ref_v), 0)
    rdf, clash, over = radial(all_q.flatten(0, 1), model.fast)
    origin_q = origin[:, None, :-1, :3] / origin[:, None, -1:, :1]
    origin_v = center(origin[:, None, :-1, 3:]) / unit
    shift = image(all_q - origin_q.repeat(3, 1, 1, 1))
    shift = shift * (s.l0[:b, None] / (unit * STEP_PS)).repeat(3, 1, 1, 1)
    speed = norm2(all_v)
    move = norm2(all_d)
    motion = torch.cat(
        (
            move,
            move.square() * 0.2,
            speed / 3,
            speed.square() / 15,
            (all_v * all_d).sum(-1, keepdim=True),
            (all_v * origin_v.repeat(3, 1, 1, 1)).sum(-1, keepdim=True) / 3,
            norm2(shift).log1p(),
        ),
        -1,
    ).mean(-2)
    recent = (1 + 3 * torch.exp(-(age - 1) / 2))[None, :, None]
    step = (score(*all_d.chunk(3)) * recent).mean()
    velocity = (score(*all_v.chunk(3)) * recent).mean()
    pos = (score(*shift.chunk(3)) / age[None, :, None].sqrt()).mean()
    structure = score(*rdf.view(3 * b, t, -1).chunk(3)).mean()
    transport = score(*motion.chunk(3)).mean()
    box = score(
        *((box_length / ref_l.repeat(2, 1, 1, 1)).log() * 100).chunk(2), torch.zeros_like(ref_l)
    ).mean()
    clash = clash.view(3 * b, t)[: 2 * b].mean()
    total = step + 0.7 * velocity + 0.6 * pos + 2 * structure + transport + 0.3 * box + 40 * clash
    failed = torch.stack([*failures, over]).any()
    stats = torch.stack((total, step, velocity, pos, structure, transport, box, clash, failed))
    return z, stats


def start(model, history, species):
    s = model.initialize(history, species)
    return State(*(torch.cat((x, x)) for x in s))
