"""Fit on observed trajectories. Validation uses disjoint parents only."""
import math
from typing import NamedTuple

import torch

from .spatial import metric_laplacian, radial_spectral
from .spde import BOX_SCALE, DT_PS, MEMORY_PS, EmergentState, build_library


class FieldPath(NamedTuple):
    s: torch.Tensor       # [parent, time, x, y, z, channel]
    rho: torch.Tensor
    thermal: torch.Tensor
    length: torch.Tensor
    control: torch.Tensor
    n_atoms: int

    def select(self, rows):
        return FieldPath(*(a[rows] for a in self[:-1]), self.n_atoms)

    def initial(self, model, projector):
        return model.initialize(self.rho, self.thermal, projector(self.s[:, :3]), *self[3:])

    def truth(self, start, stop):
        return (torch.cat([a[:, start:stop] for a in self[:3]], -1),
                (self.length[:, start:stop]/self.length[:, :1]).log())


def _features(path, scales):
    x, ell = path
    x = x/scales
    g = x.size(2)
    modes = torch.fft.fftfreq(g, d=1/g, device=x.device).square()
    shell = (modes[:, None, None]+modes[None, :, None]+modes).sqrt().round().long().flatten()
    power = torch.fft.fftn(x, dim=(2, 3, 4), norm="forward").abs().square().flatten(2, 4)
    radial = x.new_zeros(*x.shape[:2], g+1, x.size(-1)).index_add_(2, shell, power)
    # Retain the full path too: phase-blind spectra alone are not characteristic.
    return x, x.mean((2, 3, 4)), x.std((2, 3, 4)), (radial+1e-8).sqrt(), ell/.02


def multiscale_kernel_score(first, second, truth, scales):
    """Unbiased two-draw kernel score (lower is better), including trajectory kernels."""
    def kernel(a, b):
        dist = sum((x-y).square().flatten(2).mean(-1) for x, y in zip(a, b)) / len(a)
        dist = torch.cat((dist, dist.mean(1, True).expand_as(dist)), 1)
        return sum((-dist/s).exp().mean() for s in (.05, .5, 5.)) / 3

    a, b, y = (_features(path, scales) for path in (first, second, truth))
    return 1 + kernel(a, b) - kernel(a, y) - kernel(b, y)


def _states(model, path, c):
    m = [c[:, 0]]
    for x in c[:, :-1].unbind(1):
        m.append(model.remember(m[-1], x))
    ref = path.length[:, :1].expand_as(path.length)
    return EmergentState(path.rho, path.thermal, c, torch.stack(m, 1), (path.length/ref).log(),
                         path.control[:, None].expand(-1, c.size(1), -1), path.n_atoms, ref)


def _windows(states, i):
    width = states.c.size(1)-3
    return EmergentState(*(x if isinstance(x, int) else x[i//width, i%width+2] for x in states))


def _stlsq(gram, ridge=1e-3, threshold=.025):
    # Normal equations in unit-RMS coordinates, target in the final column.
    scale = gram.diag().clamp_min(1e-16).sqrt()
    norm = gram / scale.outer(scale)
    active = gram.diag()[:-1] > 1e-12
    w = scale.new_zeros(len(active))
    for _ in range(len(active)+1):
        x = norm[:-1, :-1][active][:, active]
        x.diagonal().add_(ridge)
        w[active] = torch.linalg.solve(x, norm[:-1, -1][active])
        drop = active & (w.abs() < threshold)
        if not drop.any():
            break
        active[drop] = False
        w[drop] = 0
    return w * scale[-1] / scale[:-1]


@torch.no_grad()
def _warm_start(model, projector, path):
    c = projector(path.s)
    if model.use_memory:
        scores = []
        delta = c[:, 3:]-c[:, 2:-1]
        for t in MEMORY_PS:
            model.memory_ps.fill_(t)
            lag = _states(model, path, c).memory[:, 2:-1] - c[:, 2:-1]
            scores.append((lag*delta).flatten(0, -2).sum(0).square()
                          / lag.square().flatten(0, -2).sum(0).clamp_min(1e-12))
        model.memory_ps.copy_(c.new_tensor(MEMORY_PS)[torch.stack(scores).argmax(0)])
    states = _states(model, path, c)
    dy = (states.fields.diff(dim=1)[:, 2:]/DT_PS).flatten(0, 1)
    de = (states.log_length.diff(dim=1)[:, 2:]/(DT_PS*BOX_SCALE)).flatten(0, 1)
    h = path.n_atoms**(1/3)/c.size(2)
    gram = box = 0
    block = max(1, 65536 // c.size(2)**3)
    for start in range(0, len(dy), block):
        i = torch.arange(start, min(start+block, len(dy)), device=c.device)
        state = _windows(states, i)
        phi, glob = build_library(state, model.use_memory)
        phi[..., 0, :] = metric_laplacian(phi[..., 0, :], h)
        a = torch.cat((phi, dy[i][..., None]), -1).flatten(0, 3).transpose(0, 1).double()
        g = (torch.cat((glob, de[i]), -1)*state.control[:, 1:2]).double()
        gram = gram + a.mT @ a
        box = box + g.T @ g
    model.W.copy_(torch.stack([_stlsq(m) for m in gram]))
    model.box_W.copy_(_stlsq(box, threshold=.005))
    weights = [*model.W, model.box_W]
    residuals = []
    for w, m, n in zip(weights, [*gram, box], [dy[..., 0].numel()]*len(model.W)+[len(de)]):
        vec = torch.cat((w, w.new_tensor([-1]))).double()
        residuals.append(((vec @ m @ vec).clamp_min(0)*DT_PS/n).sqrt())
    residuals[0] *= h / math.sqrt(6)
    residuals[-1] *= BOX_SCALE
    model.b[:, 0].copy_(torch.stack(residuals).clamp(1e-5, 1).expm1().log())


def _refine(model, projector, train, scales, updates, batch_size):
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    mask_w = model.W.ne(0)
    for i in range(updates):
        steps = min((8, 30, 120)[3*i//updates], train.s.size(1)-3)
        ids = torch.randint(len(train.s), (batch_size,), device=train.s.device)
        sample = train.select(ids)
        start = train.select(ids.repeat(2)).initial(model, projector)
        states = list(model.rollout(start, steps))
        fields = torch.stack([x.fields for x in states], 1)
        lengths = torch.stack([x.log_length for x in states], 1)
        obs = projector.observables(fields[..., 2:], fields[..., :1], fields[..., 1:2])
        a, b = zip(obs.chunk(2), lengths.chunk(2))
        loss = multiscale_kernel_score(a, b, sample.truth(3, 3+steps), scales)
        opt.zero_grad()
        loss.backward()
        model.W.grad.mul_(mask_w)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()


def _macro_basis(train, projector):
    z = ((train.s[:, 3:] - projector.mu_s) / projector.sigma_s).flatten(0, -2).double()
    cov = (z.T @ z) / max(1, len(z))
    return torch.linalg.eigh(cov).eigenvectors[:, -4:].to(train.s)


def _macro_summary(s, rho, thermal, ell, projector, scales, basis, n_atoms):
    u_s = ((s - projector.mu_s) / projector.sigma_s) @ basis
    u = torch.cat((u_s, rho / scales[-2], thermal / scales[-1]), -1)
    means = u[..., [0, 1, 2, 3, 5]].mean((-4, -3, -2))
    stds = u.flatten(-4, -2).std(-2, unbiased=False)
    low_k = radial_spectral(u[..., :5], n_atoms)[0].flatten(-4, -2).square().mean(-2).add(1e-8).sqrt()
    return torch.cat((means, stds, low_k, ell / BOX_SCALE), -1)


@torch.no_grad()
def _prune(model, projector, train, valid, scales, draws=8):
    """Autonomous multi-step validation MDL in rank-independent common macro observables."""
    basis = _macro_basis(train, projector)
    tr_ell = (train.length[:, 3:] / train.length[:, :1]).log()
    y_tr = _macro_summary(train.s[:, 3:], train.rho[:, 3:], train.thermal[:, 3:],
                          tr_ell, projector, scales, basis, train.n_atoms)
    m_scale = y_tr.flatten(0, 1).std(0, unbiased=False).clamp_min(.05)
    s_hat_tr = projector.decode(projector(train.s[:, 3:]), train.rho[:, 3:], train.thermal[:, 3:])
    y_hat_tr = _macro_summary(s_hat_tr, train.rho[:, 3:], train.thermal[:, 3:],
                              tr_ell, projector, scales, basis, train.n_atoms)
    proj_var = ((y_tr - y_hat_tr) / m_scale).flatten(0, 1).square().mean(0)

    steps = valid.s.size(1) - 3
    k_hor = min(12, steps)
    checks = torch.unique(torch.linspace(max(0, steps // k_hor - 1), steps - 1,
                                         k_hor, device=valid.s.device).round().long())
    check_list = checks.tolist()
    check_set = set(check_list)
    idx_f = checks + 3
    val_ell = (valid.length[:, idx_f] / valid.length[:, :1]).log()
    y_true = _macro_summary(valid.s[:, idx_f], valid.rho[:, idx_f], valid.thermal[:, idx_f],
                            val_ell, projector, scales, basis, valid.n_atoms) / m_scale
    base = valid.initial(model, projector)
    start = EmergentState(*(a if isinstance(a, int) else a.repeat((draws,) + (1,) * (a.ndim - 1))
                            for a in base))
    b_val = len(valid.s)

    def bits():
        gen = torch.Generator(device=valid.s.device).manual_seed(1729)
        kept = []
        state = start
        for step_idx in range(steps):
            state = model(state, True, generator=gen)
            if step_idx in check_set:
                kept.append(state)
        c_p = torch.stack([x.c for x in kept], 1)
        r_p = torch.stack([x.rho for x in kept], 1)
        t_p = torch.stack([x.thermal for x in kept], 1)
        e_p = torch.stack([x.log_length for x in kept], 1)
        s_p = projector.decode(c_p, r_p, t_p)
        pred = (_macro_summary(s_p, r_p, t_p, e_p, projector, scales, basis, valid.n_atoms)
                / m_scale).view(draws, b_val, len(check_list), -1)
        mu = pred.mean(0)
        var = (pred.var(0, unbiased=False) + proj_var + .05**2).clamp_min(.02**2)
        err = ((y_true * 50).round() * .02 - mu).abs() + .01
        nats = err.square() / var + var.log() + math.log(2 * math.pi * 50**2)
        return math.ceil(float(nats.sum(dtype=torch.double) * (.5 / math.log(2))))

    for w in model.parameters():
        w.mul_(100).round_().div_(100)
    total = bits() + model.structural_bits()
    while True:
        before = total
        for w in (model.W.flatten(), model.box_W, model.b[:, 1:].flatten()):
            for j in w.nonzero().flatten().tolist():
                old = w[j].clone()
                w[j] = 0
                trial = bits() + model.structural_bits()
                if trial < total:
                    total = trial
                else:
                    w[j] = old
        if total == before:
            break
    return dict(B_struct=model.structural_bits(), B_pred=bits(), B_total=total,
                windows=int(b_val * len(check_list)))


def fit_spde(model, projector, train, validation, updates=180, batch_size=4):
    """Ridge/STLSQ, autonomous stochastic refinement, then held-out model selection."""
    if min(train.s.size(1), validation.s.size(1)) < 4:
        raise ValueError("Need a 1.6 ps prefix and at least one subsequent 0.8 ps step")
    scales = torch.cat((projector.sigma_s, train.rho.std()[None], train.thermal.std()[None])).clamp_min(.001)
    _warm_start(model, projector, train)
    _refine(model, projector, train, scales, updates, batch_size)
    return _prune(model, projector, train, validation, scales)
