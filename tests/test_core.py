"""Five core contracts for atomic, temporal and legacy trajectory operators."""
import ast
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import pytest

import lagwm
import phasewm as pw
from phasewm import graph
from phasewm.graph import image
from phasewm.objectives import _box_drift, _cage_ratio
from phasewm.simulate import LEGACY_ROUTING_KEY
from tools.liquid import v70_eval, v83_experiment as experiment
from tools.liquid import v83_hypotheses as hypotheses
from tools.liquid import v90_hmz as hmz
from tools.liquid.v70_eval import load_any_simulator


class _BallisticEngine:
    """Minimal restart engine with exact clock and strict force-label seal."""
    def __init__(self, material, atoms, batches, device, seed):
        self.elapsed_steps = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def set_state(self, q, v, box, types=None):
        self.q, self.v, self.box = q, v, box

    def step_block(self, n, dt, **controls):
        self.q = (self.q + self.v * n * dt) % self.box[:, None]
        self.elapsed_steps += n

    def get_state(self):
        return dict(q=self.q, v=self.v, box=self.box)

    def eval_forces(self):
        raise AssertionError("Trajectory arms must never request force labels")


def _sample(b=2, n=12, **kwargs):
    torch.manual_seed(83)
    model = pw.PhaseOperator(pw.PhaseConfig(hidden=16, **kwargs)).double()
    grid = torch.cartesian_prod(*[torch.arange(3, dtype=torch.double)] * 3)[:n]
    q = 4.0 * grid + 1.0 + 0.3 * torch.rand(b, n, 3, dtype=torch.double)
    v = torch.randn_like(q)
    s = model.initialize(q, v - v.mean(1, True), 12.0, torch.arange(n) % 2, force_scale=0.003)
    eps = q.new_empty(b, n + 1, model.noise_width).normal_()
    return model, s, eps


def test_clean_boundaries_and_label_seal():
    forbidden = ("atomwm", "fibwm", "hypowm", "cleanwm")
    for file in Path(pw.__file__).parent.glob("*.py"):
        src = file.read_text(encoding="utf-8").lower()
        for word in (*forbidden, "lagwm", "gpu_labels", "q4", "q6", "harmonic", ".mass"):
            assert word not in src, (file.name, word)
    for module, allowed in ((v70_eval, {"measure", "ttt40"}),
                            (experiment, {"sealed_evaluation"}), (hmz, {"sealed_evaluation"}),
                            (hypotheses, {"_label_al_trajectories", "_ttt88_row"})):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imports = {n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                   and "gpu_labels" in ast.unparse(n)}
        sealed = {n for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef) and fn.name in allowed
                  for n in ast.walk(fn)}
        assert imports and imports <= sealed
    script = Path(hmz.__file__).with_name("run_v90_hmz_overnight.sh").read_bytes()
    assert b"\r" not in script and b"RUN_ROOT=$OUT_ROOT/v100" in script

    from phasewm.mdl import vector_bits
    for d in (1, 2, 3):
        q = torch.cartesian_prod(*[torch.arange(-16, 17)]*d).reshape(-1, d)
        assert (2.**-vector_bits(q)).sum() <= 1
    table = torch.tensor([[0., 0.], [1., 0.], [-1., 2.]])
    assert vector_bits(table).tolist() == [1, 6, 9]
    bits = pw.hypothesis_mdl_bits(table, 1., 6)
    assert bits["dict_bits"] == 16 and bits["hypothesis_bits"] == 16+6*np.log2(3)


@torch.no_grad()
def test_phasewm_symmetries_reversibility_and_code_absorption():
    from phasewm.hierarchy import _features, shell_stencil

    model, s, eps = _sample(multi_law=True, use_memory=False)
    z = pw.bounded_code(torch.randn(2, model.cfg.z_law_dim, dtype=s.q.dtype)*.1)
    zero = torch.zeros_like(z)
    assert "code_origin" in dict(model.named_buffers()) and model.code_origin.count_nonzero() == 0
    assert all(isinstance(head, pw.BasisLinear) for head in
               (model.field.read, model.field.energy, model.field.local, model.box))
    assert not hasattr(model.field, "log_core")
    assert all(x.count_nonzero() == 0 for x in model.predict_mechanics(s, zero))
    env = s.q.new_zeros(2, 8)
    assert model.field(s, env, zero).dissipative.count_nonzero() == 0
    assert model.field(s, env, z).dissipative.norm() > 0
    summary = torch.randn(2, 41, dtype=s.q.dtype)
    assert model._box_params(summary, zero, 12, pw.STEP_PS)[0].count_nonzero() == 0
    assert model._box_params(summary, z, 12, pw.STEP_PS)[0].norm() > 0
    assert model.step(s, pw.ProtocolControl(), eps*0, zero).dl.count_nonzero() == 0

    p = pw.ProtocolControl(mode=0)
    model.field.local.weight.zero_()
    model.field.local.bias.zero_()

    # Conservative K=10 OBABO time-reversibility & skin_rebuild=3 exactness
    end = model.step(s, p, noise=eps * 0.0, z_law=z)
    rev = model.step(end._replace(v=-end.v), p, noise=eps * 0.0, z_law=z)
    torch.testing.assert_close(image(rev.q - s.q), torch.zeros_like(s.q), atol=1e-12, rtol=0)
    torch.testing.assert_close(rev.v, -s.v, atol=1e-11, rtol=0)

    # O(3) reflection + atom permutation equivariance & Newton 3rd-law momentum conservation
    rot = torch.linalg.qr(torch.randn(3, 3, dtype=s.q.dtype)).Q
    rot[:, 0].neg_()
    perm = torch.randperm(s.q.size(1))
    s_loc = s._replace(q=0.42 + 0.16 * s.q)
    s_rot = s_loc._replace(q=(s_loc.q[:, perm] @ rot).remainder(1),
                           v=s_loc.v[:, perm] @ rot, types=s_loc.types[:, perm])
    eps_rot = eps.clone()
    eps_rot[:, :-1] = (eps[:, perm].unflatten(-1, (-1, 3)) @ rot).flatten(-2)
    a, b = model.step(s_loc, p, eps, z), model.step(s_rot, p, eps_rot, z)
    torch.testing.assert_close(b.v, a.v[:, perm] @ rot, atol=1e-10, rtol=1e-10)
    forces, _, _ = model.predict_mechanics(s_loc, z)
    assert forces.norm() > 0 and forces.sum(1).abs().max() < 1e-12
    cfg = pw.PhaseConfig(cutoff=.45)
    fabric = graph.structural_channels(s_loc.q, cfg)[..., 17:]
    assert fabric.shape == (2, 12, 6) and fabric.min() >= 0 and (fabric.amax((0, 1)) > 0).all()
    torch.testing.assert_close(graph.structural_channels(s_rot.q, cfg)[..., 17:], fabric[:, perm],
                               atol=1e-11, rtol=1e-11)

    high_mod = pw.PhaseOperator(pw.PhaseConfig(hidden=12, multi_law=True, rank=8, mod_gain=4., use_memory=False)).double()
    z_hi = z.clone()
    out_hi = high_mod.step(s_loc, p, eps, z_hi)
    high_mod.absorb_code_(z_hi.mean(0), z_hi)
    torch.testing.assert_close(high_mod.step(s_loc, p, eps, z_hi), out_hi, atol=0, rtol=0)

    hierarchy = pw.HMZPhaseWM(e0=model).double()
    controls = pw.ProtocolControl().features(2, dtype=s.q.dtype)
    assert [pw.grid_cells(n) for n in (12, 32, 1024, 2048, 16384)] == [4, 4, 6, 8, 16]
    assert pw.grid_cells(2048, 32) == 4
    values = torch.randn_like(s.q)
    cells, density = pw.deposit_tsc(s.q, values)
    torch.testing.assert_close(pw.deposit_cic(s.q, values), (cells, density))
    torch.testing.assert_close(((1+density)*cells).mean((1, 2, 3)), values.mean(1))
    assert density.sum((1, 2, 3)).abs().max() < 1e-12
    torch.testing.assert_close(pw.gather_tsc(s.q, torch.ones_like(cells)), torch.ones_like(values))
    torch.testing.assert_close(pw.gather_cic(s.q+1, cells), pw.gather_tsc(s.q, cells))
    # Deposition before normalization is the adjoint of interpolation.
    probe = torch.randn_like(cells)
    torch.testing.assert_close(((1+density)*cells*probe).mean((1, 2, 3)),
                               (values*pw.gather_tsc(s.q, probe)).mean(1), atol=1e-12, rtol=0)
    # All 27 sites contribute at a node. Gradients agree across seams and half-cell ties.
    node = s.q.new_zeros(1, 1, 3)
    weight = (1+pw.deposit_tsc(node, node)[1])/64
    assert weight.count_nonzero() == 27 and weight.max() == .75**3
    with torch.enable_grad():
        ties = s.q.new_tensor([0., .125])[:, None]+s.q.new_tensor([-1e-10, 1e-10])
        points = ties[..., None].expand(-1, -1, 3).clone().requires_grad_()
        slope, = torch.autograd.grad(pw.gather_tsc(points, probe).sum(), points)
        torch.testing.assert_close(slope[:, 0], slope[:, 1], atol=1e-7, rtol=0)

    def project(state):
        path = pw.state_path([state._replace(q=(state.q+(i-16)*.0001*state.v).remainder(1))
                              for i in range(17)])
        w = hierarchy.pi1(path)
        return w, hierarchy.pi2(pw.stack_records([w]*4))

    def vector(v):
        return v[..., [1, 2, 0]]*v.new_tensor([-1., 1., 1.])

    def transform(x):
        g = x.size(1)
        return x.permute(0, 2, 3, 1, 4).index_select(1, -torch.arange(g) % g).roll((1, 2, -1), (1, 2, 3))

    moved_q = (vector(s.q)+s.q.new_tensor([1, 2, -1])/4).remainder(1)
    torch.testing.assert_close(pw.deposit_tsc(moved_q, values), (transform(cells), transform(density)))
    torch.testing.assert_close(pw.gather_tsc(moved_q, transform(probe)), pw.gather_tsc(s.q, probe))
    w, c = project(s)
    initial = hierarchy.init_macro_from_prefix(w)
    torch.testing.assert_close(initial.kin, w.kin*w.kin.new_tensor([2., 4., 1., 1., 1.]))
    assert initial.A.shape == w.A.shape and initial.A.abs().max() < 1
    torch.testing.assert_close(w.spacing, w.length/12**(1/3))
    torch.testing.assert_close(_features(w)[..., -1:], w.spacing.log()[:, None, None].expand_as(w.kin[..., :1]))
    scaled = w._replace(spacing=2*w.spacing)
    torch.testing.assert_close(shell_stencil(probe, scaled),
                               shell_stencil(probe, w)*probe.new_tensor([1, 2, 4, 4, 4]).repeat_interleave(3))
    with torch.enable_grad():
        hierarchy.predictor = torch.nn.Linear(16, 2*4*28).double()
        loss = hmz._projection_loss(hierarchy, "B2", None, [0, 1], pw.stack_records([w]*61),
                                    np.random.default_rng(92), "cpu", update=1)
        grad, = torch.autograd.grad(loss, hierarchy.pi2.prefix_psi[-1].weight)
        assert grad.isfinite().all() and grad.norm() > 0
        del hierarchy.predictor
    # 16 consecutive increments cross the seam and exceed half a box in total.
    path = pw.state_path([s._replace(q=(s.q+i*.04).remainder(1)) for i in range(17)])
    motion = hierarchy.pi1(path).kin
    expected = 3*(.64*s.q.size(1)**(1/3))**2
    torch.testing.assert_close((motion[..., 1]*(1+motion[..., 4])).mean((1, 2, 3)),
                               s.q.new_full((2,), expected))
    shuffled = project(s._replace(q=s.q[:, perm], v=s.v[:, perm]))
    moved = project(s._replace(q=moved_q, v=vector(s.v)))
    odd = pw.MZProjector(pw.PhaseConfig(atoms_per_cell=.1), 1).double()(path)
    assert odd.shells.shape[1:4] == (5, 5, 5)
    deterministic = []
    for op, record, width in ((hierarchy.e1, w, 32), (hierarchy.e2, c, 48)):
        other = moved[op.level-1]
        assert isinstance(record, pw.FieldRecord) and record.shells.shape == (2, 4, 4, 4, 23)
        assert record.kin.shape == (2, 4, 4, 4, 5) and record.kin[..., 3].min() >= 0
        assert record.kin[..., 4].mean((1, 2, 3)).abs().max() < 1e-12
        torch.testing.assert_close(shuffled[op.level-1], record, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(other.local(), transform(record.local()), atol=1e-11, rtol=1e-11)
        h = torch.randn(2, 5, 5, 5, op.first.out_features, dtype=s.q.dtype)
        spec = op.spectral(h, odd, z)
        assert spec.norm() > 0 and spec.mean((1, 2, 3)).abs().max() < 1e-12
        assert op.spectral(h, odd, zero).count_nonzero() == 0
        torch.testing.assert_close(op.spectral(transform(h), odd, z), transform(spec), atol=1e-12, rtol=0)
        mem = op.observe(record, z_law=z)
        assert mem.shape == (2, 4, 4, 4, width)
        noise = torch.randn(2, 4, 4, 4, op.noise_width, dtype=s.q.dtype)
        torch.testing.assert_close(op(record, mem, controls, zero, noise=noise*0), record, atol=0, rtol=0)
        deterministic.append(op(record, mem, controls, z, noise=noise*0))
        assert not torch.equal(deterministic[-1].local(), record.local())
        nxt = op(record, mem, controls, z, noise=noise)
        changed = op(other, op.observe(other, z_law=z), controls, z, noise=transform(noise))
        torch.testing.assert_close(changed.local(), transform(nxt.local()), atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(changed[3:], nxt[3:])
        assert nxt.shells.min() >= 0 and nxt.kin[..., :2].min() >= 0 and nxt.A.abs().max() < 1
        assert nxt.kin[..., 2].abs().max() <= 1 and nxt.kin[..., 3].min() >= 0
        assert nxt.kin[..., 4].sum((1, 2, 3)).abs().max() < 1e-12
        extreme = op(record, mem, controls, z, noise=torch.full_like(noise, -1e5))
        assert extreme.A.abs().max() < 1 and extreme.kin[..., 4].mean((1, 2, 3)).abs().max() < 1e-12

    # Shifting the quantized dictionary changes no outputs, including both field levels.
    shift, z_shifted = z.mean(0), z.clone()
    hierarchy.absorb_code_(shift, z_shifted)
    assert torch.equal(hierarchy.code_origin, shift) and torch.equal(z_shifted, z-shift)
    null = -shift.expand_as(z)
    assert all(x.count_nonzero() == 0 for x in model.predict_mechanics(s, null))
    assert model._box_params(summary, null, 12, pw.STEP_PS)[0].count_nonzero() == 0
    after = model.step(s_loc, p, eps, z_shifted)
    torch.testing.assert_close(after, a, atol=0, rtol=0)
    for op, record, before in zip((hierarchy.e1, hierarchy.e2), (w, c), deterministic, strict=True):
        mem = op.observe(record, z_law=z_shifted)
        torch.testing.assert_close(op(record, mem, controls, z_shifted, noise=noise*0), before, atol=0, rtol=0)
        torch.testing.assert_close(op(record, mem, controls, null, noise=noise*0), record, atol=0, rtol=0)

    clone = pw.PhaseOperator(model.cfg).double()
    assert clone.box.in_features == 41 and clone.field.read.out_features == 37
    clone.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(clone.step(s_loc, p, eps, z_shifted), after, atol=0, rtol=0)

    # Drift-free dynamics are stationary at zero and symmetric in shifted log space.
    op = hierarchy.e2
    origin = c._replace(shells=torch.zeros_like(c.shells), kin=c.kin.clone())
    origin.kin[..., :2] = c.kin.new_tensor([.02, 2.])
    mem = op.observe(origin, z_law=null)
    fixed = op(origin, mem, controls, null, noise=noise*0)
    torch.testing.assert_close(fixed, origin, atol=0, rtol=0)
    pair = [op(origin, mem, controls, null, noise=sign*noise) for sign in (-1, 1)]
    logs = [(u.kin[..., :2]+1e-3).log() for u in pair]
    assert not torch.equal(*logs)
    torch.testing.assert_close(sum(logs)/2, (origin.kin[..., :2]+1e-3).log(), atol=1e-12, rtol=0)
    op.calibrate_(pw.stack_records(pair))
    expected_scale = (logs[1]-logs[0]).square().mean((0, 1, 2, 3)).sqrt()
    torch.testing.assert_close(op.scales[23:25], expected_scale)

    m1, m2 = hierarchy.e1.observe(w, z_law=z_shifted), hierarchy.e2.observe(c, z_law=z_shifted)
    plan1, plan2 = deterministic
    assert hierarchy.b1(w, plan2, m2, z_law=z_shifted).count_nonzero() == 0
    guide = hierarchy.atomic_guidance(s_loc, w, plan1, m1, c, plan2, m2, z_shifted)
    torch.testing.assert_close(model.step(s_loc, p, eps, z_shifted, guidance=guide), after, atol=0, rtol=0)
    for bridge in (hierarchy.b0, hierarchy.b1):
        bridge.net[-1].bias.fill_(100.)
    assert hierarchy.b1(w, plan2, m2, z_law=z_shifted).norm() > 0
    assert hierarchy.b1(w, w, m2, z_law=z_shifted).count_nonzero() == 0
    assert hierarchy.b1(w, plan2, m2, z_law=null).count_nonzero() == 0
    assert all(x.count_nonzero() == 0 for x in hierarchy.atomic_guidance(s_loc, w, w, m1, c, c, m2, z_shifted))
    tilt, dl, sigma = hierarchy.atomic_guidance(s_loc, w, plan1, m1, c, plan2, m2, z_shifted)
    assert 0 < tilt.abs().max() < .12 and 0 < sigma.abs().max() < .20
    assert 0 < dl.abs().max() < 1.5*model.s_dl/pw.STEP_PS
    guided = model.step(s_loc, p, eps, z_shifted, guidance=(tilt, dl, sigma))
    torch.testing.assert_close(guided.v.sum(1), after.v.sum(1), atol=1e-10, rtol=0)


def test_phasewm_loss_spread_and_twenty_fs_probe():
    model, s, _ = _sample(n=8, substeps=10)
    # A later window keeps the trajectory reference in its state and radial memory.
    ref = s.length[:, 0].expand(-1, 3)*.99
    later = model.initialize(*pw.state_to_physical(s), l_ref=ref)
    torch.testing.assert_close(later.l_ref, .99*s.length)
    assert not torch.allclose(later.m, s.m)
    env = s.q.new_zeros(2, 8)
    later.length.requires_grad_()
    later.l_ref.requires_grad_()
    pressure = model.field(later, env).pressure
    summary = model._summary(env, pressure, later, (2*s.v+7.).requires_grad_())
    assert pressure.requires_grad and summary.requires_grad
    assert summary.shape == (2, 41)

    p = pw.ProtocolControl(mode=0)
    # A single particle moves ballistically, with the same memory target at both resolutions.
    with torch.no_grad():
        one = model.initialize(s.q[:1, :1]*12., s.v[:1, :1], 12.)
        zero = s.q.new_zeros(1, 2, model.noise_width)
        coarse = model.step(one, p, zero, substeps=4, full_step=True)
        fine = model.step(one, p, zero)
        probe = model.step(one, p, zero, substeps=2)
        speed = one.v*one.v_ref/one.length
        torch.testing.assert_close(image(coarse.q-one.q), .1*speed)
        torch.testing.assert_close(image(probe.q-one.q), .02*speed)
        assert not torch.allclose(one.m, fine.m)
        torch.testing.assert_close(coarse.m, fine.m)
        torch.testing.assert_close(probe.m, one.m.lerp(fine.m, .2))

    oracle = pw.FastEAMOracle(engine=_BallisticEngine)
    forks = oracle.branch_short(*pw.state_to_physical(s), p, replicas=2, probe_substeps=2)
    assert forks.valid.all() and forks.probe_time_ps.tolist() == [0.0, 0.02] and forks.time_ps.tolist() == [0.0, 0.1]
    loss = pw.phase_loss(
        model, s,
        forks.path.select(slice(0, None, 2)), (0.1, 1.0, 0.01), p,
        paired=forks.path.select(slice(1, None, 2)),
        probe_substeps=2, rollout_substeps=4,
        probe_target=forks.probe_path.select(slice(0, None, 2)),
        probe_paired=forks.probe_path.select(slice(1, None, 2)),
    )
    loss.backward()
    assert torch.isfinite(loss) and model.field.read.weight.grad[:13].norm() > 0

    # Deterministic coherent drift omits direct box-drift penalties; collective score supervises box paths.
    error = s.q.new_tensor(.5, requires_grad=True)
    det = s._replace(length=s.length*error.exp())
    with patch.object(model, "rollout", side_effect=[[det], [s.select([0, 1, 0, 1])]]) as roll:
        score = pw.phase_loss(model, s, pw.state_path([s, s]), protocol=p, rollout_substeps=4)
    assert [call.kwargs["substeps"] for call in roll.call_args_list] == [4, 4]
    grad_err = torch.autograd.grad(score, error, allow_unused=True)[0]
    assert grad_err is None or grad_err.abs().item() == 0.

    # Check per-step and cumulative log strains and the detached ratio of batch means.
    q = torch.zeros(2, 3, 32, 3)
    length = torch.tensor([0., .01, .03]).exp().view(1, 3, 1, 1).expand(2, -1, -1, -1)
    path = pw.Path(q, q, length)
    torch.testing.assert_close(_box_drift(path, .01, 2), torch.tensor([[1., 2., 1., 3.]]).expand(2, 4))
    a = path._replace(length=torch.ones_like(length))
    b = pw.Path(q.clone(), q.clone(), a.length)
    b.q[:, 1] = torch.tensor([.1, .2])[:, None, None]
    b.v[:, 1] = 2.
    spread = torch.tensor([[.1, 1.], [.5, 1.]], requires_grad=True)
    ratio = _cage_ratio(a, b, (1., 1., 1.), spread)
    assert not ratio.requires_grad
    torch.testing.assert_close(ratio, torch.tensor([.5, 1.5]))

    # Exact expectation over two independent draws and one binary observation.
    def risk(prob):
        forecast = torch.tensor([1-prob, prob])
        weights = forecast[:, None, None]*forecast[None, :, None]*torch.tensor([.3, .7])
        outcomes = torch.cartesian_prod(*[torch.arange(2.)]*3)
        scores = pw.multiscale_kernel_score(*outcomes.T, per_window=True)
        return weights.flatten() @ scores

    assert risk(.7) < min(risk(.4), risk(.9))
    from phasewm.scoring import _field_features, kernel_gram, kernel_value, patch_embedding
    grid = torch.cartesian_prod(*[torch.arange(4.)]*3)
    clustered = (grid[:, 0] == 0).float()
    scattered = (grid.sum(1) % 4 == 0).float()
    assert clustered.sum() == scattered.sum() == 16
    features = patch_embedding(grid.expand(2, -1, -1)/4, torch.stack((clustered, scattered)))
    assert (features[0]-features[1]).norm() > .01
    # Two periodic lattices with opposite neighbor pairs at radii (13,16)/29
    # and (11,18)/29 of the cutoff. The switch satisfies w(t)+w(1-t)=1.
    n = 96
    directions = torch.tensor([[1, 7, 36], [1, 4, 15]])
    lattice = ((torch.arange(n)[:, None]*directions[:, None]) % n).double()/n
    cfg = pw.PhaseConfig(cutoff=29*2**.5/n**(2/3), max_neighbors=4)
    _, dr, r, weights = graph.geometry(lattice, cfg)
    assert weights.sum(2).sub(2).abs().max() < 1e-12 and (dr*weights).sum(2).abs().max() < 1e-12
    assert not torch.allclose(r[0], r[1])
    shells = patch_embedding(lattice, lattice.new_zeros(2, n, 1), cfg)
    assert (shells[0]-shells[1]).norm() > .01
    draws = [pw.state_path([s, model.step(s, p, substeps=1, calibrate_noise=True)]) for _ in range(2)]
    proper = pw.multiscale_kernel_score(*draws, pw.state_path([s, s]))
    assert torch.autograd.grad(proper, model.field.sigma_v.weight)[0].norm() > 0

    # A late nucleus can move on the torus. Its shape and the first increment matter.
    def field(local):
        length = local.new_ones(1, 3, 1, 1)
        return pw.FieldRecord(*local.split((23, 5, 16), -1), length, length, length*0, length/6)

    block = torch.zeros(1, 3, 4, 4, 4, 44, dtype=torch.double)
    dispersed = torch.zeros_like(block)
    block[:, 2, :2, :2, :2, 0] = 1.
    dispersed[:, 2, ::2, ::2, ::2, 0] = 1.
    moved = block.transpose(2, 3).flip(4).roll(1, 2)
    assert block.sum() == dispersed.sum()
    assert pw.multiscale_kernel_score(field(block), field(block), field(moved)).abs() < 1e-12
    assert pw.multiscale_kernel_score(field(block), field(block), field(dispersed)) > 1e-5
    first = field(block.roll(-1, 1))
    assert pw.multiscale_kernel_score(first, first, field(moved.roll(-1, 1))) > 0
    truth = field(block)
    aligned, curve, morph, global_path = _field_features(truth)
    assert aligned.shape == (1, 4, 4, 4, 44) and curve.shape == (1, 2, 56)
    assert morph.shape[:2] == (1, 2) and global_path.shape == (1, 2, 3)
    torch.testing.assert_close(curve[..., :23], (truth.shells[:, 1:]+1e-3).log().mean((2, 3, 4)))
    stretched = truth._replace(length=truth.length.clone())
    stretched.length[:, -1] *= 1.01
    scales = block.new_full((46,), .1)
    scales[-2] = .005
    assert pw.multiscale_kernel_score(truth, truth, stretched, scales=scales) > .01
    records = (truth, field(moved), field(dispersed), first, stretched)
    batch = pw.FieldRecord(*(torch.cat(xs) for xs in zip(*records, strict=True)))
    gram = kernel_gram(batch, scales=scales)
    torch.testing.assert_close(gram[0], kernel_value(truth, batch, scales=scales))
    assert torch.linalg.eigvalsh(gram).min() >= -1e-12


def test_experiment_train_and_shared_simulator(tmp_path):
    torch.manual_seed(100)
    with patch.object(experiment, "run_bank", side_effect=lambda args: args):
        cli = ["run-clean476", "--bank", "unused", "--out", str(tmp_path)]
        defaults = experiment.main(cli)
        enabled = experiment.main([*cli, "--multi-fidelity", "--hidden", "160", "--cutoff", "2.28",
                                   "--max-neighbors", "104", "--substeps", "20", "--probe-substeps", "4"])
    assert not defaults.multi_fidelity and enabled.multi_fidelity and defaults.strain_probe == 0.
    assert (defaults.hidden, defaults.cutoff, defaults.substeps) == (96, 2.05, 10)
    assert (enabled.hidden, enabled.cutoff, enabled.max_neighbors, enabled.substeps, enabled.probe_substeps) == (
        160, 2.28, 104, 20, 4)
    assert (defaults.updates, defaults.max_h) == (180, 6)
    full = pw.PhaseConfig(max_h=defaults.max_h)
    assert experiment._training_fidelity(full, enabled, 108) == (2, None)
    assert experiment._training_fidelity(full, enabled, 109) == (6, None)
    assert experiment._training_fidelity(full, defaults, 1) == (6, None)
    assert hmz._training_fidelity(full, enabled, 108) == (2, 4)
    assert hmz._training_fidelity(full, enabled, 109) == (6, 10)

    t = torch.arange(19, dtype=torch.float64) * 0.1
    grid = torch.cartesian_prod(*[torch.arange(2.0)] * 3) * 5.0 + 2.0
    data = dict(q=grid + 0.1 * torch.rand(2, 19, 8, 3), v=torch.randn(2, 19, 8, 3),
                box=torch.full((2, 19, 3), 12.0), time_ps=t,
                material=["Al", "Ni"], temp_K=[476.0, 960.0])
    cfg = pw.PhaseConfig(hidden=12, max_h=2, substeps=4, multi_law=True)
    m = pw.PhaseOperator(cfg)
    args = SimpleNamespace(out=tmp_path, arm="raw", updates=1, seed=83, batch=5, micro_batch=3, fork_batch=3,
                           fork_every=1, cont_every=20, probe_substeps=1, audit_updates=0,
                           lr=5e-4, mdl_beta=1e-3, mdl_decay=0.04, proto_tangents=False)
    _, _, rows = experiment.train(data, m, pw.FastEAMOracle(engine=_BallisticEngine), args, "cpu")
    assert rows[0]["live"] > 0 and rows[0]["fork_parents"] == 3
    assert (rows[0]["archive_frames"], rows[0]["archive_ps"], rows[0]["rollout_substeps"]) == (2, .2, 4)
    assert json.loads((tmp_path/"metrics.jsonl").read_text(encoding="utf-8")) == rows[0]

    start = m.initialize(*(data[k][:, 0] for k in ("q", "v", "box"))).select([0, 1, 0, 1])
    controls = experiment.HOLD.features(4)
    controls[2] = pw.ProtocolControl(mode=1).features(1)[0]
    assert experiment._strain_probe(start, controls, 83, amp=defaults.strain_probe) is start
    probed = experiment._strain_probe(start, controls, 83, amp=.012)
    torch.testing.assert_close(probed.length, experiment._strain_probe(start, controls, 83, amp=.012).length)
    assert torch.equal(probed.length[:3], start.length[:3])
    assert 0 < (probed.length[3]/start.length[3]).log().abs().item() <= .012
    assert torch.equal(probed.q, start.q) and torch.equal(probed.l_ref, start.l_ref)

    # Four identical initial states, two peer oracles, and exactly two strained boxes.
    fork_data = dict(data, **{k: data[k][:, :17] for k in ("q", "v", "box")}, time_ps=t[:17])
    oracle = pw.FastEAMOracle(engine=_BallisticEngine)
    model = pw.HMZPhaseWM(e0=m)
    paths = dict(scales=(.1, 1., .01), substeps=4, fork_specs=hypotheses._specs(data))
    args.strain_probe = .015
    m.zero_grad()
    with (patch.object(experiment, "_fork_pairs", wraps=experiment._fork_pairs) as forks,
          patch.object(hmz, "phase_loss", wraps=hmz.phase_loss) as live):
        assert hmz._live_forks(model, fork_data, np.zeros(4, dtype=int), paths, np.random.default_rng(42),
                               "cpu", oracle, experiment._StepBuffer(m), args, 1) == 4
        state, specs = forks.call_args.args[1:3]
        assert sorted(mat for mat, _ in specs) == ["Al", "Al", "Ni", "Ni"]
        torch.testing.assert_close(state.q, (data["q"][:1, 16]/12).expand(4, -1, -1))
        torch.testing.assert_close((state.length/12).log().abs().flatten().sort().values,
                                   torch.tensor([0., 0., .015, .015]))
        peers = [paths["fork_specs"].index(spec) for spec in specs]
        torch.testing.assert_close(live.call_args.args[5], hmz.batch_context(model, fork_data, peers, "cpu")[2])
        assert m.E_law.project.weight.grad.norm() > 0
        _, probe = hmz._law_case(model, fork_data, 0, paths["scales"], "cpu", oracle, 83)
        assert probe(torch.zeros(cfg.z_law_dim), "probe").numel() == 7*(6*8+1)
        assert forks.call_args.args[1].length.shape[0] == 3

    ckpt = tmp_path / "v83.pt"
    single = pw.PhaseOperator(pw.PhaseConfig(hidden=12, z_law_dim=16))
    assert isinstance(single.field.read, torch.nn.Linear) and single.field.log_core.ndim == 0
    old_cfg = asdict(single.cfg)
    for name in ("atoms_per_cell", "law_l1", "z_law_dim"):
        del old_cfg[name]
    torch.save(dict(version=single.version, config=old_cfg, model=single.state_dict()), ckpt)
    old = pw.load_model(ckpt)
    torch.testing.assert_close(old.field.read.weight, single.field.read.weight, atol=0, rtol=0)
    legacy = {**asdict(cfg), LEGACY_ROUTING_KEY: 1, "obsolete_field": True}
    weights = m.state_dict()
    key = "E_law.temporal.weight_ih_l0"
    weights[key] = weights[key].clone()
    weights[key][:, 17:23] = 0.
    weights[key] = torch.cat((weights[key][:, :17], weights[key][:, :1], weights[key][:, 23:],
                              weights[key].new_full((3*cfg.hidden, 8), 5.)), 1)
    torch.save(dict(version=m.version, config=legacy, model=weights), ckpt)
    bad = tmp_path/"unsupported.pt"
    torch.save(dict(version=m.version, config={**legacy, LEGACY_ROUTING_KEY: 4}, model=weights), bad)
    with pytest.raises(ValueError, match="multi-expert"):
        pw.load_model(bad)
    loaded, sim = load_any_simulator(ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    dev = next(loaded.parameters()).device
    q_out = sim(data["q"][:1, :17].to(dev), data["v"][:1, :17].to(dev),
                data["box"][:1, :17].to(dev), steps=4, chunk=2)[0]
    assert q_out.shape == (1, 4, 8, 3) and q_out.isfinite().all()

    m.eval().requires_grad_(False)
    prefix = tuple(data[k][:, :17] for k in ("q", "v", "box"))
    cpu_sim = pw.PhaseSimulator(m, graphs=False)
    codes = m.encode_law(*prefix)
    assert m.E_law.temporal.input_size == 26 and 0 < codes.count_nonzero() < codes.numel()
    torch.testing.assert_close(codes, pw.bounded_code(codes))
    torch.testing.assert_close(m.encode_law(*prefix, pw.ProtocolControl(temp_start=1100., mode=0)), codes)
    torch.testing.assert_close(m.encode_law(prefix[0], prefix[1]*3., prefix[2]), codes)
    migrated = pw.load_model(ckpt).E_law.temporal.weight_ih_l0
    assert migrated[:, 17:23].count_nonzero() == 0
    torch.testing.assert_close(migrated[:, 23:], m.E_law.temporal.weight_ih_l0[:, 23:])
    inferred = cpu_sim(*prefix, steps=1, draws=2, seed=7)
    with patch.object(m, "encode_law", side_effect=AssertionError("Ignored explicit code")):
        explicit = cpu_sim(*prefix, steps=1, draws=2, seed=7, z_law=codes.double())
        torch.testing.assert_close(explicit, inferred)
        shared = pw.chunked_rollout(m, *prefix, steps=1, simulator=cpu_sim, z_law=codes[0])
        torch.testing.assert_close(shared, cpu_sim(*prefix, steps=1, z_law=codes[:1]))

    p = experiment.HOLD.features(1)
    s = m.initialize(*(x[:1] for x in prefix), protocol=p)
    target = pw.physical_path(*(data[k][:1, 16:18] for k in ("q", "v", "box")))
    window = hypotheses._window(m, s, p, target, 83)
    scales = tuple(torch.tensor(x) for x in (.1, 1., .01))
    fit, metrics = hypotheses.optimize_code(lambda z, _: window.loss(m, z, scales), codes[0], steps=1)
    assert fit.shape == (cfg.z_law_dim,) and cfg.z_law_dim == 24 and fit.norm() <= cfg.z_max
    assert metrics["loss_otp"] <= min(metrics["loss_encoder"], metrics["loss_zero"])
    batched, _, _ = hypotheses._score(m, window, torch.stack((codes[0], fit)), scales)
    torch.testing.assert_close(batched, torch.tensor([metrics["loss_encoder"], metrics["loss_otp"]]))
    points = torch.zeros(4, cfg.z_law_dim)
    points[:, 0] = torch.tensor([-.51, -.49, .49, .51])
    assert hypotheses.ward_labels(points, 2).tolist() == [0, 0, 1, 1]
    sweep = list(hypotheses.dictionary_sweep(m, points, points, targets=[4, 2, 1], steps=[.1]))
    assert [r["K_eff"] for r, _, _ in sweep[2:]] == [2, 2, 1]
    assert sweep[-1][0]["total_mdl_bits"] < sweep[-2][0]["total_mdl_bits"]

    # A real 6.4 ps block through all five stages and the sealed evaluator.
    split = dict(q=grid+.1*torch.rand(2, 81, 8, 3), v=torch.randn(2, 81, 8, 3),
                 box=torch.full((2, 81, 3), 12.), time_ps=torch.arange(81, dtype=torch.double)*.1)
    # One familiar parent and two copies of an anomalous prefix exercise both decisions.
    test = {k: split[k][[0, 1, 1]] for k in ("q", "v", "box")}
    test["q"][1:, 16] += 2.
    test["time_ps"] = split["time_ps"]
    broken = split["time_ps"].clone()
    broken[17:] += .1
    with pytest.raises(ValueError, match="0.1 ps"):
        experiment.verify_split(dict(split, time_ps=broken))
    bank, out = tmp_path/"tiny.pt", tmp_path/"hmz"
    torch.save(dict(train=split, test=test), bank)
    shared = ["--gpu", "-1", "--bank", str(bank), "--out", str(out)]
    with patch.object(hmz, "_run", side_effect=lambda args, device: args):
        opts = hmz.main(["train", *shared])
        assert opts.strain_probe == 0. and hmz.main(["train", *shared, "--multi-law"]).strain_probe == .015
    assert (opts.bridge_steps, opts.bridge_updates, opts.field_updates) == (2, 120, None)
    with (patch.object(hmz, "_loss", wraps=hmz._loss) as losses,
          patch.object(hmz, "temporal_draw", wraps=hmz.temporal_draw) as draws,
          patch.object(pw.HMZPhaseWM, "atomic_block", autospec=True,
                       side_effect=pw.HMZPhaseWM.atomic_block) as blocks):
        trained = hmz.main(["train", *shared, "--batch", "2", "--micro-batch", "2",
                            "--batch-long", "1", "--micro-batch-long", "1", "--proj-updates", "2",
                            "--field-updates", "4", "--bridge-updates", "2", "--bridge-steps", "2",
                            "--updates", "1", "--hidden", "6", "--substeps", "1", "--max-h", "1",
                            "--multi-law", "--multi-fidelity", "--mod-gain", "4"])
    assert trained["updates"] == dict(A=1, B1=2, B2=2, C=4, D=4, E=2)
    assert (trained["bridge_steps"], trained["bridge_ps"]) == (2, .2)
    assert [(call.args[1], len(call.args[3])) for call in losses.call_args_list] == [
        (stage, 1 if stage in ("D", "E") else 2) for stage, count in trained["updates"].items()
        for _ in range(count)]
    assert [(len(call.args[1].q), call.kwargs["steps"]) for call in blocks.call_args_list] == [(2, 2)]*2
    assert [len(call.args[2].A) for call in draws.call_args_list if "conditioning" in call.kwargs] == [2, 2]
    metrics = [json.loads(row) for row in (out/"metrics.jsonl").read_text().splitlines()]
    assert [row["micro_batch"] for row in metrics] == [2]*9+[1]*6
    assert [row["stage"] for row in metrics if "distillation" in row] == ["C", "D"]
    assert [row["generated_plans"] for row in metrics if row["stage"] == "E"] == [True, False]
    for flag in ("--batch-long", "--micro-batch-long", "--proj-updates", "--field-updates",
                 "--bridge-steps", "--bridge-updates"):
        with pytest.raises(SystemExit):
            hmz.main(["train", *shared, flag, "0"])
    with pytest.raises(SystemExit):
        hmz.main(["train", *shared, "--bridge-steps", "17"])
    checkpoint = out/"checkpoint.pt"
    assert not trained["live"] and trained["version"] == pw.HMZPhaseWM.version
    prefix_bank = tmp_path/"prefix.pt"
    torch.save(dict(test={k: x[..., :17] if k == "time_ps" else x[:, :17].clone() for k, x in test.items()}),
               prefix_bank)
    report = hmz.main(["optimize-hypotheses", *shared, "--eval-bank", str(prefix_bank),
                       "--ckpt", str(checkpoint), "--opt-steps", "2", "--no-live"])
    assert report == json.loads((out/"hypotheses_pareto.json").read_text())
    assert report["pareto"] and [row["K"] for row in report["rows"]] == [2, 1]
    selected = min(report["rows"], key=lambda row: row["MDL_bits"])
    assert report["K_star"] == selected["K_eff"] and report["causal_swap_ratio"] > 0
    assert all(r["MDL_bits"] == r["B_pred"]+r["B_struct"] for r in report["rows"])
    assert report["novel_indices"] == [1, 2] and report["novel_K_eff"] == 1
    payload = out/"hypotheses_opt.pt"
    saved = torch.load(payload, weights_only=True)
    assert saved["falsified_count"] == 2 and len(saved["novel"]["rows"]) == 2
    for key in ("z_enc_eval", "z_nearest_eval", "z_discovered_eval"):
        assert saved[key].shape == (3, 24) and saved[key].tolist() == report[key]
        torch.testing.assert_close(saved[key], pw.bounded_code(saved[key]))
    torch.testing.assert_close(saved["z_discovered_eval"][0], saved["z_nearest_eval"][0])
    assert not torch.equal(saved["z_discovered_eval"][1], saved["z_nearest_eval"][1])
    torch.testing.assert_close(saved["z_discovered_eval"][1], saved["z_discovered_eval"][2])
    with patch.object(pw.PhaseOperator, "encode_law", side_effect=AssertionError("Ignored explicit codes")):
        summary = hmz.main(["eval", *shared, "--draws", "1", "--ckpt", str(checkpoint), "--codes", str(payload)])
    assert all(s["code_key"] == "discovered" for s in summary.values())
    assert {k: v["forecast_frames"] for k, v in summary.items()} == dict(micro=64, meso=4, macro=1, coupled=64)
    assert json.loads((out/"summary.json").read_text()) == summary
    assert all(s["forecast_ps"] == 6.4 for s in summary.values())
    for mode in ("meso", "macro"):
        row = summary[mode]
        assert row["u065"] == 0 and not row["u065_applicable"]
        assert row["field_probe_r2"] <= 1 and 0 <= row["field_probe_md_mae_pct"] <= 100
    restored = hmz.load_hierarchy(checkpoint)
    assert restored.cfg.mod_gain == 4.
    assert restored.b0.net[-1].weight.norm() > 0 and restored.b1.net[-1].weight.norm() > 0
    if torch.cuda.is_available():
        # Two full chunks refresh all plans/noise on replay, followed by an eager tail.
        restored.double().cuda()
        inputs = tuple(x.double().cuda() for x in prefix)
        eager, cached = (pw.HierarchicalSimulator(restored, "coupled", graphs=g) for g in (False, True))
        torch.testing.assert_close(cached(*inputs, steps=33, seed=92), eager(*inputs, steps=33, seed=92))
        assert cached._key is not None
        del eager, cached
        restored.float().cpu()
    with torch.no_grad():
        # Explicit noise and per-frame seeded draws must agree with nonzero guidance.
        s = restored.e0.initialize(*(x[:1] for x in prefix), protocol=p)
        w = restored.pi1(pw.physical_path(*(x[:1] for x in prefix)))
        c = restored.init_macro_from_prefix(w)
        args = (s, p, codes[:1], w, w, restored.e1.observe(w), c, c, restored.e2.observe(c))
        gen = torch.Generator().manual_seed(92)
        noise = restored.atomic_noise(s, 2, gen)
        final, path = pw.HierarchicalSimulator(restored).block(*args, noise=noise)
        reference = restored.atomic_block(*args, steps=2, generator=gen.manual_seed(92))
        torch.testing.assert_close((final, path), (reference[-1], pw.state_path(reference)), atol=0, rtol=0)
        restored.b0.net[-1].weight.zero_()
        restored.b0.net[-1].bias.zero_()
    micro, coupled = (pw.HierarchicalSimulator(restored, mode)(*prefix, steps=17, seed=3)
                      for mode in ("micro", "coupled"))
    torch.testing.assert_close(coupled, micro, atol=0, rtol=0)
    for mode in ("meso", "macro"):
        fields = pw.HierarchicalSimulator(restored, mode)(*prefix, seed=4)
        assert isinstance(fields, pw.FieldRecord) and not hasattr(fields, "q")
        assert fields.kin.shape == (2, 60 if mode == "meso" else 15, 4, 4, 4, 5)
        assert fields.kin[..., 4].mean((2, 3, 4)).abs().max() < 1e-6


@torch.no_grad()
def test_lagwm_v70_and_radius_graph_parity():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    q_unit = torch.rand(2, 65, 3, device=dev)
    ref = graph.cell_list(q_unit.cpu(), 1.8, 32, whole_shells=True)
    got = graph.radius_graph(q_unit, 1.8, 32, check_overflow=True).cpu()
    torch.testing.assert_close(got, ref)

    wm = lagwm.LagrangianWorldModel().to(dev).eval()
    sim = lagwm.LagrangianSimulator(wm)
    q = torch.rand(1, 17, 16, 3, device=dev) * 7.0
    v = torch.randn(1, 17, 16, 3, device=dev)
    box = torch.full((1, 17, 3), 7.0, device=dev)
    q_f, v_f, b_f = sim(q, v, box, steps=2, draws=1)
    assert q_f.shape == v_f.shape == (1, 2, 16, 3) and b_f.shape == (1, 2, 3) and q_f.isfinite().all()
