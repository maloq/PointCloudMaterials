"""Contracts for clean dynamics, live acquisition, and sealed evaluation."""
import ast
from dataclasses import replace
import itertools
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

_already_loaded = set(sys.modules)
import cleanwm as cw
from atomwm.equivariant import split, pack
from cleanwm.model import geometry, _fused_dr
from cleanwm.state import image
from tools.liquid import v82_clean_experiment as experiment
_new_imports = set(sys.modules)-_already_loaded


@pytest.fixture(autouse=True)
def deterministic():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(82)
        yield
    torch.set_num_threads(threads)


def sample(b=2, n=12, **kwargs):
    cfg = cw.CleanConfig(hidden=24, max_neighbors=16, **kwargs)
    m = cw.CleanPhaseOperator(cfg)
    q = torch.rand(b, n, 3)*10
    v = torch.randn_like(q)
    s = m.initialize(q, v, 10., torch.arange(n) % 2)
    return m, s, torch.randn(b, n+1, cfg.noise_width)


def test_seal_and_exports():
    assert _new_imports.isdisjoint({"atomwm.order", "atomwm.triton_order", "lagwm.score",
                                    "fibwm.gpu_fields", "tools.liquid.gpu_labels"})
    for name in cw.__all__:
        assert getattr(cw, name) is not None
    files = list(Path(cw.__file__).parent.rglob("*.py"))
    assert len(files) == 9
    for p in files:
        source = p.read_text(encoding="utf-8").lower()
        tree = ast.parse(source)
        symbols = ast.dump(tree).lower()
        for banned in ("triton_order", "order_features_and_entropy", "harmonics", "gpu_labels",
                       "van_hove", "cage", "atomwm.order", "lagwm.score", "q4", "q6",
                       "csvr", "bussi", "berendsen", "m_2", "m_4", "q_lm", "crystal_template",
                       "element_id", ".mass", "torch.cross", "cloud", "spacing"):
            assert banned not in source and banned not in symbols, (p, banned)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not any((node.module, alias.name) in
                               (("atomwm", "order"), ("lagwm", "score")) for alias in node.names)
    tree = ast.parse(Path(experiment.__file__).read_text(encoding="utf-8"))
    imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
               and "gpu_labels" in ast.unparse(n)]
    sealed = [n for n in tree.body if getattr(n, "name", "") in ("sealed_evaluation", "eval_ttt88")]
    assert len(imports) == len(sealed) == 2
    assert all(sum(n in list(ast.walk(fn)) for n in imports) == 1 for fn in sealed)


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_control(mode):
    p = cw.ProtocolControl(mode, 300., 600., .1, -10000., .5, 3e-6)
    x = p.features(3)
    assert x.shape == (3, 9) and (x[:, :3].argmax(1) == mode).all()
    np.testing.assert_allclose(x[0, 3:], [np.log(2), np.log(2), np.arcsinh(-1), 0.,
                                          np.log(.2), np.log(3)], atol=1e-6)
    assert cw.ProtocolControl(mode, 0., 0., 0., 0., -1., 0.).features(1).isfinite().all()


def test_increment_roundtrip_and_prefix():
    q = torch.tensor([.97, .03, .15, .95, .12], dtype=torch.float64).view(1, 5, 1, 1).expand(-1, -1, 2, 3)
    v = torch.randn_like(q)
    L = torch.tensor([10., 14., 9., 7., 13.], dtype=q.dtype).view(1, 5, 1, 1)
    dx, dv, dl = cw.Path(q, v, L).increments()
    assert dx[0, 0, 0, 0] == pytest.approx(.06*14)
    x, u, box = q[:, 0], v[:, 0], L[:, 0]
    for i in range(4):
        x, u, box = cw.reconstruct_step(x, u, box, dx[:, i], dv[:, i], dl[:, i])
        for a, b in zip((x, u, box), (q, v, L)):
            torch.testing.assert_close(a, b[:, i+1])
    torch.testing.assert_close(dv.sum(1), v[:, -1]-v[:, 0])
    torch.testing.assert_close(dl.sum(1), (L[:, -1]/L[:, 0]).log())
    ids = [0]*13+[1, 2, 3, 4]
    s = cw.init_state_from_frames((q*L)[:, ids], v[:, ids], L[:, ids])
    torch.testing.assert_close(s.d*s.v_ref*cw.STEP_PS, dx[:, -1])
    torch.testing.assert_close(s.l_ref, L[:, 0])
    for a, b in zip(cw.state_to_physical(s), (q[:, -1]*L[:, -1], v[:, -1], L[:, -1, 0].expand(-1, 3))):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("memory", [False, True])
def test_single_step_clock_and_learned_temperature(memory):
    m, s, eps = sample(history_frames=1, use_memory=memory)
    assert not s.d.any() and s.types.dtype == torch.int32
    assert m.cfg.timing(16)["forecast_ps"] == 1.6 and m.cfg.timing(16)["history_ps"] == 0.
    assert m.state_dict()["operator_step_ps"].item() == .1
    counts = []
    for layer in (m.current, m.proposed):
        layer.register_forward_hook(lambda mod, *args: counts.append(mod))
    out = m.step(s, noise=eps)
    assert counts == [m.current, m.proposed]*2
    assert bool(out.m.any()) == memory
    assert out.v_ref is s.v_ref and out.l_ref is s.l_ref
    assert not torch.allclose(out.v.square().mean(), s.v.square().mean())
    assert out.dl.abs().max() <= .08
    torch.testing.assert_close(out.d*out.v_ref*.1, image(out.q-s.q)*out.length)
    torch.testing.assert_close(out.v.mean(1), s.v.mean(1))
    assert m.step(s, noise=eps*0).v.ne(out.v).any()
    assert cw.state_context(out).shape == (2, 5)


@pytest.mark.parametrize("kind", ["rotation", "reflection", "cube", "permutation", "translation"])
def test_symmetry(kind):
    m, s, eps = sample()
    rot = torch.eye(3)
    if kind in ("rotation", "reflection"):
        # A general orthogonal map is local on a cubic torus. Keep every interacting
        # vector within a common chart. Cube isometries also test periodic bonds.
        s = s._replace(q=.42+.14*s.q)
        rot = torch.linalg.qr(torch.randn(3, 3)).Q
        if kind == "reflection":
            rot[:, 0].neg_()
    if kind == "cube":
        rot = rot[[1, 0, 2]]
    perm = torch.randperm(s.q.size(1)) if kind in ("cube", "permutation") else torch.arange(s.q.size(1))
    shift = torch.tensor([.89, .38, .77]) if kind != "permutation" else 0
    s = s._replace(d=torch.randn_like(s.d), m=torch.randn_like(s.m)*.2)
    def turn(x):
        return x[:, perm] @ rot
    def memory(h):
        x, v = split(h)
        return pack(x[:, perm], turn(v))
    t = s._replace(q=(turn(s.q)+shift).remainder(1), v=turn(s.v), d=turn(s.d),
                   m=memory(s.m), types=7-s.types[:, perm])
    other = eps.clone()
    other[:, :-1] = eps[:, perm]
    for first in range(0, 3*m.cfg.substeps, 3):
        other[:, :-1, first:first+3] = turn(eps[:, :-1, first:first+3])
    z = torch.randn(2, 16)*.1
    a, b = m.step(s, noise=eps, z_law=z), m.step(t, noise=other, z_law=z)
    f, p, w = m.predict_mechanics(s, z)
    g, y, u = m.predict_mechanics(t, z)
    critic, value = cw.ContinuationCritic(m.cfg).eval(), cw.ContinuationValuePredictor(m.cfg).eval()
    for x, target in [(image(b.q-turn(a.q)-shift), torch.zeros_like(b.q)), (b.v, turn(a.v)),
                      (b.d, turn(a.d)), (b.m, memory(a.m)), (b.dl, a.dl), (g, turn(f)),
                      (y, p[:, perm]), (u, w), (value(s), value(t)),
                      (critic(cw.state_path([s, a])), critic(cw.state_path([t, b])))]:
        torch.testing.assert_close(x, target, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(f.mean(1), torch.zeros(2, 3), atol=1e-6, rtol=0)


def test_geometry_overflow_and_kernel_units():
    _, s, _ = sample(b=3)
    cfg = cw.CleanConfig(max_neighbors=1)
    idx, dr, r, w = geometry(s.q, cfg)
    assert idx.size(-1) > 1
    expected = image(s.q[:, None]-s.q[:, :, None]).norm(dim=-1)*s.q.size(1)**(1/3)
    assert (w > 0).sum() == ((expected > 0) & (expected < cfg.cutoff)).sum()
    torch.testing.assert_close(_fused_dr(s.q, idx), dr)
    torch.testing.assert_close(r[..., 0], dr.norm(dim=-1), atol=2e-6, rtol=0)


def test_energy_score_joint_law_same_marginals():
    # Integrate the exact finite expectation over two independent draws and truth.
    joint = [(-1., -1.), (1., 1.)]
    independent = list(itertools.product((-1., 1.), repeat=2))
    def expected(law):
        triples = torch.tensor(list(itertools.product(law, law, joint)))
        def paths(x):
            v = torch.ones(len(x), 2, 2, 3)
            q = v*.5
            q[:, 1, :, 0] += x*.1
            return cw.Path(q, v, torch.ones(len(x), 2, 1, 1))
        return cw.raw_joint_energy_score(*(paths(x) for x in triples.unbind(1)))
    assert expected(independent) > expected(joint)+.001


def test_all_steps_and_gradients():
    m, s, _ = sample(b=1, n=6)
    def draw():
        return cw.state_path([s, *m.rollout(s, 16, checkpointed=True)])
    a, b = draw(), draw()
    y = cw.state_path([s]*17)
    a.v.retain_grad()
    a.length.retain_grad()
    loss = cw.raw_joint_energy_score(a, b, y, (.1, 1., .001), s.v_ref)
    loss.backward()
    assert a.v.grad[:, [1, 2, 4, 8, 16]].abs().sum((2, 3)).gt(0).all()
    assert a.length.grad[:, 1:].abs().sum((2, 3)).gt(0).all()
    assert m.motion.weight.grad.abs().sum() > 0
    assert all(p.grad.isfinite().all() for p in m.parameters() if p.grad is not None)
    assert cw.raw_joint_energy_score(y, y, y) == 0


def test_absorption_causality_and_mdl():
    m, s, eps = sample(multi_law=True)
    q = torch.rand(2, 21, 12, 3)*10
    v = torch.randn_like(q)
    L = torch.ones(2, 21, 3)*10
    z = m.encode_law(q, v, L)
    q2, v2 = q.clone(), v.clone()
    q2[:, 17:], v2[:, 17:] = 0., 1e5
    torch.testing.assert_close(z, m.encode_law(q2, v2, L))
    assert not torch.equal(z, m.encode_law(q, v*10, L))
    assert (z.norm(dim=1) <= 2).all()
    torch.testing.assert_close(z/.05, (z/.05).round())
    assert (cw.bounded_code(torch.randn(100, 16)*100).norm(dim=1) <= 2).all()
    assert not cw.CleanPhaseOperator().encode_law(q, v, L).any()
    z.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.E_law.parameters())
    codes = z.detach().clone()
    a = m.step(s, noise=eps, z_law=codes)
    m.absorb_code_(codes.mean(0), codes)
    b = m.step(s, noise=eps, z_law=m.encode_law(q, v, L))
    torch.testing.assert_close(a.v, b.v)
    torch.testing.assert_close(codes, m.encode_law(q, v, L))
    for factor in m.motion.factors():
        assert torch.linalg.matrix_norm(factor, ord=2) <= 1.00001
    bits = cw.total_mdl_bits(m, z, persistent_bits=19)
    assert bits["total_bits"] == sum(x for k, x in bits.items() if k not in ("K_eff", "total_bits"))
    assert min(bits[k] for k in ("theta_0_bits", "E_env_bits", "E_law_bits")) > 0


def test_critic_detach_and_value_equivalence():
    m, s, eps = sample()
    y = m.step(s, noise=eps)
    a, b = cw.state_path([s, y]), cw.state_path([y, s])
    c, value = cw.ContinuationCritic(m.cfg), cw.ContinuationValuePredictor(m.cfg)
    loss, gap = cw.critic_loss(c, a, b)
    assert 0 <= gap <= 1
    loss.backward()
    assert all(p.grad is None for p in m.parameters())
    cw.value_loss(value, c.eval(), s, y, a, b).backward()
    assert all(p.grad is None for p in m.parameters())
    value.zero_grad(set_to_none=True)
    target = torch.ones(len(s.q), requires_grad=True)
    correction = cw.wm_continuation_loss(m, value, s, target)
    correction.backward()
    assert m.motion.weight.grad.isfinite().all() and m.motion.weight.grad.abs().sum() > 0
    assert target.grad is None and all(p.grad is None and p.requires_grad for p in value.parameters())
    value.eval()
    torch.testing.assert_close(value(s), value(s.q, s.v*s.v_ref, s.length))
    assert ((value(s) > 0) & (value(s) < 1)).all()


def test_non_cubic_box_rejected_and_scalar_bath():
    m, s, eps = sample()
    with pytest.raises(ValueError, match="cubic"):
        m.initialize(s.q, s.v, torch.tensor([[10., 10., 11.]]).expand(2, 3))
    xi = torch.zeros_like(eps)
    xi[:, -1] = eps[:, -1]
    cold = m.step(s, noise=xi*0)
    warm = m.step(s, noise=xi)
    assert not torch.equal(cold.dl, warm.dl)
    assert not torch.equal(cold.v, warm.v)
    # Arbitrary external code magnitudes cannot bypass the quantized ball.
    code = torch.randn(2, 16)*100
    raw = m.step(s, noise=eps, z_law=code)
    clipped = m.step(s, noise=eps, z_law=cw.bounded_code(code))
    torch.testing.assert_close(raw.v, clipped.v)


def test_zero_code_recenter_and_ste():
    layer = cw.ModulatedLinear(8, 3, 5, 2)
    x = torch.randn(4, 10, 8)
    code = torch.randn(4, 5, requires_grad=True)
    z = cw.quantize_ste(code)
    z.sum().backward()
    torch.testing.assert_close(code.grad, torch.ones_like(code))
    before = layer(x, z)
    shift = z.mean(0)
    layer.absorb_code_(shift)
    torch.testing.assert_close(layer(x, z-shift), before)


class Ballistic:
    def __init__(self, material, atoms, batches, device, seed):
        self.b = batches

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def set_state(self, q, v, box, types=None):
        if (q[..., 0] < 0).any():
            raise RuntimeError("close-contact error")
        self.q, self.v, self.box = q.copy(), v.copy(), box.copy()
        self.elapsed_steps = 0

    def step_block(self, n, dt, **kwargs):
        self.q = (self.q+self.v*n*dt) % self.box[:, None]
        self.elapsed_steps += n

    def get_state(self):
        return dict(q=self.q.copy(), v=self.v.copy(), box=self.box.copy())

    def eval_forces(self):
        return self.v, np.ones(self.b), self.box


def test_oracle_and_conserved_splits():
    m, s, _ = sample()
    xyz = torch.cartesian_prod(*[torch.arange(3.)]*3)[:12]*5+2
    s = m.initialize(xyz.expand(2, -1, -1), s.v, 20.)
    oracle = cw.FastEAMOracle(engine=Ballistic)
    ctrl = cw.ProtocolControl()
    q, v, L = cw.state_to_physical(s)
    md = oracle.branch_short(q, v, L, ctrl, 2, 2, True)
    assert md.valid.all() and md.path.q.shape == (4, 3, 12, 3)
    assert [x.shape for x in md.mechanics] == [(4, 12, 3), (4,), (4, 3)]
    torch.testing.assert_close(md.path.increments()[0][::2, 0], v*.1)
    pair = oracle.paired_continuation(s, m, ctrl, 2, 4)
    assert pair.valid.all() and pair.tau_b.q.shape == (2, 4, 12, 3)
    torch.testing.assert_close(pair.state_a.q, md.endpoint().q[::2])
    for state, path in [(pair.state_a, pair.tau_a), (pair.state_b, pair.tau_b)]:
        torch.testing.assert_close(image(path.q[:, 0]-state.q)*state.length, state.v*state.v_ref*.1)
    q[0, 0, 0] = -1.
    bad = oracle.branch_short(q, v, L, ctrl, 1)
    assert bad.valid.tolist() == [False, False, True, True] and len(bad.errors) == 2
    pool = oracle.weighted_ensemble_step([(s, .75), (pair.state_a, .25)],
                                        lambda x: float(x is s), splits=3)
    assert [w.weight for w in pool] == [.25]*4
    f, p, w = m.predict_mechanics(s)
    assert cw.greybox_mechanical_loss(f, p, w, f, p.sum(1), w, (1., 1., 1.)) < 1e-10


def test_sealed_statistics_and_clock():
    times = torch.arange(977, dtype=torch.float64)*.1
    experiment.check_clock(times, 977)
    times[17:] += .1
    with pytest.raises(ValueError):
        experiment.check_clock(times, 977)
    counts = np.zeros((2, 4, 960))
    counts[0, :, 39] = 10
    stats = experiment.event_stats(counts, 100, np.array([[0, 0], [1, 1], [1, 0]]))
    assert stats["p10_curve_ps"]["4"] == stats["p10_96ps"] == .5
    assert stats["t10_med_ps"] == 4 and stats["rmst96_ps"] == 50
    assert len(stats["p10_curve_ps"]) == 25
    assert experiment.event_stats(counts*0, 100, np.array([[0, 1]]))["t10_med_ps"] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_parity():
    model, s, noise = sample(b=3, n=64)
    cfg = replace(model.cfg, max_neighbors=64)
    fast = cw.CleanPhaseOperator(cfg).cuda()
    ref = cw.CleanPhaseOperator(replace(cfg, fast_kernels=False)).cuda()
    ref.load_state_dict(fast.state_dict())
    s = cw.CleanState(*(x.detach().cuda() if x is not None else None for x in s))
    a, b = [m.step(s, noise=noise.cuda()) for m in (fast, ref)]
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=3e-4, rtol=3e-4)
    for x in (a, b):
        x.v.square().mean().backward()
    torch.testing.assert_close(fast.current.radial.weight.grad, ref.current.radial.weight.grad,
                               atol=2e-5, rtol=3e-4)


@pytest.mark.parametrize("arm", ["raw", "cont", "greybox"])
def test_train_arms(arm, monkeypatch):
    # No test split is passed to the trainer, even during final audit fitting.
    m, _, _ = sample(b=1, n=5)
    times = torch.arange(977, dtype=torch.float64)*.1
    data = dict(q=torch.rand(2, 977, 5, 3)+torch.arange(5.)[None, None, :, None]*5+1,
                v=torch.randn(2, 977, 5, 3)*.1,
                box=(32+torch.rand(2, 977, 1)*.01).expand(-1, -1, 3), time_ps=times)
    args = SimpleNamespace(arm=arm, updates=1, fork_every=1, cont_every=1, audit_updates=1,
                           seed=100, lr=.0001)
    oracle = cw.FastEAMOracle(engine=Ballistic)
    calls = Mock(wraps=m.predict_mechanics)
    monkeypatch.setattr(m, "predict_mechanics", calls)
    audit, training, records = experiment.train(data, m, oracle, args, "cpu")
    assert not audit.training and "D_future" in records[-1]
    row = records[0]
    assert np.isfinite(row["loss"]) and row["live"] > 0
    assert ("mechanical" in row) == (arm == "greybox") == bool(calls.call_count)
    assert ("continuation" in row) == (arm != "raw") == (training["value"] is not None)
    if arm != "raw":
        assert row["pool_mass"] == pytest.approx(1.)


def test_build_quench_prefix_and_seal(monkeypatch):
    controls = []
    class Quench(Ballistic):
        def step_block(self, n, dt, **kwargs):
            controls.append((n, dt, kwargs))
            super().step_block(n, dt, **kwargs)
    monkeypatch.setattr(experiment.eam, "FastEAMBatchedGPU", Quench)
    monkeypatch.setattr(experiment, "init_bulk", lambda *a: (np.arange(24.).reshape(1, 8, 3)+1, np.ones((1, 3))*32,
                                                            None, np.zeros(8)))
    monkeypatch.setattr(experiment.eam, "thermal_velocities",
                        lambda *a, seed, **kw: np.random.default_rng(seed).normal(size=(1, 8, 3))*.01)
    monkeypatch.setattr(experiment, "melt_and_verify", lambda *a: None)
    save = Mock()
    monkeypatch.setattr(experiment, "atomic", save)
    experiment.main(["build-clean476", "--out", "unused", "--train-parents", "1", "--test-parents", "1"])
    bank = save.call_args.args[1]
    assert bank["train"]["q"].shape == (1, 977, 8, 3)
    assert bank["test"]["panel"][0].shape == (8, 2, 8, 3)
    assert "panel" not in bank["train"] and bank["test"]["seed"] != bank["train"]["seed"]
    assert controls[0][0:2] == (20000, .001) and controls[1][0] == 400
    assert all(c["mode"] == 2 and c["temp_end"] == 476 and c["tau_t"] == .1 and c["tau_p"] == .5
               for _, _, c in controls)

    # A deterministic ballistic predictor should reproduce all 960 MD readouts,
    # including the final frame. Exercise the real sealed label function on CPU.
    m = cw.CleanPhaseOperator(cw.CleanConfig(hidden=16, max_neighbors=8))
    def drift(s, *args, **kwargs):
        return s._replace(q=(s.q+s.v*s.v_ref*.1/s.length).remainder(1))
    monkeypatch.setattr(m, "step", drift)
    stats, curves = experiment.sealed_evaluation(bank["test"], m, cw.ContinuationCritic(m.cfg).eval(),
                                                 cw.FastEAMOracle(engine=Quench), "cpu", 22)
    assert stats["atom_mae_pct"] == 0
    assert stats["D_future_null"] == 0 and stats["D_future_heldout_valid_parents"] == 1
    assert stats["disp_mean_rmse_pct"] < .01 and stats["vel_mean_rmse_pct"] < .01
    assert stats["rmst96_ps"] == stats["md"]["rmst96_ps"]
    assert stats["v2_ratio_96ps"] == pytest.approx(1.)
    assert len(curves.splitlines()) == 962 and curves.splitlines()[-1].startswith("96.0,")


def test_raw_tail_and_sparse_gradients():
    q = torch.cartesian_prod(*[torch.arange(4.)]*3).reshape(1, 1, 64, 3)/4
    q = q.repeat(1, 4, 1, 1)
    v = torch.randn_like(q)
    L = torch.full((1, 4, 1, 1), 20.)
    truth = cw.Path(q, v, L)
    bad = q.clone()
    bad[:, -1, 1, 2] = .35/4
    pred = cw.Path(bad.requires_grad_(), v, L)
    loss = cw.raw_joint_energy_score(pred, pred, truth)
    assert loss > 3.
    loss.backward()
    assert pred.q.grad.isfinite().all() and pred.q.grad[:, -1].abs().sum() > 0
    # A permutation after the coherent window leaves all remaining observables unchanged.
    perm = torch.randperm(64)
    moved = cw.Path(torch.cat((q[:, :-1], q[:, -1:, perm]), 1),
                    torch.cat((v[:, :-1], v[:, -1:, perm]), 1), L)
    assert cw.raw_joint_energy_score(moved, moved, truth) < 1e-5
    for n in (1, 2, 65):
        q = torch.rand(1, 5, n, 3)
        v = torch.randn_like(q)
        L = torch.ones(1, 5, 1, 1)
        other = cw.Path(q.clone().requires_grad_(), v, L)
        y = cw.Path(q.roll(1, 1), v, L)
        score = cw.raw_joint_energy_score(other, other, y, cutoff=.4, max_neighbors=2)
        score.backward()
        assert score.isfinite() and other.q.grad.isfinite().all()


def test_calibration_strain_and_independent_innovations():
    m, s, eps = sample()
    assert m.version == "v8.2.1-Clean" and m.noise_width == 16 and m.cfg.substeps == 4
    _, _, sl = m.calibrate_(cw.state_path([s, s._replace(length=s.length*1.03)]))
    assert sl > .005 and m.s_dl.item() == pytest.approx(.005)
    assert m.motion.bias.view(2, 18)[:, -1].tolist() == pytest.approx([0., .02])
    captured = []
    h1 = m.current.register_forward_pre_hook(lambda module, args: captured.append(args[-1]))
    h2 = m.proposed.register_forward_pre_hook(lambda module, args: captured.append(args[-1]))
    m.step(s, noise=eps)
    h1.remove()
    h2.remove()
    for i in range(4):
        torch.testing.assert_close(captured[i][..., :3], eps[:, :-1, 3*i:3*i+3])
    with torch.no_grad():
        m.box[-1].weight.zero_()
        for direction in (1, -1):
            m.box[-1].bias.copy_(torch.tensor([100.*direction, -100.]))
            prev = s
            for y in m.rollout(s, 50):
                assert (y.length/y.l_ref).log().abs().max() < .100001
                torch.testing.assert_close(y.dl, (y.length/prev.length).log())
                torch.testing.assert_close(y.dl_ema, prev.dl_ema.lerp(y.dl, .1))
                prev = y
            torch.testing.assert_close((prev.length/s.length).log(), torch.full_like(s.dl, direction*.1))


def test_precheck_postcheck_and_material_routing():
    calls = []
    class Explosive(Ballistic):
        def __init__(self, material, atoms, batches, **kw):
            calls.append((material, batches))
            super().__init__(material, atoms, batches, **kw)

        def get_state(self):
            st = super().get_state()
            if self.elapsed_steps:
                st["v"][1] *= 100
                st["q"][2] = np.nan
                st["box"][3] = 13.5
            return st

        def eval_forces(self):
            f, e, w = super().eval_forces()
            f = f.copy()
            f[4] = 5000
            e[5] = np.inf
            return f, e, w

    q = torch.tensor([[[0., 0., 0.], [3., 0., 0.]]]).repeat(9, 1, 1)
    q[0, 1, 0] = 19.
    v = torch.ones_like(q)
    v[2, 0, 0] = torch.nan
    box = torch.full((9, 3), 20.)
    box[1] = 13.5
    oracle = cw.FastEAMOracle(engine=Explosive)
    result = oracle.branch_short(q, v, box, cw.ProtocolControl(), 1, 1, True, material="Ni")
    assert calls == [("Ni", 6)]
    assert result.valid.nonzero().flatten().tolist() == [3]
    assert result.errors[0] == "precheck close contact r_min < 1.45A"
    assert "box" in result.errors[1] and "nonfinite" in result.errors[2]
    assert all(result.errors[i] == "postcheck overlap energy/force spike" for i in range(4, 9))


def test_curriculum_and_skipped_updates():
    assert [experiment.curriculum(i, 10)[:2] for i in (1, 2, 3, 5, 6, 10)] == [
        (1, 2), (1, 2), (2, 6), (2, 6), (3, 16), (3, 16)]
    net = torch.nn.Linear(1, 1, bias=False)
    net.weight.data.zero_()
    opt = torch.optim.AdamW(net.parameters())
    for loss in (net.weight.sum()*torch.nan, net.weight.sqrt().sum()):
        row = {}
        assert not experiment.optimize(loss, net, opt, row)
        assert row["skipped_grad"] and net.weight.grad is None and not opt.state


def synthetic_bank(materials, horizon, seed=82):
    rng = torch.Generator().manual_seed(seed)
    b = len(materials)
    n = 8
    xyz = torch.cartesian_prod(*[torch.arange(2.)]*3)*8+3
    q = xyz+torch.rand(b, 17+horizon, n, 3, generator=rng)*.01
    v = torch.randn(q.shape, generator=rng)*.05
    box = (24+torch.rand(b, 17+horizon, 1, generator=rng)*.03).expand(-1, -1, 3)
    temps = [476 if m == "Al" else 900 for m in materials]
    return dict(q=q, v=v, box=box, time_ps=torch.arange(17+horizon, dtype=torch.float64)*.1,
                temp_K=temps, material=materials,
                protocols=[experiment.protocol_for(m, t)._asdict() for m, t in zip(materials, temps)])


@pytest.mark.parametrize("task", ["clean476", "multitemp", "discovery"])
def test_overnight_commands(task, tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(experiment.eam, "FastEAMBatchedGPU", Ballistic)
    clean = task == "clean476"
    discovery = task == "discovery"
    horizon = 960 if clean else 16
    mats = ["Al", "Ni"] if discovery else ["Al", "Al"]
    train = synthetic_bank(mats, horizon)
    bank = dict(train=train, atoms=8, materials=sorted(set(mats)), protocol=experiment.HOLD._asdict(),
                timing=cw.CleanConfig().timing(horizon))
    if discovery or clean:
        test = bank["test"] = synthetic_bank(mats, horizon, 111)
    if clean:
        q, v, box = [test[k][:, 16] for k in ("q", "v", "box")]
        panel = cw.FastEAMOracle().branch_short(q, v, box, experiment.HOLD, 1, 8)
        test.update(panel=tuple(panel.path), panel_time_ps=test["time_ps"][16:18])
    path = tmp_path/"bank.pt"
    torch.save(bank, path)
    result = experiment.main(["run-"+task, "--out", str(tmp_path), "--bank", str(path),
                              "--gpu", "-1", "--arm", "cont" if discovery else "raw",
                              "--updates", "1", "--fork-every", "1", "--cont-every", "1",
                              "--audit-updates", "0"])
    checkpoint = torch.load(tmp_path/"checkpoint.pt", map_location="cpu", weights_only=True)
    assert checkpoint["best_update"] == 1 and "last_state" in checkpoint
    assert checkpoint["model"]["s_dl"] > 0
    metrics = json.loads((tmp_path/"metrics.jsonl").read_text().splitlines()[0])
    assert metrics["archive_frames"] == 16 and metrics["live"] > 0
    if clean:
        assert result["rmsd_96ps_A"]**2 == pytest.approx(result["msd_96ps_A2"])
        assert (tmp_path/"summary.json").exists()
    elif discovery:
        assert result["interventions"]["n"] == 6 and result["K_eff"] > 0
        assert metrics["fork_protocol"] not in train["protocols"]
        assert (tmp_path/"discovery_summary.json").exists()
    else:
        assert (tmp_path/"train_summary.json").exists()


def test_ttt88_archives(tmp_path, monkeypatch):
    import csv
    model = cw.CleanPhaseOperator(cw.CleanConfig(hidden=24, max_neighbors=16, multi_law=True))
    ckpt = tmp_path/"checkpoint.pt"
    torch.save(dict(model=model.state_dict(), config=experiment.asdict(model.cfg)), ckpt)
    data = synthetic_bank(["Al", "Al"], 960)
    targets = np.zeros((2, 976, 7), np.int32)
    targets[:, :16, 0] = 8
    targets[0, 55, 0] = 8
    np.savez(tmp_path/"T0476.npz", q_pref=data["q"][:, :17], v_pref=data["v"][:, :17],
             box_pref=data["box"][:, :17], targets=targets, side=8,
             md_temp_K=np.full((2, 976), 476.), md_box_L=np.full((2, 976), 24.),
             md_msd_A=np.full((2, 976), 2.))
    calls = []
    def drift(self, s, protocol, noise, z_law):
        assert z_law.shape == (2, 16) and protocol.shape == (2, 9)
        calls.append(len(s.q))
        return s
    monkeypatch.setattr(cw.CleanPhaseOperator, "step", drift)
    summary = experiment.main(["eval-ttt88", "--checkpoint", str(ckpt), "--bench-dir", str(tmp_path),
                               "--out", str(tmp_path/"report"), "--gpu", "-1", "--reps", "2"])
    assert calls == [2]*960 and len(summary["z_law_mean"]) == 16
    with (tmp_path/"report.csv").open() as f:
        row = next(csv.DictReader(f))
    assert float(row["md_p10"]) == .5 and float(row["md_t10_ps"]) == 4.
    assert float(row["md_rmst96_ps"]) == 50 and float(row["wm_end_rmsd_A"]) == 0.
    assert (tmp_path/"report_summary.json").exists()

@pytest.mark.parametrize("task", ["multitemp", "discovery"])
def test_bank_defaults_and_protocols(task, monkeypatch):
    save = Mock()
    monkeypatch.setattr(experiment, "atomic", save)
    def tiny(n, parents, seed, gpu, material, temp, horizon):
        data = synthetic_bank([material]*parents, horizon, seed)
        data["temp_K"] = [temp]*parents
        data["protocols"] = [experiment.protocol_for(material, temp)._asdict()]*parents
        return dict(data, seed=seed)
    monkeypatch.setattr(experiment, "build_split", tiny)
    experiment.main(["build-"+task, "--out", "unused"])
    bank = save.call_args.args[1]
    train = bank["train"]
    if task == "discovery":
        assert bank["atoms"] == 1024 and len(train["q"]) == 48
        assert experiment.verify_split(train) == 160
        test = bank["test"]
        assert len(test["q"]) == 12 and set(test["seeds"]).isdisjoint(train["seeds"])
        assert set(zip(train["material"], train["temp_K"])).isdisjoint(zip(test["material"], test["temp_K"]))
    else:
        assert bank["atoms"] == 2048 and len(train["q"]) == 32
        assert experiment.verify_split(train) == 240
        assert train["temp_K"][::2] == experiment.TEMPS["Al"]
    mats, controls, features = experiment.conditions(train)
    assert features.shape == (len(mats), 9)
    for mat, temp, control in zip(mats, train["temp_K"], controls):
        assert control == cw.ProtocolControl(2, temp, temp, .1, 0., .5, experiment.MATERIALS[mat]["beta"])


def test_paired_precheck_excludes_invalid_origins():
    m, s, _ = sample()
    oracle = cw.FastEAMOracle(engine=Ballistic)
    ctrl = cw.ProtocolControl()
    assert not oracle.paired_continuation(s, m, ctrl, 1, 2).valid.any()
    pos = torch.cartesian_prod(*[torch.arange(3.)]*3)[:12]*5+2
    state = m.initialize(pos.repeat(2, 1, 1), s.v, 20.)
    state.q[0, 0] = state.q[0, 1]
    pair = oracle.paired_continuation(state, m, ctrl, 2, 4)
    assert pair.valid.tolist() == [False, True]
    assert pair.tau_b.q[1].isfinite().all()
