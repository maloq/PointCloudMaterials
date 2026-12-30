"""CPU contract tests and a CUDA kernel parity check for HypoWM."""
import copy
import math
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn

from hypowm import (CoherentPhaseOperator, HypoConfig, OracleItem, Transition,
                    adaptive_rollout, calibrate_operator, coherence_diagnostics,
                    coherence_loss, dt_from_u, make_state, oracle_relative_error,
                    semigroup_ck_loss, tau_kin, transition_distance, u_from_dt)
from hypowm.discover import (evaluate_library_2d_6d, physical_cells, run_hybrid_ab,
                             run_variant_a, run_variant_b, train_baseline_erm, complete_link)
from hypowm.mdl import code_bits, core_bits, library_mdl_bits, prune_core_, quantize_ste
from hypowm.modulation import ModulatedLinear


@pytest.fixture(autouse=True)
def deterministic():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(80)
        yield
    torch.set_num_threads(threads)


def sample(device="cpu", alloy=False, b=2, n=16):
    model = CoherentPhaseOperator(HypoConfig(hidden=24)).to(device)
    q = torch.rand(b, n, 3, device=device)
    v = torch.randn_like(q)
    tags = torch.arange(n, device=device) % 2 if alloy else None
    s = model.initialize(q*8, v, 8., tags)
    eps = torch.randn(b, n+1, model.noise_width, device=device)
    return calibrate_operator(model, [s]), s, eps


def test_identity_and_noisy_tangent():
    m, s, noise = sample(alloy=True)
    y = m(s, 0., noise)
    for x, x0 in zip(y.state, s):
        assert torch.equal(x, x0)
    assert torch.count_nonzero(y.dx_phys) == torch.count_nonzero(y.dl) == 0
    assert torch.equal(y.state.v*y.state.rms, s.v*s.rms)
    for eps in (noise, noise*0):
        u = 1e-5
        a = m(s, u, eps)
        torch.testing.assert_close(a.dx_phys/(s.ell*u), s.v, atol=2e-5, rtol=2e-5)
    y = m(s, .3, noise)
    torch.testing.assert_close(y.state.v.square().mean((1, 2)), torch.ones(2))
    torch.testing.assert_close((s.q + y.dx_phys/y.state.length).remainder(1), y.state.q)
    assert not torch.equal(y.state.rms, s.rms)
    m(s, torch.tensor([0., .1]), noise).state.rms.sum().backward()
    assert m.drift.weight.grad.isfinite().all()


def transform_noise(eps, rotation, perm):
    out = eps.clone()
    out[:, :-1] = eps[:, perm]
    out[:, :-1, :12] = (out[:, :-1, :12].unflatten(-1, (4, 3)) @ rotation).flatten(-2)
    return out


@pytest.mark.parametrize("continuous", [True, False])
def test_joint_symmetries(continuous):
    m, s, eps = sample(alloy=True)
    # General rotations require a common Euclidean chart. Cube isometries also
    # preserve bonds that cross periodic seams.
    if continuous:
        s = s._replace(q=.37+.26*s.q)
        rot = torch.linalg.qr(torch.randn(3, 3)).Q
    else:
        rot = torch.eye(3)[[1, 0, 2]]
    perm = torch.randperm(s.q.size(1))
    shift = torch.tensor([.87, .52, .21])
    def move(q):
        return (q[:, perm] @ rot + shift).remainder(1)
    t = s._replace(q=move(s.q), v=s.v[:, perm] @ rot, types=5-s.types[:, perm],
                   species_sig=s.species_sig[:, perm])
    z = torch.randn(2, 16)*.2
    a = m(s, .08, eps, z)
    b = m(t, .08, transform_noise(eps, rot, perm), z)
    for x, target in [(b.dx_phys, a.dx_phys[:, perm] @ rot), (b.state.q, move(a.state.q)),
                      (b.state.v, a.state.v[:, perm] @ rot), (b.dl, a.dl), (b.u_coh, a.u_coh)]:
        torch.testing.assert_close(x, target, atol=2e-5, rtol=2e-5)


def test_units_and_r3_r4_observability():
    m, s, eps = sample()
    hot = s._replace(rms=s.rms*math.sqrt(1080/760))
    calibrate_operator(m, [s, hot])
    torch.testing.assert_close(m.rms_ref, torch.cat([s.rms, hot.rms]).log().mean().exp())
    ctx = m.context(s, .2, eps[:, -1, 1:3])
    assert ctx.shape == (2, 1, 8)
    torch.testing.assert_close(ctx[:, 0, 6:], eps[:, -1, 1:3]/math.sqrt(48))
    assert (m.context(hot, .2)[..., 4] > ctx[..., 4]).all()
    assert not torch.allclose(m(hot, .2, eps).state.v, m(s, .2, eps).state.v)
    def rescale(state):
        return state._replace(length=state.length*8, rms=state.rms*2)
    t = rescale(s)
    other = calibrate_operator(copy.deepcopy(m), [t, rescale(hot)])
    torch.testing.assert_close(tau_kin(t), 4*tau_kin(s))
    torch.testing.assert_close(u_from_dt(t, dt_from_u(s, .2)*4), torch.full((2,), .2))
    torch.testing.assert_close(ctx, other.context(t, .2, eps[:, -1, 1:3]))
    a, b = m(s, .2, eps), other(t, .2, eps)
    torch.testing.assert_close(a.dx_phys*8, b.dx_phys)
    torch.testing.assert_close(a.state.v, b.state.v)
    torch.testing.assert_close(a.state.length*8, b.state.length)


def test_absorption_and_mdl():
    m, s, eps = sample()
    z = torch.randn(2, 16)
    shift = torch.randn(16)*.4
    a = m(s, .25, eps, z)
    m.absorb_code_(shift)
    b = m(s, .25, eps, z-shift)
    for x, y in zip((*a.state[:4], *a[1:]), (*b.state[:4], *b[1:])):
        assert (x-y).abs().max() < 1e-5
    layer = ModulatedLinear(7, 5, bias=False)
    for f, axis in zip(layer.factors(), (0, 1, 1)):
        assert (f.norm(dim=axis) <= 1.000001).all()
    raw = torch.tensor([.11, -.04, 0.], requires_grad=True)
    quantize_ste(raw).sum().backward()
    assert torch.equal(raw.grad, torch.ones_like(raw))
    assert code_bits(raw*0) == 1
    assert code_bits(raw) == pytest.approx(1+2+math.log2(3)+2+2*(math.log2(3)+1))
    bits = core_bits(m)
    assert core_bits(prune_core_(copy.deepcopy(m), .03)) < bits
    assert core_bits(CoherentPhaseOperator(HypoConfig(hidden=12))) < bits
    for factor in (.2, 5.):
        other = copy.deepcopy(m)
        with torch.no_grad():
            for p in other.parameters():
                p.mul_(factor)
        assert (core_bits(other)-bits)*(factor-1) > 0
    result = library_mdl_bits(m, z, 17)
    assert result["assign_bits"] == 17 and result["K_eff"] == 2


def test_coherence_adaptation_and_scores():
    m, s, eps = sample()
    u = torch.tensor([.15, .31])
    pred = m.predict_coherence(s)
    assert ((m.cfg.u_min <= pred) & (pred <= m.cfg.u_max)).all()
    torch.testing.assert_close(pred, m(s, u, eps).u_coh)
    d = coherence_diagnostics(m, s, u)
    assert all(x.shape == (2,) and x.isfinite().all() for x in d.values())
    horizon = torch.tensor([.1, .6], requires_grad=True)
    coherence_loss(horizon, u, torch.tensor([0., 1.]), torch.zeros(2), m.cfg).backward()
    assert horizon.grad[0] < 0 < horizon.grad[1]
    teacher = copy.deepcopy(m)
    semigroup_ck_loss(m, teacher, s, u).backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert m.drift.weight.grad.isfinite().all() and m.drift.weight.grad.norm() > 0
    target = dt_from_u(s, torch.tensor([.05, m.cfg.u_max+.1]))
    out = adaptive_rollout(m, s, target, draws=2)
    torch.testing.assert_close(out.dt_history.sum(0), target.repeat(2))
    assert out.u_history.shape[0] >= 2
    assert out.sigma_div_history.max() > 0
    short = adaptive_rollout(m, s, dt_from_u(s, .01), verify_ck=True)
    torch.testing.assert_close(short.u_history[0], torch.full((2,), .01))
    with pytest.raises(RuntimeError):
        adaptive_rollout(m, s, target, max_steps=1)
    a = m(s, u, eps)
    item = OracleItem(s, dt_from_u(s, u), [a.state], [a.dx_phys])
    assert math.isfinite(oracle_relative_error(m, item, draws=2)["E_rel"])
    distance = transition_distance(a.state, a.state, s, u, a.dx_phys, a.dx_phys+s.length, m)
    assert (distance > 1).all()


class ToyLaw(nn.Module):
    """Learn a reduced transport coefficient with a low-rank perturbation."""
    def __init__(self):
        super().__init__()
        self.cfg = HypoConfig(code_dim=2, rank=1)
        self.register_buffer("ell_ref", torch.ones(()))
        self.register_buffer("rms_ref", torch.ones(()))
        self.register_buffer("order_mean", torch.zeros(32))
        self.register_buffer("order_std", torch.ones(32))
        self.law = ModulatedLinear(1, 1, 2, 1, bias=False)
        self.speed = nn.Linear(24, 1, bias=False)
        with torch.no_grad():
            self.law.weight.fill_(1.)
            self.law.A_raw.fill_(1.)
            self.law.B_raw.fill_(1.)
            self.law.M_raw.copy_(torch.tensor([[1., 0.]]))
            self.speed.weight.uniform_(-.012, .012)

    def absorb_code_(self, z):
        self.law.absorb_code_(z)

    def predict_coherence(self, s, z=None):
        return s.rms.flatten()*0+1

    def forward(self, s, u, noise=None, z=None):
        r = s.v.norm(dim=-1, keepdim=True)
        features = (r*torch.arange(1, 25)).cos()
        factor = self.law(torch.ones_like(r), z)+self.speed(features)/math.sqrt(features.size(-1))
        dx = factor*s.ell*u[:, None, None]*s.v
        return Transition(s._replace(q=(s.q+dx/s.length).remainder(1)), dx,
                          s.length*0, self.predict_coherence(s))


def toy_bank():
    s = make_state(torch.rand(1, 8, 3), torch.randn(1, 8, 3), 1.)
    def item(speed, factor):
        origin = s._replace(rms=s.rms*speed)
        dx = origin.ell*.08*factor*origin.v
        end = origin._replace(q=(origin.q+dx/origin.length).remainder(1))
        return OracleItem(origin, dt_from_u(origin, .08), [end, end], [dx, dx])
    easy, rare = item(1., 1.), item(2., 1.5)
    return [easy]*3+[rare]


def test_oracle_relative_error_persistence_and_scale():
    m = ToyLaw()
    with torch.no_grad():
        m.speed.weight.zero_()
        m.law.weight.zero_()
    s = toy_bank()[0].state0
    for scale in (.5, 1., 4.):
        dx = scale*s.ell*.4*s.v
        end = s._replace(q=(s.q+dx/s.length).remainder(1))
        item = OracleItem(s, dt_from_u(s, .4), [end]*2, [dx]*2)
        assert oracle_relative_error(m, item, draws=2)["E_rel"] == pytest.approx(1., abs=1e-4)
        exact = torch.tensor([scale, 0.])
        assert oracle_relative_error(m, item, exact, draws=2)["E_rel"] == pytest.approx(0., abs=1e-5)


def test_discovery():
    bank = toy_bank()
    m = ToyLaw()
    opts = dict(updates=20, lr=.0002, draws=2, epsilon=.25, ck_every=0)
    base = train_baseline_erm(copy.deepcopy(m), bank, balanced_cells=False, **opts)
    a = run_variant_a(copy.deepcopy(m), bank, prune=.025, **opts)
    b = run_variant_b(copy.deepcopy(m), bank, prune=.025, rounds=2, **opts)
    cells = a.events[0]["cells"]
    assert cells[0] == cells[1] == cells[2] != cells[3]
    assert len(a.clusters) == len(a.transplant_matrix) == len(a.events[0]["codes"]) == 2
    assert a.transplant_matrix[cells[0]][cells[3]] > a.epsilon
    assert a.events[0]["codes"][0] != a.events[0]["codes"][1]
    assert len(a.codes) == 2 and (a.codes == 0).all(1).sum() == 1
    assert b.events[0]["counterexample"] == 3 and b.events[0]["covered"] == [0, 1, 2]
    assert len(b.codes) == 2
    scores = [evaluate_library_2d_6d(lib, bank, core_bits_ref=core_bits(m)) for lib in (base, a, b)]
    baseline, sharp, active = scores
    assert sharp["G"] == active["G"] == 1 > baseline["G"]
    assert active["C"] > baseline["C"]
    assert active["C"] == pytest.approx(.5*(active["C_core"]+active["C_codes"]))
    assert active["C_codes"] == pytest.approx(1/(1+(active["code_bits"]+4)/128))
    assert active["compression_vs_ponies"] == pytest.approx(2*active["core_bits"]/active["total_bits"])
    assert not a.codes[sharp["regimes"][0]["hypothesis"]].any()
    assert physical_cells(m, bank).unique().numel() == 2
    assert evaluate_library_2d_6d(base, bank[2:])["G"] == baseline["G"] == .5
    assert not active["omega_bar"]


def test_live_oracle_rollback_and_hybrid():
    # A-B and B-C compatibility alone cannot authorize an A-C merge.
    assert len(complete_link([[0., .1, 1.], [.1, 0., .1], [1., .1, 0.]], .2)) == 2
    bank = toy_bank()
    model = ToyLaw()
    opts = dict(updates=0, epsilon=.25, draws=2, prune=0.)
    lib = run_hybrid_ab(model, bank[:1], lambda library, t: bank[-1], rounds=1, **opts)
    challenge = next(x for x in lib.events if x["phase"] == "challenge")
    assert challenge["counterexample"] == 1 and challenge["rollback"]
    assert len(lib.transplant_matrix) == 2 and len(lib.codes) == 1
    assert evaluate_library_2d_6d(lib, bank, bank[3:])["G_unseen"] == 0


def test_balanced_training_and_fixed_n(monkeypatch):
    import hypowm.discover as discovery
    from tools.liquid.v80_experiment import _constant_n_seed_or_slab

    for metal in ("Al", "Fe", "Ni", "Mg", "AlNi"):
        for kind in ("small_seed", "large_seed", "slab"):
            q, box, count = _constant_n_seed_or_slab(metal, 2048, kind, 42)
            assert q.shape == (2048, 3) and box.shape == (3,) and 0 < count < 2048
            if metal == "AlNi":
                np.testing.assert_allclose(q[1::2]-q[::2], 1.44)
    m, s, eps = sample(b=1)
    assert m.cfg.u_max == 2.5
    bank = []
    with torch.no_grad():
        for u in (.1, .4, 3.):
            target = m(s, min(u, 2.5), eps)
            bank.append(OracleItem(s, dt_from_u(s, u), [target.state], [target.dx_phys]))
    seen = []
    def check_teacher(student, teacher, state, probe, code, split_alpha):
        assert teacher is not m and not teacher.training
        assert not any(p.requires_grad for p in teacher.parameters())
        assert .25 <= split_alpha <= .75
        if seen:
            torch.testing.assert_close(teacher.drift.weight, before.lerp(student.drift.weight, .05))
        seen.append(split_alpha)
        return semigroup_ck_loss(student, teacher, state, probe, code, split_alpha)

    monkeypatch.setattr(discovery, "semigroup_ck_loss", check_teacher)
    es = Mock(wraps=discovery.energy_score_loss)
    monkeypatch.setattr(discovery, "energy_score_loss", es)
    before = m.drift.weight.detach().clone()
    train_baseline_erm(m, [bank], balanced_cells=True, updates=2, ck_every=1)
    assert sorted(float(call.args[4]) for call in es.call_args_list) == pytest.approx([.1, .4])
    assert len(set(seen)) == 2
    assert not torch.equal(m.drift.weight, before)


def test_torture_bank(monkeypatch):
    from tools.liquid import v80_experiment as experiment
    from tools.md import fast_eam_gpu as eam

    pressures = Counter()
    class Ballistic:
        def __init__(self, material, atoms, batches=1, **kwargs):
            self.material, self.shape = material, (batches, atoms, 3)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def set_state(self, q, v, box, types=None, **kwargs):
            if self.material == "AlNi":
                np.testing.assert_array_equal(types, np.arange(self.shape[1]) % 2)
            self.q, self.v = (np.broadcast_to(x, self.shape).copy() for x in (q, v))
            self.box = np.broadcast_to(box, (len(self.q), 3)).copy()
            self.elapsed_steps = 0

        def step_block(self, n, dt=.001, p_target=0., **kwargs):
            pressures[p_target] += 1
            self.q = (self.q + n*dt*self.v) % self.box[:, None]
            self.elapsed_steps += n

        def get_state(self):
            return dict(q=self.q.copy(), v=self.v.copy(), box=self.box.copy())

    monkeypatch.setattr(eam, "FastEAMBatchedGPU", Ballistic)
    monkeypatch.setattr(eam, "thermal_velocities", lambda mat, n, temp, seed, types:
                        np.random.default_rng(seed).normal(size=(1, n, 3)))
    args = SimpleNamespace(size=120, frames=24, atoms=64, branches=2, gpu=0, seed=80,
                           melt_blocks=1, bank=Mock(), device="cpu")
    saved = Mock()
    monkeypatch.setattr(torch, "save", saved)
    experiment.build_bank(args)
    data = saved.call_args.args[0]
    train = data["train"]
    assert len(train) == 120
    assert Counter(r["material"] for r in train[:114]) == {"Al": 86, "Ni": 14, "Fe": 14}
    assert [r["regime"][:2] for r in train[-6:]] == [f"R{i}" for i in range(1, 7)]
    assert set(Counter(r["regime"] for r in data["in_domain"]).values()) == {2}
    assert [len(data[k]) for k in ("in_domain", "unseen_same_laws", "unseen_new_laws")] == [18, 6, 6]
    assert pressures[80000.] == 48
    assert torch.equal(train[0]["origin"][0], train[5]["origin"][0])
    assert not torch.equal(train[0]["origin"][1], train[5]["origin"][1])
    for r in train + data["in_domain"]:
        assert {k for k in r if isinstance(k, int)} == {1, 2, 4, 8, 24}
        if r["regime"].startswith("R3"):
            q, v, box = r["origin"]
        if r["regime"].startswith("R4"):
            a, b, c = r["origin"]
            assert torch.equal(q, a) and torch.equal(box, c)
            assert torch.equal(b, v*math.sqrt(1080/760))
    model = CoherentPhaseOperator()
    alloy = experiment._item(model, data["unseen_new_laws"][1], 1)
    assert alloy.state0.types.unique().tolist() == [0, 1]
    lib = SimpleNamespace(model=model, events=[])
    probe = experiment._live_oracle(data, args)(lib, 0)
    assert len(probe) >= 2 and lib.events[0]["phase"] == "live"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fused():
    m, s, eps = sample("cuda", b=1, n=64)
    ref = CoherentPhaseOperator(HypoConfig(hidden=24, fast_kernels=False)).cuda()
    ref.load_state_dict(m.state_dict())
    a, b = m(s, .1, eps), ref(s, .1, eps)
    torch.testing.assert_close(a.state.v, b.state.v, atol=3e-4, rtol=3e-4)
    a.dx_phys.square().sum().backward()
    assert m.draft.last.weight.grad.isfinite().all()


def test_mixed_multistep_rollout_gradients():
    from hypowm.discover import _rollout_pair
    from hypowm.score import energy_score_loss
    m, s, _ = sample(alloy=True, b=2, n=16)
    dts = torch.cat([dt_from_u(s._replace(**{k: None if v is None else v[:1] for k, v in zip(s._fields, s)}), .2),
                     dt_from_u(s._replace(**{k: None if v is None else v[1:] for k, v in zip(s._fields, s)}), 4.6)])
    z = nn.Parameter(torch.zeros(2, m.cfg.code_dim))
    a, b = _rollout_pair(m, s, dts, z, max_steps=3)
    loss = energy_score_loss(a, b, s, s, dts/tau_kin(s), torch.zeros_like(s.q), m)
    loss.backward()
    assert z.grad is not None and z.grad.isfinite().all()
    assert m.drift.weight.grad is not None
    for name, p in m.named_parameters():
        if p.grad is not None:
            assert p.grad.isfinite().all(), f"Nonfinite grad in {name}"
