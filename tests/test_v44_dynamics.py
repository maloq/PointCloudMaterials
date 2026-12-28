"""Emergent crystallization dynamics, proper scores and liquid CLI integration."""

import csv
import math
from unittest.mock import patch

import pytest
import torch

from fibwm import graph
from fibwm.codes import Rate
from fibwm.correlation import distributional_score
from fibwm.geometry import geometry
from fibwm.model import Config, State, WorldModel
from fibwm.train import backward_objective, checkpoint_config, objective, restore
from tools.liquid import local_70_30 as local
from test_gpu_pipeline import write_raw
from test_v4_general import rotations


ARMS = ("v44_fe", "v44_fe_hybrid", "v44_flow4", "v44_mr_dist")


@pytest.fixture(autouse=True)
def setup():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(441)
    yield
    torch.set_num_threads(before)


def model_for(arm, **overrides):
    return WorldModel(local.config(**dict(local.ARMS[arm], **overrides)))


def grid(batch=2, side=6):
    return geometry(side, torch.linspace(1.2, 1.5, batch), 3.6, 2.8, .75)


@pytest.mark.parametrize("kwargs", [
    dict(dynamics="unknown"), dict(free_energy_width=0), dict(flow_stride=0),
    dict(flow_ode_steps=-1), dict(flow_stride=1.5), dict(flow_loss_weight=-.1),
    dict(flow_loss_weight=math.inf), dict(flow_loss_weight=math.nan),
    dict(dist_loss_weight=-.1), dict(dist_loss_weight=math.inf), dict(dist_loss_weight=math.nan),
    *(dict(dynamics=d, allocation="space", bits=64.) for d in ("free_energy", "fe_hybrid", "flow_step")),
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


@pytest.mark.parametrize("arm", ["base96", "v4_full96", "v43_law96", "v43_chem96"])
def test_legacy_config(arm):
    old = model_for(arm)
    saved = vars(old.cfg).copy()
    for key in ("dynamics", "free_energy_width", "flow_stride", "flow_ode_steps",
                "flow_loss_weight", "dist_loss_weight", "quiet_phase_prior"):
        del saved[key]
    restored = WorldModel(checkpoint_config(saved))
    assert restored.cfg == old.cfg
    restored.load_state_dict(old.state_dict(), strict=True)
    assert not hasattr(restored.operator, "quiet_gate")


@pytest.mark.parametrize("amp", [False, True])
def test_exact_potential_gradient(amp):
    op = model_for("v44_fe", scalars=12, environment=5, free_energy_width=37).operator.update
    z = torch.randn(2, 15, 92)
    z[:, 0] = 0
    z[:, 1] *= 1e-4
    z[:, 2] *= 8
    z.requires_grad_()
    env = torch.randn(2, 5)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        v = op.local_potential(z, env)
        analytic = op._potential_grad(z, env)
    assert v.shape == z.shape[:-1]
    reference, = torch.autograd.grad(v.sum(), z)
    torch.testing.assert_close(analytic, reference, atol=1e-4, rtol=1e-4)
    analytic.square().mean().backward()
    for layer in (op.w1, op.w2, op.w3):
        assert layer.weight.grad.isfinite().all() and layer.weight.grad.norm() > 0
    with torch.no_grad():
        op.w3.weight.zero_()
        torch.testing.assert_close(op.local_potential(z, env), .001 / 256 * z.square().sum(-1).square())


@pytest.mark.parametrize("arm", ARMS)
@torch.no_grad()
def test_rotations(arm):
    _, rot = rotations()
    op = model_for(arm).operator
    z, env, geo = 2 * torch.randn(2, 216, 88), torch.randn(2, 8), grid()
    if hasattr(op, "quiet_gate"):
        op.quiet_gate.weight.normal_(std=.05)
    if arm.startswith("v44_fe"):
        potential = op.update.local_potential
        torch.testing.assert_close(potential(z, env), potential(z @ rot, env))
        grad = op.update._potential_grad
        torch.testing.assert_close(grad(z, env) @ rot, grad(z @ rot, env))
    if arm == "v44_flow4":
        x, tau = torch.randn_like(z), torch.rand(2, 1, 1)
        velocity = op.update.velocity
        v = velocity(x, tau, z, *geo.shells(z), env)
        rv = velocity(x @ rot, tau, z @ rot, *geo.shells(z @ rot), env)
        torch.testing.assert_close(v @ rot, rv, atol=3e-5, rtol=3e-5)
    y, rate = op(z, env, geo, sample=False)
    ry, rr = op(z @ rot, env, geo, sample=False)
    torch.testing.assert_close(y @ rot, ry, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(rate.total, rr.total, atol=1e-4, rtol=3e-5)


def test_quiet_gate_only_learns_from_detached_activity():
    op = model_for("v44_mr_dist").operator
    z, env = torch.randn(2, 216, 88, requires_grad=True), torch.randn(2, 8)
    const = op.reference_constants(env)
    center, log = op.reference(z, env, constants=const)
    assert torch.equal(center, const[0] * z) and torch.equal(log, const[1].expand_as(z))
    with torch.no_grad():
        op.quiet_gate.weight.fill_(.01)
    _, log = op.reference(z, env, constants=const)
    assert (log > const[1]).all() and (log - const[1]).max() <= 1.5
    log.mean().backward()
    assert z.grad is None and op.quiet_gate.weight.grad.norm() > 0
    for arm in ("v43_law96", "v44_fe", "v44_flow4"):
        assert not hasattr(model_for(arm, quiet_phase_prior=True).operator, "quiet_gate")


def test_distributional_symmetry_sampling_and_gradients():
    obs, _ = rotations()
    geo = grid(2)
    truth = torch.randn(2, 32, 216, 2, 44)
    pred = torch.randn(4, 32, 216, 2, 44, requires_grad=True)
    score = distributional_score(truth, pred, geo)
    with torch.no_grad():
        rotated = distributional_score(truth @ obs, pred @ obs, geo)
        torch.testing.assert_close(score, rotated)
        assert distributional_score(truth, torch.cat((truth, truth)), geo) == 0
    score.backward()
    assert pred.grad.isfinite().all()
    used = pred.grad.flatten(2).norm(dim=-1) > 0
    assert not used[:, 0].any() and used[:, -1].all() and (used.sum(1) == 24).all()


def test_bimodality_translation_and_interfaces():
    geo = grid(1)
    slab = torch.zeros(1, 5, 216, 2, 44)
    slab[:, :, :108] = 1

    def score(y):
        return distributional_score(slab, torch.cat((y, y)), geo)

    assert score(slab.roll(36, 2)) < 1e-6
    assert score(torch.full_like(slab, .5)) > .1
    # Identical local quantiles but many more interfaces.
    checker = slab[:, :, torch.randperm(216)]
    assert score(checker) > .01


@pytest.mark.parametrize("stride, steps", [(1, 3), (4, 0), (4, 2), (4, 9), (4, 20)])
def test_flow_interpolation_and_rate(stride, steps):
    model = model_for("v44_flow4", flow_stride=stride)
    state = State(torch.zeros(1, 216, 88), torch.randn(1, 8), grid(1))
    rate = Rate(torch.ones(1, 216), torch.full((1, 216), 2.))

    def step(state, *, sample, constants):
        assert not sample and constants is const
        return state._replace(z=state.z + stride), rate

    const = model.operator.reference_constants(state.env)
    with patch.object(model, "step", side_effect=step) as mock:
        seq = list(model.rollout(state, steps, sample=False, constants=const))
    assert len(seq) == steps and mock.call_count == math.ceil(steps / stride)
    for j, (s, r) in enumerate(seq, 1):
        assert (s.z == j).all() and s.geometry is state.geometry
        assert (r.scalar == 1 / stride).all() and (r.angular == 2 / stride).all()


def test_flow_euler_and_matching_target():
    op = model_for("v44_flow4").operator.update
    z, target, env, geo = torch.randn(2, 216, 88), torch.randn(2, 216, 88), torch.randn(2, 8), grid()
    with patch.object(op, "velocity", return_value=torch.ones_like(z)) as velocity:
        y, rate = op(z, geo, env, sample=False)
        assert [c.args[1] for c in velocity.call_args_list] == [0., .25, .5, .75]
        assert all(c.args[3] is velocity.call_args.args[3] for c in velocity.call_args_list)
        torch.testing.assert_close(y, op.bounded(z + 1))
        assert rate.total.shape == z.shape[:-1] and not rate.total.any()
        torch.manual_seed(123)
        loss = op.flow_matching_loss(z, target, geo, env)
        torch.manual_seed(123)
        tau = torch.rand(2, 1, 1)
        x0 = z + geo.color_noise(.35 * torch.randn_like(z))
        torch.testing.assert_close(velocity.call_args.args[0], torch.lerp(x0, target, tau))
        torch.testing.assert_close(loss, (1 - (target - x0)).square().mean())


@pytest.mark.parametrize("steps", [2, 16, 20])
def test_flow_pairs_and_loss_weights(steps):
    model = model_for("v44_flow4")
    x, pitch = torch.randn(2, 16 + steps, 125, 2, 44), torch.tensor([1.3, 1.6])
    with patch.object(model.operator.update, "flow_matching_loss", return_value=x.new_tensor(2.)) as fm, \
            patch("fibwm.train.distributional_score", return_value=x.new_tensor(3.)) as dist:
        torch.manual_seed(101)
        stats = objective(model, x, pitch, 16)
        fm.assert_called_once()
        dist.assert_called_once()
    start, target, geo, env = fm.call_args.args
    n = min(max(1, steps // 4), 4)
    assert start.shape == target.shape == (2 * n, 125, 88)
    assert not any(t.requires_grad for t in (start, target, env))
    assert geo.inner.shape[0] == geo.color.shape[0] == len(start)
    with torch.no_grad():
        # The final pair always ends at the last available macro boundary.
        width = min(16, 16 + steps - 4)
        z0, e, *_ = model.encoder(model.normalize(x[:, -width-4:-4]), sample=False)
        z1, *_ = model.encoder(model.normalize(x[:, -width:]), sample=False)
        torch.testing.assert_close(start[-2:], z0)
        torch.testing.assert_close(target[-2:], z1)
        torch.testing.assert_close(env[-2:], e)
        plain = model_for("v44_flow4", dist_loss_weight=0, flow_loss_weight=0)
        plain.load_state_dict(model.state_dict())
        torch.manual_seed(101)
        base = objective(plain, x, pitch, 16)
        torch.testing.assert_close(stats[1:], base[1:])
        torch.testing.assert_close(stats[0] - base[0], x.new_tensor(.5 * 2 + .6 * 3))


@pytest.mark.parametrize("steps,segments", [(20, 2), (8, 8)])
def test_detached_segments_finish_each_macro_step_once(steps, segments):
    model = model_for("v44_flow4", flow_loss_weight=0)
    x = torch.randn(1, 4 + steps, 125, 2, 44)
    with patch.object(model, "step", wraps=model.step) as step:
        stats = backward_objective(model, x, torch.tensor([1.5]), 4,
                                   self_rollout_segments=segments)
    assert step.call_count == steps // 4
    assert stats.isfinite().all() and stats[5] == 0


@pytest.mark.parametrize("arm", ARMS)
def test_bf16_and_checkpoint_replay(arm):
    model = model_for(arm)
    x, pitch = torch.randn(2, 13, 125, 2, 44), torch.tensor([1.3, 1.6])

    def run(block):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(11)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            stats = objective(model, x, pitch, 4, checkpoint_steps=block)
        stats[0].backward()
        return stats.detach(), [p.grad.clone() for p in model.parameters()]

    eager, grad = run(0)
    replay, other = run(5)
    torch.testing.assert_close(eager, replay)
    torch.testing.assert_close(grad, other, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("arm", ARMS)
def test_compile_dispatch(monkeypatch, arm):
    model = model_for(arm)
    methods = []
    monkeypatch.setattr(graph, "compile_enabled", lambda device: True)
    monkeypatch.setattr(graph, "_compile_method", lambda obj, name: methods.append(getattr(obj, name)))
    graph.compile_hot_paths(model)
    expected = {"v44_fe": ["_step_core"], "v44_fe_hybrid": ["_step_core", "_fields", "_relax"],
                "v44_mr_dist": ["_fields", "_relax"], "v44_flow4": ["_velocity_core"]}
    assert [fn.__name__ for fn in methods] == ["_mix", *expected[arm], "_mix"]


@pytest.mark.parametrize("arm,method", [("v44_fe", "_step_core"), ("v44_flow4", "_velocity_core")])
def test_fullgraph_core(arm, method):
    op = model_for(arm).operator.update
    z, env = torch.randn(2, 216, 88, requires_grad=True), torch.randn(2, 8)
    shells = grid().shells(z)
    if arm == "v44_fe":
        args = z, env, *shells
    else:
        args = z, torch.rand(2, 1, 1), z, *shells, env
    core = getattr(op, method)
    expected = core(*args)
    traced = torch.compile(core, backend="eager", fullgraph=True)(*args)
    torch.testing.assert_close(traced, expected)
    (traced[0] if isinstance(traced, tuple) else traced).square().mean().backward()
    assert z.grad.isfinite().all() and z.grad.norm() > 0


@pytest.mark.parametrize("arm,side,steps", [
    *((arm, 6, steps) for arm in ARMS for steps in (16, 20)),
    ("v44_fe", 18, 16),
])
def test_training_update(arm, side, steps):
    model = model_for(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    history = 16 if side == 6 else 3
    x = torch.randn(1, history + steps, side**3, 2, 44)
    pitch = torch.tensor([1.4])
    before = next(model.operator.update.parameters()).detach().clone()
    stats = backward_objective(model, x, pitch, history, correlation_weight=.3,
                               checkpoint_steps=4 if side == 18 else 7)
    assert stats.isfinite().all() and stats[0] > 0
    assert (stats[5] == 0) == (arm == "v44_flow4")
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    opt.step()
    assert not torch.equal(before, next(model.operator.update.parameters()))
    assert all(p.isfinite().all() for p in model.parameters())


@pytest.mark.parametrize("arm", ["v44_fe", "v44_flow4"])
def test_liquid_run_and_transfer(tmp_path, arm):
    raw, out, transfer = tmp_path / "raw", tmp_path / "out", tmp_path / "transfer"
    raw.mkdir()
    for seed in (1, 2):
        write_raw(raw / f"{seed}.npz", seed, 5)
    local.main(["run", "--raw", str(raw), "--out", str(out), "--device", "cpu",
                "--forecast", "8", "--arm", arm, "--state-beta", ".0002", "--env-beta", ".002",
                "--updates", "1", "--reader-updates", "1", "--draws", "1"])
    weights = out / f"{arm}.pt"
    model, meta = restore(weights)
    assert meta["beta"] == dict(state=.0002, environment=.002, operator=.008)
    assert meta["step_ps"] == .1 and meta["forecast_ps"] == .8 and meta["history_ps"] == 1.6
    assert meta.get("operator_step_ps", .1) == model.cfg.flow_stride * .1
    local.transfer_eval(weights, out, transfer, draws=1, device="cpu")
    for dest in (out, transfer):
        with (dest / "parents.csv").open() as f:
            row = next(csv.DictReader(f))
        assert float(row["forecast_ps"]) == .8
        assert (float(row["max_bits"]) == 0) == (arm == "v44_flow4")


def test_v45_arms_and_barrier_weight():
    for arm in ("v45_fe_dist15", "v45_fe_hybrid_dist15", "v45_flow4_dist15", "v45_mr_dist15"):
        cfg = local.config(**local.ARMS[arm])
        assert cfg.dist_loss_weight == 1.5
    rng1 = local.np.random.default_rng(7)
    rng3 = local.np.random.default_rng(7)
    x = torch.randn(1, local.HISTORY, 8, 2, 44)
    items = [(x, 1.4)] * 3
    rows = [
        dict(material="Al", T=480.0, split="train", extra_train=False),
        dict(material="Al", T=680.0, split="train", extra_train=False),
        dict(material="Al", T=685.0, split="train", extra_train=True),
    ]
    s1 = local.PrefixSampler(items, rows, rng1, barrier_weight=1.0)
    s3 = local.PrefixSampler(items, rows, rng3, barrier_weight=3.0)
    assert len(s1.pool) == 3
    assert len(s3.pool) == 5
    assert sum(1 for k in s3.pool if k[1] == 680.0) == 3
    with pytest.raises(ValueError):
        local.PrefixSampler(items, rows, rng1, barrier_weight=0.5)
