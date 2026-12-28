"""Regression tests for the opt-in v4.3 operator and chemical observations."""
import math

import numpy as np
import pytest
import torch

from fibwm import data, fields, gpu_fields, timing
from fibwm.codes import gaussian
from fibwm.model import Config, WorldModel
from fibwm.train import backward_objective, objective, restore
from tools.growth import readout
from tools.liquid import local_70_30 as local
from tools.liquid.meter import Meter, components_gpu


@pytest.fixture(autouse=True)
def setup():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(431)
    yield
    torch.set_num_threads(before)


def model_for(arm):
    return WorldModel(local.config(**local.ARMS[arm]))


@pytest.mark.parametrize("kwargs", [
    dict(cauchy_tau=0), dict(cauchy_tau=-1), dict(cauchy_tau=math.inf),
    dict(cauchy_tau=math.nan), dict(chem_fields=True, scalars=11),
    dict(drift_free_kl=True, allocation="space", bits=64.),
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_v4_checkpoint_and_objective(tmp_path):
    model = model_for("v4_full96")
    assert not model.cfg.drift_free_kl and not model.cfg.chem_fields
    assert model.obs_width == 44 and model.center.shape == (2, 44)
    legacy = vars(model.cfg).copy()
    for key in ("drift_free_kl", "cauchy_tau", "chem_fields"):
        del legacy[key]
    path = tmp_path / "v4.pt"
    torch.save(dict(format=data.FORMAT, config=legacy, model=model.state_dict(),
                    **timing(16, 16)), path)
    loaded, meta = restore(path)
    assert loaded.cfg == model.cfg and meta["step_ps"] == .1
    x = torch.randn(1, 32, 125, 2, 44)
    pitch = torch.tensor([1.52])
    state = model.initialize(x[:, :16], pitch, sample=False)[0]
    decay, _ = model.operator.reference_constants(state.env)
    assert torch.equal(model.operator.reference(*state)[0], decay * state.z)
    torch.manual_seed(23)
    expected = objective(model, x, pitch, 16, correlation_weight=.3)
    expected[0].backward()
    torch.manual_seed(23)
    actual = backward_objective(loaded.train(), x, pitch, 16, correlation_weight=.3)
    assert actual.isfinite().all() and torch.equal(actual, expected.detach())
    for p, q in zip(model.parameters(), loaded.parameters(), strict=True):
        assert p.grad.isfinite().all() and torch.equal(p.grad, q.grad)


def test_gaussian_and_jump_cost():
    mu, log, center, ls = torch.randn(4, 3, 5) * .4
    white = (mu - center) * (-ls).exp()
    ratio = log - ls
    expected = ((white.square() + torch.expm1(2 * ratio) - 2 * ratio)
                * (.5 / math.log(2))).sum(-1)
    for kwargs in ({}, dict(cauchy_tau=None)):
        draw, cost = gaussian(mu, log, False, prior=(center, ls), **kwargs)
        assert torch.equal(draw, mu) and torch.equal(cost, expected)

    w = torch.tensor([[8.], [1.6], [.02]])
    fast, slow, small = gaussian(w, torch.zeros_like(w), False, cauchy_tau=.35)[1]
    assert 0 < fast < 5 * slow
    assert small.item() == pytest.approx(.02**2 / (2 * math.log(2)), rel=.01)


def test_martingale_reference_and_prefix():
    model = model_for("v43_law96")
    assert model.cfg.drift_free_kl and model.cfg.cauchy_tau == .35
    base = model_for("v4_full96")
    base.load_state_dict(model.state_dict(), strict=True)
    x, pitch = torch.randn(1, 3, 125, 2, 44), torch.tensor([1.5])
    state, rate, env_cost = model.initialize(x, pitch, sample=False)
    old, old_rate, old_env = base.initialize(x, pitch, sample=False)
    assert torch.equal(old.z, state.z) and torch.equal(old.env, state.env)
    assert torch.equal(old_rate.total, rate.total) and torch.equal(old_env, env_cost)
    op = model.operator
    z, env, geo = state
    center, ls = op.reference(z, env)
    assert torch.equal(center, z)
    _, cost = gaussian(z, ls, False, prior=(center, ls), color=geo, cauchy_tau=.35)
    assert not cost.count_nonzero()
    mu, log, _ = op.parameters_at(*state)
    expected = gaussian(mu, log, False, prior=(z, ls), color=geo, cauchy_tau=.35)[1]
    _, rate = model.step(state, sample=False, constants=op.reference_constants(env))
    torch.testing.assert_close(rate.total, expected)
    fixed = gaussian(mu, log, False, prior=(op.keep * z, op.log_reference_std),
                     color=geo, cauchy_tau=.35)[1]
    torch.testing.assert_close(op.fixed_price(*state), fixed)


@torch.no_grad()
def check_readout(model, x, pitch):
    state = model.initialize(x[:, :4], pitch, sample=False)[0]
    state, _ = model.step(state, sample=False)
    noise = torch.randn_like(x[:, 0])
    decoded = model.decode(state, observation_noise=noise)
    angular, disp = model.decode_eval(state, observation_noise=noise)
    torch.testing.assert_close(angular, decoded[..., -25:-3])
    torch.testing.assert_close(disp, decoded[..., 0, -3:])
    window = torch.cat((x[:, :4], decoded[:, None]), 1)
    geo = state.geometry
    features = readout.descriptors(window, geo)
    torch.testing.assert_close(features, readout.descriptors(window[..., -25:-3], geo))
    meter = Meter().eval()
    torch.testing.assert_close(meter.inputs(window, geo, features=features), meter.inputs(window, geo))
    mass, graph = meter.observe(window, geo)
    assert mass.shape == (1, 1, x.size(2)) and mass.isfinite().all()
    assert components_gpu(graph).isfinite().all()


def test_side_18():
    model = model_for("v43_law96")
    x = torch.randn(1, 5, 18**3, 2, 44)
    pitch = torch.tensor([1.2])
    stats = backward_objective(model, x, pitch, 4)
    assert stats.isfinite().all()
    assert all(p.grad.isfinite().all() for p in model.parameters())
    check_readout(model, x, pitch)


def b2():
    a = np.indices((6, 6, 6)).reshape(3, -1).T
    return np.vstack((a, a + .5)), np.full(3, 6.), np.repeat([0, 1], len(a))


def test_isolated_species_and_strict_shell():
    x = np.array([[0., .5, .5], [1.32, .5, .5], [3.5, 3.5, 3.5]])
    types = np.array([0, 1, 0])
    args = x, x, np.full(3, 6.), 1., 6
    for project in (fields.project, gpu_fields.project):
        y = np.asarray(project(*args, types=types, chem_fields=True))
        assert not y[..., 5].any()
        assert y[..., 4].min() == -1 and y[..., 4].max() == 1
        np.testing.assert_array_equal(project(*args, types=types), project(*args))


def test_chemical_projection_and_training():
    x, box, types = b2()
    r0 = math.sqrt(3) / 2
    args = x, x, box, r0, 6
    base = fields.project(*args)
    model = model_for("v43_chem96")
    assert model.obs_width == 46 and model.obs_scalars == 6 and model.cfg.scalars == 12
    random = np.random.default_rng(42).permutation(types)
    pure, ordered, mixed = [
        fields.project(*args, types=t, chem_fields=True)
        for t in (np.zeros_like(types), types, random)
    ]
    assert not pure[..., 4:6].any()
    np.testing.assert_array_equal(np.concatenate((ordered[..., :4], ordered[..., 6:]), -1), base)
    np.testing.assert_allclose(ordered[..., 5], 8 / 14, atol=1e-6)
    assert ordered[..., 5].mean() > .55 > mixed[..., 5].mean()
    assert mixed[..., 5].mean() == pytest.approx(.5, abs=.04)
    for t, expected in ((None, pure), (np.ones_like(types), pure), (types, ordered), (random, mixed)):
        result = gpu_fields.project(*args, types=t, chem_fields=True, device="cpu")
        np.testing.assert_allclose(result.numpy(), expected, atol=1e-6)
    model.calibrate([torch.from_numpy(pure)])
    assert model.normalize(torch.from_numpy(pure)).isfinite().all()
    torch.testing.assert_close(model.scale[:, 4:6], torch.full((2, 2), .01))
    batch = torch.from_numpy(np.stack([pure, mixed, ordered, mixed, ordered]))[None]
    model.calibrate([batch])
    pitch = torch.tensor([1 / r0])
    opt = torch.optim.AdamW(model.parameters())
    stats = backward_objective(model, batch, pitch, 3, correlation_weight=.3, atoms=len(types))
    assert stats.isfinite().all() and all(p.grad.isfinite().all() for p in model.parameters())
    opt.step()
    check_readout(model, batch, pitch)


def test_chemical_packet(tmp_path):
    x, box, types = b2()
    md = dict(positions=np.tile(x, (5, 1, 1)), box=np.tile(box, (5, 1)),
              timesteps=np.arange(5) * 100, md_step_ps=.001, seed=7, source="B2", split="train")
    path = tmp_path / "fields.npz"
    velocity = np.random.default_rng(42).normal(size=md["positions"].shape)
    data.prepare(md, path, history=2, forecast=2, pitch=1.15, device="cpu", batch_frames=2,
                 types=types, chem_fields=True, velocities=velocity)
    packet, meta, _, v = data.load(path, training=True, with_velocity=True, mmap=True)
    assert meta["chem_fields"] and meta["side"] == 6 and meta["target_pitch"] == 1.15
    assert packet.shape == (1, 4, 216, 2, 46) and v.shape[-1] == 9
    np.testing.assert_allclose(packet[..., 5], 8 / 14, atol=.001)


def test_chemical_run_and_transfer(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    x, box, types = b2()
    for seed in (1, 2):
        jitter = np.random.default_rng(seed).normal(scale=.005, size=(21, *x.shape))
        np.savez(raw / f"Ni_{seed}.npz", positions=x + jitter, box=box, atom_types=types,
                 timesteps=np.arange(21) * 100, md_step_ps=.001, seed=seed, T=600)
    local.main(["run", "--raw", str(raw), "--out", str(out), "--device", "cpu",
                "--forecast", "4", "--arm", "v43_chem96", "--chem-fields", "--pitch", "1.15",
                "--updates", "1", "--reader-updates", "1", "--draws", "1"])
    packet, meta, _ = data.load(out / "fields" / "1.npz")
    assert meta["target_pitch"] == 1.15 and packet[..., 5].mean() > .55
    local.transfer_eval(out / "v43_chem96.pt", out, tmp_path / "transfer", draws=1, device="cpu")
    assert (tmp_path / "transfer" / "parents.csv").is_file()
