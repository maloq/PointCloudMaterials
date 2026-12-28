"""v6.1 numerical contracts on synthetic periodic fields at 0.1 ps per frame."""

from dataclasses import asdict
from itertools import product
from unittest.mock import patch

import numpy as np
import pytest
import torch

from fibwm import data, fields, gpu_fields, timing, train
from fibwm.codes import ANGULAR, DEGREES, DIMS, gaussian
from fibwm.geometry import geometry
from fibwm.graph import GraphStep
from fibwm.measure import local_features
from fibwm.model import Config, WorldModel
from fibwm.recurrent import MultiRate
from tools.liquid import local_70_30 as local
from test_collective_velocity import trajectory


FIXES = dict(psr_unbiased=True, psr_local=True, balanced_drift_kl=True,
             steerable_shells=True, mz_steady_init=True, spatial_weight_floor=.35)


@pytest.fixture(autouse=True)
def setup():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(6101)
    yield
    torch.set_num_threads(before)


def test_registry_and_legacy_checkpoints(tmp_path):
    base = local.LAW_ARMS["v60_mz_psr"]
    assert FIXES.keys().isdisjoint(base)
    assert local.LAW_ARMS["v60_mz_psr_vel"] == dict(base, vel_fields=True, scalars=16)
    assert local.ALL_ARMS["v61_fixes"] == dict(base, **FIXES)
    assert local.ALL_ARMS["v61_fixes_vel"] == dict(base, **FIXES, vel_fields=True, scalars=24)
    for arm in ("v4_full96", "v50_law_ib", "v60_mz_psr", "v60_mz_psr_vel"):
        model = WorldModel(local.config(**local.ALL_ARMS[arm]))
        config = asdict(model.cfg)
        for key in FIXES:
            assert not config.pop(key)
        assert not any("steer" in k for k in model.state_dict())
        path = tmp_path / "legacy.pt"
        torch.save(dict(format=data.FORMAT, config=config, model=model.state_dict(),
                        **timing(16, 16)), path)
        restored, _ = train.restore(path)
        assert restored.cfg == model.cfg
        torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)


def test_cross_draw_score_exact_expectation_and_gradient():
    # Enumerate the product measure of two independent paths. The prediction
    # and decoded probe within each path can be strongly correlated.
    signs = torch.tensor(list(product((-1., 1.), repeat=2))).T.reshape(8, 1, 1)
    target = torch.full((4, 1, 1), .25)

    def scores(unbiased, m, probes):
        model = WorldModel(Config(psr_loss_weight=1., psr_unbiased=unbiased))
        model.psr_head = torch.nn.Identity()
        with patch.object(model, "rff_probes", side_effect=lambda x: x):
            return train._psr_losses(model, m, target, probes, torch.mean)

    for sm, sx in product((0., .5), (0., .25, .5)):
        m_spread = torch.tensor(sm, requires_grad=True)
        x_mean = torch.tensor(-.5, requires_grad=True)
        x_spread = torch.tensor(sx, requires_grad=True)
        m = .25 + m_spread * signs
        probes = x_mean + x_spread * signs
        supervised, consistency, mmd = scores(True, m, probes)
        # Detached targets still affect the consistency value, but only
        # MMD contributes to the decoded mean and spread gradients.
        assert supervised.item() == sm**2
        assert consistency.item() == .75**2 + (sm - sx)**2
        assert mmd.item() == .25 * .75**2
        loss = supervised + consistency + mmd
        dm, dx, ds = torch.autograd.grad(loss, (m_spread, x_mean, x_spread))
        assert dm.item() == 4 * sm - 2 * sx
        assert dx.item() == -.375
        assert ds.item() == 0.
        if sx:
            legacy = scores(False, m, probes)
            if sm == 0.:
                # With m == truth, compare both probe scores at unit weight.
                assert 4 * mmd < legacy[1]
            else:
                assert loss < sum(legacy)

    opposite = torch.cat((torch.full_like(target, 50.), torch.full_like(target, -50.)))
    probes = -.5 + .5 * signs
    baseline = sum(scores(True, torch.zeros_like(opposite), probes))
    assert sum(scores(True, opposite, probes)) > baseline


def test_local_psr_identical_pitch_and_neighborhoods():
    model = WorldModel(Config(psr_loss_weight=1., psr_local=True))
    results = []
    for side in (5, 7):
        geo = geometry(side, torch.tensor([1.52]), 3.6, 2.8, .75)
        x = torch.zeros(1, 3, side**3, 2, 44)
        x[:, 1:, 0, 0, 0] = 1.
        x[:, 2, 1, 0, 0] = 1.
        probes = model.rff_probes(x, geo)[0]
        # An isolated impulse contributes the same local response, diluted
        # only by the explicit average over sites.
        results.append((local_features(x, geo)[0, :, 0], probes[0],
                        (probes[1] - probes[0]) * side**3))
        assert results[-1][-1].norm() > .1
        # Same histogram, different neighborhoods.
        x[:, 2, 1, 0, 0] = 0.
        x[:, 2, 2 + 2 * side, 0, 0] = 1.
        assert not torch.allclose(model.rff_probes(x, geo)[0, 2], probes[2])
    torch.testing.assert_close(*results, atol=2e-4, rtol=1e-5)


def test_balanced_drift_preserves_colored_draw_and_variance_price():
    g = 8
    geo = geometry(g, torch.tensor([1.52]), 3.6, 2.8, .75)
    xyz = torch.cartesian_prod(*([torch.arange(g)] * 3))
    dc = torch.ones(1, g**3, 1)
    high = (-1.) ** xyz.sum(-1).view_as(dc)
    center = torch.randn_like(dc)
    log = torch.tensor(-.7)

    def cost(mode, balanced):
        return gaussian(center + mode, log, False, color=geo, prior=(center, log),
                        balanced_drift_kl=balanced)[1].mean()

    assert cost(high, False) / cost(dc, False) > 2.5
    assert (cost(high, True) / cost(dc, True)).item() == pytest.approx(1., abs=1e-6)
    sigma = torch.randn_like(center) * .2
    torch.manual_seed(12)
    expected = center + geo.color_noise(sigma.exp() * torch.randn_like(center))
    for balanced in (False, True):
        torch.manual_seed(12)
        draw, price = gaussian(center, sigma, True, color=geo, prior=(center, log),
                               balanced_drift_kl=balanced)
        torch.testing.assert_close(draw, expected)
        torch.testing.assert_close(price, gaussian(center, sigma, False, prior=(center, log))[1])


def _cubic_action(side, rotation, scalars):
    # Recover the irrep action independently from real bond harmonics.
    xyz = torch.randn(64, 3, dtype=torch.double)
    blocks = []
    for ell in DEGREES:
        left = gpu_fields.harmonics(xyz, (ell,))
        right = gpu_fields.harmonics(xyz @ rotation.double(), (ell,))
        blocks.append(torch.linalg.lstsq(left, right).solution.float())
    matrix = torch.block_diag(torch.eye(scalars), *blocks, *blocks)
    coords = torch.cartesian_prod(*([torch.arange(side)] * 3))
    i, j, k = ((coords @ rotation.T) % side).T
    return lambda x: x[:, (i * side + j) * side + k] @ matrix


@pytest.mark.parametrize("side", [5, 6])
def test_steerable_periodic_cubic_symmetry(side):
    cfg = Config(multi_rate=True, steerable_shells=True)
    update = MultiRate(cfg)
    # Include active MIC ties on the even grid.
    geo = geometry(side, torch.tensor([1., 1.52]), 3.6, 2.8, .75, steerable_shells=True)
    z = torch.randn(2, side**3, cfg.scalars + 2 * ANGULAR)
    env = torch.randn(2, cfg.environment)
    vector = geo._inverse(geo.directional[..., :3]).unflatten(1, (side,) * 3)
    reflected = vector.flip((1, 2, 3)).roll((1, 1, 1), (1, 2, 3))
    torch.testing.assert_close(vector, -reflected, atol=1e-7, rtol=0)
    assert vector[:, 0, 0, 0].abs().max() < 1e-7
    if side % 2 == 0:
        assert vector[:, side//2, :, :, 2].abs().max() < 1e-7
        assert vector[0, side//2, 1, 0, 0].abs() > 1e-6

    def translate(x):
        return x.unflatten(1, (side,) * 3).roll((2, -1, 3), (1, 2, 3)).flatten(1, 3)

    turn = torch.tensor([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    reflect = torch.diag(torch.tensor([1, 1, -1]))
    for transform in (translate, _cubic_action(side, turn, cfg.scalars),
                      _cubic_action(side, reflect, cfg.scalars)):
        for fn in (lambda x: update._steer(x, geo), lambda x: update(x, geo, env)[0]):
            torch.testing.assert_close(fn(transform(z)), transform(fn(z)), atol=2e-6, rtol=1e-5)


def test_directional_coupling_both_ways_all_degrees():
    cfg = Config(multi_rate=True, steerable_shells=True)
    update = MultiRate(cfg)
    geo = geometry(5, torch.tensor([1.52]), 3.6, 2.8, .75, steerable_shells=True)
    z = torch.zeros(1, 125, cfg.scalars + 2 * ANGULAR)
    z[:, 25, 0] = 1.  # neighbor at +x
    env = torch.zeros(1, cfg.environment)
    mu = update(z, geo, env)[0]
    angular = mu[0, 0, cfg.scalars:cfg.scalars + ANGULAR].split(DIMS)
    assert all(v.norm() > 1e-7 for v in angular)
    assert angular[0][:2].abs().max() < 1e-7 and angular[0][2].abs() > 1e-7
    # Reversing the source changes the sign exactly for the odd degrees.
    other = mu[0, 50, cfg.scalars:cfg.scalars + ANGULAR].split(DIMS)
    for ell, v, opposite in zip(DEGREES, angular, other):
        torch.testing.assert_close(v, (-1)**ell * opposite, atol=1e-7, rtol=1e-5)
    offset = cfg.scalars
    for v in angular:
        source = torch.zeros_like(z)
        source[0, 25, offset:offset + len(v)] = v.detach() / v.detach().norm()
        assert update._steer(source, geo)[0, 0, :cfg.scalars].norm() > 1e-6
        offset += len(v)


def test_steady_memory_uses_first_causal_drive():
    history = torch.randn(1, 1, 125, 2, 44).expand(-1, 16, -1, -1, -1)
    pitch = torch.ones(1)
    for steady in (True, False):
        model = WorldModel(Config(mz_modes=4, mz_steady_init=steady))
        first = model.initialize(history[:, :1], pitch, sample=False)[0]
        drive = model.mz_in(model.state_features(model._invariants(first.z)))
        torch.testing.assert_close(first.mz, drive if steady else (1 - model.mz_decay) * drive)
        # Isolate a constant drive from the prefix encoder's own transient.
        with torch.no_grad():
            model.mz_in.weight.zero_()
            model.mz_in.bias.fill_(1.)
        final = model.initialize(history, pitch, sample=False)[0]
        expected = torch.ones_like(model.mz_decay) if steady else 1 - model.mz_decay**16
        torch.testing.assert_close(final.mz, expected.expand_as(final.mz))
        assert final.mz[..., -1].mean().item() == pytest.approx(1. if steady else .06059, abs=1e-5)


def test_weight_floor_and_legacy_schedule():
    for value in (-.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="spatial_weight_floor"):
            Config(spatial_weight_floor=value)
    w = torch.tensor([[.5, 1., 5.]])
    t = torch.tensor([0., 16., 400., 960.])
    legacy = 1 + (w[:, None] - 1) * torch.exp(-t / 16)[None, :, None]
    assert torch.equal(train._spatial_weights(w, t, 16, 0.), legacy)
    new = train._spatial_weights(w, t, 16, .35)
    torch.testing.assert_close(new, .35 * w[:, None] + .65 * legacy)
    torch.testing.assert_close(train._spatial_weights(w, t, 4, .35), new)
    assert ((new[0, 2:, 2] - 1) / 4 >= .35).all()


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_r0_permutation_invariance_with_coordinate_ties(device):
    rng = np.random.default_rng(16)
    box = np.array([10., 9., 8.])
    x = rng.uniform(-1, 1, (1163, 3)) * box
    x[:, :2] = np.round(x[:, :2])
    expected = fields.estimate_r0(x, box)
    for _ in range(3):
        rng.shuffle(x)
        assert fields.estimate_r0(x, box) == expected
        assert gpu_fields.estimate_r0(x, box, device=device) == pytest.approx(expected, abs=1e-12)


def test_steerable_retention_budget(monkeypatch):
    gib = 2**30
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda d: 1., raising=False)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 3 * gib)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (130 * gib, 140 * gib))
    retained = local._retain_steps("cuda:0", 18, 2, 240, steerable_shells=True)
    assert 0 < retained < 240 and retained % 16 == 0
    live = 18**3 * 2 * (retained * 48 + 240 * 8) * 1024
    assert 3 * gib + live + (112 * gib) // 5 <= 115 * gib


@pytest.mark.parametrize("arm", ["v61_fixes", "v61_fixes_vel"])
def test_side_18_backward(arm):
    model = WorldModel(local.config(**local.ALL_ARMS[arm]))
    x = torch.randn(1, 5, 18**3, 2, model.obs_width)
    stats = train.backward_objective(model, x, torch.tensor([1.52]), 4)
    assert stats.isfinite().all()
    assert all(p.grad.isfinite().all() for p in model.parameters())


@pytest.mark.parametrize("arm,width,scalars", [("v61_fixes", 44, 8), ("v61_fixes_vel", 50, 24)])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_full_objective_graph_and_restore(tmp_path, monkeypatch, arm, width, scalars, device):
    monkeypatch.delenv("FIBWM_CUDA_GRAPHS", raising=False)
    cfg = local.config(**local.ALL_ARMS[arm])
    model = WorldModel(cfg).to(device)
    assert model.obs_width == width and cfg.scalars == scalars
    # 16 history frames (1.6 ps), then all 16 consecutive 0.1 ps steps (1.6 ps).
    x = torch.randn(1, 32, 125, 2, width, device=device)
    pitch = x.new_tensor([1.52])
    weights = torch.linspace(.5, 1.5, 125, device=device)[None]

    def backward(window, warm):
        return train.backward_objective(
            model, window, pitch, 16, warm=warm, checkpoint_steps=4, spatial_weight=weights,
            correlation_weight=.3, self_rollout_segments=2)

    runner = GraphStep(model, backward)
    for _ in range(4 if x.is_cuda else 1):
        model.zero_grad(set_to_none=True)
        stats = runner(x, .8, 16)
        assert stats.isfinite().all() and runner.active == x.is_cuda
        for name, param in model.named_parameters():
            assert param.grad is not None and param.grad.isfinite().all(), name
        for param in (model.operator.update.steer_mix, model.psr_head[-1].weight, model.mz_in.weight):
            assert param.grad.abs().sum() > 0
    torch.optim.SGD(model.parameters(), lr=1e-4).step()
    path = tmp_path / f"{arm}.pt"
    torch.save(dict(format=data.FORMAT, config=asdict(cfg), model=model.state_dict(),
                    operator_step_ps=local._operator_step(cfg), **timing(16, 16)), path)
    restored, meta = train.restore(path, device)
    assert restored.cfg == cfg and meta["operator_step_ps"] == .1
    assert meta["history_ps"] == meta["forecast_ps"] == 1.6
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)

    @torch.no_grad()
    def forecast(m):
        start = m.initialize(x[:, :16], pitch, sample=False)[0]
        end, rate = m.step(start, sample=False)
        return end.z, end.mz, rate.total

    torch.testing.assert_close(forecast(restored), forecast(model))


@pytest.mark.parametrize("arm", ["v61_fixes", "v61_fixes_vel"])
def test_local_run_clock_and_fields(tmp_path, arm):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    for seed in (1, 2):
        md, vel = trajectory(seed, 33)
        np.savez(raw / f"Ni_{seed}.npz", **md, T=600, velocities_A_ps=vel)
    local.main(["run", "--raw", str(raw), "--out", str(out), "--device", "cpu",
                "--arm", arm, "--pitch", "1.", "--forecast", "16", "--updates", "1",
                "--reader-updates", "1", "--draws", "1"])
    model, meta = train.restore(out / f"{arm}.pt")
    assert model.cfg == local.config(**local.ALL_ARMS[arm])
    assert meta["loss_all_steps"] and meta["operator_step_ps"] == .1
    assert meta["trained_steps"] == meta["history_fields"] == 16
    assert meta["trained_ps"] == meta["history_ps"] == 1.6
    x, _, ticks = data.load(out / "fields" / "1.npz", training=True, vel_fields=model.cfg.vel_fields)
    assert x.shape[-1] == model.obs_width
    np.testing.assert_allclose(np.diff(ticks) * .001, .1)
