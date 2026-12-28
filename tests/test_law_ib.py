"""Causal reweighting, truncated proper scores and Law-IB integration."""
import csv
import json
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from fibwm import train
from fibwm.codes import DIMS
from fibwm.correlation import correlation_score, distributional_score, trajectory_scores
from fibwm.geometry import geometry
from fibwm.graph import GraphStep
from fibwm.measure import PrefixPartition, RegimeArchiveOptimizer, descriptors, global_weights
from fibwm.model import Config, WorldModel
from tools.liquid import local_70_30 as local, meter, physics_eval
from test_collective_velocity import trajectory
from test_v4_general import rotations


@pytest.fixture(autouse=True)
def setup():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(50)
    yield
    torch.set_num_threads(before)


def model_for(arm="v50_law_ib", **kwargs):
    return WorldModel(local.config(**dict(local.ARMS[arm], **kwargs)))


@pytest.mark.parametrize("arm", ["v50_law_ib", "v50_law_vel"])
def test_frozen_causal_measure(arm):
    model = model_for(arm)
    x = torch.randn(4, 20, 125, 2, model.obs_width)
    geo = geometry(5, torch.ones(4), 3.6, 2.8, .75)
    model.calibrate([x[:, :16]])

    def prefix():
        return model.normalize(x[:, :16]), geo

    before = torch.get_rng_state()
    partition = PrefixPartition.fit([prefix()], 42)
    assert torch.equal(before, torch.get_rng_state())
    assert partition.local_centers.shape == (32, 12)
    assert len(partition.global_centers) == 4
    weights, ids = partition.assign(*prefix())
    torch.testing.assert_close(weights.mean(1), torch.ones(4))
    assert weights.std() > 0
    x[:, 16:] = torch.nan
    model.initialize(x[:, :16], geo.pitch, sample=True)
    again = PrefixPartition.fit([prefix()], 42)
    torch.testing.assert_close(vars(again), vars(partition), rtol=0, atol=0)
    torch.testing.assert_close(partition.assign(*prefix()), (weights, ids), rtol=0, atol=0)
    rotation = torch.block_diag(torch.eye(model.obs_scalars), rotations()[0][4:, 4:])
    rotated = model.normalize(x[:, :16] @ rotation)
    torch.testing.assert_close(descriptors(rotated, geo), descriptors(*prefix()))
    torch.testing.assert_close(partition.assign(rotated, geo), (weights, ids))


@pytest.mark.parametrize("arm", ["v44_mr_dist", "v44_flow4", "v46_mr_vel", "v42_full"])
def test_legacy_forward_exact(arm):
    defaults = Config()
    assert not defaults.law_ib and defaults.path_loss_weight == defaults.cagrad_phi == 0
    original = model_for(arm)
    old = vars(original.cfg).copy()
    for key in ("law_ib", "path_loss_weight", "cagrad_phi"):
        del old[key]
    restored = WorldModel(train.checkpoint_config(old))
    restored.load_state_dict(original.state_dict(), strict=True)
    assert original.cfg == restored.cfg
    x = torch.randn(1, 7, 125, 2, original.obs_width)
    v = torch.randn(1, 3, 125, 2, 9) if arm == "v42_full" else None

    def run(model):
        torch.manual_seed(51)
        return train.objective(model, x, torch.ones(1), 3, history_velocity=v)

    assert torch.equal(run(original), run(restored))


def test_archive_redundancy():
    # Two stable linear maps x' = a_g x. Same budget and learning rate for
    # every run, with exactly one minority transition per period.
    target = torch.tensor([.8, -.8])

    def fit(period, phi):
        slopes = torch.nn.Parameter(torch.zeros(2))
        archive = RegimeArchiveOptimizer([slopes], phi)
        opt = torch.optim.SGD([slopes], lr=.015)
        for t in range(1000):
            g = int(t % period == period - 1)
            x = (-1.) ** t
            opt.zero_grad(set_to_none=True)
            (.5 * (slopes[g] * x - target[g] * x).square()).backward()
            archive.step(g)
            opt.step()
        return (slopes.detach() - target).abs()

    for period in (2, 20):
        assert fit(period, .5).max() < .04
    assert fit(2, 0).max() < .01
    err = fit(20, 0)
    assert err[0] < .01 and err[1] > .3


def test_archive_direction_ema_and_resume():
    p, missing = (torch.nn.Parameter(torch.zeros(2)) for _ in range(2))
    archive = RegimeArchiveOptimizer([p, missing], .5)
    p.grad = torch.tensor([2., 0.])
    archive.step(1)
    p.grad = torch.tensor([0., 1.])
    archive.step(3)
    # Minimum-norm mixture of the orthogonal gradients has weights .2 and .8.
    mean, gw = torch.tensor([1., .5]), torch.tensor([.4, .8])
    torch.testing.assert_close(p.grad, mean + .5 * mean.norm() * gw / gw.norm())
    assert missing.grad is None
    again = RegimeArchiveOptimizer([p, missing], .5, archive.state_dict())
    p.grad = torch.tensor([4., 0.])
    again.step(1)
    assert again.counts[1] == 2 and again.vectors[1, 0] == 3


@pytest.mark.parametrize("arm", ["v50_law_ib", "v50_law_vel"])
def test_all_blocks_and_segment_origins(arm):
    model = model_for(arm, width=8)
    x = torch.randn(1, 8, 125, 2, model.obs_width)
    pitch = torch.ones(1)
    geo = geometry(5, pitch, 3.6, 2.8, .75)
    decoded = torch.randn(2, 8, 125, 2, model.obs_width, requires_grad=True)
    score = distributional_score(x, decoded, geo, law_ib=True)
    score.backward()
    for block in decoded.grad[:, 1:].split((1,) * model.obs_scalars + DIMS, -1):
        assert (block.abs().sum((2, 4)) > 0).all()
    assert distributional_score(x, torch.cat([x, x]), geo, law_ib=True) == 0

    outputs = []

    def store_decode(*args):
        prediction = decode(*args)
        outputs.append(prediction.detach())
        return prediction

    decode = train.decode_training
    with patch.object(train, "decode_training", side_effect=store_decode), \
         patch.object(train, "trajectory_scores", wraps=trajectory_scores) as traj, \
         patch.object(train, "correlation_score", wraps=correlation_score) as corr:
        stats = train.backward_objective(model, x, pitch, 4, self_rollout_segments=2,
                                         correlation_weight=.3)
    expected_rec = (outputs[0][:, 0] - x[:, 3]).square().mean()
    torch.testing.assert_close(stats[1], expected_rec)
    origin = torch.cat((outputs[0][:, -1, ..., :4], outputs[0][:, -1, ..., -40:]), -1)
    for fn in (corr, traj):
        assert fn.call_args_list[0].kwargs["prev_decoded"] is None
        actual = fn.call_args_list[1].kwargs["prev_decoded"]
        assert not actual.requires_grad and torch.equal(actual, origin)
        assert not torch.equal(actual[0], actual[1])
    assert stats.isfinite().all()


def test_streaming_path_960_and_truncation():
    a, b, y = torch.randn(3, 2, 960, 3, 2, 6)
    a.requires_grad_()
    path = train.PathScore()
    for i in range(0, 960, 240):
        score = path.update(*(z[:, i:i+240] for z in (a, b, y)))
        assert path.sums.shape == (3, 2) and not path.sums.requires_grad

    def d(x, y):
        return ((x - y).square().flatten(1).mean(1) + 1e-8).sqrt()

    expected = .5 * (d(a, y) + d(b, y) - d(a, b))
    torch.testing.assert_close(score, expected)
    score.sum().backward()
    assert a.grad[:, :720].count_nonzero() == 0
    assert (a.grad[:, 720:].abs().flatten(2).sum(-1) > 0).all()


def test_measure_calibration_and_segments():
    weights = global_weights(torch.tensor([.95, .05, 0.]))
    torch.testing.assert_close(weights, torch.tensor([1/1.9, 10., 0.]))
    assert local._calibration(90, 100) == (1., 1.)
    assert local._calibration(100, 100) == pytest.approx((.05, 0.))
    assert local._calibration(2, 2, .04) == pytest.approx((.05, 0.))
    stages = local._stages(960, 100, 1, True, 4)
    assert [n for n, *_ in stages] == [16, 32, 64, 128, 240, 960]
    assert [local._law_segments(n) for n, *_ in stages] == [1, 1, 1, 1, 1, 4]
    model = model_for(cagrad_phi=0., width=8)
    x = torch.randn(1, 8, 125, 2, 44)
    pitch = torch.ones(1)
    spatial = torch.rand(1, 125)

    def run(weight, **kw):
        torch.manual_seed(88)
        return train.objective(model, x, pitch, 4, spatial_weight=spatial,
                               sample_weight=torch.tensor([weight]), **kw)

    stats = run(1.)
    torch.testing.assert_close(run(3.), stats * 3)
    model.cfg = replace(model.cfg, cagrad_phi=.5)
    torch.testing.assert_close(run(3.), stats)
    model.cfg = replace(model.cfg, coherence_loss=False, trajectory_loss=False,
                        dist_loss_weight=0., micro_noise=False)
    ref = run(1.)
    torch.manual_seed(88)
    actual = train.backward_objective(model, x, pitch, 4, spatial_weight=spatial,
                                      self_rollout_segments=2)
    torch.testing.assert_close(actual, ref.detach())


def test_window_measure_and_homogeneous_batches():
    model = model_for(cagrad_phi=0.)
    a = torch.zeros(1, 20, 125, 2, 44)
    b = a.clone()
    b[:, 17, ..., 0] = 3
    groups = {5: [(a, 1.), (b, 1.)]}
    stages = [(2, 2, 4, "local"), (4, 1, 1, "origin")]
    sampler = local.LawSampler(model, groups, stages, 4, 12)
    sampler.begin_stage(2, {5: 2})
    # Five common windows and one rare window. The last two targets do
    # not participate in this table.
    frames = torch.cat((a[:, :18], b[:, 2:20]))
    spatial, ids, weights = sampler.measure(model, 5, frames, torch.ones(2))
    assert ids[0] != ids[1] and spatial.shape == (2, 125)
    torch.testing.assert_close(weights, torch.tensor([.6, 3.]))
    sampler.begin_stage(4, {5: 1})
    assert sampler.weights[ids[0]] == 1
    model.cfg = replace(model.cfg, cagrad_phi=.5)
    archive = local.LawSampler(model, groups, stages, 4, 12, sampler.partition)
    archive.begin_stage(2, {5: 2})
    rng = np.random.default_rng(42)
    for _ in range(20):
        parents, offsets = archive.sample(5, 4, rng)
        assert len(set(archive.labels[5][parents, offsets])) == 1


def test_spatial_kl_decay_and_prefix_weight():
    model = model_for(width=8, trajectory_loss=False, coherence_loss=False, dist_loss_weight=0.)
    x = torch.randn(2, 8, 125, 2, 44)
    pitch = torch.ones(2)
    spatial = torch.rand(2, 125)
    torch.manual_seed(7)
    start, r0, env = model.initialize(x[:, :4].repeat(2, 1, 1, 1, 1), pitch.repeat(2))
    rates = torch.stack([r.total for _, r in model.rollout(start, 4)], 1)
    decay = torch.exp(-torch.arange(1, 5) / 4)[None, :, None]
    expected = 1 + (spatial[:, None] - 1) * decay
    torch.manual_seed(7)
    stats = train.objective(model, x, pitch, 4, spatial_weight=spatial)
    torch.testing.assert_close(stats[3], (r0.total * spatial.repeat(2, 1)).mean())
    torch.testing.assert_close(stats[4], env.mean())
    torch.testing.assert_close(stats[5], (rates * expected.repeat(2, 1, 1)).mean())


def test_graph_step_packed_replay(monkeypatch):
    monkeypatch.delenv("FIBWM_CUDA_GRAPHS", raising=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model_for(width=8).to(device)
    x = torch.randn(1, 8, 125, 2, 44, device=device)

    def backward(packed, warm):
        return train.backward_objective(
            model, packed[:, :-130].view_as(x), packed[:, -1], 4, warm=warm,
            spatial_weight=packed[:, -130:-5], sample_weight=packed[:, -4],
            rec_weight=packed[0, -3], atoms=packed[:, -2], self_rollout_segments=2,
            correlation_weight=.3)

    def run(fn):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(77)
        stats = fn()
        return stats.clone(), torch.cat([p.grad.flatten() for p in model.parameters()])

    runner = GraphStep(model, backward)
    for i in range(4):
        tail = x.new_tensor([[i, 1., 1.-i/4, 125., 1.3]])
        packed = torch.cat((x.flatten(1), torch.rand(1, 125, device=device), tail), 1)
        warm = .25 * (i+1)
        ref = run(lambda: backward(packed, warm))
        actual = run(lambda: runner(packed, warm, 4))
        torch.testing.assert_close(actual, ref, rtol=1e-3, atol=1e-5)
    assert runner.active == x.is_cuda


@pytest.mark.parametrize("arm", local.LAW_ARMS)
def test_liquid_and_physics(tmp_path, arm, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Legacy stratification used for Law-IB")

    monkeypatch.setattr(local, "PrefixSampler", forbidden)
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    for seed in (1, 2):
        md, v = trajectory(seed, 33)
        np.savez(raw / f"Ni_{seed}.npz", **md, T=600, velocities_A_ps=v)
    local.main(["run", "--raw", str(raw), "--out", str(out), "--device", "cpu",
                "--arm", arm, "--pitch", "1.", "--forecast", "16", "--updates", "2",
                "--curriculum", "--batch", "2", "--reader-updates", "1", "--draws", "2"])
    model, meta = train.restore(out / f"{arm}.pt")
    assert model.cfg.law_ib and model.cfg.physical == model.cfg.conserve_mass == arm.endswith("phys")
    assert model.cfg.vel_fields == arm.endswith("vel")
    assert meta["partition"]["axes"].shape[1] == 12
    assert meta["operator_step_ps"] == .1 and meta["forecast_ps"] == meta["history_ps"] == 1.6
    logs = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert all(e["operator_step_ps"] == .1 for e in logs)
    if model.cfg.cagrad_phi > 0:
        assert all(len(set(e["regimes"])) == 1 for e in logs)
    else:
        assert all(1 <= len(set(e["regimes"])) <= 2 for e in logs)
    assert logs[-1]["kl_warm"] == pytest.approx(.05) and logs[-1]["rec_weight"] == 0.
    saved = torch.load(out / "resume.pt", weights_only=True)
    assert ("archive" in saved) == (model.cfg.cagrad_phi > 0)
    if model.cfg.cagrad_phi > 0:
        assert sum(saved["archive"]["counts"]) == 2
    torch.testing.assert_close(saved["partition"], meta["partition"])
    with (out / "parents.csv").open() as f:
        row = next(csv.DictReader(f))
        assert float(row["operator_step_ps"]) == .1 and float(row["S_path"]) > 0
    reader = meter.Meter()
    reader.load_state_dict(meta["graph"])
    runner = physics_eval.RolloutRunner(model, reader, 5)
    proj = dict(hists=np.zeros((1, 16, 125, 2, model.obs_width), dtype="f"), pitches=[1.])
    results = next(runner.evaluate([dict(proj={5: proj})], [4], 1))
    assert all(t.isfinite().all() for t in results)
