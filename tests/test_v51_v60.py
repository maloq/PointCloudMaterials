"""Equal-cell risk, functional protection and causal predictive memory."""
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

from fibwm import data, timing, train
from fibwm.codes import DEGREES, DIMS
from fibwm.geometry import geometry
from fibwm.graph import GraphStep
from fibwm.measure import DOptimalMemory, PrefixPartition, _farthest_first, twoview_descriptors
from fibwm.model import Config, WorldModel
from tools.liquid import local_70_30 as local, meter, physics_eval
from test_collective_velocity import trajectory
from test_v4_general import rotations


ARMS = ("v51_eps_net", "v51_dopt_fisher", "v60_mz_psr", "v60_mz_psr_dopt")


@pytest.fixture(autouse=True)
def setup():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(6001)
    yield
    torch.set_num_threads(before)


def model_for(arm="v60_mz_psr", **options):
    return WorldModel(local.config(width=8, **dict(local.LAW_ARMS[arm], **options)))


def test_config_and_calibration():
    for key in ("eps_net_cells", "mz_modes", "kl_floor", "psr_loss_weight", "dopt_weight"):
        for bad in (-1, float("inf"), float("nan")):
            with pytest.raises(ValueError):
                Config(**{key: bad})
    for key in ("eps_net_cells", "mz_modes"):
        with pytest.raises(ValueError):
            Config(**{key: 1.5})
    with pytest.raises(ValueError):
        Config(kl_floor=1.1)
    for update, expected in [(90, (1., 1.)), (95, (.75, .5)), (100, (.5, 0.))]:
        assert local._calibration(update, 100, kl_floor=.5) == pytest.approx(expected)
    assert local._calibration(100, 100) == pytest.approx((.05, 0.))


def test_cover_and_hierarchical_risk_ignore_plateau_multiplicity():
    cloud = torch.tensor([[0., 0.], [1., 2.], [-3., 0.]])
    centers = _farthest_first(torch.cat((cloud, cloud[:1].expand(100000, -1))), 32, None)
    assert len(centers) == 3 and torch.equal(centers[0], cloud[2])
    model = model_for("v51_eps_net")
    plateau = torch.zeros(1, 21, 125, 2, 44)
    excursion = plateau.clone()
    # Only the middle offset sees the first-frame perturbation.
    excursion[:, 2, ..., 0] = 4
    for copies in (1, 50):
        items = [(plateau, 1.)] * copies + [(excursion, 1.)]
        sampler = local.LawSampler(model, {5: items}, [(1, 2, 2, "local")], 5, 11)
        sampler.begin_stage(1, {5: 2})
        assert len(sampler.occupied[5]) == 2
        common, rare = sampler.labels[5][-1, [0, 2]]
        assert common != rare and (sampler.labels[5][:-1] == common).all()
        ids, offsets = sampler.sample(5, 6000, np.random.default_rng(42))
        mask = sampler.labels[5][ids, offsets] == rare
        assert mask.mean() == pytest.approx(.5, abs=.025)
        if copies == 1:
            # One parent has fewer common offsets but the same probability.
            assert np.mean(np.array(ids)[~mask]) == pytest.approx(.5, abs=.025)
        x = torch.cat((plateau[:, :17], excursion[:, 2:19]))
        spatial, labels, weight = sampler.measure(model, 5, x, torch.ones(2))
        assert labels.tolist() == [common, rare]
        assert torch.equal(weight, torch.ones(2))
        torch.testing.assert_close(spatial.mean(1), torch.ones(2))
        sampler.begin_stage(5, {5: 1})
        assert sampler.occupied[5] == [common]


def test_two_views_causal_invariant_and_vectorized():
    model = model_for("v51_eps_net")
    x = torch.randn(1, 32, 125, 2, 44)
    for offsets in (range(9), np.linspace(0, 15, 5, dtype=int)):
        batch, geo = next(local._prefix_batches(model, 5, [(x, 1.)], offsets))
        windows = torch.stack([x[0, i:i+16] for i in offsets])
        torch.testing.assert_close(batch, windows[:, [0, -2, -1]])
        torch.testing.assert_close(twoview_descriptors(batch, geo), twoview_descriptors(windows, geo))
    before = local._prefix_inputs(model, 5, x[:, :16], torch.ones(1))
    part = PrefixPartition.fit([before], 2, eps_net_cells=32)
    assert part.eps_net and (part.global_std > 0).all()
    x[:, 16:] = torch.nan
    now = local._prefix_inputs(model, 5, x[:, :16], torch.ones(1))
    torch.testing.assert_close(twoview_descriptors(*now), twoview_descriptors(*before))
    rotation = rotations()[0]
    parity = [(-1.) ** ell for ell, dim in zip(DEGREES, DIMS) for _ in range(dim)]
    reflection = torch.diag(torch.tensor([1.] * model.obs_scalars + parity))
    for transform in (rotation, rotation @ reflection):
        torch.testing.assert_close(twoview_descriptors(now[0] @ transform, now[1]),
                                   twoview_descriptors(*now))
    assert PrefixPartition.fit([now], 2, eps_net_cells=32).global_centers.isfinite().all()


def test_d_optimal_design_freeze_and_gradient():
    points = torch.tensor([[0.], [1.], [-1.]])
    repeats = torch.cat((points, points[1:2].expand(50, -1)))
    weights = DOptimalMemory.design_weights(repeats)
    assert weights.sum() == pytest.approx(1.)
    assert weights[2] == pytest.approx(.5, abs=1e-5)
    assert weights[repeats[:, 0] == 1].sum() == pytest.approx(.5, abs=1e-5)
    assert weights[0] < 1e-5 and (weights[3:] == weights[1]).all()
    model = model_for("v60_mz_psr_dopt")
    memory = DOptimalMemory()
    h = torch.randn(3, 4, 125, 2, 44)
    rng = np.random.default_rng(1)
    memory.freeze(model, {5: (h, torch.ones(3), torch.full((3,), 125.))}, points, 3)
    assert memory.active and memory.steps == 3
    assert memory.loss(model, rng).item() < 1e-10
    saved = DOptimalMemory(memory.state_dict())
    ref = saved.banks[5][-1].clone()
    with torch.no_grad():
        model.decoder.mix.net[-1].bias[:8].add_(.3)
    loss = saved.loss(model, rng)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert train.clip_gradients(model.parameters()).item() > 0
    torch.optim.SGD(model.parameters(), lr=.01).step()
    assert torch.equal(saved.banks[5][-1], ref) and not ref.requires_grad


def test_recursive_memory_and_segment_boundaries():
    model = model_for(allocation="time", bits=64.)
    x = torch.randn(1, 20, 125, 2, 44)
    pitch = torch.ones(1)
    state = model.initialize(x[:, :16], pitch, sample=False)[0]
    assert state.mz.shape == (1, 125, 16)
    tau = torch.tensor([.4, 1.6, 6.4, 25.6])
    torch.testing.assert_close(model.mz_decay, (-.1 / tau).exp().repeat_interleave(4))
    changed = x[:, :16].clone()
    changed[:, 0] += 3
    assert not torch.allclose(model.initialize(changed, pitch, sample=False)[0].mz, state.mz)
    zero = state._replace(mz=torch.zeros_like(state.mz))
    nxt = model.step(state, sample=False)[0]
    torch.testing.assert_close(nxt.mz, model._memory_step(state.mz, state.z))
    assert torch.equal(model.step(zero, sample=False)[0].z, nxt.z)
    with torch.no_grad():
        model.mz_out.weight.fill_(.25)
    assert not torch.equal(model.step(state, sample=False)[0].z, model.step(zero, sample=False)[0].z)
    with patch.object(train, "_segment", wraps=train._segment) as segment:
        train.backward_objective(model, x, pitch, 16, self_rollout_segments=2, checkpoint_steps=1)
    boundary = segment.call_args_list[1].kwargs["start"]
    assert not boundary.bank.requires_grad and not boundary.mz.requires_grad


def test_zero_gate_and_all_step_weighted_psr():
    torch.manual_seed(77)
    baseline = model_for("v51_eps_net")
    torch.manual_seed(77)
    model = model_for()
    x = torch.randn(2, 20, 125, 2, 44)
    pitch = torch.ones(2)
    weights = torch.tensor([0., 2.])

    def run(m, block=0):
        torch.manual_seed(8)
        return train.objective(m, x, pitch, 4, sample_weight=weights, checkpoint_steps=block)

    expected = run(baseline)
    with patch.object(train, "_psr_losses", wraps=train._psr_losses) as losses:
        actual = run(model, 4)
    _, features, truth, draws, _ = losses.call_args.args
    assert features.shape == (4, 16, 24)
    assert torch.equal(truth, x[:, 4:])
    ma, mb = model.psr_head(features).chunk(2)
    a, b = model.rff_probes(draws).chunk(2)
    target = model.rff_probes(truth)
    terms = [v[1].square().mean() for v in (ma - target, mb - target, ma - b, mb - a)]
    torch.testing.assert_close(actual[1:], expected[1:])
    torch.testing.assert_close(actual[0], expected[0] + .5 * model.cfg.psr_loss_weight * sum(terms))
    torch.testing.assert_close(actual, run(model))
    actual[0].backward()
    for layer in (model.mz_in, model.mz_out, model.psr_head[-1]):
        assert layer.weight.grad.isfinite().all() and layer.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("chem,vel", [(False, False), (True, False), (False, True), (True, True)])
def test_psr_both_terms_and_widths(chem, vel):
    model = model_for(chem_fields=chem, vel_fields=vel, scalars=18)
    features = torch.randn(4, 3, 24, requires_grad=True)
    truth = torch.randn(2, 3, 125, 2, model.obs_width)
    draws = torch.randn(4, 3, 125, 2, model.obs_width, requires_grad=True)
    sup, cross = train._psr_losses(model, features, truth, draws, torch.mean)
    m = model.psr_head(features)
    torch.testing.assert_close(sup, (m - model.rff_probes(torch.cat((truth, truth)))).square().mean())
    torch.testing.assert_close(cross, (m - model.rff_probes(draws.roll(2, 0))).square().mean())
    for term in (sup, cross):
        grads = torch.autograd.grad(term, tuple(model.psr_head.parameters()), retain_graph=True)
        assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grads)
    cross.backward()
    assert draws.grad.isfinite().all() and draws.grad.abs().sum() > 0
    assert not model.psr_omega.requires_grad and not model.psr_phase.requires_grad


def test_graph_step_packed_replay(monkeypatch):
    monkeypatch.delenv("FIBWM_CUDA_GRAPHS", raising=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model_for().to(device)
    x = torch.randn(1, 8, 125, 2, 44, device=device)

    def backward(packed, warm):
        return train.backward_objective(
            model, packed[:, :-130].view_as(x), packed[:, -1], 4, warm=warm,
            spatial_weight=packed[:, -130:-5], sample_weight=packed[:, -4],
            rec_weight=packed[0, -3], atoms=packed[:, -2], self_rollout_segments=2,
            checkpoint_steps=1, correlation_weight=.3)

    def run(fn):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(77)
        stats = fn()
        return stats.clone(), torch.cat([p.grad.flatten() for p in model.parameters()])

    runner = GraphStep(model, backward)
    for i in range(4):
        tail = x.new_tensor([[i, 1.+i/4, 1.-i/4, 125., 1.3]])
        packed = torch.cat((x.flatten(1), torch.rand(1, 125, device=device), tail), 1)
        warm = .25 * (i+1)
        ref = run(lambda: backward(packed, warm))
        actual = run(lambda: runner(packed, warm, 4))
        torch.testing.assert_close(actual, ref, rtol=1e-3, atol=1e-5)
        assert len(actual[0]) == len(train.METRICS) == 7
    assert runner.active == x.is_cuda


@pytest.mark.parametrize("arm", ARMS)
def test_training_resume_rollout_and_closure(tmp_path, arm, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Legacy stratification or archive used")

    monkeypatch.setattr(local, "PrefixSampler", forbidden)
    monkeypatch.setattr(local, "RegimeArchiveOptimizer", forbidden)
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    for seed in (1, 2):
        md, _ = trajectory(seed, 33)
        np.savez(raw / f"Ni_{seed}.npz", **md, T=600)
    replay = arm == "v60_mz_psr_dopt"
    args = ["--out", str(out), "--device", "cpu", "--arm", arm, "--updates",
            "5" if replay else "2", "--curriculum", "--batch", "1", "--reader-updates", "1"]
    save = local._save

    def save_stage(path, state):
        save(path, state)
        if replay and path.name == "resume.pt" and state["stage"] == 1:
            checkpoint.write_bytes(path.read_bytes())

    checkpoint = tmp_path / "stage1.pt"
    with patch.object(local, "_save", side_effect=save_stage):
        local.main(["run", "--raw", str(raw), "--pitch", "1.", "--forecast", "16",
                    "--draws", "2", *args])
    model, meta = train.restore(out / f"{arm}.pt")
    cfg = model.cfg
    assert cfg.law_ib and not (cfg.physical or cfg.conserve_mass or cfg.cagrad_phi)
    assert cfg.eps_net_cells == 32 and cfg.kl_floor == .5
    assert cfg.mz_modes == (4 if arm.startswith("v60") else 0)
    assert meta["operator_step_ps"] == .1 and meta["history_ps"] == meta["forecast_ps"] == 1.6
    saved = torch.load(out / "resume.pt", weights_only=True)
    assert "archive" not in saved and ("dopt" in saved) == ("dopt" in arm)
    torch.testing.assert_close(saved["partition"], meta["partition"])
    logs = [json.loads(row) for row in (out / "metrics.jsonl").read_text().splitlines()]
    assert logs[-1]["kl_warm"] == .5 and logs[-1]["rec_weight"] == 0.
    if "dopt" in arm:
        memory = DOptimalMemory(saved["dopt"])
        assert 0 < len(memory.weights) <= 32 and memory.steps == 16
        assert np.isfinite(logs[0]["dopt_loss"])
    if replay:
        assert logs[-1]["dopt_loss"] > 0
        (out / "done.json").unlink()
        checkpoint.replace(out / "resume.pt")
        with patch.object(DOptimalMemory, "freeze", side_effect=forbidden):
            local.main(["train", *args])
        resumed = torch.load(out / "resume.pt", weights_only=True)
        for key in ("model", "dopt", "optimizer", "cpu_rng"):
            torch.testing.assert_close(resumed[key], saved[key], rtol=0, atol=0)
    fields, _, ticks = data.load(out / "fields" / "1.npz", training=True)
    assert np.allclose(np.diff(ticks) * .001, .1)
    x = torch.tensor(fields[:1], dtype=torch.float32)
    audit = list(physics_eval.closure_audit(model, x, torch.ones(1), 125, [1, 16]))
    assert [row["steps"] for row in audit] == [1, 16]
    assert all(row["rollout_rel"].isfinite().all() for row in audit)
    reader = meter.Meter()
    reader.load_state_dict(meta["graph"])
    runner = physics_eval.RolloutRunner(model, reader, 5)
    proj = dict(hists=x[:, :16].numpy(), pitches=[1.])
    with patch.object(model, "rollout", wraps=model.rollout) as rollout:
        results = next(runner.evaluate([dict(proj={5: proj})], [4, 8], 1))
    assert all(t.isfinite().all() for t in results)
    if cfg.mz_modes:
        first, second = [c.args[0] for c in rollout.call_args_list]
        assert not torch.equal(first.mz, second.mz)


@pytest.mark.parametrize("arm", ["v44_mr_dist", "v46_mr_vel", "v50_law_ib"])
def test_legacy_config_and_partition(tmp_path, arm):
    model = WorldModel(local.config(**local.ALL_ARMS[arm]))
    old = vars(model.cfg).copy()
    for key in ("eps_net_cells", "kl_floor", "dopt_weight", "mz_modes", "psr_loss_weight"):
        del old[key]
    path = tmp_path / "old.pt"
    torch.save(dict(format=data.FORMAT, config=old, model=model.state_dict(), **timing(16, 16)), path)
    restored, _ = train.restore(path)
    assert model.cfg == restored.cfg
    assert not any("mz_" in k or "psr_" in k for k in restored.state_dict())
    x = torch.randn(1, 4, 125, 2, model.obs_width)
    pitch = torch.ones(1)
    geo = geometry(5, pitch, 3.6, 2.8, .75)
    partition = PrefixPartition.fit([(x, geo)], 1)
    original = {k: v for k, v in vars(partition).items() if v is not None}
    old_part = PrefixPartition(**original).to("cpu")
    torch.testing.assert_close(old_part.assign(x, geo), partition.assign(x, geo))
    torch.manual_seed(9)
    ref = train.objective(model, x, pitch, 3)
    torch.manual_seed(9)
    assert torch.equal(train.objective(restored, x, pitch, 3), ref)
