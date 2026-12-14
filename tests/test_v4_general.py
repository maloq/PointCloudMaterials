"""Compatibility, symmetry, proper scores, and the standalone v4 workflow."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import rankdata

from fibwm import data, timing
from fibwm.budget import NATS
from fibwm.correlation import horizon_weights, trajectory_scores
from fibwm.geometry import geometry
from fibwm.model import Config, WorldModel
from fibwm.recurrent import BLOCKS
from fibwm.train import METRICS, energy, objective, restore
from tools.audit import events, fieldscore
from tools.liquid import curriculum, local_70_30 as local, local_audit, v3_suite
from tools.liquid.full import COMBINED
from tools.liquid.pilot import config
from test_gpu_pipeline import write_raw
from test_liquid_v3 import rotations


@pytest.fixture(autouse=True)
def setup():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(431)
    yield
    torch.set_num_threads(before)


def full():
    return config(**local.ARMS["v4_full96"])


def test_metadata_and_checkpoints(tmp_path):
    flags = {"cage_env", "kinetic_gate", "bistable", "coherence_loss"}
    new = {"multi_rate", "trajectory_loss"}
    for cfg in (Config(), config(), config(**COMBINED)):
        assert not (flags | new) & vars(cfg).keys()
        assert not any(getattr(cfg, name) for name in flags | new)
    assert Config().allocation == "none" and config().allocation == "channel"
    assert not new & vars(config(**v3_suite.FULL)).keys()
    assert METRICS == tuple(("loss reconstruction energy state_bpc env_bits op_bpc_step "
        "state_memory_bpc op_memory_bpc_step trace_error tempo_error correlation distribution "
        "increment_score increment_corr increment_cross initial_motion_bpc op_motion_bpc_step "
        "shell_error collective_error global_state_bits global_env_bits").split())
    assert local.ARMS.keys() >= v3_suite.ARMS.keys()
    for options in (COMBINED, v3_suite.FULL, *(local.ARMS[k] for k in local.ARMS if k.startswith("v4"))):
        cfg = config(**options)
        m = WorldModel(cfg)
        path = tmp_path/"weights.pt"
        torch.save(dict(format=data.FORMAT, config=vars(cfg), model=m.state_dict(),
                        **timing(16, 960)), path)
        loaded, ck = restore(path)
        assert ck["config"] == vars(loaded.cfg) == vars(cfg)
        torch.testing.assert_close(loaded.state_dict(), m.state_dict())
    for key in new:
        with pytest.raises(ValueError):
            Config(**{key: True})
    for invalid in (dict(kinetic_gate=True), dict(conserved_atoms=10),
                    dict(cap_only=True, kinetic_gate=True, multi_rate=True)):
        with pytest.raises(ValueError):
            config(allocation="space", **invalid)


@pytest.mark.parametrize("conditional,innovation", [(False, False), (True, False), (True, True)])
@torch.no_grad()
def test_rotation_price_and_grants(conditional, innovation):
    _, rotation = rotations()
    cfg = config(**dict(local.ARMS["v4_full96"], innovation=innovation,
                        conditional_prior=conditional))
    op = WorldModel(cfg).operator
    assert not hasattr(op, "solid_head") and not hasattr(op, "couplings")
    pitch = torch.tensor([1.51, 1.65])
    geo = geometry(5, pitch, 3.6, 2.8, .75)
    env, z = torch.randn(2, 8), torch.randn(2, 125, 88)
    z[:, :10] *= 2
    if conditional:
        op.speed.weight.normal_(std=.05)
    rz = z @ rotation
    mu, log, f = op.parameters_at(z, env, geo)
    rm, rl, rf = op.parameters_at(rz, env, geo)
    torch.testing.assert_close(mu @ rotation, rm, atol=3e-5, rtol=2e-5)
    torch.testing.assert_close(log, rl)
    torch.testing.assert_close(f, rf)
    assert f.size(-1) == op.allocation.policy.in_features
    assert (f[..., -8-2*BLOCKS:-8] >= 0).all()
    grants, carry = op.allocation.grants(f, None)
    assert grants.shape == (2, 125, BLOCKS) and carry is None
    torch.testing.assert_close(grants.sum(-1).mean(1), torch.full((2,), 64.))
    assert grants.sum(-1).std(1).min() > .1
    y, rate = op(z, env, geo, sample=False)
    ry, rr = op(rz, env, geo, sample=False)
    torch.testing.assert_close(y @ rotation, ry, atol=3e-5, rtol=2e-5)
    torch.testing.assert_close(rate.total, rr.total, atol=1e-4, rtol=3e-5)
    assert (rate.total.mean(1) <= cfg.bits + .002).all()
    assert rate.total.std(1).min() > .1
    assert (rate.total <= grants.sum(-1) + .002).all()
    if not innovation:
        assert rate.total.max() > cfg.bits
    price = op.fixed_price(z, env, geo)
    torch.testing.assert_close(price, op.fixed_price(rz, env, geo), atol=2e-4, rtol=3e-5)
    _, ls = op.reference(z, env, geo)
    torch.testing.assert_close(ls, op.reference(3*z, env, geo)[1])
    if not conditional:
        torch.testing.assert_close(price, rate.total)
    else:
        assert ls.size(1) == 1 and not torch.allclose(price, rate.total)
        alloc = op.allocation
        center = op.reference(z, env, geo)[0]
        if not innovation:
            mu, log, _ = alloc.coordinates(mu, log, geo, center, ls)
        _, ratio = alloc.limit(mu, log, grants)
        mean = geo.whiten(y - op.keep*z) / op.log_reference_std.exp()
        log_var = 2 * (ls + ratio @ alloc.blocks.T - op.log_reference_std)
        expected = (mean.square() + log_var.expm1() - log_var).sum(-1) / NATS
        torch.testing.assert_close(price, expected, atol=1e-4, rtol=3e-5)


@pytest.mark.parametrize("steps", [1, 16, 81])
def test_trajectory_rotation_and_observed_anchor(steps):
    obs, _ = rotations()
    geo = geometry(5, torch.tensor([1.51, 1.6]).repeat(2), 3.6, 2.8, .75)
    y = torch.randn(2, steps+1, 125, 2, 44)
    pred = torch.randn_like(y.repeat(2, 1, 1, 1, 1)).requires_grad_()

    def terms(y, pred):
        a, b = pred[:, 1:].chunk(2)
        state = energy(a, b, y[:, 1:]) * horizon_weights(steps, y)[None, :, None]
        reduce = lambda v: v.flatten(1).mean(1)
        return torch.stack((*trajectory_scores(y, pred, geo, reduce), reduce(state)))

    scores = terms(y, pred)
    with torch.no_grad():
        changed = pred.clone()
        changed[:, 0] *= 1e4
        torch.testing.assert_close(scores, terms(y @ obs, changed @ obs))
        exact = y.repeat(2, 1, 1, 1, 1)
        assert terms(y, exact)[:3].abs().max() < 1e-6
        assert (terms(y, exact.roll(1, 2))[2] > 0).all()
    scores.sum().backward()
    assert pred.grad.isfinite().all() and not pred.grad[:, 0].count_nonzero()
    assert (pred.grad[:, 1:].flatten(2).norm(dim=-1) > 0).all()


def test_weighted_gradients_and_causal_prefix():
    w = horizon_weights(960, torch.ones(()))
    assert (w > 0).all() and w.mean().item() == pytest.approx(1.)
    a = torch.ones(1, 960, 1, 2, 44, requires_grad=True)
    values = energy(a, a, torch.zeros_like(a)).flatten()
    flat = torch.autograd.grad(values.mean(), a, retain_graph=True)[0]
    grad = torch.autograd.grad((values*w).mean(), a)[0]
    torch.testing.assert_close(grad, flat * w[None, :, None, None, None])
    assert grad[:, 0].norm() > flat[:, 0].norm() > grad[:, -1].norm()
    model = WorldModel(full())
    x = torch.randn(2, 21, 125, 2, 44)

    @torch.no_grad()
    def simulate():
        torch.manual_seed(3)
        s = model.initialize(x[:, :16], torch.tensor([1.5, 1.6]))[0]
        return (s.z, s.env, *(model.decode(st) for st, _ in model.rollout(s, 3)))

    baseline = simulate()
    x[:, 16:] *= 1000
    assert all(torch.equal(a, b) for a, b in zip(baseline, simulate()))


def test_chunked_gradients_and_weighted_objective():
    m = WorldModel(full())
    x = torch.randn(2, 32, 125, 2, 44)
    pitch, weights = torch.tensor([1.52, 1.61]), torch.tensor([.1, 1.9])

    def run(block, weight=None):
        torch.manual_seed(50)
        return objective(m, x, pitch, 16, checkpoint_steps=block, sample_weight=weights,
                         trajectory_weight=weight, correlation_weight=.3)

    stats = run(5)
    assert stats[5] <= 64.002 and stats.isfinite().all()
    stats[0].backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    assert m.operator.allocation.policy.weight.grad[1].norm() > 0
    for p in m.operator.update.parameters():
        assert p.grad.norm() > 0
    with torch.no_grad():
        torch.testing.assert_close(stats, run(0, 1.))
        off = run(5, 0.)
        assert off[0] < stats[0]
        torch.testing.assert_close(off[1:], stats[1:])


def test_trajectory_reduction_and_lag_coverage():
    geo = geometry(5, torch.tensor([1.51, 1.63]), 3.6, 2.8, .75)
    y = torch.zeros(2, 5, 125, 2, 44)
    # Linear increments of size k in every component produce block RMS exactly k.
    p = torch.arange(5.).view(1, 5, 1, 1, 1).expand_as(y).clone()
    p[1] *= 3
    p[:, 0] = 100
    weights = torch.tensor([.1, 1.9])

    def reduce(x):
        return (weights * x.flatten(1).mean(1)).mean()

    delta, _, _ = trajectory_scores(y, torch.cat((p, p)), geo, reduce)
    torch.testing.assert_close(delta, (1+2+4)/3 * (weights * torch.tensor([1., 3.])).mean())


def test_sampling_without_labels_and_curriculum():
    items = [(torch.randn(1, 20, 125, 2, 44) * i, 1.5) for i in range(1, 10)]
    rows = [dict(split="train", T=530, material="Ni", label=0) for _ in items]

    def sample():
        sampler = local.PrefixSampler(items, rows, np.random.default_rng(42))
        return sampler.groups, sampler.indices(36)

    groups, ids = sample()
    assert len(groups) == 3 and sorted(ids) == sorted(list(range(9))*4)
    for (x, _), row in zip(items, rows):
        x[:, 16:] = torch.nan
        row["label"] = 9999
    assert (groups, ids) == sample()
    for n in (80, 240, 480, 960):
        assert local._stages(n, 2, 8, True) == curriculum.schedule(n, updates=2)


def test_audit_definitions():
    q = torch.randn(2, 45, 512, 13)
    y = q[0, 1:].numpy()
    for k in (1, 4, 16):
        ref = fieldscore.correlation(y[:-k:32], y[k::32])[0]
        assert local_audit._memory(q, k)[0].item() == pytest.approx(ref, abs=1e-6)
    scores = torch.randint(0, 8, (2, 512)).float()
    np.testing.assert_array_equal(local_audit._ranks(scores).numpy()+1, rankdata(scores, axis=-1))
    graph = torch.zeros(2, 44, 5)
    graph[:, 4, 2] = 30
    graph[:, 4, 4] = torch.tensor([11, 12])
    truth = torch.zeros(44, 3)
    truth[4, 2] = 30
    alive = torch.zeros(44, 512)
    alive[4, 11] = 40
    hits = {"MD": local._onsets(truth, 2048), "graph": local._onsets(graph[..., :3], 2048)}
    geo = local_audit._geography(q, graph, hits, alive)
    ref = events.spatial(graph.numpy(), 11, 5, q[0, 0].numpy(), np.ones(512))
    assert geo["graph_core30_top10"] == ref["location10"] == 1
    assert geo["initial_Q6_top10"] == ref["q610"]
    info = local_audit._bitrate(q, torch.ones(2, 44, 512))
    assert all(v.item() == pytest.approx(1.) for v in info.values())


def test_local_curriculum_and_audit(tmp_path):
    raw, out = tmp_path/"raw", tmp_path/"out"
    raw.mkdir()
    for i in range(1, 7):
        write_raw(raw/f"{i}.npz", i, 5)
    args = ["--out", str(out), "--forecast", "8", "--arm", "v4_full96", "--curriculum",
            "--updates", "2", "--reader-updates", "1", "--draws", "2", "--device", "cpu"]
    local.main(["run", "--raw", str(raw), *args])
    for name in ("scores.csv", "points.csv", "eval/audit_table.csv"):
        assert len(pd.read_csv(out/name))
    model, ck = restore(out/"v4_full96.pt")
    assert model.cfg == full() and ck["beta"]["operator"] == .002
    assert ck["step_ps"] == .1 and ck["trained_ps"] == .8 and ck["updates"] == 2
    assert (out/"resume.pt").is_file() and (out/"done.json").is_file()
    assert len(ck["plan"]) == 2
    entries = [json.loads(v) for v in (out/"metrics.jsonl").read_text().splitlines()]
    assert [v["forecast_steps"] for v in entries] == [4, 8]
    assert all(v["op_bpc_step"] <= 64.002 for v in entries)
    report = json.loads((out/"eval/audit_summary.json").read_text())
    assert report["parents"] == 2
    assert {v["steps"] for v in report["onset_24ps_vs_96ps"]} == {2, 8}
    assert {v["steps"] for v in report["temporal_memory"]} == {1, 4}
    assert all(v["parents"] == 2 for v in report["same_T_discrimination"])
    assert len(report["spatial_bitrate"]) == 4 and len(report["spatial_geography"]) == 5
    # Simulate interruption between the last stage and reader publication.
    (out/"done.json").rename(out/"previous.json")
    local.main(["run", "--raw", str(raw), *args])
    _, again = restore(out/"v4_full96.pt")
    torch.testing.assert_close(ck["graph"], again["graph"])
    assert len((out/"metrics.jsonl").read_text().splitlines()) == 2
