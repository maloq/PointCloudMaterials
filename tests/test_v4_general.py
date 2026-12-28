"""General dynamics, symmetry, proper scores, and the standalone v4 workflow."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import rankdata

from fibwm import data, timing
from fibwm.budget import NATS
from fibwm.correlation import horizon_weights, trajectory_scores
from fibwm.fields import pair_harmonics, SH_NORMS
from fibwm.geometry import geometry
from fibwm.liquid import history_features, LAGS
from fibwm.model import Config, TimeState, WorldModel
from fibwm.recurrent import BLOCKS
from fibwm.train import energy, objective, restore
from tools.liquid import local_70_30 as local, local_audit
from tools.liquid.local_70_30 import config
from test_gpu_pipeline import write_raw


def rotations():
    """Recover real irrep matrices from rotated unit bonds in the project's basis."""
    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(64, 3))
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rot[:, 0] *= np.linalg.det(rot)
    pairs = np.column_stack((np.zeros(len(xyz), dtype=int), np.arange(1, len(xyz)+1)))

    def bonds(x):
        return pair_harmonics(np.vstack((np.zeros(3), x)), np.full(3, 10.), pairs, SH_NORMS)[1:]

    a, b = bonds(xyz), bonds(xyz @ rot)
    blocks = []
    for ell in (1, 2, 3, 4, 6, 1):
        block = slice(ell**2, (ell+1)**2)
        blocks.append(torch.tensor(np.linalg.lstsq(a[:, block], b[:, block], rcond=None)[0],
                                   dtype=torch.float))
    return (torch.block_diag(torch.eye(4), *blocks),
            torch.block_diag(torch.eye(8), *blocks, *blocks))


@pytest.fixture(autouse=True)
def setup():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(431)
    yield
    torch.set_num_threads(before)


def full():
    return config(**local.ARMS["v4_full96"])


@pytest.mark.parametrize("arm", local.ARMS)
def test_metadata_and_checkpoints(tmp_path, arm):
    cfg = config(**local.ARMS[arm])
    assert cfg.trajectory_loss == (arm != "base96")
    assert cfg.multi_rate == (arm != "base96")
    assert cfg.conserve_mass and cfg.physical
    assert cfg.bits is None and cfg.allocation == "none"
    model = WorldModel(cfg)
    path = tmp_path / "weights.pt"
    torch.save(dict(format=data.FORMAT, config=vars(cfg), model=model.state_dict(),
                    **timing(16, 960)), path)
    loaded, ck = restore(path)
    assert loaded.cfg == cfg and ck["step_ps"] == .1
    torch.testing.assert_close(loaded.state_dict(), model.state_dict())


def test_config_validation():
    assert config(allocation="none").bits is None
    assert config(allocation="channel").bits == 64.
    for invalid in (dict(conserve_mass=True), dict(width=0), dict(scalars=0),
                    dict(rate_ps=float("inf")), dict(noise_mix=1), dict(bits=-1),
                    dict(allocation="space", reference="independent")):
        with pytest.raises(ValueError):
            Config(**invalid)


@pytest.mark.parametrize("length", [2, 4, 8, 15, 16, 19])
def test_history_features(length):
    x = torch.randn(2, length, 125, 2, 44)
    lag = history_features(x, cage=False)
    cage = history_features(x, cage=True)
    assert lag.shape == (2, 8 * 20) and cage.shape == (2, 3 * 20)
    assert lag.isfinite().all() and cage.isfinite().all()
    for k, values in zip(LAGS, lag.reshape(2, 10, 4, 4).unbind(2)):
        if k >= length:
            assert not values.count_nonzero()
        else:
            assert values.count_nonzero()
    torch.testing.assert_close(lag, history_features(x[:, -16:], cage=False))
    torch.testing.assert_close(cage, history_features(x[:, -16:], cage=True))


@pytest.mark.parametrize("allocation", ["none", "channel", "space", "time"])
@pytest.mark.parametrize("multi_rate,scalars", [(False, 5), (True, 12)])
def test_latent_width_and_allocations(allocation, multi_rate, scalars):
    cfg = config(allocation=allocation, multi_rate=multi_rate, scalars=scalars,
                 reference="independent" if allocation == "none" else "persistence",
                 trajectory_loss=True, lagged_env=True, cage_env=True, micro_noise=True,
                 innovation=allocation in ("time", "none"), products=True, directed=True)
    m = WorldModel(cfg)
    x = torch.randn(2, 3, 125, 2, 44)
    state, _, _ = m.initialize(x, torch.tensor([1.5, 1.6]))
    assert state.z.shape == (2, 125, scalars + 80)
    after, rate = m.step(state)
    y = m.decode(after)
    assert y.shape == x[:, -1].shape and y.isfinite().all()
    assert rate.total.isfinite().all()
    if allocation == "time":
        assert isinstance(after, TimeState) and after.bank.shape == (2, 1)
        assert (after.bank[:, 0] + rate.total.mean(1) <= cfg.bits + .002).all()
        torch.testing.assert_close(m.operator.fixed_price(*state), rate.total)
    (y.square().mean() + rate.total.mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())


def test_mass_with_and_without_counts():
    m = WorldModel(full())
    pitch = torch.tensor([1.4, 1.7])
    h = torch.randn(2, 3, 125, 2, 44)
    for atoms in (None, 0, 211, torch.tensor([0, 347])):
        state, _, _ = m.initialize(h, pitch, sample=False, atoms=atoms)
        raw = m.decoder(state.z, state.geometry)
        compact = torch.nn.functional.softplus(raw[..., 0, 1], beta=20)
        counts = torch.as_tensor(0 if atoms is None else atoms)
        expected = torch.where(counts > 0, counts / pitch**3, compact.sum(1))
        rho = m.decode_latent(state.z, state.geometry, noise=False)[..., 1]
        torch.testing.assert_close(rho.sum(1), expected[:, None].expand(-1, 2))


def test_coherence_zero_disables_default():
    m = WorldModel(config(**local.ARMS["base96"]))
    x = torch.randn(1, 7, 125, 2, 44)

    def loss(weight):
        torch.manual_seed(19)
        return objective(m, x, torch.tensor([1.5]), 3, coherence_weight=weight)[0]

    torch.testing.assert_close(loss(None), loss(.35))
    assert loss(0.) < loss(None)


def test_time_bank_checkpoint_gradients():
    cfg = config(**dict(local.MULTI_RATE, allocation="time", cap_only=True, bits=64.))
    m = WorldModel(cfg)
    x = torch.randn(2, 8, 125, 2, 44)

    def run(block):
        m.zero_grad(set_to_none=True)
        torch.manual_seed(110)
        stats = objective(m, x, torch.tensor([1.5, 1.6]), 3, checkpoint_steps=block)
        stats[0].backward()
        assert m.operator.allocation.policy.weight.grad[0].norm() > 0
        return stats.detach(), [p.grad.clone() for p in m.parameters()]

    eager, grads = run(0)
    chunked, replay = run(2)
    torch.testing.assert_close(chunked, eager)
    torch.testing.assert_close(replay, grads)
    bits = torch.tensor([[[32.], [96.]]])
    assert local._peak_rate(cfg, bits) == 64.
    assert local._peak_rate(cfg, bits.flip(1)) == 96.


def test_material_and_sliced_hold(tmp_path):
    path = tmp_path / "Cu600_1.npz"
    packet = dict(positions=np.zeros((3, 2, 3)), box=np.ones(3), timesteps=[500, 600, 700],
                  dt=.001, seed=7, T=600, hold_index=5)
    np.savez(path, **packet)
    row, _ = local.read_raw(path)
    assert row["material"] == "Cu" and row["hold_index"] == 0
    np.savez(path, material="CuZr", **packet)
    assert local.read_raw(path)[0]["material"] == "CuZr"


@pytest.mark.parametrize("conditional,innovation", [(False, False), (True, False), (True, True)])
@torch.no_grad()
def test_rotation_price_and_grants(conditional, innovation):
    _, rotation = rotations()
    cfg = config(**dict(local.MULTI_RATE, allocation="space", bits=16., cap_only=True,
                        innovation=innovation,
                        conditional_prior=conditional))
    op = WorldModel(cfg).operator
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
    torch.testing.assert_close(grants.sum(-1).mean(1), torch.full((2,), cfg.bits))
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
            mu, log = alloc.coordinates(mu, log, geo, center, ls)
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
    m = WorldModel(config(**dict(local.MULTI_RATE, allocation="space", bits=16., cap_only=True)))
    x = torch.randn(2, 32, 125, 2, 44)
    pitch, weights = torch.tensor([1.52, 1.61]), torch.tensor([.1, 1.9])

    def run(block, weight=None):
        torch.manual_seed(50)
        return objective(m, x, pitch, 16, checkpoint_steps=block, sample_weight=weights,
                         trajectory_weight=weight, correlation_weight=.3)

    stats = run(5)
    assert stats[5] <= m.cfg.bits + .002 and stats.isfinite().all()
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
    for steps in (1, 7, 17, 73, 240, 971):
        for updates in (1, 3, 50):
            stages = local._stages(steps, updates, 8, True)
            assert stages[-1][0] == steps and stages[-1][-1] == "origin"
            assert sum(s[1] for s in stages) == updates
            assert all(u > 0 and b <= 8 for _, u, b, _ in stages)
            assert [s[0] for s in stages] == sorted({s[0] for s in stages})


def _top_fraction(scores, site):
    ranks = rankdata(-scores.numpy())
    return float(ranks[site] <= round(.1 * len(scores)))


def test_audit_definitions():
    q = torch.randn(2, 45, 512, 13)
    y = q[0, 1:].numpy()
    for k in (1, 4, 16):
        a, b = (v - v.mean(1, keepdims=True) for v in (y[:-k:32], y[k::32]))
        ref = (a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b))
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
    assert geo["graph_core30_top10"] == 1
    assert geo["initial_Q6_top10"] == _top_fraction(q[0, 0].norm(dim=-1), 11)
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
    assert model.cfg == full() and ck["beta"]["operator"] == .008
    assert ck["step_ps"] == .1 and ck["trained_ps"] == .8 and ck["updates"] == 2
    assert (out/"resume.pt").is_file() and (out/"done.json").is_file()
    assert len(ck["plan"]) == 2
    entries = [json.loads(v) for v in (out/"metrics.jsonl").read_text().splitlines()]
    assert [v["forecast_steps"] for v in entries] == [4, 8]
    assert all(np.isfinite(v["op_bpc_step"]) and v["op_bpc_step"] > 0 for v in entries)
    report = json.loads((out/"eval/audit_summary.json").read_text())
    assert report["parents"] == 2
    assert {v["steps"] for v in report["onset_24ps_vs_96ps"]} == {2, 8}
    assert {v["steps"] for v in report["temporal_memory"]} == {1, 4}
    assert all(v["parents"] == 2 for v in report["same_T_discrimination"])
    assert len(report["spatial_bitrate"]) == 4 and len(report["spatial_geography"]) == 5
    # Simulate interruption between the last stage and reader publication.
    (out/"done.json").rename(out/"previous.json")
    resume = torch.load(out/"resume.pt", weights_only=True)
    old = resume["meta"]["config"]
    old.update(unified=True, memory=False, memory_ps=4., motion="none", forcing_share=0.)
    old.pop("velocity")
    torch.save(resume, out/"resume.pt")
    local.main(["run", "--raw", str(raw), *args])
    _, again = restore(out/"v4_full96.pt")
    torch.testing.assert_close(ck["graph"], again["graph"])
    assert len((out/"metrics.jsonl").read_text().splitlines()) == 2


def test_local_uncapped(tmp_path):
    raw, extra, out = tmp_path / "raw", tmp_path / "extra", tmp_path / "out"
    raw.mkdir()
    extra.mkdir()
    for seed in (1, 2):
        write_raw(raw / f"{seed}.npz", seed, 5)
    write_raw(extra / "99.npz", 99, 5)
    rows = local.prepare(raw, out, forecast=3, device="cpu", extra_train=[extra])
    assert sum(r["split"] == "train" for r in rows) == 2 and sum(r["split"] == "test" for r in rows) == 1
    assert any(r.get("extra_train") and r["parent"] == 99 and r["split"] == "train" for r in rows)
    for arm in ("base96", "v4_full96", "v4_nocap96"):
        local.main(["train", "--out", str(out), "--arm", arm, "--device", "cpu",
                    "--lr", ".0007", "--correlation-weight", "0", "--updates", "1",
                    "--reader-updates", "1"])
        model, ck = restore(out / f"{arm}.pt")
        assert ck["beta"]["operator"] == .008 and ck["correlation_weight"] == 0
        entry = json.loads((out / "metrics.jsonl").read_text())
        assert entry["lr"] == .0007 and entry["correlation"] == 0
        assert np.isfinite(entry["op_bpc_step"])
        if arm == "v4_nocap96":
            assert model.cfg.bits is None and entry["op_bpc_step"] > 64
        local.evaluate(out, arm=arm, device="cpu", draws=1)
        assert np.isfinite(pd.read_csv(out / "parents.csv").max_bits).all()


def test_capped_training_and_detached_run(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    for seed in (1, 2):
        write_raw(raw / f"{seed}.npz", seed, 5)
    common = ["--out", str(out), "--device", "cpu", "--updates", "1", "--reader-updates", "1"]
    local.main(["run", "--raw", str(raw), "--forecast", "4", "--draws", "1",
                "--self-rollout-segments", "2", *common])
    _, ck = restore(out / "v4_full96.pt")
    assert ck["forecast_steps"] == 4 and ck["self_rollout_segments"] == 2
    local.main(["train", "--max-horizon", "2", *common])
    _, ck = restore(out / "v4_full96.pt")
    assert "self_rollout_segments" not in ck
    assert ck["forecast_steps"] == 2 and ck["trained_ps"] == .2
    assert ck["sources"][0]["forecast_steps"] == 4
    local.evaluate(out, device="cpu", draws=1)
    assert set(pd.read_csv(out / "parents.csv").forecast_steps) == {4}
