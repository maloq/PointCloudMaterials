import json

import numpy as np
import pytest
import torch

from atomwm import CLOCK, HISTORY, STEP_PS
from atomwm.data import FRAMES, read_hold, records
from atomwm.engine import Engine
from atomwm.loss import loss_block, start
from atomwm.model import Atom, physical
from atomwm.model import contact_step
from atomwm.simulate import Simulator
from atomwm.neighbors import gather, image, radius_graph, spacing


@pytest.fixture(autouse=True)
def deterministic():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(777)
        yield
    torch.set_num_threads(old)


def sample(steps=16):
    # A mildly perturbed 5^3 cubic sample. No trajectory files needed.
    r = torch.arange(5.0)
    q = torch.cartesian_prod(r, r, r) / 5
    b, t, n = 2, HISTORY + 1 + steps, len(q)
    x = torch.zeros(b, t, n + 1, 6)
    box = 12 + 0.01 * torch.randn(b, t, 1, 1)
    x[:, :, -1:, :3] = box
    noise = 0.002 * torch.randn(b, t, n, 3)
    x[:, :, :n, :3] = (q[None, None] + noise.cumsum(1)).remainder(1) * box
    x[:, :, :n, 3:] = torch.randn(b, t, n, 3)
    return x, torch.tensor([1.0, 0.0])


def test_graph_images_and_overflow():
    q = torch.rand(3, 120, 3)
    i, bad = radius_graph(q)
    assert not bad
    bonds = (image(gather(q, i) - q[:, :, None]).square().sum(-1) > 0).sum(-1)
    dist = torch.cdist(q, q)
    ref = image(q[:, None] - q[:, :, None]).norm(dim=-1)
    assert (ref <= dist + 1.0e-5).all()
    assert torch.equal((ref < 1.3201 * spacing(len(q[0]))).sum(-1) - 1, bonds)
    assert radius_graph(torch.zeros_like(q))[1]


def test_atom_symmetry_and_kinematics():
    x, sp = sample()
    x = x[:, : HISTORY + 1]
    model = Atom()
    rot = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    order = torch.randperm(x.size(2) - 1)
    shift = torch.tensor([0.01, 0.57, 0.79])
    noise = torch.randn(2, x.size(2), 6)
    y = x.clone()
    box_size = x[:, :, -1:, :3]
    y[:, :, :-1, :3] = (x[:, :, order, :3] @ rot / box_size + shift).remainder(1) * box_size
    y[:, :, :-1, 3:] = x[:, :, order, 3:] @ rot
    eps = noise.clone()
    eps[:, :-1] = torch.cat([z @ rot for z in noise[:, order].chunk(2, -1)], -1)
    a, fail = model.step(model.initialize(x, sp), noise)
    b, bad = model.step(model.initialize(y, sp), eps)
    assert not fail and not bad
    assert image(a.q[:, order] @ rot + shift - b.q).abs().max() < 3.0e-6
    torch.testing.assert_close(a.v[:, order] @ rot, b.v, atol=2.0e-5, rtol=1.0e-4)
    torch.testing.assert_close(a.h[:, order], b.h, atol=2.0e-5, rtol=1.0e-4)
    pos, vel, box = physical(a)
    assert (pos >= 0).all() and (pos < box[:, None]).all()
    assert vel.mean(1).abs().max() < 1.0e-6
    torch.testing.assert_close(a.length, b.length)


def test_all_steps_and_no_teacher_forcing():
    x, sp = sample()
    model = Atom()
    origin = x[:, HISTORY]
    s = start(model, x[:, : HISTORY + 1], sp)
    noise = torch.randn(16, 4, x.size(2), 6)
    truth = x[:, HISTORY:].clone().requires_grad_()
    age = torch.arange(1, 17)
    result, stats = loss_block(model, s, truth, origin, age, noise)
    assert stats[-1] == 0
    stats[0].backward()
    assert torch.isfinite(truth.grad).all()
    assert (truth.grad[:, 1:, :-1].abs().sum((2, 3)) > 0).all()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
        for p in model.parameters()
    )
    changed = x.clone()
    changed[:, HISTORY + 1 :, :-1] += 0.2
    engine = Engine(model, len(x), x.size(2) - 1, block=4)
    new_stats, other = engine(changed, sp, noise)
    assert not torch.allclose(new_stats, stats)
    for u, v in zip(result, other):
        torch.testing.assert_close(u, v)
    again, _ = engine(x, sp, noise)
    torch.testing.assert_close(again, stats.detach())
    with pytest.raises(ValueError):
        model.initialize(x, sp)


def test_velocity_survives_and_affects_future():
    x, sp = sample()
    model = Atom()
    z = model.initialize(x[:, : HISTORY + 1], sp)
    eps = torch.zeros(len(x), x.size(2), 6)
    z1, _ = model.step(z, eps)
    z2, _ = model.step(z._replace(v=-z.v), eps)
    assert not torch.allclose(z1.q, z2.q)
    assert not torch.allclose(z1.v, z2.v)
    assert not torch.allclose(z1.h, z2.h)
    assert not torch.allclose(z1.length, z.length)


def test_input_validation(tmp_path):
    path = tmp_path / "input.npz"
    row = dict(
        n=3,
        parent=7,
        material="Ni",
        T=600,
        cooling_ps=20,
        hold_index=2,
        forecast_origin=18,
        last_forecast=FRAMES + 1,
    )
    m = dict(row, seed=7, md_step_ps=0.001)
    t = FRAMES + 2
    a = dict(
        positions_A=np.random.default_rng(42).random((t, 3, 3)),
        velocities_A_ps=np.ones((t, 3, 3)),
        box_A=np.full((t, 3), 12.0),
        atom_id=np.arange(1, 4),
        md_step=np.arange(t) * 100,
        metadata=json.dumps(m),
    )
    np.savez(path, **a)
    state, _ = read_hold(path, row)
    assert state.shape == (977, 4, 6)
    assert CLOCK["step_ps"] == STEP_PS == 0.1 and CLOCK["forecast_ps"] == 96.0
    a["md_step"][2:] += 1
    np.savez(path, **a)
    with pytest.raises(ValueError, match="consecutive"):
        read_hold(path, row)
    train = dict(row, split="train", initial="a")
    test = dict(row, split="test", parent=8, initial="b")
    f = tmp_path / "manifest.json"
    f.write_text(json.dumps(dict(**CLOCK, rows=[train, test])))
    assert records(tmp_path, "train") == [train]
    test["initial"] = "a"
    f.write_text(json.dumps(dict(**CLOCK, rows=[train, test])))
    with pytest.raises(ValueError, match="Duplicated"):
        records(tmp_path, "train")


def test_contact_moves_both_particles_through_periodic_boundary():
    q = torch.zeros(1, 128, 3, dtype=torch.double)
    q[0, 0, 0] = 0.94
    q[0, 1, 0] = 0.06
    edges = torch.arange(128)[None, :, None].clone()
    edges[0, 0, 0] = 1
    edges[0, 1, 0] = 0
    drift = torch.zeros_like(q, requires_grad=True)
    dq = contact_step(q, edges, drift, False)
    torch.testing.assert_close(dq.sum(1), torch.zeros_like(q[:, 0]))
    assert dq[0, 0, 0] < 0 and dq[0, 1, 0] > 0
    distance = image((q + dq)[0, 1] - (q + dq)[0, 0]).norm() / spacing(128)
    assert 0.78 < float(distance.detach()) < 0.81
    distance.backward()
    assert torch.isfinite(drift.grad).all()


def test_free_continuation_across_graph_blocks():
    x, sp = sample()
    model = Atom()
    predict = Simulator(model)
    prefix = x[:, : HISTORY + 1]
    q, v, cell = predict(prefix, sp, 33, 777)
    assert q.shape == v.shape == (2, 33, x.size(2) - 1, 3)
    assert cell.shape == (2, 33, 3)
    assert torch.isfinite(q).all() and (cell > 0).all()
    assert not torch.equal(q[:, 0], q[:, 16])
    assert not torch.equal(q, predict(prefix, sp, 33, 778)[0])
    for repeated, original in zip(predict(prefix, sp, 33, 777), (q, v, cell)):
        torch.testing.assert_close(repeated, original)


def test_clock_and_model_identity_in_weights(tmp_path):
    from atomwm.train import restore
    from atomwm import NAME

    model = Atom()
    path = tmp_path / "weights.pt"
    data = dict(
        name=NAME,
        version=model.version,
        transition=model.transition,
        width=model.width,
        model=model.state_dict(),
        **CLOCK,
    )
    torch.save(data, path)
    loaded, ck = restore(path)
    assert not loaded.training and ck["step_ps"] == 0.1
    for key, value in (("step_ps", 0.2), ("name", "Field"), ("transition", "old")):
        torch.save({**data, key: value}, path)
        with pytest.raises(ValueError, match="Incompatible"):
            restore(path)


def test_joint_path_score_only(monkeypatch):
    from atomwm import loss
    from atomwm.trajectory import TrajectoryAtom, observed, path_loss

    x, sp = sample()
    model = TrajectoryAtom()
    model.calibrate(x)
    torch.testing.assert_close(
        model.units, torch.stack([t.square().mean().sqrt() for t in observed(x)])
    )
    prefix = x[:, :17]
    age = torch.arange(1, 17)
    noise = torch.randn(16, 4, x.size(2), 6)
    s = start(model, prefix, sp)
    target = x[:, 16:].clone().requires_grad_()
    z, stats = path_loss(model, s, target, x[:, 16], age, noise)
    assert stats[-1] == 0
    torch.testing.assert_close(stats[0], stats[1] - 0.5 * stats[2])
    stats[0].backward()
    assert torch.isfinite(target.grad).all()
    for channel in (slice(3), slice(3, 6)):
        assert (target.grad[:, 1:, :-1, channel].abs().sum((2, 3)) > 0).all()
    assert (target.grad[:, 1:, -1, 0].abs() > 0).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    def forbidden(*args):
        raise AssertionError("Handcrafted structure term used")

    monkeypatch.setattr(loss, "radial", forbidden)
    eng = Engine(model, 2, x.size(2) - 1)
    stats2, repeated = eng(x, 1.0 - sp, noise)
    torch.testing.assert_close(stats, stats2)
    torch.testing.assert_close(z.q, repeated.q)
    torch.testing.assert_close(z.v, repeated.v)


def test_patch_distance_is_joint_euclidean():
    from atomwm.trajectory import patch_distance

    d = torch.tensor([[[1.0, 4.0], [4.0, 9.0], [16.0, 25.0]]])
    # Padding is self; include each center exactly once.
    idx = torch.tensor([[[1, 0], [0, 2], [1, 2]]])
    expected = torch.stack([d[0, ids].mean(0).sqrt() for ids in [[0, 1], [0, 1, 2], [1, 2]]]).mean(
        0
    )
    torch.testing.assert_close(patch_distance(d, idx), expected)


def test_motion_bound_respects_projected_separation():
    from atomwm.model import feasible_move

    x, _ = sample()
    q = x[:, 0, :-1, :3] / x[:, 0, -1:, :3]
    idx, bad = radius_graph(q)
    assert not bad

    def distances(pos):
        return image(pos[:, :, None] - pos[:, None]).norm(dim=-1) / spacing(pos.size(1))

    for _ in range(12):
        d = feasible_move(q, idx, torch.randn_like(q) * 0.6, 0.67)
        out = q + spacing(q.size(1)) * d
        assert (distances(out) + 2.0e-6 >= distances(q).clamp_max(0.67)).all()


@pytest.mark.parametrize(
    "version,material",
    [
        ("1.0", None),
        ("1.1", None),
        ("1.2", None),
        ("1.2", "Al"),
        ("1.2", "Ni"),
        ("1.3", "Al"),
        ("1.3", "Ni"),
        ("1.4", "Al"),
        ("1.4.1", "Ni"),
        ("1.4.2", "Al"),
        ("1.5", "Al"),
        ("1.6", "Ni"),
    ],
)
def test_training_versions_and_frozen_prediction(tmp_path, version, material, monkeypatch):
    import atomwm.train as driver
    from atomwm import HORIZON

    x, _ = sample()
    # A full-length fake cache tests timestamp semantics. Train on short windows only.
    n = x.size(2) - 1
    rows = [
        dict(
            parent=i,
            n=n,
            initial=str(i),
            material=("Al", "Ni")[i % 2],
            split="train" if i < 2 else "test",
        )
        for i in range(4)
    ]
    (tmp_path / "manifest.json").write_text(json.dumps({**CLOCK, "rows": rows}))
    train_ids = [r["parent"] for r in records(tmp_path, "train", material)]
    assert train_ids == {None: [0, 1], "Al": [0], "Ni": [1]}[material]
    assert [r["parent"] for r in records(tmp_path, "test", material)] == [i + 2 for i in train_ids]
    for i in train_ids:
        np.save(tmp_path / f"{i}.npy", x[i].repeat(30, 1, 1)[: 17 + HORIZON].numpy())
    # No test files exist. A training read of any test array would fail.
    monkeypatch.setattr(driver, "PLAN", ((1, 2, 2, 0.001, 1), (4, 2, 2, 0.001, 4)))
    monkeypatch.setattr(driver, "HORIZON", 4)
    out = tmp_path / "training"
    options = dict(device="cpu", version=version, material=material, fork_md=False)
    if version in ("1.5", "1.6"):
        driver.train(tmp_path, out, stop_at=1, **options)
        assert (out / "step_001.pt").exists() and not (out / "done.json").exists()
        assert not (out / "step_004.pt").exists()
        with pytest.raises(ValueError, match="Cannot change experiment"):
            driver.train(tmp_path, out, resume=True, weight_decay=0.1, **options)
        driver.train(tmp_path, out, resume=True, **options)
    else:
        driver.train(tmp_path, out, **options)
    a, ck = driver.restore(out / "latest.pt")
    assert a.version == version and ck["train_parents"] == train_ids
    assert a.floor == (None if version in ("1.4", "1.4.1", "1.4.2", "1.5", "1.6") else 0.67)
    assert ck.get("material") == material
    assert ck["forecast_ps"] == 0.4 and ck["step_ps"] == 0.1 and ck["history_ps"] == 1.6
    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert all(row["version"] == version and row["overflow"] == 0 for row in metrics)
    if version == "1.6":
        assert ck["motion_only"] and not ck["fork_md"] and ck["optimizer_steps"] == 4
        assert ck["flow_steps"] == 2 and ck["field_calls"] == 4 and ck["knot_ps"] == 0.025
        assert all(row["optimizer_steps"] == row["update"] for row in metrics)
    assert all(set(row["parents"]).issubset(train_ids) for row in metrics)
    if version != "1.0":
        assert all("clash" not in row and "structure" not in row for row in metrics)
        assert all(
            row["loss"] == pytest.approx(row["distance_to_md"] - 0.5 * row["draw_distance"])
            for row in metrics
        )
    else:
        assert "clash" in metrics[0]
    # Roll back to the end of stage one and repeat from the saved RNG and optimizer.
    (out / "latest.pt").write_bytes((out / "step_001.pt").read_bytes())
    driver.train(
        tmp_path, out, device="cpu", version=version, material=material, resume=True, fork_md=False
    )
    b, _ = driver.restore(out / "latest.pt")
    for u, v in zip(a.parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(u, v)


def test_memory_replay_matches_reference_with_long_gradients():
    from atomwm.multiscale import MemoryAtom, predict, scales, score

    x, sp = sample(8)
    m = MemoryAtom(width=16)
    m.calibrate(x)
    noise = torch.randn(8, 4, x.size(2), 6)
    engine = Engine(m, 2, x.size(2) - 1, block=2)
    stats, z = engine(x, sp, noise)
    assert 0 < stats[3] < 1 and stats[-2:].sum() == 0
    expected = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    initial = start(m, x[:, : HISTORY + 1], sp)
    s = initial
    chunks = []
    for eps in noise.split(2):
        state, path, bad = predict(m, s, eps)
        assert not bad
        s = state.detach()._replace(h=state.h)
        chunks.append(path)
    for a, b in zip(z, state, strict=True):
        torch.testing.assert_close(a, b)
    last = torch.autograd.grad(chunks[-1].square().mean(), initial.h, retain_graph=True)[0]
    assert torch.isfinite(last).all() and last.norm() > 0
    truth = x[:, HISTORY:].clone().requires_grad_()
    actual, _ = score(m, torch.cat(chunks, 1), truth, x[:, HISTORY])
    torch.testing.assert_close(actual, stats[:3])
    actual[0].backward()
    assert (truth.grad[:, 1:, :-1].abs().sum((2, 3)) > 0).all()
    for p, value in zip(m.parameters(), expected, strict=True):
        torch.testing.assert_close(p.grad, value, atol=2e-6, rtol=2e-4)
    changed = x.clone()
    changed[:, -1, :-1, 3:] *= 4
    other, new_z = engine(changed, 1 - sp, noise)
    assert not torch.allclose(other[:3], stats[:3])
    for a, b in zip(new_z[:-1], z[:-1], strict=True):
        torch.testing.assert_close(a, b)
    assert scales(960) == (1, 2, 4, 8, 16, 32, 64, 192, 960)


def test_distant_score_backpropagates_between_intervals():
    from atomwm.multiscale import MemoryAtom, features, score

    x, _ = sample(32)
    model = MemoryAtom()
    model.calibrate(x)
    target = x[:, HISTORY:]
    base = features(target)
    prediction = base.repeat(2, 1, 1, 1).requires_grad_()
    truth = target.clone()
    truth[:, -1, :-1, 3:] *= 2
    stats, _ = score(model, prediction, truth, x[:, HISTORY])
    grad = torch.autograd.grad(stats[0], prediction)[0]
    assert grad[:, 0].norm() > 0 and torch.isfinite(grad).all()


@pytest.mark.parametrize(
    "version", ["1.4", "1.4.1", "1.4.2", "1.5", "1.5.1", "1.6", "1.7", "1.8", "1.9", "2.0", "2.1"]
)
def test_space_time_equivariance_and_locality(version):
    from atomwm.equivariant import split
    from atomwm.train import MODELS

    x, sp = sample(0)
    model = MODELS[version]()
    model.units.copy_(torch.tensor([0.075, 1.0, 0.001]))
    order = torch.randperm(x.size(2) - 1)
    # A signed permutation is an exact isometry of a periodic cubic cell.
    rot = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    offset = torch.tensor([0.15, 0.41, 0.07])
    y = x.clone()
    L = x[:, :, -1:, :1]
    y[:, :, :-1, :3] = ((x[:, :, order, :3] / L) @ rot + offset).remainder(1) * L
    y[:, :, :-1, 3:] = x[:, :, order, 3:] @ rot
    eps = torch.randn(2, x.size(2), model.noise_width)
    other = eps.clone()
    other[:, :-1] = (eps[:, order].unflatten(-1, (-1, 3)) @ rot).flatten(-2)
    a, b = model.initialize(x, sp), model.initialize(y, sp)
    for i in range(3):
        sa, va = split(a.h)
        sb, vb = split(b.h)
        torch.testing.assert_close(sa[:, order], sb, atol=6e-5, rtol=2e-4)
        torch.testing.assert_close(va[:, order] @ rot, vb, atol=6e-5, rtol=2e-4)
        torch.testing.assert_close(a.v[:, order] @ rot, b.v, atol=6e-5, rtol=2e-4)
        assert image(a.q[:, order] @ rot + offset - b.q).abs().max() < 5e-6
        torch.testing.assert_close(a.length, b.length)
        a, bad = model.step(a, eps)
        b, fail = model.step(b, other)
        assert not bad and not fail
    before = model.initialize(x, sp)
    changed = x.clone()
    # Only a neighbor at an early frame moves. Current state and velocities stay fixed.
    changed[:, 1, 1, 0] += 0.4
    after = model.initialize(changed, sp)
    assert not torch.allclose(before.h[:, 0], after.h[:, 0])
    torch.testing.assert_close(before.v, after.v)
    torch.testing.assert_close(before.q, after.q)
    changed = x.clone()
    changed[:, [0, 2], 0, 3:] = x[:, [2, 0], 0, 3:]
    assert not torch.allclose(before.h[:, 0], model.initialize(changed, sp).h[:, 0])


def test_no_physical_clamp_or_contact_projection():
    from atomwm.equivariant import StableAtom

    x, sp = sample(0)
    m = StableAtom()
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.proposal[-1].bias.view(2, -1)[:, -2:].copy_(torch.eye(2))
        m.cell[-1].bias[0] = 0.2
    s = m.initialize(x, sp)
    eps = torch.zeros_like(x[:, 0])
    eps[:, 0, 0] = 2.0
    eps[:, 1, 0] = -2.0
    eps[:, 1, 3] = 11.0
    eps[:, 0, 3] = -11.0
    z, bad = m.step(s, eps)
    assert not bad
    torch.testing.assert_close(z.dl, torch.full_like(z.dl, 0.2))
    torch.testing.assert_close(z.v, eps[:, :-1, 3:])
    torch.testing.assert_close(z.dx * STEP_PS, eps[:, :-1, :3])


def test_flow_path_is_invertible_and_scales_agree():
    from atomwm.flow import FlowAtom, decode_path, encode_path, haar, inverse
    from atomwm.model import center

    x, sp = sample(4)
    m = FlowAtom()
    m.calibrate(x)
    s = m.initialize(x[:, :17], sp)
    path = x[:, 16:]
    q = path[:, :, :-1, :3] / path[:, :, -1:, :1]
    target, cell = encode_path(s, m.units, path)
    dq, v, dl = decode_path(s, m.units, target, cell)
    torch.testing.assert_close(dq.transpose(1, 2), center(image(q.diff(dim=1))))
    torch.testing.assert_close(v.transpose(1, 2), center(path[:, 1:, :-1, 3:]))
    torch.testing.assert_close(dl.sum(2), (path[:, -1, -1:, :1] / s.length).log())
    torch.testing.assert_close(inverse(haar(dq)), dq)
    eps = torch.randn(2, x.size(2), m.noise_width)
    y, box, h, bad = m.sample_path(s, eps)
    dq, v, dl = decode_path(s, m.units, y, box)
    z, over = m.step(s, eps)
    assert not bad and not over
    torch.testing.assert_close(z.h, h)
    torch.testing.assert_close(z.dx * STEP_PS * z.rms, dq.sum(2) * z.length)
    torch.testing.assert_close(z.v * z.rms, v[:, :, -1])
    torch.testing.assert_close(z.dl, dl.sum(2))
    torch.testing.assert_close(z.dl, box[..., :1] * m.units[2])
    torch.testing.assert_close(image(z.q - s.q), dq.sum(2))
    # Arbitrary detail coefficients cannot change the summed displacement or volume.
    y2, b2 = y.clone(), box.clone()
    y2[:, :, 2:] += torch.randn_like(y2[:, :, 2:])
    b2[:, :, 1:] += torch.randn_like(b2[:, :, 1:])
    dq2, _, dl2 = decode_path(s, m.units, y2, b2)
    torch.testing.assert_close(dq.sum(2), dq2.sum(2))
    torch.testing.assert_close(dl.sum(2), dl2.sum(2))


def test_flow_training_dense_teacher_and_free_inference():
    from atomwm.flow import FlowAtom
    from atomwm.multiscale import predict

    x, sp = sample(16)
    m = FlowAtom()
    m.calibrate(x)
    s = m.initialize(x[:, :17], sp)
    p = x[:, 16:21].clone().requires_grad_()
    loss, bands, bad = m.match(s, p, torch.randn(2, x.size(2), m.noise_width), torch.rand(2, 1, 1))
    assert not bad and len(bands) == 4
    loss.backward()
    assert (p.grad[:, 1:, :-1].abs().sum((2, 3)) > 0).all()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.parameters())
    eng = Engine(m, 2, x.size(2) - 1, block=4, graphs=False)
    noise = torch.randn(16, 4, x.size(2), m.noise_width)
    stats, z = eng(x, sp, noise)
    assert stats[-1] == 0 and torch.isfinite(stats).all()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.parameters())
    with torch.no_grad():
        ref, _, bad = predict(m, start(m, x[:, :17], sp), noise)
        assert not bad
        torch.testing.assert_close(z.h, ref.h)
        torch.testing.assert_close(z.q, ref.q)
    alt = x.clone()
    alt[:, 17:, :-1:2] += 0.07
    other_stats, other = eng(alt, sp, noise)
    torch.testing.assert_close(z.q, other.q)
    assert not torch.allclose(stats, other_stats)


@pytest.mark.parametrize("version", ["1.4.2", "1.6", "1.7", "1.8", "1.9", "2.0", "2.1"])
def test_selective_memory_direct_derivative(version):
    from atomwm.train import MODELS

    x, sp = sample(0)
    m = MODELS[version]()
    s = m.initialize(x, sp).detach()
    s.h.requires_grad_()
    z, _ = m.step(s)
    # Gradient of any component wrt a different channel or site is exactly zero.
    dv = torch.autograd.grad(z.h[0, 0, 18], s.h, retain_graph=True)[0]
    assert torch.count_nonzero(dv) == 1 and 0 < dv[0, 0, 18] < 1
    vec = torch.randn_like(s.h)
    grad = torch.autograd.grad(z.h, s.h, vec)[0]
    assert grad.norm() <= vec.norm()


def test_forks_clock_seed_and_periodic_faces():
    from atomwm.forks import run, draws_for, verify

    rows = [dict(material="Al", T=300, split="test")]
    with pytest.raises(ValueError, match="split"):
        verify(rows)
    assert draws_for(rows, 777, 7) == draws_for(rows, 777, 7)
    assert draws_for(rows, 777, 8)[-1] != draws_for(rows, 777, 7)[-1]

    class Fake:
        material = "Al"
        skip = 0

        def set_state(self, q, v, box, seed):
            self.elapsed_steps = 0
            self.st = dict(q=q % box[:, None], v=v - v.mean(1, keepdims=True), box=box)

        def step_block(self, n, **kwargs):
            self.elapsed_steps += n + self.skip

        def get_state(self):
            return self.st

    x, _ = sample(0)
    initial = x[:, -1]
    initial[:, 0, 0] = initial[:, -1, 0]
    fake = Fake()
    path = run(fake, initial, 300, 777)
    assert fake.elapsed_steps == 100
    assert path.shape == (2, 4, 5, 126, 6)
    fake.skip = 1
    with pytest.raises(ValueError, match="consecutive"):
        run(fake, initial, 300, 777)


def test_fork_volume_can_be_excluded():
    from atomwm.flow import FlowAtom

    x, sp = sample(4)
    m = FlowAtom()
    m.calibrate(x)
    s = m.initialize(x[:, :17], sp)
    path = x[:, 16:]
    eps = torch.randn(2, x.size(2), m.noise_width)
    t = torch.rand(2, 1, 1)
    loss, _, bad = m.match(s, path, eps, t, motion_only=True)
    assert not bad
    # Change the affine box history but keep every fractional displacement and velocity.
    y = path.clone()
    y[:, 1:, :, :3] *= 2.0
    other, _, _ = m.match(s, y, eps, t, motion_only=True)
    torch.testing.assert_close(loss, other)
    loss.backward()
    assert all(p.grad is None for p in m.volume.parameters())
    assert all(p.grad is not None for p in m.details.parameters())


def test_slow_training_and_identical_paths():
    from atomwm.slow import correlation, fit, diagnostics, observed

    # Different constant offsets cannot masquerade as within-melt slow variables.
    x = torch.randn(4, 161, 5, dtype=torch.double)
    x[:, :, 0] = x[:, :, 0].cumsum(1)
    x[:, :, -1] = torch.arange(4, dtype=torch.double)[:, None]
    basis, rates = fit(x)
    torch.testing.assert_close(correlation(x @ basis), rates)
    assert basis.shape == (5, 4) and (basis[-1] == 0).all()
    assert rates[0] > rates[1]
    raw, _ = sample(32)
    basis, _ = fit(observed(raw[:, HISTORY:]))
    f = raw[:1, HISTORY + 1 :]
    diag = diagnostics(basis, raw[0], f[:, :, :-1, :3], f[:, :, :-1, 3:], f[:, :, -1, :3])
    assert diag and max(v for k, v in diag.items() if k.endswith("rmse")) < 1e-5


def test_centered_flow_variance_is_within_start_only():
    from atomwm.flow import CenteredFlow, encode_path
    from atomwm.model import State

    x, sp = sample(4)
    m = CenteredFlow()
    m.calibrate(x)
    s = m.initialize(x[:, :17], sp)
    s = State(*(z.repeat_interleave(4, dim=0) for z in s))
    path = x[:, 16:].repeat_interleave(4, dim=0)
    path[:, 1:, :-1, :] += torch.randn_like(path[:, 1:, :-1, :]) * 0.001
    y, _ = encode_path(s, m.units, path)
    expected = y.unflatten(0, (2, 4)).var(1).mean((0, 1, 3))
    noise = torch.randn(8, x.size(2), m.noise_width)
    loss, bands, bad = m.match(s, path, noise, torch.rand(8, 1, 1), motion_only=True, replicas=4)
    assert m.fork_updates.item() == 1 and not bad and len(bands) == 4
    torch.testing.assert_close(m.fork_variance.flatten(), expected, atol=1e-9, rtol=2e-5)
    loss.backward()
    assert m.common.weight.grad.norm() > 0 and m.details.weight.grad.norm() > 0
    with torch.no_grad():
        m.step(s, noise)
    assert m.fork_updates.item() == 1


def test_coupled_strain_midpoint_and_inertial_box():
    from atomwm.coupled import KNOTS, CoupledAtom
    from atomwm.flow import inverse

    x, sp = sample(0)
    m = CoupledAtom()
    m.units.copy_(torch.tensor([0.075, 1.0, 0.001]))
    s = m.initialize(x, sp)
    changed = x.clone()
    # Affine strain in the first frame keeps fractional geometry and final dl fixed.
    changed[:, 0, :, :3] *= 1.01
    alt = m.initialize(changed, sp)
    torch.testing.assert_close(s.dl, alt.dl)
    assert not torch.allclose(s.h, alt.h)
    seen = []
    hook = m.proposed.register_forward_pre_hook(lambda module, args: seen.append(args[:3]))
    with torch.no_grad():
        for p in m.common.parameters():
            p.zero_()
        m.box_head[-1][-1].weight.zero_()
    cond, _, bad = m.condition(s)
    hook.remove()
    assert not bad and len(seen) == 1
    mid, vel, disp = seen[0]
    scalar, basis, idx, w, common, draft, box = cond
    assert scalar.shape[-1] == 64 and basis.shape[-2:] == (8, 3) and box.shape[1:] == (1, 168)
    dx1, dx2, v1, v2 = draft.unbind(-2)
    sx, sv, sl = m.units.unbind()
    torch.testing.assert_close(image(mid - s.q), (dx1 + dx2) * s.rms * (sx / sv) / s.length)
    torch.testing.assert_close(vel, v2 * KNOTS)
    torch.testing.assert_close(disp, dx2 * (sx / sv) / (STEP_PS / KNOTS))
    assert torch.equal(idx, radius_graph(mid)[0])
    torch.testing.assert_close(w.sum(-2), torch.ones_like(w.sum(-2)))
    raw = inverse(common.reshape(*s.q.shape[:2], 4, 6))
    torch.testing.assert_close(raw[:, :, 0], torch.cat((dx1, v1), -1))
    for k in (1, 2, 3):
        torch.testing.assert_close(raw[:, :, k], torch.cat((dx2, v2), -1))
    noise = torch.randn(len(x), x.size(2), m.noise_width)
    z, bad = m.step(s, noise)
    assert not bad
    torch.testing.assert_close(z.dl, 0.5 * s.dl + 0.35 * sl * noise[:, -1:, :1])
    torch.testing.assert_close(z.dx * s.rms * STEP_PS, image(z.q - s.q) * z.length)
    other = noise.clone()
    other[:, -1, 1:] += 10
    again, _ = m.step(s, other)
    for a, b in zip(z, again, strict=True):
        torch.testing.assert_close(a, b)
    with torch.no_grad():
        m.box_ar.fill_(-3.0)
        z, _ = m.step(s, torch.zeros_like(noise))
        torch.testing.assert_close(z.dl, 0.85 * m.box_ar.tanh() * s.dl)


def test_coupled_rk2_gaussian_width(monkeypatch):
    from atomwm.coupled import CoupledAtom

    m = CoupledAtom()
    noise = torch.randn(32, 513, 24)
    calls = []

    def gaussian(cond, y, t):
        calls.append(t)
        return ((2 * t - 1) / ((1 - t) ** 2 + t**2)) * y

    monkeypatch.setattr(m, "field_residual", gaussian)
    y = m.integrate_residual(None, noise)
    assert calls == [0, 0.25, 0.5, 0.75]
    torch.testing.assert_close(y, 0.98 * m.source(noise))
    assert 0.96 <= y.std() <= 1.01


def test_coupled_replica_regression_and_variance(monkeypatch):
    from atomwm.coupled import CoupledAtom
    from atomwm.flow import encode_path
    from atomwm.model import State, center

    x, sp = sample(4)
    m = CoupledAtom()
    torch.testing.assert_close(m.fork_variance, torch.full((8, 1), 1e-4))
    m.calibrate(x)
    s = m.initialize(x[:, :17], sp)
    s = State(*(z.repeat_interleave(4, dim=0) for z in s))
    path = x[:, 16:].repeat_interleave(4, dim=0)
    path[:, 1:, :-1] += 0.002 * torch.randn_like(path[:, 1:, :-1])
    noise = torch.randn(len(path), x.size(2), 24)
    t = torch.rand(len(path), 1, 1)
    for options in ({"replicas": 1}, {"replicas": 4, "motion_only": False}):
        with pytest.raises(ValueError):
            m.match(s, path, noise, t, **options)
    cond, _, _ = m.condition(s)
    common, draft = cond[4:6]
    y = encode_path(s, m.units, path)[0].unflatten(0, (2, 4))
    variance = y.var(1).mean((0, 1, 3))[:, None]
    avg = y.mean(1).repeat_interleave(4, dim=0)
    residual = (y.flatten(0, 1) - avg) * (4 / 3) ** 0.5
    q = path[:, :, :-1, :3] / path[:, :, -1:, :1]
    dx = center(image(q.diff(dim=1))) * (s.length / s.rms * m.units[1] / m.units[0])[:, None]
    v = center(path[:, 1:, :-1, 3:]) / (s.rms[:, None] * 4)
    pair = torch.cat((dx[:, :2], v[:, :2]), 1).transpose(1, 2)
    raw_mean = pair.unflatten(0, (2, 4)).mean(1).repeat_interleave(4, dim=0)
    seen = []

    def zero_field(cond, y, t):
        seen.append(y)
        return torch.zeros_like(y)

    monkeypatch.setattr(m, "field_residual", zero_field)
    loss, bands, bad = m.match(s, path, noise, t, replicas=4)
    assert not bad and not bands.requires_grad and bands.shape == (4,)
    torch.testing.assert_close(m.fork_variance, variance)
    y0 = m.source(noise)
    target = residual / variance.sqrt()
    torch.testing.assert_close(seen[0], torch.lerp(y0, target, t.unsqueeze(-1)))
    expected = (common - avg).square().mean() + 0.25 * (draft - raw_mean).square().mean()
    torch.testing.assert_close(loss, expected + (target - y0).square().mean())
    identical = x[:, 16:].repeat_interleave(4, dim=0)
    m.match(s, identical, noise, t, replicas=4)
    torch.testing.assert_close(m.fork_variance, variance / 2)
    assert m.fork_updates == 2


def test_coupled_collectives_and_spatial_gradient_isolation():
    from atomwm.coupled import _step_positions, collective_descriptors
    from atomwm.model import center
    from atomwm.slow import observed

    x, _ = sample(4)
    frames = x[0, HISTORY + 1 :]
    cell = frames[:, -1:, :1]
    v = center(frames[:, :-1, 3:])
    q = frames[:, :-1, :3] / cell
    dq = image(q[1:] - q[:-1]).requires_grad_()
    positions = _step_positions(q[:1, None], dq[None])[0]
    torch.testing.assert_close(image(positions - q[1:]), torch.zeros_like(positions))
    obs, over = collective_descriptors(positions, v[1:], cell[1:], False)
    assert not over and obs.shape == (3, 47)
    frozen = observed(frames[1:]).float()
    torch.testing.assert_close(obs[:, :16], frozen[:, :16])
    torch.testing.assert_close(obs[:, 44], frozen[:, 16])
    grad = torch.autograd.grad(obs[-1, 32:44].sum(), dq)[0]
    assert grad[:-1].count_nonzero() == 0 and grad[-1].norm() > 0
    rot = torch.tensor([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    order = torch.randperm(q.size(1))
    other, _ = collective_descriptors(
        (q[1:, order] @ rot + 0.47).remainder(1), v[1:, order] @ rot, cell[1:], False
    )
    torch.testing.assert_close(other, obs, atol=1e-5, rtol=2e-5)


def test_coupled_joint_score_all_frames_and_late_symmetry():
    from atomwm.coupled import CoupledAtom, coupled_score
    from atomwm.multiscale import SCALES, features

    x, _ = sample(16)
    m = CoupledAtom()
    m.calibrate(x)
    assert m.mob_units.shape == (len(SCALES), 3) and m.slow_basis.shape == (47, 8)
    assert m.slow_delta_rms.shape == (len(SCALES), 8)
    truth = x[:1, HISTORY:].clone().requires_grad_()
    path = features(x[:, HISTORY:]).clone()
    path[0] *= 0.93
    path.requires_grad_()
    stats, over = coupled_score(m, path, truth, truth[:, 0])
    assert not over and stats[0] == stats[1] - 0.5 * stats[2]
    stats[0].backward()
    for grad in (truth.grad[:, 1:], path.grad):
        assert torch.isfinite(grad).all()
        for channel in (slice(3), slice(3, 6)):
            assert (grad[:, :, :-1, channel].abs().sum((2, 3)) > 0).all()
        assert (grad[:, :, -1].abs().sum(-1) > 0).all()
    assert (truth.grad[:, 1:, -1, 0].abs() > 0).all()
    rotated = path.detach().clone()
    rotated[:, 8:, :, 3:6] = -rotated[:, 8:, :, [5, 3, 4]]
    other, _ = coupled_score(m, rotated, truth.detach(), truth[:, 0].detach())
    torch.testing.assert_close(stats, other, atol=2e-5, rtol=1e-5)
    rotated[:, 0, :, 3:6] *= -1
    early, _ = coupled_score(m, rotated, truth.detach(), truth[:, 0].detach())
    assert not torch.allclose(stats, early)


def test_coupled_full_horizon_includes_unsampled_frames():
    from atomwm import HORIZON
    from atomwm.coupled import CoupledAtom, coupled_score
    from atomwm.multiscale import features

    x, _ = sample(32)
    model = CoupledAtom()
    model.calibrate(x)
    # Repeat a short path to test the 15-frame descriptor stride and all mobility windows.
    raw = x[:, HISTORY:].repeat(1, 30, 1, 1)[:, : HORIZON + 1]
    truth = raw[:1].clone().requires_grad_()
    path = features(raw)
    path[0, ..., 3:6] *= 0.87
    path.requires_grad_()
    stats, bad = coupled_score(model, path, truth, truth[:, 0])
    assert not bad and stats[0] == stats[1] - 0.5 * stats[2]
    stats[0].backward()
    assert torch.isfinite(path.grad).all() and torch.isfinite(truth.grad).all()
    for channel in (slice(3), slice(3, 6)):
        assert (truth.grad[:, 1:, :-1, channel].abs().sum((2, 3)) > 0).all()
    assert (truth.grad[:, 1:, -1, 0].abs() > 0).all()


def test_coupled_empty_radial_bins_do_not_amplify_slow_increments():
    from atomwm.coupled import CoupledAtom, collective_descriptors, coupled_score
    from atomwm.model import center
    from atomwm.multiscale import predict

    bank, sp = sample(32)
    frames = bank[:, HISTORY:].flatten(0, 1)
    length = frames[:, -1:, :1]
    obs, over = collective_descriptors(
        frames[:, :-1, :3] / length, center(frames[:, :-1, 3:]), length, fast=False
    )
    assert not over and (obs[:, :6] == 0).all()
    empty_std = obs[:, 16:22]
    assert (empty_std == empty_std[0, 0]).all()
    assert empty_std[0, 0].item() == pytest.approx(1e-4, rel=1e-6)

    m = CoupledAtom()
    m.calibrate(bank)
    assert (m.obs_rms[:6] == 0.01).all() and (m.obs_rms[16:22] == 0.01).all()
    assert not m.slow_basis[:6].any() and not m.slow_basis[16:22].any()
    assert 0 < m.slow_basis.abs().max() < 25.0
    assert (m.slow_rms >= 0.05).all()
    assert (m.slow_delta_rms >= 0.05 * m.slow_rms - 1e-7).all()

    # Score the first 1.6 ps of free motion before any MD forks calibrate the noise.
    with torch.no_grad():
        s = start(m, bank[:1, : HISTORY + 1], sp[:1])
        noise = torch.randn(16, 2, bank.size(2), m.noise_width)
        _, path, bad = predict(m, s, noise)
    truth = bank[:1, HISTORY : HISTORY + 17].clone().requires_grad_()
    path.requires_grad_()
    stats, over = coupled_score(m, path, truth, truth[:, 0])
    assert not bad and not over and stats.isfinite().all() and 0 < stats[0] < 10.0
    stats[0].backward()
    for grad in (path.grad, truth.grad[:, 1:]):
        assert grad.isfinite().all() and (grad.abs().sum((2, 3)) > 0).all()


def test_coupled_small_bank_and_autocast():
    from atomwm.coupled import CoupledAtom

    x, sp = sample(1)
    x[:, :, -1, :3] = 12
    m = CoupledAtom()
    m.calibrate(x)
    assert all(t.isfinite().all() for t in m.buffers())
    torch.testing.assert_close(m.slow_basis, torch.eye(47, 8))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        s = m.initialize(x[:, :17], sp)
        z, bad = m.step(s)
    assert not bad and all(t.dtype == torch.float32 and t.isfinite().all() for t in z)
    (z.v.square().mean() + z.dl.mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.residual_parameters())


@pytest.mark.parametrize(
    "version,alpha",
    [("1.6", 0.35), ("1.7", 0.35), ("1.8", 0.65), ("1.9", 0.45), ("2.0", 0.45), ("2.1", 0.45)],
)
def test_coupled_hybrid_forks_and_static_gradient_buffers(version, alpha):
    from atomwm.forks import _safe_rollout
    from atomwm.model import physical
    from atomwm.train import MODELS, hybrid_gradients

    class FakeEAM:
        material = "Al"

        def __init__(self, reject_hybrid):
            self.reject_hybrid = reject_hybrid
            self.attempts = []

        def set_state(self, q, v, box, seed):
            assert q.shape == (16, 125, 3)
            self.origin = q.copy()
            self.attempts.append((seed, self.origin))
            self.elapsed_steps = 0
            self.rng = np.random.default_rng(seed)
            self.st = {"q": q.copy(), "v": v - v.mean(1, keepdims=True), "box": box.copy()}

        def step_block(self, n, **kwargs):
            assert kwargs["temp_start"] == 350 and kwargs["dt"] == 0.001 and n == 25
            self.elapsed_steps += n
            if self.reject_hybrid and len(self.attempts) == 1 and self.elapsed_steps == 50:
                raise RuntimeError("electron density outside embedding table")
            for key in ("q", "v", "box"):
                shape = (16, 1) if key == "box" else self.st[key].shape
                self.st[key] += self.rng.normal(scale=0.001, size=shape)

        def get_state(self):
            return self.st

    x, _ = sample(4)
    rows = [
        {"parent": i, "material": "Al", "split": "train", "T": t} for i, t in enumerate((700, 350))
    ]
    model = MODELS[version]()
    if version in ("1.8", "1.9", "2.0", "2.1"):
        # Keep the ballistic rollout clear of the teacher's rejection threshold.
        x[:, :, :-1, 3:] *= 0.1
    model.calibrate(x)
    model.lock_noise = True
    engine = Engine(model, 1, 125, block=2, graphs=False)
    opt = torch.optim.AdamW(engine.params, lr=1e-4)
    addresses = [(id(p.grad), p.grad.data_ptr()) for p in engine.params]
    noise = torch.randn(4, 2, 126, 24) * 0.1
    box = {model.box_ar, *model.box_head.parameters()}
    flow = set(model.residual_parameters())
    for update, scenario in enumerate(("safe", "clash", "md_error"), 1):
        retry = scenario == "md_error"
        teacher = FakeEAM(reject_hybrid=retry)
        expected = 2 if scenario == "safe" else 0
        stats, end = engine(x[1:], torch.zeros(1), noise)
        assert not stats[-1] and len(engine.last_rollout_states) == 1
        pair = engine.last_rollout_states[0]
        assert all(not t.requires_grad for t in pair)
        torch.testing.assert_close(pair.h, end.h)
        assert _safe_rollout(pair, False)
        assert not _safe_rollout(pair._replace(length=pair.l0 * 1.36), False)
        assert not _safe_rollout(pair._replace(v=pair.v * float("nan")), False)
        speed = pair.v.clone()
        speed[0, 0] = torch.tensor([12.0, 0.0, 0.0])
        assert _safe_rollout(pair._replace(v=speed), False)
        speed[0, 0, 1] = 1.0
        assert not _safe_rollout(pair._replace(v=speed), False)
        if scenario == "clash":
            clash = pair.q.clone()
            direction = image(clash[1, 0] - clash[1, 1])
            unit = direction / direction.norm() * spacing(clash.size(1))
            clash[1, 0] = (clash[1, 1] + 0.56 * unit).remainder(1)
            assert _safe_rollout(pair._replace(q=clash), False)
            clash[1, 0] = (clash[1, 1] + 0.53 * unit).remainder(1)
            assert not _safe_rollout(pair._replace(q=clash), False)
            engine.last_rollout_states = [pair._replace(q=clash)]
        torch.nn.utils.clip_grad_norm_(engine.params, 1.0, foreach=True)
        archive = {p: p.grad.clone() for p in engine.params}
        assert all(archive[p].count_nonzero() == 0 for p in flow)
        assert archive[model.box_ar].abs() > 0
        # Independently capture the raw MD gradients before clipping and blending.
        raw = {}

        def save(p, g, raw=raw):
            raw[p] = g.detach().clone()

        handles = [p.register_hook(lambda g, p=p: save(p, g)) for p in engine.params]
        info = hybrid_gradients(engine, teacher, rows, x, {0: 0, 1: 1}, 777, update, False, [1])
        for handle in handles:
            handle.remove()
        assert info["onpolicy_used"] == expected and teacher.elapsed_steps == 100
        assert info["onpolicy_fallback"] is retry
        assert info["temperature"] == 350
        assert len(teacher.attempts) == (2 if retry else 1)
        assert all(seed == info["restart_seed"] for seed, _ in teacher.attempts)
        if scenario != "clash":
            np.testing.assert_allclose(teacher.attempts[0][1][8::4], physical(pair)[0].numpy())
        assert info["parents"] == [1] * (4 - expected)
        assert len(info["offsets"]) == 4 - expected
        frames = [HISTORY + offset for offset in info["offsets"]]
        np.testing.assert_allclose(
            teacher.origin[::4][: len(frames)], x[1, frames, :-1, :3].numpy()
        )
        if expected:
            assert info["onpolicy_parent"] == 1 and info["rollout_checkpoint"] == 0
        else:
            assert "onpolicy_parent" not in info and "rollout_checkpoint" not in info
        assert all(torch.isfinite(p.grad).all() for p in engine.params)
        assert not box.intersection(raw)
        assert all(raw[p].norm() > 0 for p in flow)
        factor = min(1.0, 1.0 / (info["flow_grad"] + 1e-6))
        for p in engine.params:
            if p in box:
                expected_grad = archive[p]
            else:
                expected_grad = raw[p] * factor
                if p not in flow:
                    expected_grad = expected_grad + alpha * archive[p]
            torch.testing.assert_close(p.grad, expected_grad)
        opt.step()
        assert all(opt.state[p]["step"] == update for p in engine.params)
        assert addresses == [(id(p.grad), p.grad.data_ptr()) for p in engine.params]
        assert model.fork_updates == update


@pytest.mark.parametrize("version", ["1.7", "1.8", "1.9", "2.0"])
def test_universal_smoke_and_restore(tmp_path, version):
    from atomwm import HORIZON
    from atomwm.balanced import BalancedAtom
    from atomwm.tensor import TensorAtom
    from atomwm.topological import TopologicalAtom
    from atomwm.train import SMOKE, restore, train
    from atomwm.universal import UniversalAtom

    # A small cell keeps the complete 17-update, 960-step CPU curriculum practical.
    n = 32
    x = torch.zeros(FRAMES, n + 1, 6)
    box = 12 + 0.001 * torch.randn(FRAMES, 1, 1)
    x[:, -1:, :3] = box
    q = torch.rand(1, n, 3) + 0.001 * torch.randn(FRAMES, n, 3).cumsum(0)
    x[:, :-1, :3] = q.remainder(1) * box
    x[:, :-1, 3:] = torch.randn(FRAMES, n, 3)
    np.save(tmp_path / "0.npy", x.numpy())
    row = {"parent": 0, "initial": "a", "n": n, "material": "Al", "split": "train"}
    (tmp_path / "manifest.json").write_text(json.dumps(dict(**CLOCK, rows=[row])))
    out = tmp_path / "universal"
    train(tmp_path, out, device="cpu", version=version, smoke=True, fork_md=False)
    m, ck = restore(out / "latest.pt")
    cls, transition = {
        "1.7": (UniversalAtom, "atom.universal.1"),
        "1.8": (TopologicalAtom, "atom.topological.1"),
        "1.9": (BalancedAtom, "atom.balanced.1"),
        "2.0": (TensorAtom, "atom.tensor.1"),
    }[version]
    assert type(m) is cls and not m.training and ck["transition"] == transition
    assert ck["forecast_steps"] == HORIZON and ck["forecast_ps"] == 96
    assert ck["step_ps"] == STEP_PS and ck["history_ps"] == 1.6 and ck["grad_steps"] == 1
    assert ck["optimizer_steps"] == ck["update"] == sum(stage[1] for stage in SMOKE)
    assert ck["flow_steps"] == 2 and ck["knots"] == 4 and ck["knot_ps"] == 0.025
    assert ck["motion_only"] and not ck["fork_md"] and not m.lock_noise
    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == ck["update"] and (out / "done.json").exists()
    assert all(r["update"] == r["optimizer_steps"] and r["overflow"] == 0 for r in metrics)
    for name, value in m.state_dict().items():
        torch.testing.assert_close(value, ck["model"][name], rtol=0, atol=0)
    torch.save({**ck, "flow_steps": 4}, out / "invalid.pt")
    with pytest.raises(ValueError, match="Incompatible"):
        restore(out / "invalid.pt")


@torch.no_grad()
def test_universal_inertial_knots_and_projection_rng():
    from atomwm.coupled import CoupledAtom
    from atomwm.flow import KNOTS, inverse, zero_mean
    from atomwm.universal import D_ATOM, SW_SLICES, UniversalAtom

    rng = torch.get_rng_state()
    previous = CoupledAtom()
    expected = torch.get_rng_state()
    torch.set_rng_state(rng)
    model = UniversalAtom()
    assert torch.equal(torch.get_rng_state(), expected)
    assert sum(p.numel() for p in previous.parameters()) == sum(
        p.numel() for p in model.parameters()
    )
    torch.testing.assert_close(model.sw_proj[:, :D_ATOM], torch.eye(D_ATOM))
    torch.testing.assert_close(model.sw_proj.norm(dim=0), torch.ones(SW_SLICES))
    torch.testing.assert_close(model.sw_proj, UniversalAtom().sw_proj)
    bias = model.draft[-1][-1].bias.view(4, 18)
    assert (bias[:2, -1] == 1 / KNOTS).all() and bias[2:].count_nonzero() == 0
    for p in model.parameters():
        p.zero_()
    x, sp = sample(0)
    s = model.initialize(x, sp)
    s.v.zero_()
    s.v[:, 0, 0] = 5
    s.v[:, 1, 0] = -5
    s.v[:, 2, 1] = 128
    s.v[:, 3, 1] = -128
    cond, _, bad = model.condition(s)
    knots = inverse(cond[4].unflatten(-2, (KNOTS, 2)).flatten(-2))
    velocity = zero_mean(s.v)
    assert not bad
    assert torch.equal(cond[5][:, :, 2:] * KNOTS, velocity[:, :, None].expand(-1, -1, 2, -1))
    assert torch.equal(knots[..., 3:] * KNOTS, velocity[:, :, None].expand(-1, -1, KNOTS, -1))
    z, bad = model.step(s, torch.zeros(len(x), x.size(2), model.noise_width))
    assert not bad and torch.equal(z.v, velocity)


def test_polar_and_magnitude_losses():
    from atomwm.universal import _mag_w2, _polar_loss

    u = torch.randn(2, 13, 4, 3, dtype=torch.double)
    zero = torch.zeros_like(u, requires_grad=True)
    for loss in (_polar_loss, _mag_w2):
        assert (loss(u, zero) > 0).all() and (loss(u, u) >= 0).all()
        torch.testing.assert_close(loss(u, u), torch.zeros_like(u[..., 0]), atol=1e-14, rtol=0)
        grad = torch.autograd.grad((loss(zero, u) + loss(zero, zero)).sum(), zero)[0]
        assert grad.isfinite().all()
    # Magnitude transport identifies equal speed distributions, even with opposite directions.
    shuffled = -u.flip(1)
    assert _mag_w2(shuffled, u).count_nonzero() == 0 and (_polar_loss(shuffled, u) > 0).all()
    assert (_mag_w2(u.flip(2), u) > 0).all()
    assert _polar_loss(zero, zero).count_nonzero() == 0


def test_polar_regression_preserves_speed_under_angular_noise():
    from atomwm.universal import _polar_loss

    theta = torch.empty(4096).uniform_(-1.1, 1.1)
    theta = torch.cat((theta, -theta))
    u = 2 * torch.stack((theta.cos(), theta.sin(), torch.zeros_like(theta)), -1)
    polar = torch.tensor([0.5, 0.0, 0.0], requires_grad=True)
    euclidean = polar.detach().clone().requires_grad_()
    opt = torch.optim.Adam([polar, euclidean], lr=0.07)
    for _ in range(200):
        opt.zero_grad()
        (_polar_loss(polar, u).mean() + (euclidean - u).square().mean()).backward()
        opt.step()
    assert polar.norm().item() == pytest.approx(2, abs=1e-3)
    assert euclidean.norm().item() == pytest.approx(2 * theta.cos().mean().item(), abs=1e-3)
    assert euclidean.norm().item() < 1.65


def test_universal_isotropic_multipoles_and_small_quantiles():
    from atomwm.universal import _multipoles, _quantile_bands

    # The vertices of a regular icosahedron integrate polynomials up to degree five.
    golden = (1 + 5**0.5) / 2
    vertices = torch.tensor([[0, a, b * golden] for a in (-1, 1) for b in (-1, 1)])
    unit = torch.cat([vertices.roll(i, 1) for i in range(3)]) / (1 + golden**2) ** 0.5
    weights = torch.tensor([0.0, 0.75, 1.0])[:, None].expand(-1, 12) / 12
    moments = list(_multipoles(unit[None].expand(3, -1, -1), weights))
    assert [p.size(-1) for p in moments] == [3, 6, 10, 15]
    assert all(p.abs().max() < 1e-5 for p in moments)
    one = torch.randn(2, 1, 3)
    torch.testing.assert_close(_quantile_bands(one), one[:, 0].repeat(1, 10))
    ordered = torch.arange(200.0)[:, None]
    bands = _quantile_bands(ordered)
    torch.testing.assert_close(
        bands, torch.tensor([0, 2, 9.5, 32.5, 74.5, 124.5, 166.5, 189.5, 197, 199])
    )


@pytest.mark.parametrize("reflection", [False, True])
def test_universal_atoms_and_score_symmetries(reflection):
    from atomwm.multiscale import features
    from atomwm.universal import UniversalAtom, universal_atoms, universal_score

    # A compact configuration lets us rotate all physical bonds freely inside a cubic torus.
    n = 32
    truth = torch.zeros(1, 5, n + 1, 6)
    truth[:, :, -1, :3] = 12
    q = 0.18 * torch.rand(5, n, 3)
    v = torch.randn_like(q)
    truth[0, :, :-1, :3] = q * 12
    truth[0, :, :-1, 3:] = v
    cell = truth[0, :, -1:, :1]
    rot, _ = torch.linalg.qr(torch.randn(3, 3))
    if reflection:
        rot[:, 0].neg_()
    assert (rot.det().item() < 0) == reflection
    perm = torch.randperm(n)
    shift = torch.tensor([0.94, 0.05, 0.97])
    moved = (q[:, perm] @ rot + shift).remainder(1)
    rotated = v[:, perm] @ rot
    a, density, bad = universal_atoms(q, v, cell)
    b, other, over = universal_atoms(moved, rotated, cell)
    assert not bad and not over and a.shape == (5, n, 20) and density.shape == (5, 1)
    torch.testing.assert_close(b, a[:, perm], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(density, other)
    torch.testing.assert_close(a[..., -2], v.norm(dim=-1))
    alt = truth.clone()
    alt[0, :, :-1, :3] = moved * 12
    alt[0, :, :-1, 3:] = rotated
    path = features(truth).repeat(2, 1, 1, 1)
    path[..., :6] += 0.03 * torch.randn_like(path[..., :6])
    transformed = path[:, :, perm].clone()
    transformed[..., :6] = (transformed[..., :6].unflatten(-1, (2, 3)) @ rot).flatten(-2)
    model = UniversalAtom()
    stats, bad = universal_score(model, path, truth, truth[:, 0])
    again, over = universal_score(model, transformed, alt, alt[:, 0])
    assert not bad and not over
    torch.testing.assert_close(stats, again, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("version,width", [("1.7", 201), ("1.8", 241), ("1.9", 241)])
def test_universal_calibration_matches_full_bank(version, width):
    from atomwm.coupled import _moments
    from atomwm.model import center
    from atomwm.topological import topological_atoms
    from atomwm.train import MODELS
    from atomwm.universal import _quantile_bands, universal_atoms

    x, _ = sample(10)
    x = torch.cat((x, x[:1].clone()))
    x[-1, :, :-1, 3:] *= 2
    m = MODELS[version]()
    describe = universal_atoms if version == "1.7" else topological_atoms
    m.calibrate(x)
    frames = x[:, HISTORY:]
    cell = frames[:, :, -1:, :1]
    v = center(frames[:, :, :-1, 3:])
    q = frames[:, :, :-1, :3] / cell
    atoms, log_rho, bad = describe(q.flatten(0, 1), v.flatten(0, 1), cell.flatten(0, 1))
    assert not bad and m.slow_basis.shape == (width, 8)
    mean = atoms.mean((0, 1))
    rms = (atoms - mean).square().mean((0, 1)).sqrt().clamp_min(1e-2)
    torch.testing.assert_close(m.atom_mean, mean)
    torch.testing.assert_close(m.atom_rms, rms)
    coords = ((atoms - mean) / rms).sort(dim=-2).values
    cloud = torch.cat((_quantile_bands(coords), log_rho), -1)
    torch.testing.assert_close(
        m.cloud_rms, cloud.square().mean(0).sqrt().clamp_min(1e-2), atol=4e-5, rtol=2e-5
    )
    torch.testing.assert_close(m.speed_rms, _moments(v).square().mean((0, 1)).sqrt())
    assert (m.slow_rms >= 0.05).all() and (m.slow_delta_rms >= 0.05 * m.slow_rms).all()


def test_universal_spatial_jacobian_and_rare_collision():
    from atomwm.coupled import _step_positions
    from atomwm.multiscale import features
    from atomwm.universal import UniversalAtom, _quantile_bands, universal_atoms, universal_score

    x, _ = sample(16)
    model = UniversalAtom()
    model.calibrate(x)
    truth = x[:1, HISTORY:]
    path = features(truth).repeat(2, 1, 1, 1)
    cell = truth[0, 1:, -1:, :1]
    q0 = truth[:, :1, :-1, :3] / truth[:, :1, -1:, :1]
    dq = (path[:1, ..., :3] / cell).requires_grad_()
    q = _step_positions(q0, dq)[0]
    atoms, _, over = universal_atoms(q, path[0, ..., 3:6], cell)
    grad = torch.autograd.grad(atoms[-1].sum(), dq)[0]
    assert not over and grad[:, :-1].count_nonzero() == 0 and grad[:, -1].norm() > 0
    assert grad.isfinite().all()
    # Only the last frame changes, beyond the microscopic part of the score.
    before, _ = universal_score(model, path, truth, truth[:, 0])
    bond = image(q[-1, 1] - q[-1, 0]).detach()
    delta = (bond.norm() - 0.25 * spacing(q.size(1))) * bond / (2 * bond.norm())
    path[:, -1, 0, :3] += delta * cell[-1, 0]
    path[:, -1, 1, :3] -= delta * cell[-1, 0]
    after, bad = universal_score(model, path, truth, truth[:, 0])
    assert not bad and after[0] > before[0] + 0.1
    clash = q[-1:].detach().clone()
    clash[0, 0] += delta
    clash[0, 1] -= delta
    changed, _, _ = universal_atoms(clash, path[0, -1:, :, 3:6], cell[-1:])
    low = _quantile_bands(changed.sort(dim=1).values)[0, 0]
    assert low.item() == pytest.approx(0.25, abs=1e-5)
    assert atoms[-1, :, 0].min() - low > 0.4


def test_universal_full_horizon_gradients():
    from atomwm import HORIZON
    from atomwm.multiscale import features
    from atomwm.universal import UniversalAtom, universal_score

    bank, _ = sample(32)
    m = UniversalAtom()
    m.calibrate(bank)
    raw = bank[:, HISTORY:].repeat(1, 30, 1, 1)[:, : HORIZON + 1]
    truth = raw[:1].clone().requires_grad_()
    path = features(raw)
    path[0, ..., :6] *= 0.93
    path.requires_grad_()
    stats, bad = universal_score(m, path, truth, truth[:, 0])
    assert not bad and stats[0] == stats[1] - 0.5 * stats[2]
    stats[0].backward()
    for grad in (path.grad, truth.grad[:, 1:, :-1]):
        assert grad.isfinite().all()
        for channel in (slice(3), slice(3, 6)):
            assert (grad[..., channel].abs().sum((2, 3)) > 0).all()
    assert (truth.grad[:, 1:, -1, 0].abs() > 0).all()
    assert (path.grad[..., 6].abs().sum(-1) > 0).all()


def test_universal_constant_box_and_bfloat16():
    from atomwm.multiscale import features
    from atomwm.universal import UniversalAtom, universal_score

    x, sp = sample(1)
    x[:, :, -1, :3] = 12
    m = UniversalAtom()
    m.calibrate(x[:, :1])
    assert all(t.isfinite().all() for t in m.buffers())
    torch.testing.assert_close(m.slow_basis, torch.eye(201, 8))
    m.calibrate(x)
    assert all(t.isfinite().all() for t in m.buffers())
    assert m.units[2] == 1e-6 and (m.mob_units[:, -1] == 1e-6).all()
    truth = x[:1, HISTORY:]
    path = features(x[:, HISTORY:]).requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        s = m.initialize(x[:, : HISTORY + 1], sp)
        z, bad = m.step(s)
        stats, over = universal_score(m, path, truth, truth[:, 0])
    assert not bad and not over and stats.dtype == torch.float32 and stats.isfinite().all()
    assert all(t.dtype == torch.float32 and t.isfinite().all() for t in z)
    (stats[0] + z.v.square().mean() + z.dl.mean()).backward()
    assert path.grad.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.residual_parameters())


def test_universal_hybrid_tries_next_checkpoint(monkeypatch):
    from atomwm import forks
    from atomwm.universal import UniversalAtom

    class Teacher:
        material = "Al"

    x, sp = sample(4)
    m = UniversalAtom()
    m.calibrate(x)
    pair = m.initialize(x[:, : HISTORY + 1], sp).detach()
    q = pair.q.clone()
    q[1, 0] = q[1, 1]
    unsafe = pair._replace(q=q)
    seen = []
    safe_rollout = forks._safe_rollout

    def checked(s, fast):
        safe = safe_rollout(s, fast)
        seen.append(safe)
        return safe

    def branches(md, origin, temp, restart):
        torch.testing.assert_close(origin[-2:, :-1, :3], physical(pair)[0])
        paths = origin[:, None, None].repeat(1, forks.DRAWS, 5, 1, 1)
        paths[:, :, 1:, :-1] += 0.001 * torch.randn_like(paths[:, :, 1:, :-1])
        return paths

    monkeypatch.setattr(forks, "_safe_rollout", checked)
    monkeypatch.setattr(forks, "run", branches)
    rows = [{"material": "Al", "parent": 8, "split": "train", "T": 350}]
    loss, info = forks.hybrid_fork_loss(
        m, Teacher(), rows, x, {0: 0}, 777, 4, False, onpolicy_pool=([0], [pair, unsafe])
    )
    assert seen == [False, True] and info["rollout_checkpoint"] == 0
    assert info["onpolicy_used"] == 2 and not info["onpolicy_fallback"]
    assert m.fork_updates == 1 and (m.fork_variance > 0).all()
    loss.backward()
    for module in (m.common, m.draft, m.flow):
        assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters())
        assert any(p.grad.norm() > 0 for p in module.parameters())
    assert all(p.grad is None for p in m.box_head.parameters())


@pytest.mark.parametrize("version", ["1.7", "1.8", "1.9"])
def test_universal_match_scales_and_replica_variance(monkeypatch, version):
    from atomwm.flow import KNOTS, encode_path, inverse
    from atomwm.model import State
    from atomwm.train import MODELS
    from atomwm.universal import _mag_w2, _polar_loss

    x, sp = sample(4)
    m = MODELS[version]()
    m.calibrate(x)
    s = m.initialize(x[:, : HISTORY + 1], sp)
    s = State(*(z.repeat_interleave(2, 0) for z in s))
    path = x[:, HISTORY:].repeat_interleave(2, 0)
    path[:, 1:, :-1] += torch.randn_like(path[:, 1:, :-1]) * 0.01
    noise = torch.randn(len(path), x.size(2), m.noise_width)
    t = torch.rand(len(path), 1, 1)
    with pytest.raises(ValueError):
        m.match(s, path, noise, t, replicas=1)
    with pytest.raises(ValueError):
        m.match(s, path, noise, t, replicas=2, motion_only=False)
    monkeypatch.setattr(m, "field_residual", lambda cond, y, t: torch.zeros_like(y))
    loss, bands, bad = m.match(s, path, noise, t, replicas=2)
    assert not bad and not bands.requires_grad
    encoded, _ = encode_path(s, m.units, path)
    grouped = encoded.unflatten(0, (-1, 2))
    variance = grouped.var(1).mean((0, 1, 3))[:, None].clamp_min(1e-8)
    torch.testing.assert_close(variance, m.fork_variance)
    avg = grouped.mean(1).repeat_interleave(2, 0)
    target = (encoded - avg) * 2**0.5 / variance.sqrt()
    flow = (target - m.source(noise)).square().mean((0, 1, 3)).view(KNOTS, 2).mean(1)
    cond, _, _ = m.condition(s)
    common, draft = cond[4:6]
    pred, truth = [inverse(z.reshape(*s.q.shape[:2], KNOTS, 6)) for z in (common, avg)]
    v, u = pred[..., 3:] * KNOTS, truth[..., 3:] * KNOTS
    dx = (common - avg)[:, :, ::2].square().mean((0, 1, 3))
    pred_dx, target_dx = draft[:, :, :2], truth[:, :, :2, :3]
    draft_dx = (pred_dx - target_dx).square().mean()
    if version in ("1.8", "1.9"):
        dx[0] = _polar_loss(common[:, :, 0], avg[:, :, 0]).mean()
        draft_dx = (
            _polar_loss(pred_dx, target_dx).mean()
            + _mag_w2(pred_dx.sum(2), target_dx.sum(2)).mean()
        ) / 2
    expected = flow + dx / 2
    expected += _polar_loss(v, u).mean((0, 1)) / 8 + _mag_w2(v, u).mean((0, 1)) / 16
    expected += _mag_w2(common[:, :, 0], avg[:, :, 0]).mean() / 8
    expected += draft_dx / 8
    expected += _polar_loss(draft[:, :, 2:] * KNOTS, u[:, :, :2]).mean() / 32
    torch.testing.assert_close(bands, expected)
    torch.testing.assert_close(loss, expected.mean())


@pytest.mark.parametrize("version", ["1.8", "1.9"])
@torch.no_grad()
def test_topological_parameters_buffers_and_free_flight(version):
    from atomwm.coupled import CoupledAtom
    from atomwm.flow import KNOTS, inverse, zero_mean
    from atomwm.train import MODELS
    from atomwm.universal import UniversalAtom

    seed = torch.get_rng_state()
    previous = UniversalAtom()
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(seed)
    m = MODELS[version]()
    assert torch.equal(torch.get_rng_state(), expected_rng)
    for model in (CoupledAtom(), previous, m):
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 386311
    assert m.draft[-1][-1].bias.count_nonzero() == 0
    assert m.sw_proj.shape == (24, 56) and m.cloud_rms.shape == (241,)
    torch.testing.assert_close(m.sw_proj[:, :24], torch.eye(24))
    extra = torch.randn(24, 32, generator=torch.Generator().manual_seed(1801))
    torch.testing.assert_close(m.sw_proj[:, 24:], torch.nn.functional.normalize(extra, dim=0))
    torch.testing.assert_close(m.state_dict()["slow_basis"], torch.eye(241, 8))

    for module in (m.draft, m.common, m.flow):
        for p in module.parameters():
            p.zero_()
    m.units.copy_(torch.tensor([0.073, 1.41, 0.001]))
    x, sp = sample(0)
    s = m.initialize(x, sp)
    assert len(s) == 9
    s.v[:, :2, 0] = torch.tensor([18.0, -18.0])
    s.v.add_(0.4)
    velocity = zero_mean(s.v)
    dq = velocity * s.rms * STEP_PS / s.length
    common = m.condition(s)[0][4]
    knots = inverse(common.reshape(*s.q.shape[:2], KNOTS, 6))
    decoded = knots[..., :3] * (s.rms * (m.units[0] / m.units[1]) / s.length)[:, :, None]
    torch.testing.assert_close(decoded * KNOTS, dq.unsqueeze(2).expand_as(decoded))
    torch.testing.assert_close(knots[..., 3:] * KNOTS, velocity.unsqueeze(2).expand_as(decoded))
    end, over = m.step(s, torch.zeros(len(x), x.size(2), m.noise_width))
    assert not over
    torch.testing.assert_close(image(end.q - s.q), dq, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(end.v, velocity, atol=2e-7, rtol=1e-6)


@pytest.mark.parametrize("reflection", [False, True])
def test_topological_link_symmetries_and_checkpoint_gradients(reflection):
    from atomwm.topological import topological_atoms
    from atomwm.universal import universal_atoms

    q = (0.18 * torch.rand(33, 32, 3)).requires_grad_()
    v = torch.randn_like(q, requires_grad=True)
    cell = torch.full((len(q), 1, 1), 12.0, requires_grad=True)
    atoms, rho, bad = topological_atoms(q, v, cell)
    assert not bad and atoms.shape == (33, 32, 24)
    with torch.no_grad():
        base, density, _ = universal_atoms(q, v, cell)
        assert torch.equal(base, atoms[..., :20]) and torch.equal(density, rho)
        rot, _ = torch.linalg.qr(torch.randn(3, 3))
        if reflection:
            rot[:, 0].neg_()
        perm = torch.randperm(q.size(1))
        moved = (q[:, perm] @ rot + torch.tensor([0.95, 0.02, 0.91])).remainder(1)
        other, _, over = topological_atoms(moved, v[:, perm] @ rot, 2.3 * cell)
        assert not over
        torch.testing.assert_close(other[..., -4:], atoms[:, perm, -4:], atol=4e-5, rtol=3e-5)
        scaled, _, _ = topological_atoms(q, v, 2.3 * cell)
        assert torch.equal(scaled[..., -4:], atoms[..., -4:])
    grad = torch.autograd.grad(atoms[..., -4:].sum(), q)[0]
    assert grad.isfinite().all() and (grad.abs().sum((1, 2)) > 0).all()


def test_topological_regular_and_open_links():
    from atomwm.topological import topological_atoms

    octahedron = torch.cat((torch.eye(3), -torch.eye(3)))
    angle = torch.arange(5) * 2 * torch.pi / 5
    ring = torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)), -1)
    hemisphere = torch.cat((ring, torch.eye(3)[2:]))
    # One triangular face of the octahedron is an equilateral link.
    triangle = octahedron[:3]
    q = torch.full((3, 32, 3), 0.5)
    q[:, 0] = 0
    for frame, shell in zip(q, (octahedron, hemisphere, triangle), strict=True):
        frame[1 : 1 + len(shell)] = (shell * spacing(32)).remainder(1)
    atoms, _, over = topological_atoms(q.requires_grad_(), torch.zeros_like(q), torch.ones(3, 1, 1))
    assert not over
    closed, opened, face = atoms[:, 0, -4:]
    assert closed[2] > 0 and abs(closed[3] - 2) < 0.2
    assert opened[3] < closed[3]
    assert face[2] == 0 and face[1] > 0
    grad = torch.autograd.grad(atoms[:, 0, -4:].sum(), q)[0]
    assert grad.isfinite().all() and grad.norm() > 0


def test_topological_transport_early_gradients_and_caging():
    from atomwm.multiscale import features
    from atomwm.topological import TopologicalAtom, _cage2, _van_hove2, topological_score

    x, _ = sample(8)
    truth = x[:1, HISTORY:]
    origin = truth[:, 0]
    m = TopologicalAtom()
    matched = features(truth).repeat(2, 1, 1, 1)
    caged = matched.clone()
    caged[:, 1::2, :, :3] = -caged[:, ::2, :, :3]
    best, bad = topological_score(m, matched, truth, origin)
    worse, over = topological_score(m, caged, truth, origin)
    assert not bad and not over and worse[0] > best[0]

    # Only the last increment differs. A one-step discrepancy cannot directly
    # contribute a derivative at step zero through either transport statistic.
    path = matched.clone()
    path[:, -1, :, :3] *= 3
    path.requires_grad_()
    motion = torch.cat((path[..., :3], matched[:1, ..., :3]))
    disp = torch.nn.functional.pad(motion.cumsum(1), (0, 0, 0, 0, 1, 0))
    vh = _van_hove2(disp)
    cage, bad = _cage2(disp, path, truth, origin, False)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        stats, over = topological_score(m, path, truth, origin)
    assert not bad and not over and stats.dtype == torch.float32
    assert stats[0] == stats[1] - 0.5 * stats[2]
    for loss in (vh.sum(), cage.sum(), stats[0]):
        grad = torch.autograd.grad(loss, path, retain_graph=True)[0]
        assert grad.isfinite().all() and (grad[:, 0, :, :3].abs().sum((1, 2)) > 0).all()


@pytest.mark.parametrize("version", ["1.8", "1.9", "2.0"])
@torch.no_grad()
def test_topological_simulator_matches_direct_steps(version):
    from atomwm.train import MODELS

    history, sp = sample(0)
    m = MODELS[version]().eval()
    m.units.copy_(torch.tensor([0.075, 1.0, 0.001]))
    result = Simulator(m)(history, sp, HISTORY + 1, 42)
    rng = torch.Generator().manual_seed(42)
    state = m.initialize(history, sp)
    direct = []
    for count in (HISTORY, 1):
        noise = torch.randn(count, len(sp), history.size(2), m.noise_width, generator=rng)
        for eps in noise:
            state, bad = m.step(state, eps)
            assert not bad
            direct.append(physical(state))
    for values, expected in zip(result, zip(*direct, strict=True), strict=True):
        torch.testing.assert_close(values, torch.stack(expected, 1), atol=0, rtol=0)


@pytest.mark.parametrize("window", [4, 8, 15, 16])
def test_balanced_position_rounding_and_window_jacobian(window):
    from atomwm.balanced import _windowed_positions
    from atomwm.coupled import _step_positions

    q0 = torch.rand(2, 1, 32, 3)
    dq = (0.08 * torch.randn(2, 33, 32, 3)).requires_grad_()
    q = _windowed_positions(q0, dq, window)
    assert torch.equal(q, _step_positions(q0, dq))
    for step in (0, window - 1, window, 32):
        grad = torch.autograd.grad(q[:, step].sum(), dq, retain_graph=True)[0]
        expected = torch.zeros_like(dq)
        expected[:, max(0, step + 1 - window) : step + 1] = 1
        assert torch.equal(grad, expected)


@pytest.mark.parametrize("steps,stride", [(128, 2), (512, 8), (960, 15)])
def test_balanced_cloud_gradients_between_selected_frames(steps, stride, monkeypatch):
    from unittest.mock import Mock

    from atomwm import universal
    from atomwm.balanced import BalancedAtom, _balanced_cloud_and_core2, _windowed_selected_frames
    from atomwm.coupled import _selected_frames

    model = BalancedAtom()
    truth = torch.zeros(1, steps + 1, 33, 6)
    truth[:, :, -1, :3] = 12
    truth[:, :, :-1, :3] = 12 * torch.rand(1, 1, 32, 3)
    origin = truth[:, 0]
    path = (0.01 * torch.randn(2, steps, 32, 7)).requires_grad_()
    with torch.no_grad():
        selected = _windowed_selected_frames(path, truth, origin)
        assert selected[-1] == stride
        torch.testing.assert_close(selected, _selected_frames(path, truth, origin), rtol=0, atol=0)
        graph = Mock(wraps=radius_graph)
        monkeypatch.setattr(universal, "radius_graph", graph)
        reference, bad = universal._cloud_distance2(model, path, truth, origin)
        calls = graph.call_count
        graph.reset_mock()
    describe = Mock(wraps=model._atoms)
    monkeypatch.setattr(model, "_atoms", describe)
    cloud, core, over = _balanced_cloud_and_core2(model, path, truth, origin)
    assert not bad and not over and describe.call_count == 1
    assert graph.call_count == calls > 0
    assert torch.equal(cloud, reference)
    grad = torch.autograd.grad((cloud + core).sum(), path)[0][..., :3]
    last = (steps - 1) // stride * stride
    assert grad.isfinite().all() and (grad[:, : last + 1].abs().sum((2, 3)) > 0).all()
    assert grad[:, last + 1 :].count_nonzero() == 0


def test_balanced_speed_parent_scales_overheating_and_every_step():
    from atomwm.balanced import _speed2

    # Identical relative errors at 1250 K and 50 K, in the same batch.
    hot = torch.randn(1, 128, 32, 3)
    v = torch.cat((hot, 0.2 * hot))
    path = torch.zeros(4, 128, 32, 7)
    path[..., 3:6] = v.repeat(2, 1, 1, 1)
    assert _speed2(path, v).count_nonzero() == 0
    path[..., 3:6] *= 1.2
    speed = _speed2(path.requires_grad_(), v)
    torch.testing.assert_close(speed[0], speed[1], rtol=5e-5, atol=1e-6)
    d1, d2, spread = (speed[1] + 1e-10).sqrt().unbind()
    assert 0.5 * (d1 + d2 - spread) > 1.0
    grad = torch.autograd.grad(speed.sum(), path)[0][..., 3:6]
    assert grad.isfinite().all() and (grad.abs().sum((2, 3)) > 0).all()

    # Redistributing speeds at fixed kinetic energy isolates the Maxwell term.
    changed = v.clone()
    changed[:, :, ::2] = 0
    changed *= (v.square().sum((2, 3), True) / changed.square().sum((2, 3), True)).sqrt()
    path = path.detach()
    path[..., 3:6] = changed.repeat(2, 1, 1, 1)
    assert (_speed2(path, v)[:, :2] > 1.0).all()


def test_balanced_contact_penalty_reaches_preceding_increments():
    from atomwm.balanced import BalancedAtom, _balanced_cloud_and_core2

    model = BalancedAtom()
    bank, _ = sample(0)
    truth = bank[:1, -1:].expand(-1, 9, -1, -1)
    origin = truth[:, 0]
    path = torch.zeros(2, 8, 125, 7)
    _, clean, bad = _balanced_cloud_and_core2(model, path, truth, origin)
    assert not bad and clean.max() < 1e-8
    # Move a single pair symmetrically to 0.25 nearest-neighbor spacings in the last frame.
    length = origin[0, -1, 0]
    bond = image((origin[0, 1, :3] - origin[0, 0, :3]) / length)
    delta = 0.5 * length * (1 - 0.25 * spacing(125) / bond.norm()) * bond
    path[:, -1, 0, :3] += delta
    path[:, -1, 1, :3] -= delta
    _, core, over = _balanced_cloud_and_core2(model, path.requires_grad_(), truth, origin)
    assert not over and (core[:, :2] > clean[:, :2] + 1.0).all() and core[0, 2] == 0
    grad = torch.autograd.grad(core.sum(), path)[0][..., :3]
    assert grad.isfinite().all() and grad[:, :-4].count_nonzero() == 0
    assert ((grad[:, -4:, 0] - grad[:, -4:, 1]) @ delta > 0).all()


def test_balanced_van_hove_dimensionless_log():
    from atomwm.balanced import _balanced_van_hove2

    # A single atom and lag make the two transformed distances analytic.
    disp = torch.zeros(3, 2, 1, 3)
    disp[:, 1, 0, 0] = torch.tensor([0.06, 0.12, 0.03])
    radii = (disp[:, 1, 0, 0].square() + 1e-6).sqrt()
    u = radii / (radii[-1].square() + 0.05**2).sqrt()
    i, j = [0, 1, 0], [2, 2, 1]
    log_diff = ((u[i] + 0.15) / (u[j] + 0.15)).log() / 0.35
    expected = 0.5 * ((u[i] - u[j]).square() + log_diff.square())
    torch.testing.assert_close(_balanced_van_hove2(disp)[0], expected)


@pytest.mark.parametrize("version", ["1.9", "2.0"])
def test_balanced_replay_uses_joint_score(version):
    from atomwm.balanced import balanced_score
    from atomwm.multiscale import predict
    from atomwm.train import MODELS

    x, sp = sample(16)
    m = MODELS[version]()
    m.calibrate(x)
    noise = torch.randn(16, 4, x.size(2), m.noise_width)
    stats, _ = Engine(m, 2, 125, block=4, graphs=False)(x, sp, noise)
    with torch.no_grad():
        _, path, bad = predict(m, start(m, x[:, : HISTORY + 1], sp), noise)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        score, over = balanced_score(m, path.requires_grad_(), x[:, HISTORY:], x[:, HISTORY])
    assert not bad and not over and score.dtype == torch.float32
    torch.testing.assert_close(stats[:3], score)
    assert score[0] == score[1] - 0.5 * score[2]
    grad = torch.autograd.grad(score[0], path)[0]
    assert grad.isfinite().all() and (grad.abs().sum(2) > 0).all()


def test_fast_trajectory_labels_exact_across_crystallization(monkeypatch):
    from tools.liquid import gpu_labels

    # The five-frame survival window straddles the original 64-frame boundary.
    axis = torch.arange(3.0)
    cells = torch.cartesian_prod(axis, axis, axis)
    motif = torch.tensor([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]]) * 0.5
    lattice = (cells[:, None] + motif).flatten(0, 1)
    box = torch.full((72, 3), 3.0)
    jitter = torch.linspace(0.35, 0.0, len(box))[:, None, None]
    xyz = lattice + jitter * torch.randn(len(box), len(lattice), 3)
    xyz[59:62] = torch.rand_like(xyz[59:62]) * 3
    xyz[62:] = lattice + 0.003 * torch.randn_like(xyz[62:])
    args = (xyz, box, "Al", 8)
    old, local, phase = gpu_labels.label_trajectory(
        *args, atom_budget=32768, return_local=True, return_phase=True
    )
    assert local.shape == (len(box), 512, 3)
    assert old[0, 0] < old[-1, 0] and old[65, 6] < old[66, 6] == len(lattice)

    def forbidden(*args):
        pytest.fail("Skipped local maps must never call _local")

    monkeypatch.setattr(gpu_labels, "_local", forbidden)
    options = dict(batch_frames=256, atom_budget=524288, return_local=False)
    fast, skipped = gpu_labels.label_trajectory(*args, **options)
    assert skipped is None and torch.equal(old, fast)
    fast, skipped, phases = gpu_labels.label_trajectory(*args, return_phase=True, **options)
    assert skipped is None and torch.equal(old, fast) and torch.equal(phase, phases)
    from atomwm.large_ttt import _labels

    past, parts = None, []
    for q, cell in zip(xyz.split(64), box.split(64), strict=True):
        labels, past = _labels(q[None], cell[None], "Al", past)
        parts.append(labels[0])
    assert torch.equal(torch.cat(parts), old[:, [4, 6]])


def _orthogonal(reflection):
    r, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if (r.det() < 0).item() != reflection:
        r[:, 0].neg_()
    return r


@pytest.mark.parametrize("reflection", [False, True])
def test_tensor_geometry_and_analytical_gradient(reflection):
    from atomwm.tensor import _edge_tensor_coupling, _monomial_tensors

    u = torch.randn(2, 7, 5, 3, dtype=torch.float64)
    u[0, 0, 0] = torch.tensor([0, 1, 0])
    u = torch.nn.functional.normalize(u, dim=-1)
    w = torch.rand_like(u[..., 0])
    w[1, 0] = 0
    wn = w / (w.sum(-1, keepdim=True) + 1e-6)
    idx = torch.randint(7, wn.shape)
    rot = _orthogonal(reflection)
    edges, nodes, norms, powers = _monomial_tensors(u, wn)
    assert [x.size(-1) for x in edges] == [6, 10, 15]
    inv, steer, coarse = _edge_tensor_coupling(u, idx, wn, edges, nodes, powers)
    assert inv.shape == (*wn.shape, 6) and steer.shape == (*wn.shape, 9)
    edges2, nodes2, norms2, powers2 = _monomial_tensors(u @ rot, wn)
    inv2, steer2, coarse2 = _edge_tensor_coupling(u @ rot, idx, wn, edges2, nodes2, powers2)
    steer = steer.unflatten(-1, (3, 3))
    for a, b in (
        (norms, norms2),
        (inv, inv2),
        (coarse, coarse2),
        (steer @ rot, steer2.unflatten(-1, (3, 3))),
    ):
        torch.testing.assert_close(a, b, atol=2e-14, rtol=2e-14)
    assert (steer * u.unsqueeze(-2)).sum(-1).abs().max() < 2e-14

    def align(bonds):
        unit = torch.nn.functional.normalize(bonds, dim=-1)
        basis = _monomial_tensors(unit, wn)[0]
        return torch.stack(
            [(gather(y, idx) * m).sum(-1) for y, m in zip(nodes, basis, strict=True)], -1
        )

    eps = 1e-5
    axes = torch.eye(3, dtype=u.dtype) * eps
    fd = torch.stack([(align(u + e) - align(u - e)) / (2 * eps) for e in axes], -1)
    torch.testing.assert_close(steer, fd, rtol=1e-8, atol=5e-10)


def test_tensor_centrosymmetric_shell():
    from atomwm.tensor import _monomial_tensors

    axis = torch.arange(-1, 2, dtype=torch.float64)
    grid = torch.cartesian_prod(axis, axis, axis)
    shell = grid[grid.square().sum(-1) == 2] / np.sqrt(2)
    random = torch.nn.functional.normalize(torch.randn_like(shell[:6]), dim=-1)
    bonds = torch.stack((shell, shell @ _orthogonal(False), torch.cat((random, -random))))[None]
    torch.testing.assert_close(bonds.sum(-2), torch.zeros_like(bonds[:, :, 0]), atol=1e-15, rtol=0)
    basis, nodes, norms, _ = _monomial_tensors(bonds, torch.full_like(bonds[..., 0], 1 / 12))
    assert nodes[0][0, 0].norm() < 1e-14 and nodes[1][0, 0].norm() < 1e-14
    assert nodes[2][0, 0].norm() > 0.05
    torch.testing.assert_close(norms[0, 0], norms[0, 1])
    assert not torch.isclose(norms[0, 0, 2], norms[0, 2, 2])
    # The norm is rotation invariant. Orientation lives in the contraction.
    aligned = basis[2][0].mean(1) @ nodes[2][0, 0]
    assert aligned[0] > aligned[1]


@pytest.mark.parametrize("reflection", [False, True])
@pytest.mark.parametrize("version,count", [("2.0", 392917), pytest.param("2.1", 386187, id="order21")])
def test_tensor_interaction_and_step(reflection, version, count):
    from atomwm.equivariant import pack, split
    from atomwm.train import MODELS

    rot = _orthogonal(reflection).float()
    # Arbitrary O(3) actions preserve a local patch clear of all periodic faces.
    x, sp = sample(0)
    x = x[:1, :, :33].clone()
    x[:, :, -1] = torch.tensor([12, 12, 12, 0, 0, 0])
    x[:, :, :-1, :3] = 6 + torch.rand(1, 1, 32, 3) * 2 + torch.randn(1, 17, 32, 3) * 0.01
    y = x.clone()
    y[:, :, :-1, :3] = (x[:, :, :-1, :3] - 6) @ rot + 6
    y[:, :, :-1, 3:] = x[:, :, :-1, 3:] @ rot
    model = MODELS[version]()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == count
    if version == "2.1":
        x.requires_grad_()
        # Exercise the tangential channels even before the first optimizer update.
        with torch.no_grad():
            for layer in (model.current, model.proposed):
                assert layer.combine_steer.weight.count_nonzero() == 0
                layer.combine_steer.weight.normal_(std=0.02)
    model.units.copy_(torch.tensor([0.075, 1.0, 0.001]))
    a, b = (model.initialize(data, sp[:1]) for data in (x, y))
    assert len(a) == 9 and a.h.shape == (1, 32, 64)

    def rotate(h):
        s, v = split(h)
        return pack(s, v @ rot)

    ctx = model.context(a)
    out, bad = model.proposed(a.q, a.v, a.dx, a.h, ctx, False)
    other, err = model.proposed(b.q, b.v, b.dx, b.h, ctx, False)
    assert not bad and not err
    torch.testing.assert_close(rotate(out), other, atol=5e-5, rtol=2e-4)
    eps = torch.randn(1, 33, model.noise_width)
    eps2 = eps.clone()
    eps2[:, :-1] = (eps[:, :-1].unflatten(-1, (-1, 3)) @ rot).flatten(-2)
    z, bad = model.step(a, eps)
    z2, err = model.step(b, eps2)
    assert not bad and not err
    torch.testing.assert_close(rotate(z.h), z2.h, atol=6e-5, rtol=2e-4)
    torch.testing.assert_close((z.q - 0.5) @ rot, z2.q - 0.5, atol=2e-6, rtol=2e-4)
    torch.testing.assert_close(z.length, z2.length)
    for v, transformed in ((z.dx, z2.dx), (z.v, z2.v)):
        torch.testing.assert_close(v @ rot, transformed, atol=5e-5, rtol=2e-4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        z, bad = model.step(a, eps)
    assert not bad
    (z.dx.square().mean() + z.v.square().mean() + z.dl.square().mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    if version == "2.1":
        assert all(t.dtype == torch.float32 and t.isfinite().all() for t in z)
        assert x.grad.isfinite().all() and x.grad.norm() > 0


@pytest.mark.parametrize("reflection", [False, True])
def test_universal_order_features_and_pair_entropy(reflection):
    from atomwm.equivariant import geometry
    from atomwm.order import _pair_entropy, _universal_order_features

    grid = torch.linspace(0.55, 1.28, 24)
    q = torch.rand(2, 64, 3, requires_grad=True)
    idx, bad = radius_graph(q)
    dr, r, w = geometry(q, idx)
    assert not bad and (w == 0).any()
    rot = _orthogonal(reflection).float()
    rotated = dr @ rot
    r_rot = (rotated.square().sum(-1, keepdim=True) + 1e-12).sqrt()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        s2, avg = _pair_entropy(r, w, idx, grid)
        edge, steer, node, order = _universal_order_features(dr, r, w, idx, grid)
    assert edge.shape == (*idx.shape, 14) and steer.shape == (*idx.shape, 9)
    assert node.shape == (2, 64, 18) and order.shape == (2, 64, 10)
    assert all(t.dtype == torch.float32 and t.isfinite().all() for t in (s2, avg, edge, steer, node, order))
    torch.testing.assert_close(node[..., -2:], torch.cat((s2, avg), -1))
    torch.testing.assert_close(order[..., :2], -node[..., -2:])
    torch.testing.assert_close(edge[..., 10:], edge[..., 6:10].square())
    assert edge[..., 6:][w.squeeze(-1) == 0].count_nonzero() == 0
    with torch.no_grad():
        other = _pair_entropy(r_rot, w, idx, grid)
        torch.testing.assert_close((s2, avg), other, atol=1e-5, rtol=2e-5)
        e, tangent, n, o = _universal_order_features(rotated, r_rot, w, idx, grid)
        torch.testing.assert_close((edge, node, order), (e, n, o), atol=1e-5, rtol=2e-5)
        expected = (steer.unflatten(-1, (3, 3)) @ rot).flatten(-2)
        torch.testing.assert_close(expected, tangent, atol=1e-5, rtol=2e-5)
    for loss in (s2.sum(), avg.sum(), order.sum() + edge.sum() + steer.square().sum()):
        grad = torch.autograd.grad(loss, q, retain_graph=True)[0]
        assert grad.isfinite().all() and grad.norm() > 0


@pytest.mark.parametrize("diamond", [False, True], ids=["fcc", "diamond"])
def test_order21_periodic_crystals_and_entropy(diamond):
    from atomwm.equivariant import geometry
    from atomwm.order import _pair_entropy, _universal_order_features

    axis = torch.arange(2.0)
    cells = torch.cartesian_prod(axis, axis, axis)
    motif = torch.tensor([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]]) * 0.5
    if diamond:
        motif = torch.cat((motif, motif + 0.25))
    crystal = (cells[:, None] + motif).flatten(0, 1) / 2
    q = torch.stack((crystal, torch.rand_like(crystal))).requires_grad_()
    idx, over = radius_graph(q)
    assert not over
    dr, r, w = geometry(q, idx)
    grid = torch.linspace(0.55, 1.28, 24)
    s2, avg = _pair_entropy(r, w, idx, grid)
    edge, _, node, order = _universal_order_features(dr, r, w, idx, grid)
    assert s2[0].mean() < s2[1].mean() and avg[0].mean() < avg[1].mean()
    if diamond:
        # The four nearest bonds connect opposite tetrahedra on the two sublattices.
        nearest = w[0, ..., 0].topk(4).indices
        assert (edge[0, ..., 7].gather(-1, nearest) < 0).all()
        assert order[0, :, 7].mean() > order[1, :, 7].mean()
    else:
        assert order[0, :, 9].mean() > order[1, :, 9].mean()
        assert order[0, :, 5].mean() > order[1, :, 5].mean()
    torch.testing.assert_close(order[..., 5], node[..., 7])
    torch.testing.assert_close(order[..., 6:], node[..., 12:16])
    (s2 + avg + order).sum().backward()
    assert q.grad.isfinite().all() and q.grad[1].norm() > 0


@torch.no_grad()
def test_order21_shared_substeps_and_ballistic_knots():
    from atomwm.flow import KNOTS, inverse, zero_mean
    from atomwm.order import UniversalOrderAtom

    x, sp = sample(0)
    model = UniversalOrderAtom()
    model.units.copy_(torch.tensor([0.073, 1.41, 0.001]))
    state = model.initialize(x, sp)
    seen = []
    for layer in (model.current, model.proposed):
        layer.register_forward_pre_hook(lambda module, args: seen.append((module, *args[:3])))
    for head in (model.sub_draft, model.sub_half):
        head[-1][-1].weight.zero_()
    cond, _, bad = model.condition(state)
    assert not bad and [item[0] for item in seen] == [model.current, model.proposed] * 2
    scalar, basis, idx, w, common, half1, box = cond
    assert scalar.shape[-1] == 64 and basis.shape[-2:] == (8, 3) and box.shape[1:] == (1, 168)
    torch.testing.assert_close(w.sum(-2), torch.ones_like(w.sum(-2)))
    vel = zero_mean(state.v)
    dq = vel * state.rms * (STEP_PS / KNOTS) / state.length
    for i, (_, pos, v, d) in enumerate(seen):
        torch.testing.assert_close(image(pos - state.q), dq * i)
        if i:
            torch.testing.assert_close(v, vel)
            torch.testing.assert_close(d, vel)
    assert torch.equal(idx, radius_graph(seen[1][1])[0])
    raw = inverse(common.reshape(*state.q.shape[:2], KNOTS, 6))
    scale = state.rms * (model.units[0] / model.units[1]) / state.length
    torch.testing.assert_close(raw[..., :3] * scale[:, :, None], dq[:, :, None].expand_as(raw[..., :3]))
    torch.testing.assert_close(raw[..., 3:] * KNOTS, vel[:, :, None].expand_as(raw[..., 3:]))
    torch.testing.assert_close(half1, torch.cat(raw[:, :, :2].chunk(2, -1), -2))


def test_order21_replica_parity():
    from copy import deepcopy

    from atomwm.coupled import CoupledAtom
    from atomwm.model import State
    from atomwm.order import UniversalOrderAtom

    model = UniversalOrderAtom()
    reference = deepcopy(model)
    x, sp = sample(4)
    state = model.initialize(x[:, : HISTORY + 1], sp).detach()
    replicas = 3
    grouped = State(*(z.repeat_interleave(replicas, 0) for z in state))
    path = x[:, HISTORY:].repeat_interleave(replicas, 0)
    path[:, 1:, :-1] += 0.01 * torch.randn_like(path[:, 1:, :-1])
    noise = torch.randn(len(path), x.size(2), model.noise_width)
    args = (grouped, path, noise, torch.rand(len(path), 1, 1), True, replicas)
    sizes = []
    model.current.register_forward_pre_hook(lambda module, args: sizes.append(len(args[0])))
    with torch.no_grad():
        expected = CoupledAtom._match_replicas(reference, *args)
    actual = model._match_replicas(*args)
    assert sizes == [len(x), len(x)]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(model.fork_variance, reference.fork_variance)
    assert model.fork_updates == reference.fork_updates == 1
    (actual[0][4].square().mean() + actual[2].mean()).backward()
    for module in (model.current, model.proposed, model.sub_draft, model.sub_half, model.flow):
        assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters())


@pytest.mark.parametrize("steps", [1, 16])
def test_universal_order_score(steps):
    from atomwm.multiscale import features
    from atomwm.order import UniversalOrderAtom, universal_order_score

    model = UniversalOrderAtom()
    truth = torch.zeros(2, steps + 1, 33, 6)
    truth[:, :, -1, :3] = 12
    q = torch.rand(2, 1, 32, 3) + 0.002 * torch.randn(2, steps + 1, 32, 3).cumsum(1)
    truth[:, :, :-1, :3] = q.remainder(1) * 12
    truth[:, :, :-1, 3:] = torch.randn_like(q)
    path = features(truth).repeat(2, 1, 1, 1)
    path = (path + 0.003 * torch.randn_like(path)).requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        stats, over = universal_order_score(model, path, truth, truth[:, 0])
    assert not over and stats.dtype == torch.float32 and stats.isfinite().all()
    assert stats.shape == (3,) and stats[0] == stats[1] - 0.5 * stats[2]
    stats[0].backward()
    assert path.grad.isfinite().all() and (path.grad.abs().sum(2) > 0).all()
    # Each parent has its own mobility scale and pairwise norm.
    with torch.no_grad():
        separate = [
            universal_order_score(model, path[i::2], truth[i : i + 1], truth[i : i + 1, 0])[0]
            for i in range(2)
        ]
    torch.testing.assert_close(stats, torch.stack(separate).mean(0))


def test_order21_smoke_and_restore(tmp_path):
    from atomwm.coupled import CoupledHistory
    from atomwm.order import UniversalOrderAtom
    from atomwm.train import SMOKE, restore, train

    x = torch.zeros(FRAMES, 33, 6)
    box = 12 + 0.001 * torch.randn(FRAMES, 1, 1)
    x[:, -1:, :3] = box
    q = torch.rand(1, 32, 3) + 0.001 * torch.randn(FRAMES, 32, 3).cumsum(0)
    x[:, :-1, :3] = q.remainder(1) * box
    x[:, :-1, 3:] = torch.randn_like(q)
    np.save(tmp_path / "0.npy", x.numpy())
    row = dict(parent=0, initial="a", n=32, material="Al", split="train")
    (tmp_path / "manifest.json").write_text(json.dumps(dict(**CLOCK, rows=[row])))
    out = tmp_path / "order"
    train(tmp_path, out, device="cpu", version="2.1", smoke=True, fork_md=False, stop_at=1)
    model, ck = restore(out / "latest.pt")
    assert type(model) is UniversalOrderAtom and type(model.prefix) is CoupledHistory
    assert ck["transition"] == "atom.order.1" and ck["step_ps"] == STEP_PS
    assert ck["update"] == SMOKE[0][1] and ck["knots"] == 4 and ck["knot_ps"] == 0.025
    assert not model.training and not ck["fork_md"] and ck["motion_only"]
    torch.testing.assert_close(model.state_dict(), ck["model"], rtol=0, atol=0)
    proj = torch.randn(21, 32, generator=torch.Generator().manual_seed(21021))
    torch.testing.assert_close(model.joint_proj, torch.nn.functional.normalize(proj, dim=0))
    for module in (model, model.current, model.proposed):
        torch.testing.assert_close(module.s2_grid, torch.linspace(0.55, 1.28, 24))


@pytest.mark.parametrize("reflection", [False, True])
@torch.no_grad()
def test_ib_equivariance_and_kl(reflection):
    from atomwm.equivariant import SCALAR, VECTOR, pack, split
    from atomwm.ib import EquivariantIB

    ib = EquivariantIB().eval()
    h = torch.randn(2, 13, SCALAR + 3 * VECTOR)
    eps = torch.randn_like(h)
    z, kl, scalar, vector = ib(h, eps, return_channels=True)
    torch.testing.assert_close(z, h + np.exp(-3.0) * eps)
    assert kl >= 0 and (scalar >= 0).all() and (vector >= 0).all()
    torch.testing.assert_close(kl, scalar.sum() + vector.sum())
    u, v = split(h)
    base = np.exp(-6.0) - 1 + 6
    torch.testing.assert_close(scalar, 0.5 * (u.square().mean((0, 1)) + base))
    torch.testing.assert_close(vector, 0.5 * (v.square().sum(-1).mean((0, 1)) + 3 * base))

    # Exercise learned mixing and input-dependent variances, including vector lengths.
    for p in ib.parameters():
        p.normal_(std=0.08)
    rot = _orthogonal(reflection).float()

    def rotate(x):
        s, v = split(x)
        return pack(s, v @ rot)

    z, kl = ib(h, eps)
    h_rot, eps_rot = rotate(h), rotate(eps)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        other, kl_rot = ib(h_rot, eps_rot)
    assert other.dtype == kl_rot.dtype == torch.float32
    torch.testing.assert_close(other, rotate(z), atol=1e-5, rtol=0)
    assert kl >= 0 and (kl_rot - kl).abs() < 1e-5
    for p in ib.parameters():
        p.zero_()
    z, kl = ib(h, eps)
    assert kl == 0 and torch.equal(z, eps)


def test_ib_replay_gradient_flow():
    from atomwm.ib import IBOrderAtom
    from atomwm.multiscale import predict
    from atomwm.order import universal_order_score

    x, sp = sample(4)
    x, sp = x[:1, :, -33:], sp[:1]
    model = IBOrderAtom(fast=False, ib_beta=0.1)
    model.calibrate(x)
    model.lock_noise = True
    engine = Engine(model, 1, 32, block=2, graphs=False)
    assert model.noise_width == 88
    noise = torch.randn(4, 2, 33, model.noise_width)
    rng = torch.get_rng_state()
    stats, end = engine(x, sp, noise)
    assert not stats[-1]
    for module in (model.ib.scalar_head, model.ib.vector_mean, model.ib.vector_logstd, model.prefix):
        assert all(p.grad.isfinite().all() for p in module.parameters())
        assert any(p.grad.norm() > 0 for p in module.parameters())
    params = [*model.ib.parameters(), *model.prefix.parameters()]
    grads = [p.grad.clone() for p in params]

    # Compare both replay blocks and the shared prefix against one autograd graph.
    torch.set_rng_state(rng)
    initial = start(model, x[:, : HISTORY + 1], sp)
    after_init = torch.get_rng_state()
    direct, path, bad, _, kl = predict(
        model, initial, noise, return_residuals=True, return_kl=True
    )
    assert not bad and torch.equal(torch.get_rng_state(), after_init)
    torch.testing.assert_close(end, direct)
    score, _ = universal_order_score(model, path, x[:, HISTORY:], x[:, HISTORY])
    loss = score[0] + model.ib_beta * (model._last_init_kl + kl)
    torch.testing.assert_close(grads, list(torch.autograd.grad(loss, params)), atol=2e-6, rtol=2e-4)

    torch.set_rng_state(rng)
    model.ib_beta = 0.0
    _, same_end = engine(x, sp, noise)
    torch.testing.assert_close(same_end, end, rtol=0, atol=0)
    for p, grad in zip(model.ib.parameters(), grads):
        assert not torch.allclose(p.grad, grad)


@torch.no_grad()
def test_ib_restore_roundtrip(tmp_path):
    from atomwm import NAME
    from atomwm.coupled import RK2_STEPS
    from atomwm.flow import KNOTS
    from atomwm.ib import IBOrderAtom
    from atomwm.train import restore

    model = IBOrderAtom(ib_beta=0.1)
    model.units.copy_(torch.tensor([0.075, 1.0, 0.001]))
    path = tmp_path / "ib.pt"
    ck = dict(
        name=NAME, version="2.1-ib", transition="atom.order.ib.1", width=model.width,
        sweeps=model.sweeps, floor=model.floor, flow_steps=RK2_STEPS, knots=KNOTS,
        model=model.state_dict(), ib_beta=model.ib_beta, **CLOCK,
    )
    torch.save(ck, path)
    restored, _ = restore(path)
    assert type(restored) is IBOrderAtom and not restored.training and restored.ib_beta == 0.1
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
    history, sp = sample(0)
    history, sp = history[:1, :, -33:], sp[:1]
    sim = Simulator(restored)
    rng = torch.get_rng_state()
    actual = sim(history, sp, 2, 17)
    assert torch.equal(torch.get_rng_state(), rng)
    torch.testing.assert_close(actual, sim(history, sp, 2, 17), atol=0, rtol=0)
    s = restored.initialize(history, sp, ib_noise=torch.zeros(1, 32, 64))
    eps = torch.zeros(1, 33, 88)
    a, _ = restored.step(s, eps)
    eps[:, :-1, 24:] = 1
    b, _ = restored.step(s, eps)
    torch.testing.assert_close(b.h - a.h, torch.full_like(a.h, np.exp(-3.0)))


def _order_inputs(k=32):
    # Include coincident, masked but nonzero, and padded zero-length edges.
    idx = torch.randint(0, 7, (2, 7, k))
    dr = torch.randn(*idx.shape, 3)
    r = torch.rand(*idx.shape, 1) * 0.6 + 0.65
    dr = torch.nn.functional.normalize(dr, dim=-1) * r
    w = torch.rand_like(r)
    dr[..., -3:, :] = 0
    w[..., -2:, :] = 0
    w[..., 0, :] = 0
    r[..., -2:, :] = 0
    return dr.requires_grad_(), r.requires_grad_(), w.requires_grad_(), idx


def test_order21_harmonic_polynomials():
    from atomwm.triton_order import _harmonics6_ref
    from fibwm.gpu_fields import harmonics

    u = torch.nn.functional.normalize(torch.randn(4096, 3), dim=-1)
    u[:3] = torch.eye(3)
    u[-1] = 0
    directed = torch.arange(len(u)) < len(u) - 2
    safe = torch.where(directed[:, None], u, torch.tensor([0., 0., 1.]))
    expected = harmonics(safe, degrees=(6,)) * directed[:, None]
    torch.testing.assert_close(_harmonics6_ref(u, directed), expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("k", [32, 64])
def test_order21_analytical_backward(k):
    from atomwm import triton_order as f
    from atomwm.order import _universal_order_features

    dr, r, w, idx = _order_inputs(k)
    inputs = dr, r, w
    grid = torch.linspace(0.55, 1.28, 24)
    edge, steer, node, _ = _universal_order_features(*inputs, idx, grid)
    expected = edge, steer, node[..., :16]
    entropy = node[..., 16:17]
    g = torch.randn_like(entropy)
    ref = torch.autograd.grad(entropy, r, g, retain_graph=True)[0]
    torch.testing.assert_close(f._pair_entropy_bwd_ref(r, w, grid, g), ref, atol=1e-5, rtol=0)

    y = f._node_tensors_fwd_ref(*inputs)
    gy = torch.randn_like(y)
    torch.testing.assert_close(
        f._node_tensors_bwd_ref(*inputs, gy), torch.autograd.grad(y, inputs, gy), atol=1e-5, rtol=0
    )
    y = y.detach().requires_grad_()
    out = f._edge_coupling_fwd_ref(*inputs, idx, y)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=0)
    grads = tuple(torch.randn_like(t) for t in out)
    torch.testing.assert_close(
        f._edge_coupling_bwd_ref(*inputs, idx, y, *grads),
        torch.autograd.grad(out, (*inputs, y), grads), atol=1e-5, rtol=0,
    )
    # Also stress unscaled high fan-in without FP32 scatter roundoff.
    doubles = tuple(t.detach().double().requires_grad_() for t in (*inputs, y))
    args = *doubles[:3], idx, doubles[3]
    outputs = f._edge_coupling_fwd_ref(*args)
    upstream = tuple(torch.randn_like(t) for t in outputs)
    torch.testing.assert_close(
        f._edge_coupling_bwd_ref(*args, *upstream),
        torch.autograd.grad(outputs, doubles, upstream), atol=1e-10, rtol=0,
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        s2 = f.FusedPairEntropy.apply(r, w, grid)
        actual = f.FusedOrderFeatures.apply(*inputs, idx)
    torch.testing.assert_close(s2, entropy, atol=1e-6, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(s2, r, g)[0], ref, atol=1e-5, rtol=0)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grads),
        torch.autograd.grad(expected, inputs, grads), atol=1e-5, rtol=0,
    )


@pytest.mark.parametrize("version", ["1.6", "2.1"])
def test_locked_residual_replay_exact(version, monkeypatch):
    from unittest.mock import Mock
    from atomwm.train import MODELS
    from atomwm import replay

    model = MODELS[version]()
    x, sp = sample(6)
    x, sp = x[:1], sp[:1]
    model.calibrate(x)
    model.lock_noise = True
    noise = torch.randn(6, 2, 126, model.noise_width)
    integrate = Mock(wraps=model.integrate_residual)
    monkeypatch.setattr(model, "integrate_residual", integrate)
    engine = Engine(model, 1, 125, block=2, graphs=False)
    actual = engine(x, sp, noise)
    assert integrate.call_count == len(noise)
    assert engine.blocks[2, True].residuals.shape == (2, 2, 125, 8, 3)
    cached = [p.grad.clone() for p in model.parameters()]
    # Keep lock_noise on (the same stop-gradient). Ignore the supplied cache
    # only in the reverse sweep to recover the original recomputation.
    original = replay.predict

    def uncached(*args, **kwargs):
        kwargs["residuals"] = None
        return original(*args, **kwargs)

    monkeypatch.setattr(replay, "predict", uncached)
    integrate.reset_mock()
    expected = engine(x, sp, noise)
    assert integrate.call_count == 2 * len(noise)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(cached, [p.grad for p in model.parameters()], rtol=0, atol=0)


def test_order21_shared_score_geometry(monkeypatch):
    from unittest.mock import Mock
    from atomwm import order
    from atomwm.balanced import _balanced_cloud_and_core2, _windowed_selected_frames
    from atomwm.multiscale import features

    model = order.UniversalOrderAtom()
    x, _ = sample(12)
    truth = x[:1, HISTORY:]
    path = features(truth).repeat(2, 1, 1, 1)
    path = (path + 0.003 * torch.randn_like(path)).requires_grad_()
    args = model, path, truth, truth[:, 0]
    geometry = Mock(wraps=order.geometry)
    monkeypatch.setattr(order, "geometry", geometry)
    result = order.universal_order_score(*args)
    assert geometry.call_count == 2  # 36 frames, checkpointed as 32 + 4
    grad = torch.autograd.grad(result[0][0], path)[0]

    def separate(model, path, truth, origin, disp):
        cloud, core, over = _balanced_cloud_and_core2(model, path, truth, origin)
        q, _, _, stride = _windowed_selected_frames(path, truth, origin)
        values = []
        for xyz in q.flatten(0, 1).split(32):
            idx, bad = radius_graph(xyz, model.fast)
            over = over | bad
            inputs = order.geometry(xyz, idx)
            values.append(order._universal_order_features(*inputs, idx, model.s2_grid)[-1])
        o = torch.cat(values).unflatten(0, q.shape[:2]) / model.order_scale
        return cloud, core, order._order_distance2(model, o, disp, stride), over

    monkeypatch.setattr(order, "_environment_distances", separate)
    expected = order.universal_order_score(*args)
    expected_grad = torch.autograd.grad(expected[0][0], path)[0]
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-6)
    torch.testing.assert_close(grad, expected_grad, rtol=0, atol=1e-6)


def test_order21_checkpoint_schema_and_resume(tmp_path, monkeypatch):
    import hashlib
    from atomwm import train as driver
    from atomwm.order import UniversalOrderAtom

    model = UniversalOrderAtom()
    assert model.version == "2.1" and model.transition == "atom.order.1"
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 386187
    schema = [(k, list(v.shape), str(v.dtype)) for k, v in model.state_dict().items()]
    # Ordered names, shapes and dtypes captured before the optimization.
    assert hashlib.sha256(str(schema).encode()).hexdigest() == (
        "fb39595488627bb90bd954a49827f370a53fa72dfb4d7a45da5aea0d3a422198"
    )
    x, _ = sample(2)
    np.save(tmp_path / "0.npy", x[0].repeat(52, 1, 1)[:FRAMES].numpy())
    row = dict(parent=0, initial="a", n=125, material="Ni", split="train")
    (tmp_path / "manifest.json").write_text(json.dumps(dict(**CLOCK, rows=[row])))
    monkeypatch.setattr(driver, "PLAN", ((1, 1, 1, 0.001, 1), (2, 1, 1, 0.001, 1)))
    monkeypatch.setattr(driver, "HORIZON", 2)
    opts = dict(device="cpu", version="2.1", material="Ni", fork_md=False)
    out = tmp_path / "resume"
    driver.train(tmp_path, out, **opts)
    expected, ck = driver.restore(out / "latest.pt")
    (out / "latest.pt").write_bytes((out / "step_001.pt").read_bytes())
    driver.train(tmp_path, out, resume=True, **opts)
    resumed, after = driver.restore(out / "latest.pt")
    assert after["update"] == ck["update"] == 2
    torch.testing.assert_close(expected.state_dict(), resumed.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(ck["optimizer"], after["optimizer"], rtol=0, atol=0)


class _Pointer:
    """Linear tensor address for the CPU kernel arithmetic tests."""

    def __init__(self, tensor, offset=0):
        self.data, self.offset = tensor.flatten(), offset

    def __add__(self, offset):
        return _Pointer(self.data, self.offset + offset)

    def __sub__(self, offset):
        return _Pointer(self.data, self.offset - offset)


def _mock_triton(monkeypatch, module):
    """Run the same kernel bodies one program at a time, without a compiler."""
    import importlib.util
    import sys
    from types import ModuleType

    def load(ptr, mask=None, other=0.0):
        if mask is None:
            return ptr.data[ptr.offset]
        return torch.where(mask, ptr.data[torch.where(mask, ptr.offset, 0)], other)

    def store(ptr, value, mask=None):
        if mask is None:
            ptr.data[ptr.offset] = value
        else:
            mask = mask.expand_as(ptr.offset)
            ptr.data[ptr.offset[mask]] = torch.as_tensor(value).expand_as(mask)[mask].to(ptr.data)

    def atomic_add(ptr, value, mask=None, sem=None):
        if mask is None:
            ptr.data[ptr.offset] += value
        else:
            ptr.data.index_add_(0, ptr.offset[mask].long(), value[mask])

    triton = ModuleType("triton")
    tl = triton.language = ModuleType("triton.language")
    triton.jit = lambda fn: fn
    tl.constexpr, tl.static_range = int, range
    tl.div_rn, tl.sqrt_rn = torch.div, torch.sqrt
    tl.program_id = lambda axis: tl.row
    tl.full = lambda shape, value, dtype: torch.full(shape, value, dtype=dtype)
    tl.load, tl.store, tl.atomic_add = load, store, atomic_add
    tl.dot = lambda a, b, input_precision: a @ b
    tl.trans, tl.sigmoid, tl.rsqrt = torch.t, torch.sigmoid, torch.rsqrt
    tl.max, tl.abs = torch.amax, torch.abs
    tl.maximum = lambda x, y: y.clamp_min(x)
    tl.minimum = lambda x, y: y.clamp_max(x)
    for name in ("float32", "int32", "arange", "sum", "cumsum", "where", "sqrt", "exp", "log", "floor"):
        setattr(tl, name, getattr(torch, name))
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "triton", triton)
        patch.setitem(sys.modules, "triton.language", tl)
        spec = importlib.util.spec_from_file_location("atomwm._kernel_test", module.__file__)
        kernels = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kernels)

    def launch(kernel, rows, *args):
        buffers = [_Pointer(x) if isinstance(x, torch.Tensor) else x for x in args]
        for tl.row in range(rows):
            kernel(*buffers)

    return kernels, launch


def test_triton_radius_tiled(monkeypatch):
    from atomwm import triton_graph
    from atomwm.neighbors import reference

    f, launch = _mock_triton(monkeypatch, triton_graph)
    n, k = 521, 32
    q = torch.rand(2, n, 3)
    q[0, :20] = q[0, -1]
    q[0, -7:] = q[0, -1].clone()
    q[1, :40] = q[1, -1]
    radius = 0.11
    idx = torch.empty(2, n, k, dtype=torch.int32)
    bad = torch.empty(2, n, dtype=torch.bool)
    launch(f._radius_tiled, 2 * n, q, idx, bad, radius**2, n, k, 512)
    expected, over = reference(q, radius, k)
    assert torch.equal(idx, expected) and bad.any() == over
    assert not bad[0].any() and bad[1].any()

    if torch.cuda.is_available() and triton_graph.HAS_TRITON:
        # Exact binary coordinates avoid ambiguous cutoff ties across devices.
        large = torch.randint(0, 256, (1, 4099, 3)).float().cuda() / 256
        expected, over = reference(large, 0.091, k)
        idx, bad = triton_graph.build(large, 0.091, k)
        assert torch.equal(idx, expected) and bad == over


@pytest.mark.parametrize("only_node", [False, True])
def test_triton_order_register_math(monkeypatch, only_node):
    from atomwm import triton_order
    from atomwm.order import _universal_order_features

    f, launch = _mock_triton(monkeypatch, triton_order)
    dr, r, w, idx = _order_inputs()
    inputs = dr, r, w
    b, n, k = idx.shape
    rows = b * n
    grid = torch.linspace(0.55, 1.28, 24)
    edge, steer, node, _ = _universal_order_features(*inputs, idx, grid)
    expected = edge, steer, node[..., :16], node[..., 16:17]
    e, s, h, entropy = (torch.zeros_like(x) for x in expected)
    de, ds, dh, grad = (torch.randn_like(x) for x in expected)
    if only_node:
        de.zero_()
        ds.zero_()
    ref = torch.autograd.grad(expected, inputs, (de, ds, dh, grad))
    y = torch.empty(b, n, 44)
    dy = torch.zeros_like(y)
    grads = tuple(torch.empty_like(x) for x in inputs)
    gr = torch.empty_like(r)
    with torch.no_grad():
        launch(f._entropy, rows, r, w, grid, entropy, None, None, k, False)
        launch(f._entropy, rows, r, w, grid, None, grad, gr, k, True)
        launch(f._node_tensors, rows, *inputs, y, None, None, None, None, k, False)
        launch(f._edge_coupling, rows, *inputs, idx, y, e, s, h, *([None] * 7), n, k, False, only_node)
        launch(f._edge_coupling, rows, *inputs, idx, y, None, None, None, de, ds, dh, dy,
               *grads, n, k, True, only_node)
        launch(f._node_tensors, rows, *inputs, y, dy, *grads, k, True)
        grads[1].add_(gr)
    if not only_node:
        torch.testing.assert_close((e, s), expected[:2], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close((h, entropy), expected[2:], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(grads, ref, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("k", [32, 64])
def test_triton_order_cuda_capture(k):
    from atomwm import triton_order as f
    from atomwm.order import _universal_order_features

    if not f.HAS_TRITON:
        pytest.skip("requires Triton")
    dr, r, w, idx = _order_inputs(k)
    grid = torch.linspace(0.55, 1.28, 24)
    e, s, h, _ = _universal_order_features(dr, r, w, idx, grid)
    expected = e, s, h[..., :16], h[..., 16:17]
    g = tuple(torch.randn_like(t) for t in expected)
    ref = torch.autograd.grad(expected, (dr, r, w), g)
    inputs = tuple(t.detach().cuda().requires_grad_() for t in (dr, r, w))
    idx, grid = idx.int().cuda(), grid.cuda()
    go = tuple(t.cuda() for t in g)

    def evaluate():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = f.FusedOrderFeatures.apply(*inputs, idx)
            s2 = f.FusedPairEntropy.apply(inputs[1], inputs[2], grid)
            node = f.FusedOrderFeatures.apply(*inputs, idx, True)[2]
        return (*out, s2), torch.autograd.grad((*out, s2), inputs, go), node, (
            torch.autograd.grad(node, inputs, go[2])
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out, grads, node, node_grads = evaluate()
    graph.replay()
    ref_node = _universal_order_features(dr, r, w, idx.cpu(), grid.cpu())[2][..., :16]
    node_ref = torch.autograd.grad(ref_node, (dr, r, w), g[2])
    for result, target in zip((*out, *grads, node, *node_grads), (*expected, *ref, ref_node, *node_ref), strict=True):
        torch.testing.assert_close(result.cpu(), target, rtol=1e-4, atol=1e-5)


def _message_case(k, device, skip):
    """Use repeated neighbors, noncontiguous inputs, a partial tile and a fully empty tile."""
    from atomwm.order import UniversalOrderInteraction
    from atomwm.neighbors import CUTOFF

    layer = UniversalOrderInteraction().to(device)
    b, n = 2, 5
    idx = torch.randint(n, (b, n, k * 2), device=device, dtype=torch.int32)[..., ::2]

    def leaf(*shape):
        return torch.randn(*shape, 2, device=device)[..., 0].requires_grad_()

    q = leaf(b, n, 3)
    with torch.no_grad():
        q[0, 0].zero_()
        q[0, 1] = torch.tensor([0.5, -0.5, 1.5], device=device)
        idx[0, 0, 0] = 1
        idx[1, 0, 0] = 1
        q[1, 0].zero_()
        q[1, 1].fill_(0.42)
    dr, edge, steer = (leaf(b, n, k, c) for c in (3, 14, 9))
    r, w = (leaf(b, n, k, 1) for _ in range(2))
    with torch.no_grad():
        r.uniform_(0.35, 1.4)
        w.uniform_()
        w[:, :, -2:] = 0
        w[:, 0, -32:] = 0
    v, sent, x, entropy = (leaf(b, n, c) for c in (3, 16, 12, 1))
    transport = leaf(b, n, 3, 2).transpose(-1, -2)
    first, _, last = layer.filter.read
    params = (layer.inv_norm.weight, layer.inv_norm.bias, layer.filter.centers,
              layer.filter.precision, first.weight, first.bias, last.weight, last.bias)
    variables = (q, dr, r, w, v, sent, transport, edge, steer, x, entropy, *params)
    upstream = [leaf(b, n, *shape).detach() * 0.05 for shape in
                ((8, 37), (12,), (1,), (k, 3), (k, 1), (k, 1))]

    def run(f=None):
        scale = torch.rsqrt(steer.unflatten(-1, (3, 3)).square().mean((0, 1, 2, 4)) + 1e-6) * 0.5
        if f is None:
            fields = gather(torch.cat((v, sent, transport.flatten(-2)), -1), idx)
            dv = fields[..., :3] - v.unsqueeze(2)
            radial = (r, r.square(), (dr * dv).sum(-1, True), dv.square().sum(-1, True))
            filt = layer.filter(torch.cat((*radial, layer.inv_norm(edge)), -1)) * w
            dirs = torch.cat([z * s for z, s in zip(steer.chunk(3, -1), scale.unbind())], -1)
            summed = filt.transpose(-1, -2) @ torch.cat((fields[..., 3:], dr, dv, dirs), -1)
            neighbors = [(gather(z, idx) * w).sum(-2) for z in (x, entropy)]
            d = image(gather(q, idx) - q.unsqueeze(2)) / spacing(n)
            radius = (d.square().sum(-1, True) + 1e-12).sqrt()
            valid = idx != torch.arange(n, device=device)[None, :, None]
            a = ((CUTOFF - radius) * 4).clamp(0, 1)
            geom = d, radius, valid[..., None] * a.square() * (3 - 2 * a)
        else:
            summed = f.FusedOrderMessages.apply(
                dr, r, w, idx, v, sent, transport, edge, steer, scale, *params, skip
            )
            neighbors = [f.FusedWeightedGather.apply(z, idx, w) for z in (x, entropy)]
            geom = f.FusedGeometry.apply(q, idx)
        outputs = (summed, *neighbors, *geom)
        grads = list(torch.autograd.grad(outputs, (*variables, scale), upstream))
        if skip:
            # At geometry's exact zeros the envelope Jacobian is zero.
            grads[3] = grads[3] * (w != 0)
        return tuple(t.detach() for t in outputs), grads

    return run


@pytest.mark.parametrize("k,skip", [(32, False), (64, False), (64, True)])
def test_messages_analytical_backward(monkeypatch, k, skip):
    from atomwm import triton_messages

    run = _message_case(k, "cpu", skip)
    expected = run()
    torch.testing.assert_close(run(triton_messages), expected, atol=1e-6, rtol=1e-6)
    kernels, launch = _mock_triton(monkeypatch, triton_messages)

    class Kernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            return lambda *args, **kwargs: launch(self.fn, grid[0], *args)

    for name in ("_messages", "_weighted", "_geometry"):
        setattr(kernels, name, Kernel(getattr(kernels, name)))
    kernels._use_triton = lambda x, idx: True
    torch.testing.assert_close(run(kernels), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("k,skip", [(32, False), (64, False), (64, True)])
def test_messages_cuda_capture(k, skip):
    from atomwm import triton_messages as f

    if not f.HAS_TRITON:
        pytest.skip("requires Triton")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run = _message_case(k, "cuda", skip)
        expected = run()
        for _ in range(3):
            run(f)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = run(f)
        for _ in range(2):
            graph.replay()
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)
    torch.cuda.current_stream().wait_stream(stream)


@torch.no_grad()
def test_large_ttt_ib_stream():
    from atomwm.ib import IBOrderAtom
    from atomwm.large_ttt import chunked_rollout

    model = IBOrderAtom()
    assert model.version == "2.1-ib" and model.transition == "atom.order.ib.1"
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 393659
    model.units.copy_(torch.tensor([0.075, 1.0, 0.001]))
    history, species = sample(0)
    sim = Simulator(model)
    args = history[:1, :, -33:], species[:1], HISTORY + 1, 1701
    full = sim(*args)
    parts = list(chunked_rollout(sim, *args, chunk_steps=6))
    for ref, blocks in zip(full, zip(*parts, strict=True), strict=True):
        assert torch.equal(ref, torch.cat(blocks, 1))


def test_large_ttt_batched_survival():
    from atomwm.large_ttt import _labels
    from tools.liquid.gpu_labels import label_trajectories, label_trajectory

    axis = torch.arange(3.0)
    cells = torch.cartesian_prod(axis, axis, axis)
    motif = torch.tensor([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]]) * 0.5
    lattice = (cells[:, None] + motif).flatten(0, 1)
    xyz = lattice.expand(3, 11, -1, -1).clone()
    xyz[1, 3:6].uniform_(0, 3)
    xyz[2, :5].uniform_(0, 3)
    boxes = torch.full((3, 11, 3), 3.0)
    expected = torch.stack([label_trajectory(q, b, "Al", 8, batch_frames=4,
                            return_local=False)[0] for q, b in zip(xyz, boxes, strict=True)])
    assert expected[0, 4, 6] == len(lattice) and not expected[:, :4, 6].any()
    for block in (2, 10, 256):
        actual = label_trajectories(xyz, boxes, "Al", 8, batch_frames=block)
        assert torch.equal(actual, expected)
    past, parts = None, []
    for q, b in zip(xyz.split(3, 1), boxes.split(3, 1), strict=True):
        curves, past = _labels(q, b, "Al", past)
        parts.append(curves)
    assert torch.equal(torch.cat(parts, 1), expected[..., [4, 6]])


def test_large_ttt_first_hits():
    from atomwm.large_ttt import first_hits

    hits = first_hits([10, 30, 70, 130, 30, 40, 80], [0, 0, 0, 0, 17, 20, 33], 1000)
    assert hits["lrg1"] == STEP_PS
    assert hits["lrg5"] == pytest.approx(0.25)
    assert hits["lrg10"] == pytest.approx(0.35)
    assert np.isnan(hits["lrg20"])
    assert hits["core15"] == STEP_PS and hits["core30"] == pytest.approx(0.3)


@torch.no_grad()
def test_large_ttt_stream_and_labels():
    from atomwm.large_ttt import chunked_rollout, measure
    from atomwm.tensor import TensorAtom
    from tools.liquid.gpu_labels import label_trajectory

    model = TensorAtom()
    model.units.copy_(torch.tensor([0.075, 1.0, 0.001]))
    history, sp = sample(0)
    sim = Simulator(model)
    steps = 35
    full = sim(history, sp, steps, 901)
    chunks = list(chunked_rollout(sim, history, sp, steps, 901, chunk_steps=11))
    assert [len(q[0]) for q, _, _ in chunks] == [11, 11, 11, 2]
    for ref, parts in zip(full, zip(*chunks, strict=True), strict=True):
        assert torch.equal(ref, torch.cat(parts, 1))
    result = measure(chunks, history[:, -1], "Al", steps)
    for i in range(len(sp)):
        labels, _ = label_trajectory(
            full[0][i],
            full[2][i],
            "Al",
            8,
            batch_frames=256,
            atom_budget=524288,
            return_local=False,
        )
        np.testing.assert_array_equal(result["largest"][i], labels[:, 4])
        np.testing.assert_array_equal(result["core"][i], labels[:, 6])
    ref = measure([full], history[:, -1], "Al", steps)
    for key in ref:
        np.testing.assert_allclose(result[key], ref[key], rtol=1e-12, atol=1e-12)


def test_large_ttt_tables_and_resume(tmp_path, monkeypatch):
    import csv

    from atomwm import large_ttt as suite

    calls = []
    ck = {"material": "Ni", "version": "2.0", "forecast_steps": 960}
    monkeypatch.setattr(suite, "restore", lambda *args: (Atom(), ck))
    weights = tmp_path / "test.pt"
    weights.write_bytes(b"synthetic")

    def experiment(sim, config, device):
        calls.append(config)
        history, _ = sample(10)
        frames = history[:, HISTORY + 1 :]
        chunks = [(frames[:, :, :-1, :3], frames[:, :, :-1, 3:], frames[:, :, -1, :3])]
        data = suite.measure(chunks, history[:, HISTORY], "Ni", 10)
        data["lrg1"] = np.array([0.25, np.nan])
        return dict(
            **data,
            **{f"md_{k}": v for k, v in data.items()},
            history_ps=STEP_PS * np.arange(-HISTORY, 1),
            time_ps=STEP_PS * np.arange(1, 11),
        )

    monkeypatch.setattr(suite, "_run_temperature", experiment)
    options = {
        "temps": [900],
        "reps": 2,
        "atoms": 125,
        "horizon_ps": 1,
        "md_reference": True,
        "device": "cpu",
    }
    for _ in range(2):
        suite.run(weights, tmp_path, scale_atoms=0, **options)
    assert len(calls) == 1 and (tmp_path / "T0900.npz").is_file()
    assert not (tmp_path / "scale_test.csv").exists()
    assert (
        json.loads((tmp_path / "summary.json").read_text())["experiments"][0]["forecast_steps"]
        == 10
    )
    with (tmp_path / "large_ttt_summary.csv").open() as stream:
        events = list(csv.DictReader(stream))
    assert len(events) == 12 and events[0]["event"] == "lrg1"
    assert events[0]["hit_rate"] == "0.5" and events[0]["mean_hit_ps"] == "0.25"
    with (tmp_path / "horizon_drift.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 and {r["source"] for r in rows} == {"atom", "md"}
    assert all(float(r["time_ps"]) == 1 and float(r["msd_A2"]) > 0 for r in rows)
    weights.write_bytes(b"different")
    with pytest.raises(ValueError, match="Incompatible cached"):
        suite.run(weights, tmp_path, scale_atoms=0, **options)


def test_large_ttt_paired_md_clock_and_scale(tmp_path, monkeypatch):
    from atomwm import large_ttt as suite
    from atomwm.tensor import TensorAtom

    history, _ = sample(0)
    initial = history[0, 0].numpy()
    seeds = []

    class FakeMD:
        def __init__(self, material, atoms, batches, seed, device):
            self.material, self.atoms, self.batches = material, atoms, batches
            seeds.append(seed)
            self.elapsed_steps = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            if not exc[0]:
                assert self.elapsed_steps == 2000 + (HISTORY + 10) * 100

        def set_state(self, q, v, box, types):
            assert self.elapsed_steps == 0

        def step_block(self, n, **kwargs):
            assert kwargs["dt"] == 0.001 and kwargs["tau_t"] == 0.1 and kwargs["tau_p"] == 1
            assert n == (100 if self.elapsed_steps else 2000)
            self.elapsed_steps += n

        def get_state(self):
            return {
                "q": initial[:-1, :3] + (self.elapsed_steps - 2000) * 1e-4,
                "v": initial[:-1, 3:],
                "box": initial[-1, :3],
            }

    model = TensorAtom()
    model.units.copy_(torch.tensor([0.075, 1.0, 0.001]))
    ck = {"material": "Al", "version": "2.0", "forecast_steps": 960}
    monkeypatch.setattr(suite, "restore", lambda *args: (model, ck))
    monkeypatch.setattr(suite, "FastEAMBatchedGPU", FakeMD)
    monkeypatch.setattr(suite, "init_bulk", lambda *args: (None,) * 4)
    monkeypatch.setattr(suite, "thermal_velocities", lambda *a, **k: None)
    monkeypatch.setattr(suite, "melt_and_verify", lambda md, *a: np.full(md.batches, 20.0))
    monkeypatch.setattr(suite, "CHUNK", 6)
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"synthetic")
    suite.run(
        weights,
        tmp_path,
        temps=[330],
        reps=1,
        atoms=125,
        horizon_ps=1,
        md_reference=True,
        scale_atoms=125,
        device="cpu",
    )
    assert len(set(seeds)) == 4
    with np.load(tmp_path / "T0330.npz") as data:
        assert data["origin_tick"] == 3600 and data["largest"].shape == (1, 10)
        np.testing.assert_allclose(data["md_msd_A2"], 0.03, atol=1e-6)
        np.testing.assert_allclose(data["md_v2_ratio"], 1)
    assert len((tmp_path / "scale_test.csv").read_text().splitlines()) == 1 + 3 * 4 * 2
