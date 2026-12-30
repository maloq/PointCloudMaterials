"""Standalone dynamics, calibration and sealed experiment contracts."""
import ast
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import phasewm as pw
from phasewm import graph
from phasewm.graph import gather, geometry, image, radial_basis
from phasewm.objectives import _coherent, _collective, _macro_spread, _spread
from tools.liquid import v83_experiment as experiment


@pytest.fixture(autouse=True)
def deterministic():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(83)
        yield
    torch.set_num_threads(threads)


def sample(b=2, n=14, **kwargs):
    model = pw.PhaseOperator(pw.PhaseConfig(hidden=16, **kwargs)).double()
    axis = torch.arange(3, dtype=torch.double)
    grid = torch.cartesian_prod(axis, axis, axis)[:n]
    q = 4*grid+1+torch.rand(b, n, 3, dtype=torch.double)
    v = torch.randn_like(q)
    s = model.initialize(q, v-v.mean(1, True), 12., torch.arange(n) % 2, force_scale=.003)
    return model, s, q.new_empty(b, n+1, model.noise_width).normal_()


def test_source_boundary_and_label_seal():
    files = list(Path(pw.__file__).parent.rglob("*.py"))
    assert sorted(f.name for f in files) == [
        "__init__.py", "config.py", "graph.py", "mdl.py", "model.py", "objectives.py",
        "oracle.py", "simulate.py", "train.py",
    ]
    for file in files:
        src = file.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for word in ("atomwm", "fibwm", "lagwm", "hypowm", "cleanwm", "gpu_labels",
                     "q4", "q6", "harmonic", ".mass"):
            assert word not in src.lower() and word not in ast.dump(tree).lower(), (file, word)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                assert node.level == 1 and node.module in {f.stem for f in files}
                continue
            if isinstance(node, ast.ImportFrom):
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            else:
                continue
            for name in modules:
                if name in {"triton", "triton.language"}:
                    assert file.name == "graph.py"
                elif name == "tools.md.fast_eam_gpu":
                    assert file.name == "oracle.py"
                elif name == "tools.liquid.v83_experiment":
                    assert file.name == "train.py" and isinstance(node, ast.ImportFrom)
                    main = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "main")
                    assert node in main.body and [a.name for a in node.names] == ["main"]
                else:
                    assert name.split(".")[0] in {"torch", "math", "itertools", "typing", "dataclasses"}
    runner = ast.parse(Path(experiment.__file__).read_text(encoding="utf-8"))
    labels = [node for node in ast.walk(runner) if isinstance(node, (ast.Import, ast.ImportFrom))
              and "gpu_labels" in ast.unparse(node)]
    sealed = next(n for n in runner.body if getattr(n, "name", "") == "sealed_evaluation")
    assert len(labels) == 1 and labels[0] in list(ast.walk(sealed))
    for tree in (runner, ast.parse(Path(__file__).read_text(encoding="utf-8"))):
        forbidden = {"atomwm", "fibwm", "lagwm", "hypowm", "cleanwm"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module.split(".")[0] not in forbidden
            elif isinstance(node, ast.Import):
                assert not any(a.name.split(".")[0] in forbidden for a in node.names)


def test_default_two_hop_capacity_and_weak_local_damping():
    model = pw.PhaseOperator()
    field = model.field
    assert model.cfg.hidden == 96
    assert 95_000 <= sum(p.numel() for p in model.parameters()) <= 115_000
    cfg = model.cfg
    assert (cfg.substeps, cfg.cutoff, cfg.skin, cfg.skin_rebuild) == (10, 2.05, .30, 3)
    assert cfg.max_neighbors == 80 and cfg.amp_bf16 and model.noise_width == 6
    assert pw.PhaseConfig(substeps=1).noise_width == 6
    with pytest.raises(ValueError):
        pw.PhaseConfig(skin_rebuild=0)
    layers = (field.first_in, field.first, field.second_in, field.second, field.read)
    assert [(l.in_features, l.out_features) for l in layers] == [
        (18, 96), (96, 24+6), (18+4*24+3*6+1, 96), (96, 96), (96, 1+6+6+24)]
    assert field.local_in[0].in_features == 96+8+16+25
    assert not hasattr(field, "drag")
    assert field.local.bias[0].item() == -4.5
    assert field.local.weight[1:5].std() < .03*field.local.weight[5:].std()
    assert not field.local.bias[1:5].any()


@pytest.mark.parametrize("multi_law", [False, True])
def test_stream_and_shared_checkpoint_loader(tmp_path, multi_law):
    from tools.liquid.v70_eval import load_any_simulator

    cfg = pw.PhaseConfig(hidden=12, substeps=1, multi_law=multi_law)
    original = pw.PhaseOperator(cfg)
    checkpoint = dict(version=original.version if multi_law else pw.VERSION,
                      config=asdict(cfg), model=original.state_dict())
    protocol = None if multi_law else pw.ProtocolControl(mode=1, temp_start=476.)
    if protocol is not None:
        checkpoint["protocol"] = protocol._asdict()
    path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint, path)
    model, sim = load_any_simulator(path, "cpu")
    assert isinstance(sim, pw.PhaseSimulator) and sim.model is model
    assert not model.training and model.cfg == cfg and model.checkpoint_protocol == protocol
    assert pw.timing()["history_frames"] == 17 and pw.timing()["forecast_ps"] == 96.

    grid = torch.cartesian_prod(*[torch.arange(2.)]*3)*5+2
    q = grid+.1*torch.rand(2, 17, 8, 3)
    box = torch.tensor([12., 14.])[:, None, None].expand(2, 17, 3)
    prefix = q, torch.randn_like(q), box
    args = dict(steps=5, draws=2, seed=47, types=torch.arange(8) % 2)
    blocks = list(sim.stream(*prefix, chunk=2, **args))
    assert [a.size(1) for a, _, _ in blocks] == [2, 2, 1]
    q_out, v_out, L_out = joined = tuple(torch.cat(xs, 1) for xs in zip(*blocks))
    assert q_out.shape == v_out.shape == (4, 5, 8, 3) and L_out.shape == (4, 5, 3)
    assert not torch.equal(v_out[0], v_out[1])
    expected = pw.chunked_rollout(original, *prefix, chunk=5, protocol=protocol, **args)
    torch.testing.assert_close(joined, expected, rtol=0, atol=0)

    override = pw.ProtocolControl(mode=0, temp_start=[300., 600.])
    first = next(pw.chunked_rollout(model, *prefix, simulator=sim, stream=True, chunk=1,
                                    protocol=override, **args))
    torch.testing.assert_close(first[2], box[:, -1:].repeat_interleave(2, dim=0))
    assert not torch.equal(first[1], v_out[:, :1])


@pytest.mark.parametrize("kind", ["rotation", "reflection", "cube", "translation", "permutation"])
def test_symmetries_of_stochastic_step_and_physical_mechanics(kind):
    model, s, eps = sample(multi_law=True)
    s = s._replace(m=torch.randn_like(s.m))
    n = s.q.size(1)
    rot = torch.eye(3, dtype=s.q.dtype)
    if kind in ("rotation", "reflection"):
        # General O(3) is local in a cubic periodic chart. Signed permutations
        # below additionally exercise wrapped bonds across the box boundary.
        s = s._replace(q=.42+.16*s.q)
        rot = torch.linalg.qr(torch.randn_like(rot)).Q
        if kind == "reflection":
            rot[:, 0].neg_()
    if kind == "cube":
        rot = rot[[1, 0, 2]]
    perm = torch.randperm(n) if kind in ("cube", "permutation") else torch.arange(n)
    shift = s.q.new_tensor([.8, .36, .51]) if kind != "permutation" else 0.

    def turn(x):
        return x[:, perm] @ rot

    def turn_memory(m):
        polar = turn(m[..., 16:].unflatten(-1, (4, 3)))
        return torch.cat((m[:, perm, :16], polar.flatten(-2)), -1)

    other = s._replace(q=(turn(s.q)+shift).remainder(1), v=turn(s.v), m=turn_memory(s.m),
                       types=7-s.types[:, perm])
    noise = eps.clone()
    noise[:, :-1] = turn(eps[:, :-1].unflatten(-1, (-1, 3))).flatten(-2)
    z = torch.randn(2, 16, dtype=s.q.dtype)*.1
    a = model.step(s, noise=eps, z_law=z)
    b = model.step(other, noise=noise, z_law=z)
    f, u, tensor = model.predict_mechanics(s, z, full_virial=True)
    g, p, w = model.predict_mechanics(other, z)
    for x, target in [(image(b.q-turn(a.q)-shift), torch.zeros_like(b.q)),
                      (b.v, turn(a.v)), (b.m, turn_memory(a.m)), (b.dl, a.dl),
                      (g, turn(f)), (p, u[:, perm]), (w, (rot.T @ tensor @ rot).diagonal(dim1=1, dim2=2))]:
        torch.testing.assert_close(x, target, atol=2e-10, rtol=2e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("amp,tol", [(False, 1e-5), (True, 6e-4)])
def test_cuda_graph_stream_refreshes_inputs_and_preserves_blocks(tmp_path, amp, tol):
    from tools.liquid.v70_eval import load_any_simulator

    model = pw.PhaseOperator(pw.PhaseConfig(hidden=16, multi_law=True, amp_bf16=amp))
    path = tmp_path / f"operator_{amp}.pt"
    torch.save(dict(version=model.version, config=asdict(model.cfg), model=model.state_dict()), path)
    model, captured = load_any_simulator(path, "cuda")
    eager = pw.PhaseSimulator(model, graphs=False)
    previous_graph = None
    for i in range(2):
        q = torch.rand(1, 17, 16, 3, device="cuda")*12
        prefix = q, torch.randn_like(q), 12.
        args = dict(steps=5, chunk=2, seed=3+i, types=torch.randint(2, (16,), device="cuda"),
                    protocol=pw.ProtocolControl(mode=2-i, temp_start=300., temp_end=350.+i*100))
        y = captured(*prefix, **args)
        assert captured.graph is not None
        if previous_graph is not None:
            assert captured.graph is previous_graph
        previous_graph = captured.graph
        x = eager(*prefix, **args)
        torch.testing.assert_close(y, x, rtol=tol, atol=tol)
        assert all(t.dtype == torch.float32 for t in y)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_spread_replay_matches_eager_gradients_with_two_live_losses():
    m = pw.PhaseOperator(pw.PhaseConfig(hidden=16, multi_law=True)).cuda()
    q = torch.rand(2, 16, 3, device="cuda")*12
    p = experiment.HOLD.features(2, device="cuda")
    s = m.initialize(q, torch.randn_like(q), 12., protocol=p)
    z = torch.randn(2, m.cfg.z_law_dim, device="cuda", requires_grad=True)
    # Keep an ordinary trajectory graph alive while capturing the same parameters.
    end = m.step(s, p, z_law=z, substeps=2)
    states = [s, s._replace(v=s.v*1.3, length=.97*s.length)]
    draws = [m.predict_noise_spread(x, p, z) for x in states]
    assert m._spread_graph is not None
    eager = [m._noise_spread(x, p, z) for x in states]
    torch.testing.assert_close(draws, eager)
    params = z, m.field.sigma_v.weight, m.bath.weight, m.box.weight

    def gradients(values):
        return torch.autograd.grad(sum(t.sum() for pair in values for t in pair), params)

    expected, actual = gradients(eager), gradients(draws)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=1e-5)
    assert all(t.isfinite().all() and t.norm() > 0 for t in actual)
    end.v.square().mean().backward()
    assert m.field.read.weight.grad.norm() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_training_bank_residency_and_vectorized_windows(monkeypatch):
    data = {key: torch.randn(3, 21, *shape) for key, shape in
            (("q", (8, 3)), ("v", (8, 3)), ("box", (3,)))}
    size = sum(t.nbytes for t in data.values())
    device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (4*size, 10*size))
    assert experiment._training_bank(data, device) is data
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (4*size+1, 10*size))
    bank = experiment._training_bank(data, device)
    assert all(t.is_cuda for t in bank.values()) and not data["q"].is_cuda
    rows = torch.tensor([2, 0, 2], device=device)
    times = torch.tensor([1, 2, 0], device=device)[:, None]+torch.arange(19, device=device)
    batch = experiment.frames(bank, rows[:, None], times, device)
    for t, src in zip(batch, data.values()):
        torch.testing.assert_close(t.cpu(), torch.stack((src[2, 1:20], src[0, 2:], src[2, :19])))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype,amp", [(torch.float32, True), (torch.float32, False), (torch.float64, True)])
def test_cuda_amp_is_local_to_mlps(dtype, amp):
    m = pw.PhaseOperator(pw.PhaseConfig(hidden=16, amp_bf16=amp)).to("cuda", dtype)
    q = torch.rand(2, 16, 3, device="cuda", dtype=dtype)*12
    state = m.initialize(q, torch.randn_like(q), 12.)
    seen = []
    m.field.second.register_forward_hook(lambda _, args, out: seen.append(out.dtype))
    result = m.step(state)
    assert set(seen) == {torch.bfloat16 if amp and dtype == torch.float32 else dtype}
    assert all(t.dtype == dtype for t in result if t is not None)
    result.v.square().mean().backward()
    assert torch.isfinite(m.field.read.weight.grad).all()


def test_scalar_and_polar_memory_from_prefix_and_causal_update():
    model = pw.PhaseOperator().double()
    q = torch.rand(2, 17, 7, 3, dtype=torch.double)*2
    v = torch.randn_like(q)
    rot = torch.linalg.qr(torch.randn(3, 3, dtype=q.dtype)).Q
    rot[:, 0].neg_()
    a = model.initialize(q, v, 12.)
    b = model.initialize(q @ rot+6., v @ rot, 12.)
    assert a.m.shape == (2, 7, 28)
    assert a.m[..., :16].std() > 0
    polar = a.m[..., 16:].unflatten(-1, (4, 3))
    assert 0 < polar.norm(dim=-1).min() and polar.norm(dim=-1).max() < 1
    torch.testing.assert_close(b.m[..., :16], a.m[..., :16])
    torch.testing.assert_close(b.m[..., 16:].view_as(polar), polar @ rot)
    # Changing early velocities while holding the final frame and v_ref fixed
    # must affect both kinds of memory.
    prefix = v.clone()
    prefix[:, 1:4] *= 2.
    c = model.initialize(q, prefix, 12.)
    for sl in (slice(16), slice(16, 28)):
        assert not torch.allclose(c.m[..., sl], a.m[..., sl])
    a.m.retain_grad()
    drift = model.field(a, q.new_zeros(2, 8))
    drift.dissipative.square().mean().backward()
    for sl in (slice(16), slice(16, 28)):
        assert not torch.allclose(drift.memory[..., sl], a.m[..., sl])
        assert a.m.grad[..., sl].norm() > 0


@pytest.mark.parametrize("channel", [1, 7])
@torch.no_grad()
def test_transverse_three_body_force_and_virial(channel):
    model = pw.PhaseOperator().double()
    q = torch.tensor([[[2., 2., 2.], [5., 2., 2.], [2., 6., 2.]]], dtype=torch.double)
    s = model.initialize(q, torch.ones_like(q), 12.)
    # Excite one multipole on just the directed 0 -> 1 edge. The third
    # particle supplies a perpendicular component to both endpoint moments.
    field = model.field
    field.log_core.fill_(-100.)
    field.first.weight.zero_()
    field.first.bias[24] = 1.
    idx = geometry(s.q, model.cfg)[0]

    def isolate(_, args, out):
        x = torch.zeros_like(out)
        x[:, 0, :, channel] = (idx[:, 0] == 1).to(out)
        return x

    field.read.register_forward_hook(isolate)
    f, _, virial = model.predict_mechanics(s, full_virial=True)
    edge = q[0, 1]-q[0, 0]
    assert f[0, 0, 1] > 1e-4 and abs(f[0, 0] @ edge) < 1e-12
    torch.testing.assert_close(f[0, 1], -f[0, 0])
    assert f.sum(1).abs().max() < 1e-12 and f[0, 2].abs().max() < 1e-12
    torch.testing.assert_close(virial[0], -torch.outer(edge, f[0, 0]))


def test_one_field_shared_by_mechanics_and_every_substep(monkeypatch):
    # A small cap creates asymmetric edge lists. Every directed edge must
    # still scatter equal and opposite impulses, including across boundaries.
    model, s, eps = sample(max_neighbors=3)
    field = model.field
    forces = Mock(wraps=field.conservative_forces)
    search = Mock(wraps=field.skin_graph)
    slow = Mock(wraps=field.slow_rates)
    monkeypatch.setattr(field, "conservative_forces", forces)
    monkeypatch.setattr(field, "skin_graph", search)
    monkeypatch.setattr(field, "slow_rates", slow)
    end = model.step(s, noise=eps)
    assert search.call_count == 4 and forces.call_count == 11 and slow.call_count == 2
    calls = forces.call_args_list
    assert [i for i, c in enumerate(calls) if c.kwargs.get("need_node")] == [0, 10]
    for i, call in enumerate(calls):
        assert call.kwargs["idx"] is calls[3*(i//3)].kwargs["idx"]
        assert search.call_args_list[i//3].args[0] is calls[3*(i//3)].args[0]
    assert slow.call_args_list[1].args[0].m is s.m
    mech = model.predict_mechanics(s)
    assert forces.call_count == 12 and slow.call_count == 2
    assert sum(isinstance(m, pw.InteractionField) for m in model.modules()) == 1
    changed = s._replace(v=7*s.v, v_ref=s.v_ref*11, m=torch.randn_like(s.m), dl=s.dl+3.)
    for a, b in zip(mech, model.predict_mechanics(changed)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    strained = model.predict_mechanics(s._replace(l_ref=s.l_ref*1.04))
    assert not torch.allclose(mech[0], strained[0])
    assert mech[0].norm() > 0
    assert mech[0].sum(1).abs().max() < 1e-12
    assert (end.v-s.v).sum(1).abs().max() < 1e-12
    drift = model.field(s, s.q.new_zeros(len(s.q), 8))
    torch.testing.assert_close(drift.conservative*s.v_ref*s.force_scale, mech[0])
    trace = mech[2].sum(-1, keepdim=True)/s.force_scale[:, 0]
    torch.testing.assert_close(drift.pressure[:, -1:], trace/(s.q.size(1)*s.v_ref[:, 0].square()))
    assert drift.pressure[:, :-1].norm() > 0 and trace.norm() > 0
    assert drift.dissipative.sum(1).abs().max() < 1e-12
    assert drift.dissipative.norm(dim=-1).max() < 2
    assert model.operator_step_ps.item() == .1 and model.cfg.timing(16)["forecast_ps"] == 1.6
    assert model.cfg.timing(6)["history_ps"] == 1.6 and model.cfg.timing(6)["substep_ps"] == .01


@pytest.mark.parametrize("memory", [False, True])
@torch.no_grad()
def test_two_independent_outer_kicks_and_memory(memory):
    model, s, eps = sample(use_memory=memory)
    p = pw.ProtocolControl(mode=0)
    # Isolate the exact projected noise by removing deterministic acceleration and drag.
    field = model.field
    field.read.weight[:13].zero_()
    field.log_core.fill_(-1000.)
    field.local.weight[:5].zero_()
    field.local.bias[0] = -1000.
    field.sigma_v.weight.zero_()
    sigma = torch.nn.functional.softplus(field.sigma_v.bias)
    assert .006 < sigma < .014
    a, b = (.05**.5*sigma*pw.model.center(e) for e in eps[:, :-1].chunk(2, -1))
    end = model.step(s, p, noise=eps)
    delta = .1*s.v_ref*(s.v+a)/s.length
    torch.testing.assert_close(image(end.q-s.q-delta), torch.zeros_like(s.q), atol=1e-14, rtol=0)
    torch.testing.assert_close(end.v, s.v+a+b, atol=1e-14, rtol=0)
    torch.testing.assert_close(end.length, s.length)
    assert bool(end.m.any()) == memory
    assert s.m.shape == end.m.shape == (*s.q.shape[:2], 28)
    if not memory:
        other = model.step(s._replace(m=torch.randn_like(s.m)), p, noise=eps)
        assert not other.m.any()
        torch.testing.assert_close(end.v, other.v)


@torch.no_grad()
def test_conservative_reversibility_and_skin_reuse():
    model, s, eps = sample(use_memory=False)
    model.field.local.weight.zero_()
    model.field.local.bias[0] = -1000.
    p = pw.ProtocolControl(mode=0)
    end = model.step(s, p, noise=eps*0)
    reverse = model.step(end._replace(v=-end.v), p, noise=eps*0)
    torch.testing.assert_close(image(reverse.q-s.q), torch.zeros_like(s.q), atol=1e-13, rtol=0)
    torch.testing.assert_close(reverse.v, -s.v, atol=1e-12, rtol=0)
    fresh = pw.PhaseOperator(pw.PhaseConfig(hidden=16, skin_rebuild=1, use_memory=False)).double()
    fresh.load_state_dict(model.state_dict())
    torch.testing.assert_close(end, fresh.step(s, p, noise=eps*0), atol=1e-12, rtol=0)


@pytest.mark.skipif(not graph.HAS_TRITON or not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_triton_radius_matches_cell_list_and_overflow_fallback(monkeypatch):
    q = torch.rand(2, 513, 3)
    q[:, 0] = q.new_tensor([.999, .25, .75])
    q[:, 1] = q.new_tensor([.001, .25, .75])
    reference = graph.cell_list
    calls = Mock(wraps=reference)
    monkeypatch.setattr(graph, "cell_list", calls)
    for k in (80, 57, 3):
        expected = reference(q, 1.6, k, whole_shells=True)
        actual = graph.radius_graph(q.cuda(), 1.6, k, check_overflow=True)
        assert calls.call_count == int(k == 3)
        torch.testing.assert_close(actual.cpu(), expected)
        torch.testing.assert_close(actual, reference(q.cuda(), 1.6, k, whole_shells=True))
    # Equal-distance ties at capacity must keep the reference's whole shells.
    lattice = torch.cartesian_prod(*[torch.arange(5.)]*3)[None]/5
    ids = graph.radius_graph(lattice.cuda(), 1.6, 3, check_overflow=True)
    torch.testing.assert_close(ids.cpu(), reference(lattice, 1.6, 3, whole_shells=True))
    calls.reset_mock()
    q_gpu = q.cuda()
    graph.radius_graph(q_gpu, 1.6, 57)
    graph.radius_graph(q_gpu, 1.6, 3)
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured):
        # A tensor truth test would break capture.
        fast = graph.radius_graph(q_gpu, 1.6, 57)
        graph.radius_graph(q_gpu, 1.6, 3)
    captured.replay()
    assert not calls.called
    torch.testing.assert_close(fast.cpu(), reference(q, 1.6, 57, whole_shells=True))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_neighbor_ranks_dense_and_isolated(device):
    q = torch.rand(2, 109, 3, device=device)*.15
    q[:, 0] = .7
    expected = image(q[:, :, None]-q[:, None]).norm(dim=-1)*109**(1/3)
    expected.diagonal(dim1=1, dim2=2).fill_(torch.inf)
    expected = expected.topk(12, largest=False).values.sort(1).values
    torch.testing.assert_close(pw.objectives._neighbors(q, pw.PhaseConfig()), expected)


def test_cached_geometry_is_c2_at_physical_cutoff_under_strain():
    # 216 atoms give a local distance scale of six. Use the actual floating
    # point distance as cutoff so that the equality case is exercised exactly.
    q = torch.zeros(1, 216, 3, dtype=torch.double)
    q[0, 1, 0] = .34
    q.requires_grad_()
    idx = (torch.arange(216)+1).remainder(216).view(1, 216, 1)
    cutoff = float(q[0, 1, 0].detach()*216**(1/3))
    scale = q.new_tensor([[[.95]]])
    dr, r, w, basis = graph.geometry_from_idx(q, idx, cutoff, scale)
    assert all(x.dtype == q.dtype for x in (dr, r, w, basis))
    torch.testing.assert_close(basis, radial_basis(r*scale[:, None], cutoff))
    assert r[0, 0].item() == cutoff and w[0, 0].item() == 0.
    grad = torch.autograd.grad(w[0, 0], q, create_graph=True)[0]
    hess = torch.autograd.grad(grad[0, 1, 0], q)[0]
    assert not grad.any() and not hess.any()
    for factor, active in ((1.01, False), (.99, True)):
        weight = graph.geometry_from_idx(q*factor, idx, cutoff, scale)[2]
        assert bool(weight[0, 0] > 0) == active


@pytest.mark.parametrize("n", [27, 343, 16384])
def test_periodic_cell_list_vs_brute_force(n):
    cfg = pw.PhaseConfig()
    x = torch.rand(2, n, 3, dtype=torch.double)
    x[:, :2, 0] = x.new_tensor([.998, .002])
    x[:, 1, 1:] = x[:, 0, 1:]
    idx, dr, r, w = geometry(x, cfg)
    rows = torch.arange(n) if n < 1000 else torch.arange(20)
    brute = image(x[:, None]-x[:, rows, None])*n**(1/3)
    dist = brute.norm(dim=-1)
    dist[:, rows, rows] = torch.inf
    values, order = dist.topk(min(n, cfg.max_neighbors), largest=False)
    expected = torch.where(values < cfg.cutoff, order, rows[None, :, None])
    torch.testing.assert_close(idx[:, rows], expected)
    torch.testing.assert_close(dr[:, rows], brute.gather(2, expected[..., None].expand(-1, -1, -1, 3)))
    torch.testing.assert_close(dr.norm(dim=-1, keepdim=True), r)
    t = r[:, rows, :, 0]/cfg.cutoff
    torch.testing.assert_close(w[:, rows, :, 0], (values < cfg.cutoff)*(1-t)**3*(1+3*t+6*t*t))
    bands = radial_basis(r[:, rows], cfg.cutoff)
    assert bands.size(-1) == 17 and bands.isfinite().all()


@torch.no_grad()
def test_symmetric_neighbor_cap_does_not_select_tied_labels():
    model = pw.PhaseOperator(pw.PhaseConfig(max_neighbors=3)).double()
    axes = torch.eye(3, dtype=torch.double)
    x = torch.cat((axes[:1]*0, axes, -axes))[None]+2
    s = model.initialize(x, torch.randn_like(x), 4.)
    perm = torch.tensor([2, 1, 5, 0, 3, 6, 4])
    f = model.predict_mechanics(s)[0]
    other = model.predict_mechanics(s._replace(q=s.q[:, perm]))[0]
    torch.testing.assert_close(other, f[:, perm])


@torch.no_grad()
def test_second_order_convergence_with_bath_and_incremental_box():
    model = pw.PhaseOperator(pw.PhaseConfig(hidden=16)).double()
    model.box.weight[0, -1] = .05
    model.box.bias[0] = .15
    q = torch.cartesian_prod(*[torch.arange(3, dtype=torch.double)]*3)[None]*3+.6
    s = model.initialize(q, torch.randn_like(q), 9.)
    s = s._replace(length=1.04*s.length, v=1.1*s.v)

    def forecast(n):
        op = pw.PhaseOperator(pw.PhaseConfig(hidden=16, substeps=n)).double()
        op.load_state_dict(model.state_dict())
        end = op.step(s, noise=q.new_zeros(1, q.size(1)+1, op.noise_width))
        return torch.cat([x.flatten() for x in (end.q, end.v, end.m, end.length)])

    reference = forecast(64)
    errors = [(forecast(n)-reference).norm() for n in (5, 10, 20)]
    for coarse, fine in zip(errors, errors[1:]):
        assert 3.5 < coarse/fine < 5


@torch.no_grad()
def test_first_local_rates_are_independent_of_neighbor_velocities(monkeypatch):
    model, s, _ = sample()
    s = s._replace(m=torch.randn_like(s.m))
    rates, seen = model.field.rates, []

    def observe(*args):
        result = rates(*args)
        seen.append(result)
        return result

    monkeypatch.setattr(model.field, "rates", observe)
    changed = s.v.clone()
    changed[:, 1:] = 5*torch.randn_like(changed[:, 1:])
    for v in (s.v, changed):
        model.field(s._replace(v=v), s.q.new_zeros(len(s.q), 8))
    # Inspect the local rate before global momentum projection.
    assert len(seen) == 2
    for original, perturbed in zip(*seen):
        torch.testing.assert_close(original[:, 0], perturbed[:, 0], atol=0, rtol=0)
        assert not torch.allclose(original[:, 1:], perturbed[:, 1:])


@torch.no_grad()
def test_maxwellian_neighbor_velocity_correlation():
    model = pw.PhaseOperator(pw.PhaseConfig(max_neighbors=32))
    v = torch.randn(12, 125, 3)
    x = torch.cartesian_prod(*[torch.arange(5.)]*3)[None]+torch.randn_like(v)*.035
    s = model.initialize(x, v, 5.)
    end = model.step(s)
    idx, _, _, w = geometry(s.q, model.cfg)

    def correlation(u):
        nbr = gather(u, idx)
        local = u[:, :, None]
        return 2*(local*nbr*w).sum()/((local.square()+nbr.square())*w).sum()

    # Keep the original neighbors fixed to isolate recoil from particle exchange.
    assert abs(correlation(end.v)) < .015
    assert abs(correlation(end.v)-correlation(s.v)) < .005


@torch.no_grad()
def test_dimensionless_temperature_and_velocity_rescaling():
    m = pw.PhaseOperator(pw.PhaseConfig(multi_law=True)).double()
    q = torch.rand(2, 17, 7, 3, dtype=torch.double)*12
    v = torch.randn_like(q)
    start = q.new_tensor([300., 700.])
    p = pw.ProtocolControl(mode=1, temp_start=start, temp_end=start*1.5, tau_t=.2, p_target=2.)
    scaled = p._replace(temp_start=start*5, temp_end=start*7.5)
    hot = v*5**.5
    a = m.initialize(q, v, 12., protocol=p)
    packed = scaled.features(2, dtype=q.dtype)
    b = m.initialize(q, hot, 12., protocol=packed)
    packed[:, 4] = 1.  # Reusing a protocol buffer must not change the stored prefix.
    assert a.t_ref.shape == (2, 1)
    torch.testing.assert_close(a.t_ref[:, 0], start)
    torch.testing.assert_close(b.select([1, 0]).detach().t_ref, 5*a.t_ref.flip(0))
    torch.testing.assert_close(a.v, b.v)
    torch.testing.assert_close(a.m, b.m)
    torch.testing.assert_close(a.v_ref*5**.5, b.v_ref)
    assert m.initialize(q, v, 12.).t_ref.eq(1.).all()
    z = m.encode_law(q, v, 12., p)
    torch.testing.assert_close(z, m.encode_law(q, hot, 12., scaled))

    # Test the dimensionless controls and thermostat at fixed reduced state.
    # Physical drift distances still scale with the physical velocity.
    seen = []
    m.E_env.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    eps = q.new_zeros(2, 8, m.noise_width)
    summary = q.new_zeros(2, m.box.in_features)
    results = []
    for state, control in ((a, p), (b, scaled)):
        ctrl = control.features(2, dtype=q.dtype)
        m.step(state, ctrl, eps, z)
        results.append(m._reservoirs(state, state.v, summary, ctrl, z, eps[:, -1], .025))
    expected = q.new_tensor([0., 1., 0., 0., 0., 0., 0., 0.]).repeat(2, 1)
    expected[:, [3, 4, 6, 7]] = q.new_tensor([1.5, 1.5, 2., 5.]).log()
    expected[:, 5] = q.new_tensor(2.).asinh()
    for features in seen:
        torch.testing.assert_close(features, expected)
    torch.testing.assert_close(results[0], results[1])


@torch.no_grad()
def test_thermal_shock_uses_fixed_prefix_temperature():
    model, base, _ = sample()
    s = model.initialize(*pw.state_to_physical(base), protocol=pw.ProtocolControl(temp_start=400.))
    # New holds have no internal ramp, but differ from the original prefix.
    p = pw.ProtocolControl(temp_start=[200., 800.]).features(2, dtype=s.q.dtype)
    out, _ = model._reservoirs(s, s.v, s.v.new_zeros(2, model.box.in_features), p, None, s.v.new_zeros(2, 2), .1)
    kinetic = out.square().mean((1, 2))
    decay = 1-s.v.new_tensor(-1.).exp()
    torch.testing.assert_close(kinetic, s.v.new_tensor([.5, 2.])**decay)
    assert kinetic[0] < 1 < kinetic[1]
    assert model.step(s, p).t_ref.eq(400.).all()


@torch.no_grad()
def test_unbiased_bath_and_stress_driven_clamped_box():
    model, s, _ = sample(substeps=1)
    p = pw.ProtocolControl().features(2, dtype=s.q.dtype)
    s = s._replace(length=s.l_ref*s.q.new_tensor([.05, -.05]).view(2, 1, 1).exp())
    noise = s.q.new_zeros(2, 2)
    summary = torch.randn(2, model.box.in_features, dtype=s.q.dtype)
    model.bath.weight.normal_()
    model.bath.bias.fill_(1.)
    model.box.weight.zero_()
    model.box.weight[0, 16] = .25
    model.box.weight[0, -1] = .5
    summary[:, 16:] = 0

    def update():
        return model._reservoirs(s, s.v, summary, p, None, noise, pw.STEP_PS)

    # Arbitrary bath outputs cannot move an equilibrium kinetic temperature.
    velocity, length = update()
    torch.testing.assert_close(velocity, s.v)
    torch.testing.assert_close(length, s.length, rtol=0, atol=0)
    # Equal structural and mechanical signals give the same *increment* at either strain.
    summary[0, 16], summary[1, -1] = 2., 1.
    dl = (update()[1]/s.length).log()
    torch.testing.assert_close(dl, torch.ones_like(dl)*2.5*model.s_dl*s.q.new_tensor(.5).tanh())
    noise[:, 1] = noise.new_tensor([100., -100.])
    strain = (update()[1]/s.l_ref).log().flatten()
    torch.testing.assert_close(strain, s.q.new_tensor([.10, -.10]))


@torch.no_grad()
def test_bath_and_box_variance_scale_as_inverse_population():
    model = pw.PhaseOperator()
    # Hold the conditioning summary fixed and use common random numbers to
    # isolate global innovations from local force and Maxwell sampling errors.
    draws = 1024
    eps = torch.randn(draws, 3)
    p = pw.ProtocolControl().features(draws)
    variances = []
    for n in (64, 512):
        v = torch.randn(1, n, 3)
        v -= v.mean(1, True)
        s = model.initialize(torch.rand_like(v), v, 1.).select(torch.zeros(draws, dtype=torch.long))
        summary = torch.zeros(draws, model.box.in_features)
        out, length = model._reservoirs(s, s.v, summary, p, None, eps, .025)
        variances.append(torch.stack((out.square().mean((1, 2)).var(), length.log().var())))
        hot, high = model._reservoirs(s._replace(length=s.length*1.1), s.v*2, summary, p, None, eps*0, .025)
        assert 1 < hot.square().mean() < 4
        torch.testing.assert_close(high, s.length*1.1, rtol=0, atol=0)
    assert variances[0].min() > 0
    torch.testing.assert_close(variances[0]/variances[1], torch.full((2,), 8.), rtol=.03, atol=0)


class Ballistic:
    """Minimal restart engine with known clock, no stochastic innovations."""
    def __init__(self, material, atoms, batches, device, seed):
        self.elapsed_steps = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def set_state(self, q, v, box, types=None):
        self.q, self.v, self.box = q, v, box

    def step_block(self, n, dt, **controls):
        self.q = (self.q+self.v*n*dt) % self.box[:, None]
        self.elapsed_steps += n

    def get_state(self):
        return dict(q=self.q, v=self.v, box=self.box)

    def eval_forces(self):
        raise AssertionError("Raw and continuation arms must never request force labels")


@torch.no_grad()
def test_synchronized_twenty_fs_probe_and_full_clock():
    class Tracked(Ballistic):
        events = []

        def __enter__(self):
            self.events.append("open")
            return self

        def set_state(self, *args):
            self.events.append("restart")
            super().set_state(*args)

        def step_block(self, n, dt, **controls):
            self.events.append((n, dt, controls["ramp_offset"], controls["total_ramp_steps"]))
            super().step_block(n, dt, **controls)

    m, s, eps = sample(n=8, use_memory=False)
    m.field.read.weight.zero_()
    m.field.log_core.fill_(-1000.)
    m.field.local.weight.zero_()
    m.field.local.bias[0] = -1000.
    p = pw.ProtocolControl(mode=0)
    md = pw.FastEAMOracle(engine=Tracked)
    inputs = pw.state_to_physical(s)
    forks = md.branch_short(*inputs, p, replicas=2, probe_substeps=2)
    assert Tracked.events == ["open", "restart", (20, .001, 0, 100), (80, .001, 20, 100)]
    assert forks.valid.all() and forks.mechanics is None
    assert forks.time_ps.tolist() == [0., .1] and forks.probe_time_ps.tolist() == [0., .02]
    for k, path in ((2, forks.probe_path), (10, forks.path)):
        end = m.step(s, p, eps*0, substeps=k)
        expected = pw.state_path([s, end])
        torch.testing.assert_close(path.select(slice(None, None, 2)), expected, atol=1e-14, rtol=0)
        torch.testing.assert_close(path.select(slice(1, None, 2)), expected, atol=1e-14, rtol=0)
    plain = md.branch_short(*inputs, p)
    assert plain.probe_path is None and plain.probe_time_ps is None
    torch.testing.assert_close(plain.path, forks.path)
    with pytest.raises(ValueError, match="MD tick"):
        md.branch_short(*inputs, p, probe_substeps=1, substeps_per_01ps=3)
    for k in (0, 11):
        with pytest.raises(ValueError, match="substep"):
            m.step(s, p, eps, substeps=k)


def test_draw_major_loss_and_scaled_probe_mean(monkeypatch):
    m, s, eps = sample(n=8, multi_law=True)
    p = pw.ProtocolControl(mode=0, temp_start=[310., 690.])
    z = torch.randn(2, 16, dtype=s.q.dtype)*.1
    noise = s.q.new_empty(2, 3, *eps.shape).normal_()
    truth = pw.state_path([s]*4).detach()
    base = pw.state_path([s, m.step(s, p, eps*0, z, substeps=2)]).detach()
    # Synthetic offsets give normalized mean errors 1 and 2 at t = 20 fs.
    q, v = base.q.clone(), base.v.clone()
    q[:, 1] += .04/base.length[:, 1]
    v[:, 1] += .8
    probe = base._replace(q=q, v=v)
    m.eval()
    scales = (.1, 1., .01)
    kwargs = dict(paired=truth, noise=noise, checkpointed=False)
    initial = pw.phase_loss(m, s, truth, scales, p, z, **kwargs)
    step = Mock(wraps=m.step)
    spread = Mock(wraps=m.predict_noise_spread)
    monkeypatch.setattr(m, "step", step)
    monkeypatch.setattr(m, "predict_noise_spread", spread)
    loss = pw.phase_loss(m, s, truth, scales, p, z, probe_target=probe, probe_paired=base, **kwargs)
    torch.testing.assert_close(loss-initial, loss.new_tensor(1.))
    assert spread.call_count == 1
    assert [len(call.args[0].q) for call in step.call_args_list] == [2, 4, 4, 4, 2]
    for i, call in enumerate(step.call_args_list[1:4]):
        torch.testing.assert_close(call.args[1], p.features(2, dtype=s.q.dtype).repeat(2, 1))
        torch.testing.assert_close(call.args[2], noise[:, i].flatten(0, 1))
        torch.testing.assert_close(call.args[3], z.repeat(2, 1))
    assert step.call_args.kwargs["substeps"] == 2 and not step.call_args.args[2].any()
    loss.backward()
    assert m.field.read.weight.grad[:13].norm() > 0


def test_noisy_restart_fits_projected_kick_spread():
    class Noisy(Ballistic):
        def step_block(self, n, dt, **controls):
            v = torch.from_numpy(self.v)
            ref = v.square().mean((1, 2), keepdim=True).sqrt()
            kicks = [.04*.05**.5*ref*pw.model.center(torch.randn_like(v)) for _ in range(2)]
            self.v = (v+kicks[0]).numpy()
            super().step_block(n, dt, **controls)
            self.v = (v+kicks[0]+kicks[1]).numpy()

    m, s, _ = sample(n=8, substeps=2)
    p = pw.ProtocolControl(mode=0)
    forks = pw.FastEAMOracle(engine=Noisy).branch_short(*pw.state_to_physical(s), p, replicas=16)
    assert forks.valid.all()
    a, b = [forks.path.select(slice(i, None, 2)) for i in range(2)]
    s = s.detach().select(torch.arange(2).repeat_interleave(8))
    m.requires_grad_(False)
    head = m.field.sigma_v
    head.weight.zero_()
    head.bias.requires_grad_(True)
    optimizer = torch.optim.Adam([head.bias], lr=.09)
    obs = _spread(_coherent(a, (1., 1.), 1), _coherent(b, (1., 1.), 1))
    for _ in range(36):
        optimizer.zero_grad()
        pw.phase_loss(m, s, a, (.1, 1., .01), p, paired=b, checkpointed=False).backward()
        optimizer.step()
    micro, macro = m.predict_noise_spread(s, p)
    assert not macro.any()
    torch.testing.assert_close(micro.mean(0), obs.mean(0), atol=0, rtol=.15)
    assert torch.nn.functional.softplus(head.bias).item() == pytest.approx(.04, rel=.15)


def test_closed_form_bath_box_and_local_spread(monkeypatch):
    m, s, _ = sample(n=8)
    m.requires_grad_(False)
    m.bath.weight.zero_()
    m.box.weight.zero_()
    m.field.sigma_v.weight.zero_()
    s = s.detach()
    # Equilibrium baths have log K variance 2*(1-exp(-2))/(3N) after 0.1 ps.
    calls = Mock(wraps=m.field.forward)
    monkeypatch.setattr(m.field, "forward", calls)
    local, macro = m.predict_noise_spread(s)
    assert calls.call_count == 1
    std = ((1-s.q.new_tensor(-2.).exp())/12).sqrt()
    kinetic = 2*(std.square()/2).exp()*torch.erf(std/2)
    torch.testing.assert_close(macro[:, 0], kinetic.expand(2))
    torch.testing.assert_close(macro[:, 1], (m.s_dl_fluct*(4/(8*torch.pi))**.5).expand(2))
    projected, disabled = m.predict_noise_spread(s, pw.ProtocolControl(mode=0))
    assert not disabled.any() and (local > projected).all()
    sig = torch.nn.functional.softplus(m.field.sigma_v.bias)
    expected = s.v_ref[:, 0]*sig*(7/8)**.5*s.q.new_tensor([.001**.5, .2**.5])
    torch.testing.assert_close(projected, expected)


def test_oracle_prechecks_before_native_restart():
    class Checked(Ballistic):
        sizes = []

        def set_state(self, q, v, box, types=None):
            assert (box > 8).all() and (q[:, 1, 0] == 3.).all()
            self.sizes.append(len(q))
            super().set_state(q, v, box, types)

    q = torch.zeros(6, 2, 3)
    q[:, 1, 0] = torch.tensor([3., 3., 1.34, 10.7, 3., 3.])
    length = torch.tensor([8., 7., 12., 12., float("nan"), 12.])
    result = pw.FastEAMOracle(engine=Checked).branch_short(q, q*0, length, experiment.HOLD)
    assert Checked.sizes == [2]
    assert result.valid.tolist() == [False]*10+[True, True]
    assert all("box" in result.errors[i] for i in [0, 1, 2, 3, 8, 9])
    assert all("contact" in result.errors[i] for i in range(4, 8))
    assert all(x.isfinite().all() for x in result.path)


def test_handoff_and_bank_temperature_references():
    m, s, _ = sample()
    _, protocols, features = experiment.conditions(dict(q=s.q, temp_K=[350., 650.]))
    origin = m.initialize(*pw.state_to_physical(s), protocol=features)
    torch.testing.assert_close(origin.t_ref[:, 0], s.q.new_tensor([350., 650.]))
    pair = pw.FastEAMOracle(engine=Ballistic).paired_continuation(
        origin.select([1]), m, protocols[1], b_steps=1, r_steps=1, null=True)
    assert pair.valid.all() and pair.state_a.t_ref.item() == pair.state_b.t_ref.item() == 650.


def test_oracle_speed_and_nonfinite_postchecks():
    class Unstable(Ballistic):
        def step_block(self, *args, **kwargs):
            super().step_block(*args, **kwargs)
            self.v = self.v.copy()
            self.v[:, :, 0] = torch.tensor([6., 6.1, 12., 12.1, 0., 0., 0.])[:, None].numpy()
            self.q[4, 0, 2] = float("nan")

        def eval_forces(self):
            force = self.v.copy()
            force[6 if self.elapsed_steps else 5, 0, 0] = float("inf")
            return force, self.v.sum((1, 2)), self.v.sum(1)

    q = torch.zeros(7, 2, 3)
    q[:, 1, 0] = 3.
    v = torch.zeros_like(q)
    v[2:4, :, 0] = 2.
    forks = pw.FastEAMOracle(engine=Unstable).branch_short(q, v, 12., experiment.HOLD,
                                                          replicas=1, greybox=True)
    assert forks.valid.tolist() == [True, False, True, False, False, False, False]
    assert all("speed" in forks.errors[i] for i in [1, 3])
    assert all("nonfinite" in forks.errors[i] for i in [4, 5, 6])
    assert all(x.isfinite().all() for x in (*forks.path, *forks.mechanics))
    torch.testing.assert_close(forks.mechanics[0][2], v[2])


def test_paired_aleatoric_calibration_with_wrong_drift():
    model, s, eps = sample(n=8)
    s = s.detach()
    p = pw.ProtocolControl(mode=0)
    forks = pw.FastEAMOracle(engine=Ballistic).branch_short(*pw.state_to_physical(s), p, replicas=2)
    assert forks.valid.all() and forks.mechanics is None
    assert forks.time_ps.tolist() == [0., .1]
    a, b = [forks.path.select(slice(i, None, 2)) for i in range(2)]
    torch.testing.assert_close(a.v, b.v)
    torch.testing.assert_close(a.v[:, 0], s.v*s.v_ref)
    # Freeze all drift parameters, so a force error cannot be fitted away.
    model.requires_grad_(False)
    model.field.sigma_v.requires_grad_(True)
    optimizer = torch.optim.Adam(model.field.sigma_v.parameters(), lr=.08)

    @torch.no_grad()
    def probe():
        x, y = [model.step(s, p, noise=e) for e in (eps, -eps)]
        return (x.v-y.v).norm()

    initial = probe()
    for _ in range(20):
        optimizer.zero_grad()
        loss = pw.phase_loss(model, s, a, (.1, 1., .01), p, paired=b, checkpointed=False)
        loss.backward()
        optimizer.step()
    assert 0 < probe() < .12*initial
    assert (model.step(s, p, noise=eps*0).v-s.v).norm() > .01


@pytest.mark.parametrize("checkpointed", [False, True])
def test_noise_scale_gradients_only_from_one_step_calibration(checkpointed):
    model, s, _ = sample(n=8, substeps=2)
    s = s.detach()
    scales = (.1, 1., .01)
    noise = s.q.new_empty(2, 4, len(s.q), 9, model.noise_width).normal_()

    def draw(eps, calibrate_noise):
        steps = 1 if calibrate_noise else 4
        states = model.rollout(s, steps, noise=eps, checkpointed=checkpointed, calibrate_noise=calibrate_noise)
        return pw.state_path([s, *states])

    a, b = [draw(eps, False) for eps in noise]
    target = pw.state_path([s]*5)
    pw.collective_energy_score(a, b, target, scales, s.v_ref).backward()
    assert model.field.read.weight.grad[:13].norm() > 0
    for param in model.field.sigma_v.parameters():
        assert param.grad is None or not param.grad.any()
    for head in (model.bath, model.box):
        assert head.weight.grad[0].norm() > 0
        assert not head.weight.grad[-1].any() and not head.bias.grad[-1]

    def noise_grads():
        return [param.grad[-1].clone() for head in (model.field.sigma_v, model.bath, model.box)
                for param in (head.weight, head.bias)]

    model.zero_grad(set_to_none=True)
    a1, b1 = [draw(eps, True) for eps in noise]
    for full, short in ((a, a1), (b, b1)):
        torch.testing.assert_close(full.select((slice(None), slice(2))), short)
    local, global_spread = model.predict_noise_spread(s)
    micro = local/s.q.new_tensor(scales[:2])
    macro = global_spread/s.q.new_tensor([model.s_dk.item(), scales[2]])
    calibration = .25*((micro-model.aleatoric_spread).abs().mean()+(macro-model.macro_spread_target).abs().mean())
    calibration.backward()
    expected = noise_grads()
    assert all(g.isfinite().all() and g.norm() > 0 for g in expected)
    model.zero_grad(set_to_none=True)
    pw.phase_loss(model, s, target, scales, noise=noise, checkpointed=checkpointed).backward()
    torch.testing.assert_close(noise_grads(), expected)


def test_spread_targets_update_only_on_training_pairs():
    model, s, eps = sample(n=8, substeps=1)
    s = s.detach()
    a, b = [pw.state_path([s, model.step(s, noise=e)]).detach() for e in (eps, -eps)]
    scales = (.1, 1., .01)
    obs = _spread(_coherent(a, scales, 1), _coherent(b, scales, 1)).mean()
    obs_m = _macro_spread(a, b, s.v_ref, scales, model.s_dk).mean(0)
    assert model.aleatoric_spread.item() == pytest.approx(.015)
    torch.testing.assert_close(model.macro_spread_target, s.q.new_full((2,), .02))
    initial = model.aleatoric_spread.clone(), model.macro_spread_target.clone()
    model.eval()
    pw.phase_loss(model, s, a, scales, paired=b)
    model.train()
    with torch.no_grad():
        pw.phase_loss(model, s, a, scales, paired=b)
    archive = pw.phase_loss(model, s, a, scales)
    torch.testing.assert_close((model.aleatoric_spread, model.macro_spread_target), initial)
    paired = pw.phase_loss(model, s, a, scales, paired=b)
    torch.testing.assert_close(model.aleatoric_spread, initial[0].lerp(obs, .2))
    torch.testing.assert_close(model.macro_spread_target, initial[1].lerp(obs_m, .2))
    (archive+paired).backward()


def test_law_prefix_causality_and_exact_absorption():
    m, s, eps = sample(multi_law=True)
    q = torch.rand(2, 20, 14, 3, dtype=torch.double)*5
    v = torch.randn_like(q)
    length = torch.ones(2, 20, 3, dtype=q.dtype)*5
    z = m.encode_law(q, v, length)
    assert z.norm(dim=-1).max() <= m.cfg.z_max
    torch.testing.assert_close((z/.05).round(), z/.05)
    z.sum().backward()
    assert m.E_law.project.weight.grad.norm() > 0
    q[:, 17:], v[:, 17:], length[:, 17:] = 0., 1e6, float("nan")
    codes = z.detach().clone()
    torch.testing.assert_close(codes, m.encode_law(q, v, length))
    before = m.step(s, noise=eps, z_law=codes)
    ref = m.predict_mechanics(s, codes)
    shift = codes.mean(0)
    m.absorb_code_(shift, codes)
    after = m.step(s, noise=eps, z_law=codes)
    torch.testing.assert_close(codes, m.encode_law(q, v, length))
    for a, b in zip((before.q, before.v, before.m, *ref),
                    (after.q, after.v, after.m, *m.predict_mechanics(s, codes))):
        torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-12)
    bits = pw.total_mdl_bits(m, codes)
    assert bits["E_law_bits"] > 0 and bits["total_bits"] > bits["theta_0_bits"] > 0


def test_six_step_checkpointed_gradient_and_continuation():
    m, s, _ = sample(b=1, n=8, multi_law=True)
    z = m.encode_law(*pw.state_to_physical(s))
    critic = pw.ContinuationCritic(m.cfg).double()
    value = pw.ContinuationValue(m.cfg).double()
    path = pw.state_path([s, *m.rollout(s, 6, z_law=z, checkpointed=True)])
    y = pw.state_path([s]*7).detach()
    loss = pw.phase_loss(m, s, y, (.1, 1., .01), z_law=z)
    loss = loss+critic(path).square().mean()+value(s).square().mean()
    loss.backward()
    assert m.field.local.weight.grad[5:].norm() > 0
    for module in (critic, value, m.field, m.E_law, m.history, m.initial_scalars, m.field.local, m.bath, m.box):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads) and sum(g.norm() for g in grads) > 0


def test_all_16_collective_steps_and_atom_permutation_invariance():
    model, s, _ = sample(b=1, n=8)
    path = pw.state_path([s, *model.rollout(s, 16)]).detach()
    truth = pw.state_path([s]*17).detach()
    v = path.v.clone().requires_grad_()
    length = path.length.clone().requires_grad_()
    pred = path._replace(v=v, length=length)
    loss = pw.collective_energy_score(pred, pred, truth, (.1, 1., .01), s.v_ref)
    loss.backward()
    for grad in (v.grad, length.grad):
        assert grad[:, 1:].abs().sum((2, 3)).gt(0).all()
    perm = torch.randperm(path.v.size(2))
    shuffled = path._replace(q=path.q[:, :, perm], v=path.v[:, :, perm])
    error = pw.collective_energy_score(shuffled, shuffled, path, (.1, 1., .01), s.v_ref)
    assert error < 1e-12
    # A sign flip keeps speeds and kinetic energies identical, but changes the VACF.
    for k in range(1, 17):
        v = path.v.clone()
        v[:, k].neg_()
        changed = path._replace(v=v)
        assert pw.collective_energy_score(changed, changed, path, (.1, 1., .01), s.v_ref) > 0


def test_collective_vacf_and_unwrapped_msd_profiles():
    model, s, _ = sample(b=1, n=8)
    times = torch.arange(5, dtype=s.q.dtype).view(1, -1, 1, 1)
    # Cross the periodic seam and reverse velocities at every other lag.
    q = (.95+times*.17).expand(1, 5, 8, 3).remainder(1)
    v = (s.v*s.v_ref)[:, None]*(-1.)**times
    path = pw.Path(q, v, s.length[:, None].expand(1, 5, 1, 1))
    scales = (.5, 1., .01)
    views = list(_collective(path, scales, s.v_ref, model.cfg, model.s_dk))
    lag = times.flatten()[1:]
    vacf = (-1.)**lag
    msd = (.17*12./scales[0])**2*lag
    profiles = [x[0] for x in views if x.shape == (1, 4)]
    assert any(torch.allclose(x, vacf) for x in profiles)
    assert any(torch.allclose(x, msd) for x in profiles)


def test_clock_and_restart_seams():
    frames = 23
    t = torch.arange(frames, dtype=torch.float64)*.1
    data = dict(q=torch.rand(2, frames, 8, 3), v=torch.rand(2, frames, 8, 3),
                box=torch.ones(2, frames, 3), time_ps=t.repeat(2, 1))
    assert experiment.verify_split(data) == 6
    data["time_ps"][1, 17:] += .1
    with pytest.raises(ValueError, match="0.1 ps"):
        experiment.verify_split(data)

    class BrokenClock(Ballistic):
        def step_block(self, *args, **kwargs):
            super().step_block(*args, **kwargs)
            self.elapsed_steps += 1

    _, s, _ = sample()
    with pytest.raises(ValueError, match="clock"):
        pw.FastEAMOracle(engine=BrokenClock).branch_short(*pw.state_to_physical(s), experiment.HOLD)


def test_optimizer_skips_nonfinite_gradient_and_recovers():
    net = torch.nn.Linear(1, 1, bias=False)
    opt = torch.optim.AdamW(net.parameters(), weight_decay=.04)
    before = net.weight.detach().clone()
    row = {}
    # Finite zero loss, singular derivative. Neither Adam state nor decay may advance.
    loss = (net.weight-before).sqrt().sum()
    assert torch.isfinite(loss)
    assert experiment.optimize(loss, net, opt, row) is False
    assert row["skipped_nonfinite"] and net.weight.grad is None and not opt.state
    torch.testing.assert_close(net.weight, before, atol=0, rtol=0)
    assert experiment.optimize(net.weight.sum(), net, opt) is True
    assert not torch.equal(net.weight, before)


def test_default_training_batch_and_decay(monkeypatch):
    monkeypatch.setattr(experiment, "run_bank", lambda args: args)
    args = experiment.main(["run-multitemp", "--bank", "unused", "--out", "unused"])
    assert (not args.multi_law and args.batch == 32 and args.micro_batch == 128
            and args.fork_batch == 4 and args.compile and args.fork_every == 5 and args.mdl_decay == .04)
    clean = experiment.main(["run-clean476", "--bank", "unused", "--out", "unused"])
    assert clean.eval_batch == 64 and clean.probe_substeps == 2 and clean.updates == 500
    assert experiment.main(["run-multitemp", "--bank", "unused", "--out", "unused",
                            "--probe-substeps", "0", "--no-compile"]).probe_substeps == 0


def test_microbatch_exceeding_parents_and_grouped_forks(monkeypatch):
    t = torch.arange(19, dtype=torch.float64)*.1
    grid = torch.cartesian_prod(*[torch.arange(2.)]*3)*5+2
    data = dict(q=grid+torch.rand(2, 19, 8, 3)*.1, v=torch.randn(2, 19, 8, 3),
                box=(12+.01*torch.rand(2, 19, 1)).expand(-1, -1, 3), time_ps=t,
                material=["Al", "Ni"], temp_K=[476., 960.])
    base = pw.PhaseOperator(pw.PhaseConfig(hidden=12, max_h=2, multi_law=True))
    oracle = pw.FastEAMOracle(engine=Ballistic)
    # Verify _fork_pairs groups mixed [Al, Ni, Al, Ni] into 2 batched engine calls in parent order.
    s4 = base.initialize(data["q"][[0, 1, 0, 1], :17], data["v"][[0, 1, 0, 1], :17], data["box"][[0, 1, 0, 1], :17])
    p_al, p_ni = experiment.protocol_for("Al", 476.), experiment.protocol_for("Ni", 960.)
    calls = Mock(wraps=oracle.branch_short)
    monkeypatch.setattr(oracle, "branch_short", calls)
    grouped = experiment._fork_pairs(oracle, s4, [("Al", p_al), ("Ni", p_ni), ("Al", p_al), ("Ni", p_ni)],
                                     False, 11, probe_substeps=2)
    assert calls.call_count == 2 and grouped.valid.shape == (8,) and grouped.probe_path.q.shape == (8, 2, 8, 3)
    torch.testing.assert_close(grouped.path.v[::2, 0], s4.v*s4.v_ref)

    # Zero stochastic innovations so monolithic batch=7 and micro_batch=3 (3+3+1) match exactly.
    monkeypatch.setattr(torch.Tensor, "normal_", lambda self, *a, **kw: self.zero_())
    weights = []
    for micro in (7, 3):
        m = pw.PhaseOperator(base.cfg)
        m.load_state_dict(base.state_dict())
        args = SimpleNamespace(arm="raw", updates=1, seed=83, batch=7, micro_batch=micro, fork_batch=4,
                               fork_every=1, cont_every=20, probe_substeps=2, audit_updates=0,
                               lr=.0005, mdl_beta=1e-3, mdl_decay=.04, proto_tangents=False)
        _, _, rows = experiment.train(data, m, oracle, args, "cpu")
        assert rows[0]["batch"] == 7 and rows[0]["micro_batch"] == micro and rows[0]["fork_parents"] == 4
        weights.append({k: v.clone() for k, v in m.state_dict().items()})
    for k in weights[0]:
        torch.testing.assert_close(weights[0][k], weights[1][k], rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_compiled_operator_matches_eager_and_replays_graph():
    base = pw.PhaseOperator(pw.PhaseConfig(hidden=16, amp_bf16=False)).cuda()
    comp = pw.PhaseOperator(base.cfg).cuda()
    comp.load_state_dict(base.state_dict())
    comp.compile_()
    assert comp._compiled
    q = torch.rand(2, 17, 16, 3, device="cuda")*12
    v = torch.randn_like(q)
    s0 = base.initialize(q, v, 12.)
    s1 = comp.initialize(q, v, 12.)
    eps = torch.randn(2, 17, comp.noise_width, device="cuda")
    out0 = base.step(s0, noise=eps)
    out1 = comp.step(s1, noise=eps)
    torch.testing.assert_close(out1.v, out0.v, rtol=1e-4, atol=1e-4)
    out0.v.square().mean().backward()
    out1.v.square().mean().backward()
    torch.testing.assert_close(comp.field.read.weight.grad, base.field.read.weight.grad, rtol=1e-3, atol=1e-4)
    sim = pw.PhaseSimulator(comp.eval(), graphs=True)
    y = sim(q, v, 12., steps=4, chunk=2, seed=7)
    assert sim.graph is not None and y[0].shape == (2, 4, 16, 3)


@pytest.mark.parametrize("arm", ["raw", "cont", "greybox"])
def test_train_arms_and_protocol_forks(arm, monkeypatch):
    class Greybox(Ballistic):
        def eval_forces(self):
            return self.v, self.q.sum((1, 2)), self.v.sum(1)

    m = pw.PhaseOperator(pw.PhaseConfig(hidden=12, max_h=2))
    args = SimpleNamespace(arm=arm, updates=1, seed=83, batch=3, fork_every=1, cont_every=1, probe_substeps=2,
                           audit_updates=0, lr=.0001, mdl_decay=.04, proto_tangents=arm == "raw")
    monkeypatch.setattr(experiment.eam, "potential", lambda mat: SimpleNamespace(mass=1.))
    t = torch.arange(19, dtype=torch.float64)*.1
    grid = torch.cartesian_prod(*[torch.arange(2.)]*3)*5+2
    data = dict(q=grid+torch.rand(3, 19, 8, 3)*.1, v=torch.randn(3, 19, 8, 3),
                box=(12+.01*torch.rand(3, 19, 1)).expand(-1, -1, 3), time_ps=t)
    oracle = pw.FastEAMOracle(engine=Greybox if arm == "greybox" else Ballistic)
    monkeypatch.setattr(oracle, "branch_short", Mock(wraps=oracle.branch_short))
    optimizers = Mock(wraps=torch.optim.AdamW)
    monkeypatch.setattr(torch.optim, "AdamW", optimizers)
    refs = []
    m.field.register_forward_pre_hook(lambda module, args: refs.append(args[0].t_ref))
    audit, training, rows = experiment.train(data, m, oracle, args, "cpu")
    assert refs and all(t.eq(476.).all() for t in refs)
    assert optimizers.call_args_list[0].kwargs["weight_decay"] == args.mdl_decay
    assert not audit.training and rows[0]["live"] > 0
    assert rows[0]["probe_ps"] == .02 and rows[0]["probe_substeps"] == 2
    assert oracle.branch_short.call_args_list[0].kwargs["probe_substeps"] == 2
    assert rows[0]["fork_parents"] == len(oracle.branch_short.call_args_list[0].args[0]) == 2
    assert ("mechanical" in rows[0]) == (arm == "greybox")
    assert ("continuation" in rows[0]) == (training["value"] is not None) == (arm != "raw")
    if args.proto_tangents:
        assert rows[0]["tangent_protocols"] == 4


@pytest.mark.parametrize("task", ["multitemp", "discovery", "clean476"])
def test_v82_bank_compatibility_and_clock_checks(task):
    mats = ["Al", "Ni" if task == "discovery" else "Al"]
    steps = 960 if task == "clean476" else 16
    time = torch.arange(steps+17, dtype=torch.double)*.1
    if task != "clean476":
        time = torch.stack((time, time+5))
    data = dict(q=torch.rand(2, steps+17, 8, 3), v=torch.randn(2, steps+17, 8, 3),
                box=torch.ones(2, steps+17, 3)*10, material=mats, time_ps=time)
    bank = dict(version="v8.2.1-Clean", train=data, atoms=8, protocol=experiment.HOLD._asdict(),
                timing=pw.PhaseConfig(substeps=2).timing(steps))

    def load():
        buffer = BytesIO()
        torch.save(bank, buffer)
        buffer.seek(0)
        return experiment.load_bank(buffer, task)

    assert load()["train"]["q"].shape == data["q"].shape
    time[..., 17:] += .1
    with pytest.raises(ValueError, match="0.1 ps"):
        load()


@torch.no_grad()
def test_sealed_ballistic_panel_and_eight_physical_audits(monkeypatch):
    # Keep real label extraction and all 960 steps. Only replace the native
    # restart engine, material lookup and the learned drift for this fixture.
    model = pw.PhaseOperator(pw.PhaseConfig(hidden=12))
    oracle = pw.FastEAMOracle(engine=Ballistic)
    monkeypatch.setattr(experiment.eam, "potential", lambda mat: SimpleNamespace(mass=1.))
    t = torch.arange(977, dtype=torch.double)*.1
    v = torch.randn(1, 1, 8, 3)*.01
    q = torch.cartesian_prod(*[torch.arange(2.)]*3).view(1, 1, 8, 3)*12+5
    data = dict(q=q+v*t.float()[None, :, None, None], v=v.expand(-1, 977, -1, -1),
                box=torch.full((1, 977, 3), 24.), time_ps=t)
    origin = experiment.frames(data, [0], 16, "cpu")
    panel = oracle.branch_short(*origin, experiment.HOLD, replicas=8)
    data.update(panel=tuple(panel.path), panel_time_ps=t[16]+panel.time_ps)

    def drift(s, *args, **kwargs):
        return s._replace(q=(s.q+pw.STEP_PS*s.v*s.v_ref/s.length).remainder(1))

    monkeypatch.setattr(model, "step", drift)
    stats, csv = experiment.sealed_evaluation(data, model, pw.ContinuationCritic().eval(),
                                              oracle, "cpu", 83, eval_batch=4)
    assert stats["atom_mae_pct"] == 0 and stats["D_future_null"] == 0
    assert stats["disp_mean_rmse_pct"] < .2 and stats["vel_mean_rmse_pct"] < .01
    assert stats["forecast_frames"] == 960 and stats["forecast_ps"] == 96
    assert stats["history_frames"] == 17 and stats["history_ps"] == 1.6
    assert stats["draws"] == 4 and stats["audit_draws"] == 8
    assert len(csv.splitlines()) == 962 and csv.splitlines()[-1].startswith("96.0,")
    for arm in ("md", "wm"):
        assert len(stats["physical_audit"][arm]) == 8
        assert stats["physical_audit"][arm]["temperature_K"]["v2_ratio_96ps"] == pytest.approx(1.)
