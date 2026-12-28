"""Numerics, graph lifecycle and batched evaluation regressions."""

from collections import Counter
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from fibwm import correlation, data, graph, timing, velocity
from fibwm.codes import ANGULAR, Irreps, gaussian, gram_indices
from fibwm.correlation import _path_frames
from fibwm.geometry import geometry
from fibwm.graph import GraphStep
from fibwm.model import WorldModel
from fibwm.train import (amp_context, backward_objective, configure_precision, decode_training,
                         objective, restore)
from tools.liquid import local_70_30 as local


@pytest.fixture(autouse=True)
def seed_and_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    torch.manual_seed(321)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("count", [1, 2, 4, 6, 9])
def test_vectorized_invariants_and_gradient(count):
    irreps = Irreps()
    # Strided angular blocks as in the actual field layout.
    terms = [torch.randn(2, 3, 5, ANGULAR+8, requires_grad=True)[..., 8:]
             for _ in range(count)]
    expected = torch.cat([(a*b) @ irreps.mean for i, a in enumerate(terms) for b in terms[i:]], -1)
    actual = irreps.invariants(terms)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
    weight = torch.randn_like(actual) / count**.5
    torch.testing.assert_close(torch.autograd.grad(actual, terms, weight),
                               torch.autograd.grad(expected, terms, weight), rtol=0, atol=1e-6)


def test_cached_gram_indices(monkeypatch):
    device = torch.device("cpu")
    with torch.inference_mode():
        first = gram_indices(7, device)
    assert gram_indices(7, device) is first
    assert not any(t.is_inference() for t in first)
    assert gram_indices(4, device) is not first
    layer = Irreps()
    x = torch.randn(3, 7, ANGULAR, requires_grad=True)
    expected = layer._gram(x)
    compiled = torch.compile(layer._gram, backend="eager", fullgraph=True)

    def unexpected(*args, **kwargs):
        raise AssertionError("Rebuilt cached triangular indices")

    monkeypatch.setattr(torch, "triu_indices", unexpected)
    actual = compiled(x)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert x.grad.isfinite().all()


@pytest.mark.parametrize("arm", ["base96", "v4_full96", "v4_nocap96", "v42_full", "v42_shift"])
def test_restore_legacy_config(tmp_path, arm):
    cfg = local.config(**local.ARMS[arm])
    saved = dict(vars(cfg), unified=True, motion="none", memory=False, memory_ps=4.,
                 thermal=0., spatial_decode=False, forcing_share=0., forcing_ps=0.,
                 emphasis="none", adaptive_memory=False, uniform_retention=False, local_clock=False)
    if cfg.velocity == "none":
        saved.pop("velocity")
    model = WorldModel(cfg)
    path = tmp_path / "weights.pt"
    meta = dict(format=data.FORMAT, config=saved, **timing(16, 960))
    for payload in (meta, dict(meta=meta, stage=1, updates=5)):
        torch.save(dict(**payload, model=model.state_dict()), path)
        restored, ck = restore(path)
        assert restored.cfg == cfg and ck["config"] == vars(cfg)
        torch.testing.assert_close(restored.state_dict(), model.state_dict())
    for bad in (dict(unified=False), dict(motion="signed"), dict(forcing_share=.5)):
        torch.save(dict(meta, config=dict(saved, **bad), model=model.state_dict()), path)
        with pytest.raises(ValueError, match="Unsupported checkpoint mode"):
            restore(path)
    broken = dict(model.state_dict())
    broken.pop("scale")
    torch.save(dict(meta, model=broken), path)
    with pytest.raises(RuntimeError, match="scale"):
        restore(path)


def test_compile_policy(monkeypatch):
    monkeypatch.delenv("FIBWM_COMPILE", raising=False)
    monkeypatch.setattr(graph, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(graph, "importlib", SimpleNamespace(import_module=lambda name: object()))
    assert graph.compile_enabled("cuda:1")
    assert not graph.compile_enabled("cpu")
    monkeypatch.setenv("FIBWM_COMPILE", "OFF")
    assert not graph.compile_enabled("cuda")
    monkeypatch.setenv("FIBWM_COMPILE", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not graph.compile_enabled("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(graph.sys, "platform", "win32")
    assert not graph.compile_enabled("cuda")
    monkeypatch.setattr(graph.sys, "platform", "linux")

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(graph.importlib, "import_module", missing)
    assert not graph.compile_enabled("cuda")
    monkeypatch.setenv("FIBWM_COMPILE", "on")
    assert graph.compile_enabled("cpu")
    monkeypatch.setattr(torch, "compile", None)
    assert not graph.compile_enabled("cuda")
    monkeypatch.setenv("FIBWM_COMPILE", "invalid")
    with pytest.raises(ValueError, match="FIBWM_COMPILE"):
        graph.compile_enabled("cuda")


def test_compiled_v4_checkpoint_and_forward(tmp_path, monkeypatch):
    if hasattr(torch, "_dynamo"):
        torch._dynamo.reset()
    cfg = local.config(**local.ARMS["v4_full96"])
    reference = WorldModel(cfg)
    checkpoint = tmp_path / "v4.pt"
    torch.save(reference.state_dict(), checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    model = WorldModel(cfg)
    names = []
    compile_fn = torch.compile

    def trace(fn, *, mode, backend, fullgraph):
        # Exercise Dynamo's full graph tracing without requiring a C++ compiler in CI.
        assert (mode, backend, fullgraph) == ("default", "inductor", True)
        names.append(fn.__qualname__)
        return compile_fn(fn, mode=mode, backend="eager", fullgraph=fullgraph)

    monkeypatch.setattr(torch, "compile", trace)
    monkeypatch.setenv("FIBWM_COMPILE", "off")
    graph.compile_hot_paths(model)
    assert not names
    monkeypatch.setenv("FIBWM_COMPILE", "on")
    graph.compile_hot_paths(model)
    graph.compile_hot_paths(model)
    assert names == ["Mixing._mix", "MultiRate._fields", "MultiRate._relax", "Mixing._mix"]
    assert list(model.state_dict()) == list(saved)
    model.load_state_dict(saved, strict=True)
    x = torch.randn(1, 3, 125, 2, 44)

    def run(m):
        state = m.initialize(x, torch.tensor([1.51]), sample=False, atoms=500)[0]
        state, cost = m.step(state, sample=False)
        loss = m.decode_latent(state.z, state.geometry, noise=False).square().mean() + cost.total.mean()
        loss.backward()
        return loss.detach(), [p.grad for p in m.parameters()]

    torch.testing.assert_close(run(model), run(reference))
    assert all(getattr(fn, "_fibwm_compiled", False) for fn in (
        model.encoder.update._mix, model.operator.update._fields,
        model.operator.update._relax, model.decoder.mix._mix))
    assert list(model.state_dict()) == list(saved)
    WorldModel(cfg).load_state_dict(model.state_dict(), strict=True)


def test_lazy_compile_fallback(monkeypatch):
    model = WorldModel()
    attempts = []

    def unsupported(fn, **options):
        def fail(*args):
            attempts.append(fn)
            raise RuntimeError("no compiler")
        return fail

    monkeypatch.setenv("FIBWM_COMPILE", "on")
    monkeypatch.setattr(torch, "compile", unsupported)
    controls = model.encoder.update
    x = torch.randn(2, 125, 88)
    expected = controls(x, x)
    graph.compile_hot_paths(model)
    with pytest.warns(RuntimeWarning, match="using eager"):
        torch.testing.assert_close(controls(x, x), expected)
    torch.testing.assert_close(controls(x, x), expected)
    assert len(attempts) == 1


@pytest.mark.parametrize("device,fused", [("cpu", False), (torch.device("cuda:1"), True)])
def test_adamw_device_and_resume(device, fused):
    # Construction and empty-state migration need no CUDA allocations.
    model = torch.nn.Linear(2, 1)
    old = torch.optim.AdamW(model.parameters()).state_dict()
    fresh = local._adamw(model.parameters(), device, lr=.002)
    resumed = local._adamw(model.parameters(), device, state=old, lr=.002)
    assert fresh.param_groups[0]["fused"] is fused
    assert resumed.param_groups[0]["fused"] is fused
    assert old["param_groups"][0]["fused"] is None


def test_half_patterns_and_windows():
    values = np.arange(65536, dtype=np.uint16).view(np.float16)
    actual = np.fromiter((data._finite_fields(v) for v in values.reshape(-1, 1)), bool)
    np.testing.assert_array_equal(actual, np.isfinite(values))
    x = np.zeros(2**20+1, dtype=np.float16)
    x[-1] = -np.inf
    assert not data._finite_fields(x)
    assert not data._finite_fields(x.astype(np.float32))
    frames = np.arange(120).reshape(20, 2, 3)
    for starts in ([0], [1, 3, 5], [0, 4, 8], [0, 5, 11]):
        idx = np.array(starts)[:, None] + np.arange(4)
        windows = data._windows(frames, idx)
        np.testing.assert_array_equal(windows, frames[idx])
        if starts != [0, 5, 11]:
            assert np.shares_memory(frames, windows)


@pytest.mark.parametrize("side", [5, 8, 13])
def test_one_inverse_for_both_shells(monkeypatch, side):
    geo = geometry(side, torch.tensor([1.51, 1.6]), 3.6, 2.8, .75)
    x = torch.randn(2, 2, 3, side**3, 5, requires_grad=True)
    reference = (geo.inner_neighbors(x), geo.neighbors(x))
    inverse = torch.fft.irfftn
    calls = []

    def count(*args, **kwargs):
        calls.append(1)
        return inverse(*args, **kwargs)

    monkeypatch.setattr(torch.fft, "irfftn", count)
    result = geo.shells(x)
    assert len(calls) == 1
    torch.testing.assert_close(result, reference, rtol=0, atol=1e-6)
    for pair in (result, reference):
        grad, = torch.autograd.grad(sum(y.square().mean() for y in pair), x)
        if pair is result:
            actual = grad
        else:
            torch.testing.assert_close(actual, grad)


@pytest.mark.parametrize("origins", [1, 4])
def test_overlapping_paths(origins):
    x = torch.randn(2, 3, 10, 4, requires_grad=True)
    t = torch.arange(origins)[:, None] + torch.tensor([0, 1, 4])
    a, b = _path_frames(x, t), x.index_select(2, t.flatten())
    torch.testing.assert_close(a, b)
    weight = torch.randn_like(a)
    torch.testing.assert_close(torch.autograd.grad(a, x, weight), torch.autograd.grad(b, x, weight))


def test_memory_budget(monkeypatch):
    gib = 2**30
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda d: 1., raising=False)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (45*gib, 48*gib))
    retained = local._retain_steps("cuda", 8, 2, 960)
    assert retained == 720
    assert local._retain_steps("cuda", 8, 2, 7) == 7
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (32*gib, 32*gib))
    assert local._retain_steps("cuda", 8, 1, 960) == 960
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (30*gib, 32*gib))
    assert local._retain_steps("cuda", 8, 1, 960) == 960
    assert 0 < local._retain_steps("cuda", 13, 1, 960) < retained
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda d: .5)
    assert local._retain_steps("cuda", 13, 1, 960) == 0


def test_graph_retries_and_shape_release(monkeypatch):
    class Window:
        shape, dtype, device, is_cuda = (2, 3), torch.float32, torch.device("cuda"), True

    model = torch.nn.Linear(1, 1)
    events = []
    monkeypatch.delenv("FIBWM_CUDA_GRAPHS", raising=False)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda d: 7)
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, d: events.append(state))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("release"))
    monkeypatch.setattr("fibwm.graph.warmup", lambda d, fn, *args: fn(*args))
    runner = GraphStep(model, lambda x, w: "eager")

    def capture(*args):
        assert model.weight.grad is None
        events.append("capture")
        model.weight.grad = torch.ones_like(model.weight)
        if "retry" not in events:
            raise torch.cuda.OutOfMemoryError()
        raise RuntimeError("capture failed")

    monkeypatch.setattr(runner, "_capture", capture)
    for _ in range(3):
        assert runner(Window(), .3, 2, on_oom=lambda: events.append("retry")) == "eager"
    assert events == ["capture", 7, "release", "retry", "capture", 7, "release"]
    assert model.weight.grad is None and not runner.active
    runner(Window(), .5, 96)
    assert events[-2:] == ["release", "release"]
    monkeypatch.setenv("FIBWM_CUDA_GRAPHS", "OFF")
    assert not GraphStep(model, None).enabled


def _objective(model, x, warm=1., retain=0):
    return objective(model, x, x.new_full((len(x),), 1.51), 16, warm=warm, atoms=500,
                     correlation_weight=.3, checkpoint_steps=2, retain_steps=retain)


def _grad(model):
    return torch.cat([p.grad.flatten() for p in model.parameters()])


@pytest.mark.parametrize("arm", ["v4_full96", "v4_nocap96", "base96"])
def test_autocast_and_partial_retention(arm):
    x = torch.randn(1, 21, 125, 2, 44)
    model = WorldModel(local.config(**local.ARMS[arm]))
    seen = []
    model.operator.update.net[0].register_forward_hook(lambda m, args, y: seen.append(y.dtype))

    def run(amp, retain):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(123)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
            stats = _objective(model, x, retain=retain)
        stats[0].backward()
        return stats.detach(), _grad(model), torch.get_rng_state()

    reference, grad, rng = run(False, 0)
    torch.testing.assert_close(run(False, 2), (reference, grad, rng))
    result, other, after = run(True, 2)
    assert torch.bfloat16 in seen and torch.equal(after, rng)
    assert result.dtype == other.dtype == torch.float32
    assert result.isfinite().all() and other.isfinite().all()
    torch.testing.assert_close(result[0], reference[0], atol=0, rtol=.01)
    assert torch.cosine_similarity(grad, other, 0) > .99
    WorldModel(model.cfg).load_state_dict(model.state_dict(), strict=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_accuracy_and_inference(monkeypatch):
    monkeypatch.delenv("FIBWM_CUDA_GRAPHS", raising=False)
    monkeypatch.setenv("FIBWM_AMP", "bf16")
    model = WorldModel(local.config(**local.ARMS["v4_full96"])).cuda()
    x = torch.randn(1, 20, 125, 2, 44, device="cuda")

    def backward(window, warm):
        with amp_context(window.device):
            stats = _objective(model, window, warm, retain=2)
        stats[0].backward()
        return stats.detach()

    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(123)
    ref = _objective(model, x)
    ref[0].backward()
    ref = ref.detach()
    grad = _grad(model)
    configure_precision("cuda")
    graph.compile_hot_paths(model)
    runner = GraphStep(model, backward)
    for _ in range(4):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(123)
        actual = runner(x, 1., 4)
        assert actual.isfinite().all() and _grad(model).isfinite().all()
        torch.testing.assert_close(actual[0], ref[0], atol=0, rtol=.01)
        assert torch.cosine_similarity(grad, _grad(model), 0) > .99
    assert runner.active
    with torch.inference_mode():
        block = local._InferenceBlock(model.eval())
        noise = torch.randn_like(x[:, :16])
        for pitch in (1.51, 1.48, 1.6):
            state = model.initialize(x[:, :16], x.new_tensor([pitch]), atoms=x.new_tensor([500]))[0]
            before = torch.cuda.get_rng_state()
            expected = block._run(state, noise, 16)
            torch.cuda.set_rng_state(before)
            result = block(state, noise, 16)
            torch.testing.assert_close(result[1:], expected[1:], rtol=.01, atol=1e-4)
        assert block.graph is not None


@pytest.mark.parametrize("side,draws,size", [(8, 16, 4), (12, 16, 2), (13, 16, 2),
                                              (8, 32, 2), (13, 64, 1)])
def test_production_batch_size(side, draws, size):
    assert local._parent_batch_size(side, draws) == size


def test_mixed_parent_evaluation(tmp_path, monkeypatch):
    # Four held-out parents in manifest order, with a trailing singleton at side 12.
    rows = local.split_parents([dict(parent=i, material="Ni", T=600, initial=str(i),
                                     side=13 if i == 10 else 12, n_atoms=8192)
                                for i in range(13)])
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    assert [r["side"] for r in test] == [12, 13, 12, 12]
    clock = timing(16, 1)
    (tmp_path/"manifest.json").write_text(json.dumps(dict(rows=rows, **clock)))
    for folder in ("fields", "labels", "labels_ptm"):
        (tmp_path/folder).mkdir()
    for row in test:
        parent, side = row["parent"], row["side"]
        name = f"{parent}.npz"
        rng = np.random.default_rng(parent)
        fields = rng.normal(size=(17, side**3, 2, 44)).astype("f2")
        ticks = np.arange(18)[None] * 100
        np.savez(tmp_path/"fields"/name, fields=fields, format=data.FORMAT, seed=parent,
                 source=name, side=side, n_atoms=8192, split="test", pitch_r0=1.4+parent*.01,
                 target_pitch=1.5, r0_A=2.5, rows=np.arange(18)[None], md_steps=ticks,
                 md_step_ps=.001, indices=np.arange(17)[None], frame_ids=np.arange(1, 18),
                 velocity_format=velocity.FORMAT, velocity=fields[..., :velocity.WIDTH], **clock)
        for folder in ("labels", "labels_ptm"):
            np.savez(tmp_path/folder/name, columns=local.COLUMNS, ticks=ticks[0, 1:],
                     targets=np.zeros((17, len(local.COLUMNS)), dtype="i4"),
                     local=np.zeros((17, side**3, 3), dtype="i4"), **row)
    cfg = local.config(**local.ARMS["v42_shift"])
    heads = dict(graph=local.meter.Meter().state_dict(),
                 structural=local.readout.GrowthMeter().state_dict(), seed=291, train_rows=train)
    torch.save(dict(format=data.FORMAT, config=vars(cfg), model=WorldModel(cfg).state_dict(),
                    sources=[dict(seed=r["parent"]) for r in train], **heads, **clock),
               tmp_path/"v42_shift.pt")
    torch.save(heads, tmp_path/"v42_shift_ptm_readers.pt")
    reads, batches = Counter(), []
    load, initialize = np.load, WorldModel.initialize

    def track(path, *args, **kwargs):
        if getattr(path, "parent", None) == tmp_path/"fields":
            reads[path.stem] += 1
        return load(path, *args, **kwargs)

    def record(model, history, *args, **kwargs):
        batches.append(len(history))
        assert kwargs["velocity"].shape[:2] == history.shape[:2]
        return initialize(model, history, *args, **kwargs)

    monkeypatch.setattr(np, "load", track)
    monkeypatch.setattr(WorldModel, "initialize", record)
    local.evaluate(tmp_path, arm="v42_shift", draws=2, device="cpu", labels="both")
    assert batches == [4, 2, 2]
    assert reads == Counter(str(r["parent"]) for r in test)
    for name in ("parents.csv", "points.csv", "scores.csv", "eval/by_parent.csv"):
        frame = pd.read_csv(tmp_path/name)
        other = pd.read_csv(tmp_path/"ptm"/name)
        assert set(frame.label_source) == {"steinhardt"} and set(other.label_source) == {"ptm"}
        pd.testing.assert_frame_equal(frame.drop(columns="label_source"), other.drop(columns="label_source"))
        if name == "parents.csv":
            assert frame.parent.unique().tolist() == [r["parent"] for r in test]
            assert (frame.groupby("parent").size() == 18).all()
            assert frame.initial_site_bits.nunique() == len(test)
            assert np.isfinite(frame[["max_bits", "mean_site_step_bits", "q6_mse_1",
                                      "next_dx_mse", "total_mae"]]).all().all()

    # Exercise production draw counts through the same grouping and dispatch.
    groups = []

    def record_batch(out, rows, model, readers, block, draws, *args):
        groups.append((rows[0]["side"], len(rows)*draws))

    monkeypatch.setattr(local, "_evaluate_batch", record_batch)
    monkeypatch.setattr(local, "_write_eval_outputs", lambda *args: None)
    local.evaluate(tmp_path, arm="v42_shift", draws=16, device="cpu", labels="both")
    assert groups == [(12, 32), (12, 16), (13, 16)]


@pytest.mark.parametrize("side", [5, 8])
def test_gaussian_single_fft_pair(side, monkeypatch):
    geo = geometry(side, torch.tensor([1.51, 1.65]), 3.6, 2.8, .75)
    mu = torch.randn(2, side**3, 88, requires_grad=True)
    log = torch.randn_like(mu, requires_grad=True)
    center, prior = torch.randn_like(mu), torch.randn(2, 1, 88)
    torch.manual_seed(101)
    draw = mu + geo.color_noise(log.exp() * torch.randn_like(mu))
    shift = geo.whiten(mu - center) * (-prior).exp()
    ratio = 2 * (log - prior)
    bits = (shift.square() + ratio.expm1() - ratio).sum(-1) / (2 * np.log(2.))
    calls = Counter()

    def track(fn):
        def apply(*args, **kwargs):
            calls[fn] += 1
            return fn(*args, **kwargs)
        return apply

    for name in ("rfftn", "irfftn"):
        monkeypatch.setattr(torch.fft, name, track(getattr(torch.fft, name)))
    torch.manual_seed(101)
    actual, rate = gaussian(mu, log, True, color=geo, prior=(center, prior))
    assert list(calls.values()) == [1, 1]
    torch.testing.assert_close((actual, rate), (draw, bits))
    torch.testing.assert_close(torch.autograd.grad(actual.mean() + rate.mean(), (mu, log)),
                               torch.autograd.grad(draw.mean() + bits.mean(), (mu, log)))


def test_mixing_fullgraph_ranks():
    from fibwm.recurrent import Mixing

    cfg = local.config(**local.MULTI_RATE)
    layer = Mixing(cfg)
    saved = layer.state_dict()
    gram_indices(4, torch.device("cpu"))
    compiled = torch.compile(layer.forward, backend="aot_eager", fullgraph=True)
    for shape in ((2, 125, 88), (2, 3, 125, 88)):
        x = torch.randn(shape, requires_grad=True)
        msg = torch.randn_like(x)
        actual = compiled(x, msg)
        assert actual[0].shape == x.shape and actual[1].size(-1) == 0
        expected = layer(x, msg)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual[0].sum(), x),
                                   torch.autograd.grad(expected[0].sum(), x))
    Mixing(cfg).load_state_dict(layer.state_dict(), strict=True)
    assert saved.keys() == layer.state_dict().keys()


@pytest.mark.parametrize("allocation", ["none", "time"])
def test_detached_self_rollout(monkeypatch, allocation):
    cfg = local.config(**dict(local.MULTI_RATE, allocation=allocation,
                              bits=64. if allocation == "time" else None))
    model = WorldModel(cfg)
    x = torch.randn(1, 20, 125, 2, 44)
    pitch = torch.tensor([1.51])
    starts = []
    rollout = model.rollout

    def track(state, steps):
        assert steps == 2
        if starts:
            assert all(p.grad is not None for p in model.parameters())
            assert not state.z.requires_grad and not state.env.requires_grad
            if allocation == "time":
                assert not state.bank.requires_grad
        starts.append(state)
        return rollout(state, steps)

    monkeypatch.setattr(model, "rollout", track)

    def backward(window, warm):
        return backward_objective(model, window, pitch, 16, warm=warm, atoms=500,
                                  correlation_weight=.3, self_rollout_segments=2)

    runner = GraphStep(model, backward)
    for i in range(2):
        model.zero_grad(set_to_none=True)
        starts.clear()
        torch.manual_seed(97)
        stats = runner(x, .5, 4)
        assert not stats.requires_grad and len(starts) == 2
        assert _grad(model).isfinite().all()
        if not i:
            baseline, first = starts[1], stats
            x[:, 16:] *= 3
        else:
            torch.testing.assert_close(starts[1], baseline)
            torch.testing.assert_close(stats[3:5], first[3:5])
            assert stats[0] != first[0]


def test_segment_metric_and_gradient_scaling():
    from fibwm.train import _segment

    model = WorldModel(local.config(**local.MULTI_RATE))
    x, pitch = torch.randn(1, 22, 125, 2, 44), torch.tensor([1.51])
    opts = dict(atoms=500, warm=.4, correlation_weight=.3)
    torch.manual_seed(55)
    end, first = _segment(model, x[:, :19], pitch, 16, **opts)
    detached = end._replace(z=end.z.detach(), env=end.env.detach())
    _, second = _segment(model, x[:, 18:], pitch, 1, start=detached, **opts)
    expected = (first + second) / 2
    expected[0].backward()
    grad = _grad(model)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(55)
    result = backward_objective(model, x, pitch, 16, self_rollout_segments=2,
                                checkpoint_steps=2, **opts)
    assert torch.equal(second[3:5], torch.zeros(2))
    torch.testing.assert_close(result[3:5], first[3:5])
    torch.testing.assert_close(result[[0, 1, 2, 5, 6]], expected[[0, 1, 2, 5, 6]])
    torch.testing.assert_close(_grad(model), grad)


def test_large_decoder_batches_and_cached_truth(monkeypatch):
    from fibwm.geometry import Geometry

    model = WorldModel(local.config(**local.MULTI_RATE))
    geo = geometry(5, torch.tensor([1.51, 1.51]), 3.6, 2.8, .75)
    widths = []
    model.decoder.register_forward_pre_hook(lambda m, args: widths.append(args[0].size(1)))
    with torch.no_grad():
        decode_training(model, torch.randn(2, 258, 125, 88), geo, 16, 257)
    assert widths == [1, 256, 1]
    truth = torch.randn(1, 66, 125, 2, 44)
    pred = torch.randn(2, 66, 125, 2, 44, requires_grad=True)
    shells, calls = Geometry.shells, []

    def track(self, x):
        calls.append((len(x), torch.is_grad_enabled()))
        return shells(self, x)

    monkeypatch.setattr(Geometry, "shells", track)
    sum(correlation.trajectory_scores(truth, pred, geo)).backward()
    assert calls == [(1, False), (1, True)]
    calls.clear()
    correlation.spatial_coherence_score(truth, pred, geo).backward()
    assert calls.count((1, False)) == 1
    assert (2, True) in calls and (1, True) not in calls


def test_segment_curriculum():
    stages = local._stages(1920, 100, 1, True, self_rollout_segments=2)
    assert [s[0] for s in stages] == [16, 32, 64, 128, 256, 512, 960, 1920]
    assert sum(s[1] for s in stages) == 100
    for invalid in (0, -1, 7):
        with pytest.raises(ValueError):
            local._stages(1920, 100, 1, True, self_rollout_segments=invalid)
