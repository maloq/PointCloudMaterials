"""Cross-device regression tests for the standalone liquid workflow."""
import json
import shutil
import weakref

import numpy as np
import pandas as pd
import pytest
import torch

from fibwm import data, fields, gpu_fields
from fibwm.geometry import geometry
from fibwm.liquid import physical_moments
from fibwm.model import WorldModel
from fibwm.train import restore
from tools.liquid import gpu_labels, local_70_30 as local, local_audit, meter
from tools.liquid.ptm_labels import _local_ptm

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def lattice(side, bcc=False):
    basis = [[0, 0, 0], [.5, .5, .5]] if bcc else [
        [0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]
    return (np.indices((side,)*3).reshape(3, -1).T[:, None]+basis).reshape(-1, 3)


@pytest.mark.parametrize("device", DEVICES)
def test_projection(device):
    rng = np.random.default_rng(42)
    xyz = lattice(5)
    b = np.repeat(np.array([5., 5.1, 4.99, 5.08])[:, None], 3, 1)
    q = xyz[None] + rng.normal(0, .02, (4, len(xyz), 3))
    q[:, :4] = [[0, 0, 0], [0, 0, .66], [0, 0, -.62], [5.09, -.12, .05]]
    q = q.astype("f4")
    r = fields.estimate_r0(q[1], b[1])
    assert gpu_fields.estimate_r0(q[1], b[1], device=device) == pytest.approx(r, abs=1e-12)
    out = gpu_fields.project_trajectory(q, b, side=5, r0=r, batch_frames=2, device=device)
    assert out.device.type == device
    for i in range(1, len(q)):
        prev = q[i-1].astype(float)/b[i-1]*b[i]
        ref = fields.project(q[i], prev, b[i], r, 5)
        pred = gpu_fields.project(q[i], prev, b[i], r, 5, device=device)
        for y in (pred, out[i-1]):
            np.testing.assert_allclose(y.cpu(), ref, atol=2e-5, rtol=0)
            np.testing.assert_array_equal(y.half().cpu(), ref.astype("f2"))
    # Inclusive threshold, exact poles, wraparound and no duplicate images.
    x = torch.tensor([[[0., 0, 0], [0, 0, 1.32], [0, 0, 8.68]]],
                     device=device, dtype=torch.double)
    i, j, d = gpu_fields.pairs(x, x.new_full((1, 3), 10), 1.32)
    assert len(i) == 1 + int(10.-8.68 <= 1.32)
    assert torch.isfinite(gpu_fields.harmonics(d)).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n,side", [(2048, 8), (8192, 13), (16384, 16)])
def test_large_projection(n, side, device):
    rng = np.random.default_rng(n)
    b = np.full(3, n**(1/3))
    x = rng.random((n, 3))*b
    prev = x+rng.normal(0, .02, x.shape)
    r = gpu_fields.estimate_r0(x, b, device=device)
    assert r == pytest.approx(fields.estimate_r0(x, b), abs=1e-12)
    ref = fields.project(x, prev, b, r, side)
    y = gpu_fields.project(x, prev, b, r, side, device=device).cpu().numpy()
    np.testing.assert_allclose(y, ref, rtol=0, atol=3e-5)
    np.testing.assert_allclose(y[..., 1].astype(float).sum(0)*(b[0]/(side*r))**3, n)


@pytest.mark.parametrize("stretch", [(1., 1., 1.), (1., 1.15, 1.25)])
def test_disjoint_windows_and_npt(tmp_path, stretch):
    b = np.repeat(np.linspace(5, 5.2, 12)[:, None], 3, 1)
    rng = np.random.default_rng(17)
    x = (lattice(5)[None]+rng.normal(0, .01, (12, 500, 3))).astype("f2")
    b *= stretch
    x = x.astype(float) * stretch
    md = dict(positions=x, box=b, timesteps=np.arange(12)*10, md_step_ps=.01,
              split="train", seed=1, source="npt")
    for path, dev in (("ref", None), ("torch", "cpu")):
        data.prepare(md, tmp_path/path, history=2, forecast=2, windows=2, device=dev)
    ref, meta, _ = data.load(tmp_path/"ref")
    y, current, _ = data.load(tmp_path/"torch")
    assert current["pitch_r0"] == pytest.approx(meta["pitch_r0"])
    assert meta["pitch_r0"] == pytest.approx(np.cbrt(b[2].prod()) / (meta["side"] * meta["r0_A"]))
    np.testing.assert_array_equal(ref, y)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("side", [8, 12, 13, 16])
def test_components_and_meter(side, device):
    torch.manual_seed(7)
    a = torch.rand(8, side**3, 16)
    a[:3] = 0
    a[0, [0, side-1, 3], :3] = torch.tensor([12, 8, 1.])
    a[0, side-1, 5] = .5
    a[1, :, :] = 1
    ref = meter.components(a.numpy(), meter.neighbors(side))
    actual = meter.components_gpu(a.to(device), side)
    np.testing.assert_allclose(actual[:, :3].cpu(), ref[:, :3], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(actual[:, 3:].cpu(), ref[:, 3:])
    np.testing.assert_array_equal(ref[0], [36, 24, 16, 0, 0])
    net = meter.Meter().to(device)
    geo = geometry(side, torch.tensor([1.51], device=device), 3.6, 2.8, .75)
    inputs = net.inputs(torch.randn(1, 5, side**3, 2, 44, device=device), geo)
    meter.loss(net, inputs, inputs.new_ones((1, 1, side**3, 3))).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_dense_reader_edges(device, monkeypatch):
    torch.manual_seed(38)
    net = meter.Meter().to(device)
    geo = geometry(5, torch.tensor([1.51, 1.48], device=device), 3.6, 2.8, .75)
    signal = torch.randn(2, 7, 125, 2, 44, device=device)
    inputs = net.inputs(signal, geo)
    net.mass.bias[0] -= net(inputs)[0].median()
    occ, _, _, dense = net(inputs)
    active = occ >= 0
    valid = active[..., None] & active[..., meter.device_neighbors(5, active.device)]
    k, t, i, e = valid.nonzero(as_tuple=True)
    nodes = net.node(((inputs[..., :22] - net.center) / net.scale).clamp(-8, 8))
    j = meter.device_neighbors(5, active.device)[i, e]
    expected = torch.full_like(dense, torch.finfo(dense.dtype).min)
    expected[k, t, i, e] = net._edges(nodes[k, t, i], nodes[k, t, j], inputs[k, t, i, 22+e])
    assert 0 < len(k) < valid.numel()
    net.eval()
    monkeypatch.setattr(torch.Tensor, "nonzero", lambda *args: pytest.fail("blocking nonzero"))
    actual = net(inputs)[-1]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual, torch.where(valid, dense, torch.finfo(dense.dtype).min),
                               atol=0, rtol=0)
    full = net.observe_features(inputs)[1]
    compact = net.observe(signal[..., 19:41], geo)[1]
    torch.testing.assert_close(full, compact)
    net.mass.bias[0].fill_(-100)
    empty = net.observe(signal, geo)[1]
    assert not empty[..., 2:].any()


@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_decode_eval_and_rollout_constants(monkeypatch, device):
    model = WorldModel(local.config(**local.MULTI_RATE)).to(device).eval()
    x = torch.randn(1, 16, 125, 2, 44, device=device)
    model.calibrate([x])
    state = model.initialize(x, x.new_tensor([1.5]), atoms=500, sample=False)[0]
    geo = state.geometry
    assert torch.equal(geo.inverse_color, geo.color.reciprocal())
    calls = []
    model.operator.speed.register_forward_hook(lambda *args: calls.append(1))
    seq, costs = zip(*model.rollout(state, 3, sample=False))
    assert len(calls) == 1
    for step, rate in zip(seq, costs):
        state, expected = model.step(state, sample=False)
        torch.testing.assert_close((step.z, rate.total), (state.z, expected.total), rtol=0, atol=0)
    state = state._replace(z=torch.stack([s.z for s in seq], 1))
    noise = torch.randn_like(x[:, :3])
    full = model.decode(state, observation_noise=noise)
    monkeypatch.setattr("fibwm.liquid.physical_moments", lambda *args: pytest.fail("density FFT"))
    angular, dx = model.decode_eval(state, observation_noise=noise)
    torch.testing.assert_close(angular, full[..., 19:41], rtol=0, atol=0)
    torch.testing.assert_close(dx, full[:, 0, :, 0, 41:44], rtol=0, atol=0)


def test_training_reference_gradients():
    model = WorldModel(local.config(**local.MULTI_RATE)).train()
    x = torch.randn(1, 16, 125, 2, 44)
    state = model.initialize(x, x.new_tensor([1.5]), sample=False)[0]
    weights = tuple(model.operator.speed.parameters())
    seq = list(model.rollout(state, 3, sample=False))
    cached = torch.stack([rate.total for _, rate in seq])
    direct = []
    for _ in seq:
        state, rate = model.step(state, sample=False)
        direct.append(rate.total)
    direct = torch.stack(direct)
    torch.testing.assert_close(cached, direct, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(cached.mean(), weights),
                               torch.autograd.grad(direct.mean(), weights))


@pytest.mark.parametrize("steps", [1, 16, 321])
def test_shared_audit(steps):
    row = dict(parent=1, material="Ni", T=600)
    md = torch.randn(steps+1, 30, 13)
    sim = torch.randn(3, steps, 30, 13)
    bits = torch.rand(3, steps, 30)
    graph = torch.zeros(3, steps, 5)
    graph[:, -1, 2] = 30
    hits = {"MD": local._onsets(graph[0, :, :3], 500),
            "graph": local._onsets(graph[..., :3], 500)}
    alive = torch.zeros(steps, 30)
    shared = local_audit.measure_shared(row, md, sim, bits)
    values = local_audit.measure_mode(row, md, sim, graph, hits, alive, shared)
    assert not any(key[1].endswith("top10") for key in shared[0])
    rows = local_audit.measure(row, md, sim, graph, hits, alive, bits)
    assert len(rows) == len(values)
    q = torch.cat((md[:1].expand(4, -1, -1, -1), torch.cat((md[None, 1:], sim))), 1)
    sigma = q[:, int(steps > 1):].diff(dim=1).flatten(1).std(1, unbiased=False)
    for key, expected in (("sigma_md", sigma[0]), ("sigma_sim", sigma[1:].mean()),
                          ("sigma_ratio", sigma[1:].mean()/sigma[0])):
        torch.testing.assert_close(values["temporal_memory", key, 1, ""], expected)
    for lag in (1, 4, 16, 80, 160, 320):
        if lag > steps:
            break
        start = int(lag < steps)
        a, b = [(t - t.mean(2, keepdim=True)).flatten(1)
                for t in (q[:, start:-lag:32], q[:, start+lag::32])]
        c = (a*b).sum(1) / (a.norm(dim=1)*b.norm(dim=1))
        torch.testing.assert_close(values["temporal_memory", "C6_md", lag, ""], c[0])
        torch.testing.assert_close(values["temporal_memory", "C6_sim", lag, ""], c[1:].mean())
    for key, expected in local_audit._bitrate(q[1:], bits).items():
        torch.testing.assert_close(values["spatial_bitrate", key, steps, ""], expected)
    if steps >= 5:
        assert values["spatial_geography", "graph_core30_top10", steps, ""] == 1
        assert values["onset_24ps_vs_96ps", "graph", steps, "core30"] == 1


def test_reader_cache_across_linked_runs(tmp_path, monkeypatch):
    prepared = tmp_path/"prepared"
    rows = local.split_parents([dict(parent=i, material="Ni", T=600, initial=str(i))
                                for i in range(3)])
    for name in ("fields", "labels", "labels_ptm"):
        (prepared/name).mkdir(parents=True)
    (prepared/"manifest.json").write_text(json.dumps(dict(rows=rows, **local.timing(16, 16))))
    train = [r for r in rows if r["split"] == "train"]
    calls = []

    def fit(out, rows, updates, device, rng, label_dir):
        calls.append((label_dir.name, updates))
        return {"weight": torch.tensor(len(calls))}, {}

    monkeypatch.setattr(local, "_fit_readers", fit)
    ck = dict(seed=7, reader_updates=3)
    for run in (tmp_path/"low", tmp_path/"high"):
        local.subset(prepared, run, ["Ni"])
        graph, _ = local._cached_readers(run, train, 7, 3, "cpu", run/"labels")
        assert graph["weight"] == 1
        graph, _ = local._load_or_fit_ptm_readers(run, "v4_full96", ck, train, None,
                                                  "cpu", run/"labels_ptm")
        assert graph["weight"] == 2 and (run/"v4_full96_ptm_readers.pt").is_file()
    local._load_or_fit_ptm_readers(run, "v4_full96", ck, train, 4, "cpu", run/"labels_ptm")
    assert calls == [("labels", 3), ("labels_ptm", 3), ("labels_ptm", 4)]
    assert len(list((prepared/"readers_cache").glob("*.pt"))) == 3


@torch.inference_mode()
def test_streamed_dual_evaluation(tmp_path, monkeypatch):
    steps = 67
    row = dict(parent=7, material="Ni", T=600, n_atoms=500, side=5)
    model = WorldModel(local.config(**local.MULTI_RATE)).eval()
    readers = {mode: (meter.Meter().eval(), local.readout.GrowthMeter().eval(), None, None, [], [])
               for mode in ("steinhardt", "ptm")}
    labels = {mode: (np.zeros((steps, 3), "i4"), np.zeros((steps, 125), "i4")) for mode in readers}
    packet = (np.random.randn(16, 125, 2, 44).astype("f4"), 1.5, None,
              np.zeros((steps+1, 125, 13), "f4"), np.zeros((125, 3), "f4"), labels)
    sizes, calls, signals = [], [], []
    components, shared = meter.components_gpu, local_audit.measure_shared
    descriptors = local.readout.descriptors

    def track_components(x, side):
        sizes.append(x.size(1))
        return components(x, side)

    def track_shared(*args):
        calls.append(args[0]["parent"])
        return shared(*args)

    def track_signal(x, *args, **kwargs):
        signals.append(x.clone())
        return descriptors(x, *args, **kwargs)

    monkeypatch.setattr(meter, "components_gpu", track_components)
    monkeypatch.setattr(local_audit, "measure_shared", track_shared)
    monkeypatch.setattr(local.readout, "descriptors", track_signal)
    local._evaluate_batch(tmp_path, [row], model, readers, local._InferenceBlock(model, steps), 2,
                          steps, 7, "cpu", {mode: {} for mode in readers}, [packet])
    assert sizes == [64, 64, 3, 3] and calls == [7]
    assert signals[0].shape == (2, 68, 125, 2, 22)
    assert torch.equal(signals[0][:, -4:], signals[1][:, :4])
    for *_, records, audit in readers.values():
        assert len(records) == 18 and len(audit) > 0


def test_eval_batch_retry(tmp_path, monkeypatch):
    model = WorldModel().eval()
    rows = [dict(parent=i, side=5, n_atoms=500) for i in range(4)]
    ck = dict(graph=meter.Meter().state_dict(), structural=local.readout.GrowthMeter().state_dict(),
              seed=7)
    sizes, output = [], []

    def evaluate(root, batch, model, readers, *args):
        sizes.append(len(batch))
        records, audit = readers["steinhardt"][-2:]
        records.extend(batch)
        audit.extend(batch)
        if len(batch) > 2:
            raise torch.cuda.OutOfMemoryError()

    def write(dest, records, audit, summary):
        assert records == audit
        output.extend(records)

    monkeypatch.setattr(local, "_load_parent", lambda *args: None)
    monkeypatch.setattr(local, "_evaluate_batch", evaluate)
    monkeypatch.setattr(local, "_write_eval_outputs", write)
    local._run_evaluation(tmp_path, tmp_path, rows, 16, model, ck, "base96", 1, "cpu",
                          "steinhardt", None, None)
    assert sizes == [4, 2, 2] and output == rows
    for gib, limits in [(30, (8, 4)), (130, (16, 8))]:
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (gib*2**30, gib*2**30))
        assert tuple(local._parent_batch_size(s, 16, "cuda") for s in (8, 13)) == limits


def test_vectorized_confirmations():
    curves = torch.zeros(3, 10, 3)
    curves[0, :4, 0] = 50
    curves[0, 5:, 0] = 50
    curves[1, 1:6, 1] = 30
    curves[2, [0, 4, 9], 2] = torch.tensor([30., 8., 15.])
    hit = local._onsets(curves, 500)
    assert hit["10%"].tolist() == [6, -1, -1] and hit["20%"].max() == -1
    assert hit["largest30"].tolist() == [-1, 2, -1]
    assert [int(hit[k][2]) for k in ("core8", "core15", "core30")] == [1, 6, -1]


@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_density_and_fft(device):
    m = WorldModel(local.config(**local.ARMS["v4_full96"])).to(device)
    for side, n in [(8, 2048), (12, 8192), (13, 8192), (16, 16384)]:
        pitch = torch.tensor([1.49, 1.55], device=device)
        atoms = pitch.new_tensor([n, n+16])
        geo = geometry(side, pitch, 3.6, 2.8, .75, atoms=atoms)
        z = torch.randn(2, 2, side**3, 88, device=device)
        inner, outer = geo.shells(z)
        assert torch.equal(inner, geo.inner_neighbors(z))
        assert torch.equal(outer, geo.neighbors(z))
        decoded = m.decode_latent(z, geo, noise=False)
        for v in (decoded, physical_moments(decoded, geo)):
            mass = v[..., 1].sum(-2)*pitch[:, None, None]**3
            torch.testing.assert_close(mass, atoms[:, None, None].expand_as(mass))
        unknown = geo._replace(atoms=None)
        y = m.decode_latent(z, unknown, noise=False)
        compact = physical_moments(m.decoder(z, unknown))[..., 0, 1]
        torch.testing.assert_close(y[..., 0, 1], compact)
        torch.testing.assert_close(y[..., 1, 1].sum(-1), compact.sum(-1))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("material", ["Ni", "Al", "Cu", "Fe", "Ta", "AlNi"])
def test_crystal_and_causality(device, material):
    bcc = material in ("Fe", "Ta", "AlNi")
    x = lattice(6, bcc)
    rng = np.random.default_rng(24)
    q = x[None]+rng.normal(0, .008, (7, len(x), 3))
    b = np.full((7, 3), 6.)
    q[-1] = rng.random(x.shape)*6
    y, cells, phase = gpu_labels.label_trajectory(q, b, material, 8, device=device,
                                                  batch_frames=2, return_phase=True)
    assert y.shape == (7, len(gpu_labels.COLUMNS))
    assert cells.shape == (7, 512, 3)
    assert (y[:6, 0] > .95*len(x)).all() and y[-1, 0] < .01*len(x)
    assert ((phase[:6] == (3 if bcc else 1)).float().mean() > .95)
    assert torch.equal(y[:, 0], y[:, 2]+y[:, 3])
    assert torch.equal(y[:, 0], cells[..., 0].sum(1))
    assert torch.equal(y[:, 5], cells[..., 1].sum(1))
    assert y[:4, 5:].count_nonzero() == 0 and y[4, 6] == len(x)
    ref = _local_ptm(q[4], b[4], 8, [np.ones(len(x), int)]*5, meter.neighbors(8))
    np.testing.assert_array_equal(cells[4].cpu(), ref)
    prefix = gpu_labels.label_trajectory(q[:6], b[:6], material, 8, device=device)
    assert all(torch.equal(a[:6], v) for a, v in zip((y, cells), prefix))


def test_split_and_collisions():
    rows = [dict(parent=i, material=("Al", "Ni")[i//10], T=500, initial=f"{i:064x}")
            for i in range(20)]
    split = local.split_parents(rows)
    assert split == local.split_parents(rows[::-1])
    assert [r["split"] for r in split] == (["train"]*7+["test"]*3)*2
    for k in ("parent", "initial"):
        with pytest.raises(ValueError, match=k):
            local.split_parents(rows+[dict(rows[-1], **{k: rows[0][k],
                                ("initial" if k == "parent" else "parent"): 99})])


def test_subset_preserves_global_rounding(tmp_path):
    rows = local.split_parents([dict(parent=i, material=("Al", "Ni")[i//5], T=500, initial=str(i))
                                for i in range(10)])
    for folder in ("fields", "labels"):
        (tmp_path/folder).mkdir()
    (tmp_path/"manifest.json").write_text(json.dumps(dict(rows=rows, **local.timing(16, 16))))
    dest = tmp_path/"subset"
    local.subset(tmp_path, dest, ["Ni"])
    selected, _ = local._manifest(dest)
    assert selected == rows[5:] and not (dest/"labels_ptm").exists()
    # 3 of 5 Ni parents train in the pooled benchmark, 4 if re-split in isolation.
    assert sum(r["split"] == "train" for r in selected) == 3
    assert local.split_parents(selected) != selected
    manifest = json.loads((dest/"manifest.json").read_text())
    assert manifest["subset"] is True and "split_sizes" not in manifest
    assert manifest["rows"] == rows[5:]
    # Full benchmarks still require the exact standalone apportionment.
    del manifest["subset"]
    for full in (manifest, dict(manifest, subset=False)):
        (dest/"manifest.json").write_text(json.dumps(full))
        with pytest.raises(ValueError, match="assignments"):
            local._manifest(dest)


@pytest.mark.parametrize("index,change,error", [
    (0, {"split": "invalid"}, "Invalid split"),
    (4, {"parent": 0}, "Duplicate parent"),
    (4, {"initial": "hash1"}, "initial hash"),
    (2, {"coordinate_hash": "hash1"}, "initial hash"),
    (0, {"split": "test"}, "both train and test"),
    (1, {"split": "train"}, "both train and test"),
    (4, {"split": "test"}, "Extra training"),
])
def test_invalid_subset_manifest(tmp_path, index, change, error):
    strata = [(500, "train"), (500, "test"), (600, "train"), (600, "test"), (500, "train")]
    rows = [dict(parent=i, material="Ni", T=temp, initial=f"hash{i}", split=split)
            for i, (temp, split) in enumerate(strata)]
    rows[-1]["extra_train"] = True
    rows[index].update(change)
    manifest = dict(rows=rows, subset=True, **local.timing(16, 16))
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=error):
        local._manifest(tmp_path)


@pytest.mark.parametrize("device", DEVICES)
def test_hcp_orthorhombic_and_survival(device):
    a = np.sqrt(3.)
    c = np.sqrt(8/3)
    cell = np.array([1., a, c])
    basis = [[0, 0, 0], [.5, a/2, 0], [.5, a/6, c/2], [0, 2*a/3, c/2]]
    reps = (8, 5, 5)
    b = cell*reps
    xyz = (np.indices(reps).reshape(3, -1).T[:, None]*cell+basis).reshape(-1, 3)
    q = np.tile(xyz, (5, 1, 1))
    y, cells, phase = gpu_labels.label_trajectory(q, b, "Al", 5, device=device, return_phase=True)
    assert (phase == 2).all() and y[-1, -1] == len(xyz)
    assert (cells[..., 0].sum(1) == len(xyz)).all()
    field = gpu_fields.project(xyz, xyz, b, 1., 5, device=device)
    np.testing.assert_allclose(field[..., 1].double().sum(0).cpu()*b.prod()/125, len(xyz))
    history = torch.tensor([[[1, 3, 5, 2, 1], [1, 3, 5, 2, 1],
                             [1, 3, 4, 2, 1], [1, 0, 5, 2, 1]]], device=device)
    alive, core = gpu_labels._survival(history)
    assert alive.sum() == 3 and core.item() == 2


def write_raw(path, seed, side, *, broken=False, material="Ni"):
    rng = np.random.default_rng(seed)
    x = lattice(side)
    q = (x[None]+rng.normal(0, .012, (34, len(x), 3))).astype("f4")
    b = np.full((34, 3), float(side), dtype="f4")
    ticks = np.arange(34)*100
    if broken:
        ticks[18:] += 1
    meta = dict(material=material, seed=seed, T=600, hold_index=1)
    if seed % 2:
        meta["dt"] = .001
        np.savez(path, positions_A=q.astype("f2"), box_A=b[:, None]*np.eye(3),
                 md_step=ticks, metadata=meta if seed == 1 else json.dumps(meta))
    else:
        np.savez(path, positions=q-1, box_low=np.full_like(b, -1), box_high=b-1,
                 timesteps=ticks, dt_ps=.001, **meta)


def test_side_updates():
    groups = {13: range(163), 12: range(2)}
    assert local._side_updates(groups, 165) == {12: 2, 13: 163}
    assert local._side_updates(groups, 100) == {12: 1, 13: 99}
    assert local._side_updates(groups, 150) == {12: 2, 13: 148}
    assert local._side_updates(groups, 2) == {12: 1, 13: 1}
    assert local._side_updates(groups, 1) == {12: 0, 13: 1}
    assert local._side_updates({**groups, 8: range(1)}, 4) == {8: 1, 12: 1, 13: 2}
    tied = {s: range(3) for s in (13, 8, 12)}
    assert local._side_updates(tied, 2) == {8: 1, 12: 1, 13: 0}
    assert local._side_updates(tied, 4) == {8: 2, 12: 1, 13: 1}


def test_training_side_blocks(tmp_path, monkeypatch):
    raw, out = tmp_path/"raw", tmp_path/"out"
    raw.mkdir()
    for seed, side in enumerate((5, 6, 6, 5), 1):
        write_raw(raw/f"{seed}.npz", seed, side)
    rows = local.prepare(raw, out, forecast=2, device="cpu")
    small, large = sorted({r["side"] for r in rows})
    live, budgets = weakref.WeakSet(), []

    def retain(device, side, size, steps, pools):
        assert not live and pools == 1
        budgets.append((steps, side))
        return steps

    class TrackedStep(local.GraphStep):
        def __init__(self, model, backward):
            assert not live and all(p.grad is None for p in model.parameters())
            super().__init__(model, backward)
            live.add(self)

        def __call__(self, window, warm, steps, *, on_oom=None):
            if budgets[-1][1] == small and self.key is None:
                on_oom()  # Simulate the retry without requesting CUDA memory.
            return super().__call__(window, warm, steps)

    monkeypatch.setattr(local, "_retain_steps", retain)
    monkeypatch.setattr(local, "GraphStep", TrackedStep)
    local.train(out, device="cpu", updates=12, curriculum=True, reader_updates=1)
    assert not live
    assert budgets == [(n, s) for n in (1, 2) for s in (small, large)]
    entries = [json.loads(line) for line in (out/"metrics.jsonl").read_text().splitlines()]
    assert [r["update"] for r in entries] == list(range(1, 13))
    for stage in (1, 2):
        block = [r for r in entries if r["stage"] == stage]
        assert [r["side"] for r in block] == [small]*2 + [large]*4
        assert [r["retain_steps"] for r in block] == [0]*2 + [stage]*4


@pytest.mark.parametrize("device", DEVICES)
def test_local_run(tmp_path, device):
    raw, out = tmp_path/"raw", tmp_path/"out"
    raw.mkdir()
    write_raw(raw/"1.npz", 1, 5, broken=True)
    with pytest.raises(ValueError, match="consecutive"):
        local.read_raw(raw/"1.npz")
    for i in range(1, 5):
        write_raw(raw/f"{i}.npz", i, 5+i%2)
    local.main(["run", "--raw", str(raw), "--out", str(out), "--forecast", "16",
                "--updates", "2", "--reader-updates", "2", "--device", device, "--draws", "1"])
    _, ck = restore(out/"v4_full96.pt")
    assert {s["seed"] for s in ck["sources"]} == {1, 2, 3}
    assert len({s["side"] for s in ck["sources"]}) == 2
    assert ck["step_ps"] == .1 and ck["trained_steps"] == 16 and ck["loss_all_steps"]
    assert set(pd.read_csv(out/"parents.csv").parent) == {4}
    for path in ("scores.csv", "points.csv"):
        frame = pd.read_csv(out/path)
        assert len(frame) and (frame.forecast_ps == 1.6).all()
        assert set(frame.meter) == {"graph", "structural"}
    for record in (out/"metrics.jsonl").read_text().splitlines():
        val = json.loads(record)["op_bpc_step"]
        assert np.isfinite(val) and val > 0

    # Verify dual Steinhardt + PTM evaluation on the exact same checkpoint & rollouts
    shutil.copytree(out / "labels", out / "labels_ptm")
    local.evaluate(out, arm="v4_full96", draws=1, device=device, labels="both", reader_updates=2)
    assert (out / "v4_full96_ptm_readers.pt").is_file()
    ptm_scores = pd.read_csv(out / "ptm" / "scores.csv")
    assert len(ptm_scores) and (ptm_scores.label_source == "ptm").all()
    assert (out / "ptm" / "eval" / "audit_summary.json").is_file()


def test_subset_transfer_eval(tmp_path, monkeypatch):
    raw, extra, prepared = tmp_path/"raw", tmp_path/"extra", tmp_path/"prepared"
    raw.mkdir()
    extra.mkdir()
    for seed, material in enumerate(("Al", "Al", "Ni", "Ni", "Al", "Ni"), 1):
        write_raw((raw if seed <= 4 else extra)/f"{seed}.npz", seed, 5, material=material)
    rows = local.prepare(raw, prepared, forecast=2, device="cpu", extra_train=[extra])
    shutil.copytree(prepared/"labels", prepared/"labels_ptm")
    source, target = tmp_path/"Al", tmp_path/"Ni"
    for dest in (source, target):
        local.main(["subset", "--src", str(prepared), "--out", str(dest), "--materials", dest.name])
        assert json.loads((dest/"manifest.json").read_text())["subset"] is True
        assert local._manifest(dest) == ([r for r in rows if r["material"] == dest.name], 2)
        for folder in ("fields", "labels", "labels_ptm"):
            assert (dest/folder).samefile(prepared/folder)

    ckpt = local.train(source, device="cpu", updates=1, reader_updates=1)
    local.evaluate(source, device="cpu", draws=1, labels="both", reader_updates=2)
    ptm = source/"v4_full96_ptm_readers.pt"
    original = {p: p.read_bytes() for p in (ckpt, ptm)}
    heads = {mode: torch.load(p, weights_only=True) for mode, p in
             (("steinhardt", ckpt), ("ptm", ptm))}
    assert {r["parent"] for r in heads["ptm"]["train_rows"]} == {1, 5}

    def forbidden(*args, **kwargs):
        pytest.fail("Transfer must never invoke reader training or local PTM caching")

    evaluate_batch = local._evaluate_batch

    def verify_batch(root, batch, model, readers, *args):
        assert root == target and not model.training and torch.is_inference_mode_enabled()
        evaluate_batch(root, batch, model, readers, *args)
        torch.testing.assert_close(model.state_dict(), heads["steinhardt"]["model"], rtol=0, atol=0)
        for mode, (graph, structural, *_) in readers.items():
            assert not graph.training and not structural.training
            torch.testing.assert_close(graph.state_dict(), heads[mode]["graph"], rtol=0, atol=0)
            torch.testing.assert_close(structural.state_dict(), heads[mode]["structural"], rtol=0, atol=0)

    monkeypatch.setattr(local, "_fit_readers", forbidden)
    monkeypatch.setattr(local, "_load_or_fit_ptm_readers", forbidden)
    monkeypatch.setattr(local, "_evaluate_batch", verify_batch)
    provenance = {"source_arm", "source_materials", "target_split"}
    for split, expected in (("test", [4]), ("all", [3, 4])):
        dest = tmp_path/split
        args = ["transfer-eval", "--checkpoint", str(ckpt), "--target", str(target),
                "--out", str(dest), "--device", "cpu", "--draws", "1"]
        local.main(args + (["--split", split, "--labels", "both"] if split == "all" else []))
        for mode, sub in (("steinhardt", "."), ("ptm", "ptm")):
            for name in ("parents.csv", "points.csv", "scores.csv", "eval/by_parent.csv", "eval/audit_table.csv"):
                frame = pd.read_csv(dest/sub/name)
                ref = pd.read_csv(source/sub/name)
                assert set(frame) == set(ref) | provenance
                assert set(frame.source_materials) == {"Al"} and set(frame.source_arm) == {"v4_full96"}
                assert set(frame.label_source) == {mode}
                assert set(frame.target_split) == set(frame.split) == {split}
                if name == "parents.csv":
                    assert frame.parent.unique().tolist() == expected
                    assert set(frame.material) == {"Ni"} and len(frame) == 18*len(expected)
            report = json.loads((dest/sub/"eval/audit_summary.json").read_text())
            reference = json.loads((source/sub/"eval/audit_summary.json").read_text())
            assert set(report) == set(reference) | provenance
            assert report["source_materials"] == "Al" and report["source_arm"] == "v4_full96"
            assert report["target_split"] == split and report["parents"] == len(expected)
            assert report["forecast_steps"] == 2 and report["forecast_ps"] == .2
    assert all(p.read_bytes() == contents for p, contents in original.items())
    assert not list(target.glob("*.pt"))

    # Even a target-local file must never substitute for missing source readers.
    ptm.rename(target/ptm.name)
    with pytest.raises(FileNotFoundError):
        local.transfer_eval(ckpt, target, tmp_path/"missing", labels="ptm", device="cpu")
    local.transfer_eval(ckpt, target, tmp_path/"auto", draws=1, device="cpu")
    assert (tmp_path/"auto/parents.csv").is_file() and not (tmp_path/"auto/ptm").exists()


def test_segment_clock_and_atom_order(tmp_path):
    parts = []
    for k in (0, 3):
        root = tmp_path / str(k)
        root.mkdir()
        parts.append(dict(first_frame=k, stop_frame=k+3, raw_start=0, path=str(root)))
        np.save(root/"positions.npy", np.ones((3, 2, 3)))
        np.save(root/"box_low.npy", np.zeros((3, 3)))
        np.save(root/"box_high.npy", np.ones((3, 3)))
        np.save(root/"atom_ids.npy", [1, 2])
        np.save(root/"timesteps.npy", np.arange(k, k+3)*100)
    src = dict(frames=6, parts=parts, stride_md_steps=100, first_step=0,
               dt_ps=.1, source="x", seed=3, split="train")
    good = data.read_segments(src, 0, 6)
    data.check_clock(good["timesteps"], good["md_step_ps"])
    np.save(root/"timesteps.npy", [400, 500, 600])
    with pytest.raises(ValueError, match="consecutive"):
        data.read_segments(src, 0, 6)
    np.save(root/"atom_ids.npy", [2, 1])
    with pytest.raises(ValueError, match="Atom order"):
        data.read_segments(src, 0, 6)
