"""Cross-device regression tests for the standalone liquid workflow."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from fibwm import data, fields, gpu_fields
from fibwm.geometry import geometry
from fibwm.liquid import physical_moments
from fibwm.model import WorldModel
from fibwm.train import restore
from tools.liquid import gpu_labels, local_70_30 as local, meter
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
    np.testing.assert_array_equal(actual.cpu(), ref)
    np.testing.assert_array_equal(ref[0], [36, 24, 16, 0, 0])
    net = meter.Meter().to(device)
    geo = geometry(side, torch.tensor([1.51], device=device), 3.6, 2.8, .75)
    inputs = net.inputs(torch.randn(1, 5, side**3, 2, 44, device=device), geo)
    meter.loss(net, inputs, inputs.new_ones((1, 1, side**3, 3))).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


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
@pytest.mark.parametrize("material", ["Ni", "Al", "Cu", "Fe", "Ta"])
def test_crystal_and_causality(device, material):
    x = lattice(6, material in ("Fe", "Ta"))
    rng = np.random.default_rng(24)
    q = x[None]+rng.normal(0, .008, (7, len(x), 3))
    b = np.full((7, 3), 6.)
    q[-1] = rng.random(x.shape)*6
    y, cells, phase = gpu_labels.label_trajectory(q, b, material, 8, device=device,
                                                  batch_frames=2, return_phase=True)
    assert y.shape == (7, len(gpu_labels.COLUMNS))
    assert cells.shape == (7, 512, 3)
    assert (y[:6, 0] > .95*len(x)).all() and y[-1, 0] < .01*len(x)
    assert ((phase[:6] == (3 if material in ("Fe", "Ta") else 1)).float().mean() > .95)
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


def write_raw(path, seed, side, *, broken=False):
    rng = np.random.default_rng(seed)
    x = lattice(side)
    q = (x[None]+rng.normal(0, .012, (34, len(x), 3))).astype("f4")
    b = np.full((34, 3), float(side), dtype="f4")
    ticks = np.arange(34)*100
    if broken:
        ticks[18:] += 1
    meta = dict(material="Ni", seed=seed, T=600, hold_index=1)
    if seed % 2:
        meta["dt"] = .001
        np.savez(path, positions_A=q.astype("f2"), box_A=b[:, None]*np.eye(3),
                 md_step=ticks, metadata=meta if seed == 1 else json.dumps(meta))
    else:
        np.savez(path, positions=q-1, box_low=np.full_like(b, -1), box_high=b-1,
                 timesteps=ticks, dt_ps=.001, **meta)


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
    import shutil
    shutil.copytree(out / "labels", out / "labels_ptm")
    local.evaluate(out, arm="v4_full96", draws=1, device=device, labels="both", reader_updates=2)
    assert (out / "v4_full96_ptm_readers.pt").is_file()
    ptm_scores = pd.read_csv(out / "ptm" / "scores.csv")
    assert len(ptm_scores) and (ptm_scores.label_source == "ptm").all()
    assert (out / "ptm" / "eval" / "audit_summary.json").is_file()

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
