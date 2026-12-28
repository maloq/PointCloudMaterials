"""CPU contracts for dynamic velocity observations and joint spatial diagnostics."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from fibwm import data, fields, gpu_fields, velocity
from fibwm.correlation import distributional_score
from fibwm.geometry import geometry
from fibwm.model import Config, WorldModel
from fibwm.train import backward_objective, checkpoint_config, restore
from tools.liquid import local_70_30 as local, meter, physics_eval as pe
from test_physics_eval import checkpoint

ARMS = ("v46_mr_vel", "v46_fe_vel", "v46_flow4_vel")


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(46)
        yield
    torch.set_num_threads(threads)


def reference(x, v, box, r0, side):
    """Independent dense pair matrix, full 3x3 covariance and both sparse kernels."""
    d = x[:, None] - x[None]
    d -= box * np.rint(d / box)
    length = np.linalg.norm(d, axis=-1)
    mask = (length > 1e-8) & (length <= 1.32*r0)
    axis = d / np.where(mask, length, 1)[..., None]
    u = v - v.mean(0)
    u /= np.sqrt((u*u).sum(1).mean() + 1e-12)
    speed = (u*u).sum(1)
    direction = u / np.sqrt(speed[:, None] + 1e-12)
    along = (direction[:, None] * axis).sum(-1)
    def neighbors(values):
        return (values * mask).sum(1) / mask.sum(1).clip(1)
    pair = neighbors(direction @ direction.T)
    longitudinal = neighbors(-along * along.T)
    result = []
    for sigma in (None, fields.SIGMA*r0):
        w = fields.weights(x, box, side, sigma=sigma).toarray()
        w /= np.where(w.sum(1) > 0, w.sum(1), 1)[:, None]
        diff = u - (w @ u)[:, None]
        cov = np.einsum("ni,nij,nik->njk", w, diff, diff)
        temp = cov.trace(axis1=1, axis2=2)
        dev = cov - temp[:, None, None] * np.eye(3) / 3
        aniso = np.sqrt((dev*dev).sum((1, 2)) + 1e-12) - 1e-6
        kurt = np.log1p((w @ speed**2) / ((w @ speed)**2).clip(1e-6))
        result.append(np.column_stack((np.linalg.norm(w @ direction, axis=1), w @ pair,
                                       w @ longitudinal, temp, aniso, kurt)))
    return np.stack(result, 1)


@pytest.mark.parametrize("chem", [False, True])
def test_projection_and_definitions(chem):
    rng = np.random.default_rng(42)
    box = np.array([6., 6.1, 6.2])
    x = rng.random((85, 3)) * box
    x[:4] = [[0, 0, 0], [1.32, 0, 0], [0, 0, 0], [5.9, 0, 0]]
    v = rng.normal(size=x.shape)
    args = x, x + .02*v, box, 1., 5
    kwargs = dict(types=np.arange(len(x)) % 2, chem_fields=chem)
    start = 4 + 2*chem
    cpu = fields.project(*args, **kwargs, vel=v, vel_fields=True)
    tensor = gpu_fields.project(*args, **kwargs, vel=v, vel_fields=True, device="cpu")
    assert cpu.shape == (125, 2, 50 + 2*chem)
    np.testing.assert_allclose(tensor.numpy(), cpu, atol=1e-6)
    np.testing.assert_allclose(cpu[..., start:start+6], reference(x, v, box, 1., 5), atol=1e-7)
    base = fields.project(*args, **kwargs)
    np.testing.assert_array_equal(np.concatenate((cpu[..., :start], cpu[..., -40:]), -1), base)
    cfg = Config(chem_fields=chem, vel_fields=True, scalars=18)
    assert torch.equal(pe.extract_vel_invariants(tensor, cfg), tensor[..., start:start+6].flatten(-2))
    torch.testing.assert_close(pe.universal_invariants(tensor), pe.universal_invariants(torch.from_numpy(base)))
    zeros = fields.project(*args, **kwargs, vel=np.zeros_like(v), vel_fields=True)
    assert np.isfinite(zeros).all() and not zeros[..., start:start+6].any()


def test_o3_boost_scale_and_zero_gradients():
    assert velocity.COLLECTIVE_NAMES == ("v_coh", "v_pair", "v_long", "v_temp", "v_aniso", "v_kurt")
    v, pos = torch.randn(2, 19, 3, dtype=torch.double)
    i, j = torch.triu_indices(19, 19, offset=1)
    d = pos[j] - pos[i]
    w = torch.rand(4, 19, dtype=v.dtype)
    w /= w.sum(1, keepdim=True)
    w[0] = 0

    def observe(v, d):
        return velocity.collective_moments(w @ velocity.collective_products(v, i, j, d))

    expected = observe(v, d)
    assert not expected[0].any()
    rotation = torch.linalg.qr(torch.randn(3, 3, dtype=v.dtype)).Q
    for transform in (rotation, -rotation):
        for scale in (1., -7., .5):
            actual = observe(scale*v @ transform + 3., d @ transform)
            torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
    still = torch.zeros_like(v, requires_grad=True)
    y = observe(still, d*0)
    assert not y.any()
    y.sum().backward()
    assert still.grad.isfinite().all()


def trajectory(seed=1, frames=9):
    rng = np.random.default_rng(seed)
    sites = np.indices((5,)*3).reshape(3, -1).T
    q = sites + rng.normal(0, .03, (frames, len(sites), 3))
    md = dict(positions=q, box=np.full((frames, 3), 5.), timesteps=np.arange(frames)*100,
              md_step_ps=.001, seed=seed, source="Ni", split="train")
    return md, rng.normal(size=q.shape)


def test_packet_validation_and_legacy(tmp_path):
    md, v = trajectory()
    opts = dict(history=2, forecast=2, windows=2, pitch=1., vel_fields=True)
    for bad in (None, v[:-1], np.full_like(v, np.nan)):
        with pytest.raises(ValueError, match="velocities"):
            data.prepare(md, tmp_path/"bad", velocities=bad, **opts)
    for device in (None, "cpu"):
        path = tmp_path/str(device)
        data.prepare(md, path, device=device, velocities=v, batch_frames=3, chem_fields=True, **opts)
        x, meta, _ = data.load(path, training=True, vel_fields=True, mmap=device is None)
        assert meta["vel_fields"] and x.shape == (2, 4, 125, 2, 52)
        with np.load(path) as a:
            assert "velocity" not in a and a["vel_fields"].item()
        if device is None:
            expected = x.copy()
        else:
            np.testing.assert_allclose(x, expected, atol=1e-6)
    model = WorldModel(Config(vel_fields=True, chem_fields=True, scalars=18))
    model.calibrate([torch.zeros_like(torch.from_numpy(x))])
    assert (model.scale[:, 4:12] == .01).all()
    for chem in (True, False):
        with pytest.raises(ValueError, match="vel_fields"):
            Config(vel_fields=True, chem_fields=chem, scalars=15+2*chem)
    old = WorldModel(Config())
    restored = WorldModel(checkpoint_config({}))
    assert not restored.cfg.vel_fields
    restored.load_state_dict(old.state_dict(), strict=True)


@pytest.mark.parametrize("arm", ARMS)
def test_all_steps_and_gradients(tmp_path, arm):
    md, v = trajectory(frames=20)
    path = tmp_path/"packet.npz"
    data.prepare(md, path, pitch=1., history=3, forecast=16, velocities=v, vel_fields=True)
    values, meta, _ = data.load(path, training=True)
    x = torch.from_numpy(values).float().requires_grad_()
    model = WorldModel(local.config(**local.ARMS[arm]))
    assert model.obs_width == 50 and model.obs_scalars == 10 and model.cfg.scalars == 16
    model.calibrate([x])
    stats = backward_objective(model, x, torch.tensor([meta["pitch_r0"]]), 3, atoms=125,
                               checkpoint_steps=4, correlation_weight=.3)
    assert stats.isfinite().all() and stats[0] > 0
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert (x.grad[:, 3:, ..., 4:10].abs().sum(2) > 0).all()


def test_joint_quantiles():
    geo = geometry(5, torch.ones(2), 3.6, 2.8, .75)
    x = torch.randn(1, 5, 125, 2, 52)
    y = x.repeat(2, 1, 1, 1, 1)
    y[..., 4:6] += 4
    assert distributional_score(x, y, geo) == 0
    y[..., 6:12] += 1
    y.requires_grad_()
    loss = distributional_score(x, y, geo)
    assert loss > 0
    loss.backward()
    assert (y.grad[:, 1:, ..., 6:12].abs().sum(2) > 0).all()


@pytest.mark.parametrize("arm", ARMS)
def test_local_run(tmp_path, arm):
    raw, out = tmp_path/"raw", tmp_path/"out"
    raw.mkdir()
    for seed in (1, 2):
        md, v = trajectory(seed, 33)
        np.savez(raw/f"Ni_{seed}.npz", **md, T=600, velocities_A_ps=v)
    local.main(["run", "--raw", str(raw), "--out", str(out), "--device", "cpu",
                "--arm", arm, "--vel-fields", "--pitch", "1.", "--forecast", "16",
                "--updates", "1", "--reader-updates", "1", "--draws", "1"])
    model, meta = restore(out/f"{arm}.pt")
    assert model.cfg.vel_fields and meta["loss_all_steps"]
    assert meta["operator_step_ps"] == (.4 if arm == "v46_flow4_vel" else .1)
    assert meta["trained_steps"] == 16 and meta["trained_ps"] == 1.6
    assert set(pd.read_csv(out/"parents.csv").parent) == {2}
    with pytest.raises(ValueError, match="collective velocity"):
        local.train(out, arm="v4_full96", device="cpu", updates=1)


def test_velocity_coordinate_coupling():
    x = torch.randn(2, 128, 18)
    v = torch.cat((x[..., :6], torch.randn(2, 128, 6)), -1)
    phi = torch.linspace(0, 1, 128).repeat(2, 1)
    phi[:, 32], phi[:, 95] = .25, .75
    v[..., 0] = phi
    pool = []
    same = pe.velocity_coord_coupling((x, x), (v, v), (phi, phi), pool=pool)
    assert same.pop("VC_corr_r") == 1 and all(value == 0 for value in same.values())
    corr, phase, counts = pe._coupling_tables(pool[0][0])
    sample = torch.cat((x[..., :9], v[..., :6]), -1).flatten(0, 1)
    torch.testing.assert_close(corr, torch.corrcoef(sample.double().T)[:9, 9:])
    for k, mask in enumerate((phi < .25, (phi >= .25) & (phi <= .75), phi > .75)):
        assert counts[k] == mask.sum()
        torch.testing.assert_close(phase[k], v[mask][:, :6].double().mean(0))
    shuffled = pe.velocity_coord_coupling((x, x), (v, v.flip(1)), (phi, phi))
    assert shuffled["W1_vel_err"] == 0 and shuffled["VC_corr_err"] > 75
    assert shuffled["VC_corr_r"] < .5 and shuffled["VC_phase_err"] > 10
    shifted = v.clone().view(2, 128, 2, 6)
    shifted[..., :3] += shifted.std(1, unbiased=False).mean(0)[:, :3]
    metrics = pe.velocity_coord_coupling((x, x), (v, shifted.flatten(-2)), (phi, phi))
    assert metrics["W1_vel_err"] == pytest.approx(50.)
    assert metrics["W1_vdir_err"] == pytest.approx(100.)
    assert metrics["W1_vdist_err"] == 0


def test_physics_cache_run_and_score(tmp_path, monkeypatch, capsys):
    from tools.md import fast_eam_gpu as md

    class Engine:
        def __init__(self, *args, **kwargs):
            self.elapsed_steps = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def set_state(self, *args, **kwargs):
            self.elapsed_steps = 0

        def step_block(self, n, **kwargs):
            self.elapsed_steps += n

        def get_state(self):
            frame, v = trajectory(self.elapsed_steps, 1)
            return dict(q=frame["positions"], box=frame["box"], v=v)

    cases = [(t, "Ni", kind, 0., 700., 1, 7)
             for t, kind in zip("ABC", ("sphere", "4_droplets", "slab_z"))]
    monkeypatch.setattr(pe, "_schedule", lambda materials: cases)
    monkeypatch.setattr(pe, "_template", lambda *args: (None, None, 0))
    monkeypatch.setattr(md, "FastEAMBatchedGPU", Engine)
    monkeypatch.setattr(md, "thermal_velocities", lambda *a, **k: np.zeros((1, 125, 3)))
    monkeypatch.setattr(gpu_fields, "estimate_r0", lambda *args, **kwargs: 1.)
    project = gpu_fields.project_trajectory
    monkeypatch.setattr(gpu_fields, "project_trajectory", lambda *a, **kw: project(*a, **kw, device="cpu"))
    cache = tmp_path/"sym.pkl"
    small = pe._simulate(*cases[0], [5])["proj"][5]
    assert "hists_vel" not in small and "hists" not in small
    pe.main(["cache", "--out", str(cache), "--sides", "5", "--with-vel-hists"])
    packets = pd.read_pickle(cache)
    for key in ("key_vel", "t0_vel", "key_inv", "meter_ang5"):
        np.testing.assert_array_equal(small[key], packets["A"][0]["proj"][5][key])
    for t in "ABC":
        pr = packets[t][0]["proj"][5]
        assert pr["t0_vel"].shape == (1, 125, 12)
        assert pr["key_vel"].shape == (1, len(pr["key_ps"]), 125, 12)
        assert pr["hists_vel"].shape == (1, 16, 125, 2, 6)
        assert all(pr[k].dtype == np.float16 for k in ("key_vel", "t0_vel", "hists_vel"))
        np.testing.assert_array_equal(pr["hists_vel"][:, -1].reshape(1, 125, 12), pr["t0_vel"])
        frame, v = trajectory(2000, 1)
        q = frame["positions"][0]
        expected = fields.project(q, q, frame["box"][0], 1., 5, vel=v[0], vel_fields=True)
        np.testing.assert_array_equal(pr["t0_vel"][0], expected[..., 4:10].reshape(125, 12).astype("f2"))
    cfg = Config(dynamics="flow_step", flow_stride=4, flow_ode_steps=1, width=8, vel_fields=True, scalars=16)
    path = checkpoint(tmp_path, "vel.pt", cfg, meter.Meter())
    out = ["--out", str(tmp_path)]
    capsys.readouterr()
    pe.main(["run", "--models", f"vel:7:{path}", "--cache", str(cache), "--side", "5", "--draws", "2", *out])
    output = capsys.readouterr().out
    assert "VC_corr_r" in output and "W1_vel_err" in output
    pe.main(["score", *out])
    assert capsys.readouterr().out == output
    for name in pe.FILES:
        df = pd.read_csv(tmp_path/f"{name}.csv")
        assert np.isfinite(df.filter(regex="^(VC_|W1_)")).all().all()
    plots = json.loads((tmp_path/"vel_coord_coupling.json").read_text())["vel:Ni"]
    assert tuple(plots["velocities"]) == velocity.COLLECTIVE_NAMES
    for source in ("md", "wm"):
        assert np.shape(plots[f"R_{source}"]) == (9, 6)
        assert np.shape(plots[f"phase_{source}"]) == (3, 6)
        assert sum(plots[f"counts_{source}"]) == 3*125*(2 if source == "wm" else 1)
