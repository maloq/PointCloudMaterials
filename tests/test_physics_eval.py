"""CPU contract tests for the spatial benchmark, including stochastic replay."""
from dataclasses import asdict, replace
from itertools import product
import json
import pickle
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from fibwm import data, timing
from fibwm.model import Config, TimeState, WorldModel
from test_v4_general import rotations
from tools.liquid import meter, physics_eval as pe


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(127)
        yield
    torch.set_num_threads(threads)


def test_real_spherical_harmonics_and_chemistry():
    # Project basis recovered by least squares on rotated 3-D unit bonds.
    rotation, _ = rotations()
    x = torch.randn(2, 7, 11, 2, 44)
    inv = pe.universal_invariants(x)
    assert inv.shape == (2, 7, 11, 18)
    assert torch.isfinite(inv).all()
    torch.testing.assert_close(pe.universal_invariants(x @ rotation), inv, atol=1e-6, rtol=1e-6)
    chem = torch.cat((x[..., :4], torch.randn_like(x[..., :2]), x[..., 4:]), -1)
    assert torch.equal(pe.universal_invariants(chem), inv)
    channels = inv.unflatten(-1, (2, 9))
    assert torch.equal(channels[..., :4], x[..., :4])
    for i, (start, end) in enumerate([(4, 7), (7, 12), (12, 19), (19, 28), (28, 41)], 4):
        expected = (x[..., start:end].square().mean(-1) + 1e-8).sqrt()
        torch.testing.assert_close(channels[..., i], expected)
    x[..., -3:] = 1e5
    assert torch.equal(pe.universal_invariants(x), inv)
    zeros = pe.universal_invariants(torch.zeros_like(x).half())
    assert zeros.dtype == torch.float32
    torch.testing.assert_close(zeros[..., 4:9], torch.full_like(zeros[..., 4:9], 1e-4), atol=1e-10, rtol=0)


def test_cold_slab_pooled_axis_numpy_and_tensor():
    def slab(mat, temp, sign):
        grid = torch.zeros(2, 6, 6, 6, 18)
        grid[..., 0, :] = 1
        grid[..., -1, :] = 3
        grid[..., 3, :] = 2 + sign * torch.arange(1, 19)
        return dict(material=mat, T_hold=temp, proj={6: dict(t0_inv=grid.flatten(1, 3).numpy())})

    axes = pe.fit_universal_axes([slab("Ni", 950, -1), slab("Fe", 900, -1), slab("Ni", 850, 1)], 6)
    for mat, sign in (("Ni", 1), ("Fe", -1)):
        axis = axes[mat]
        a = torch.full((18,), 2.)
        b = a + sign * torch.arange(1, 19)
        torch.testing.assert_close(axis["mu_l"], a)
        torch.testing.assert_close(axis["mu_c"], b)
        torch.testing.assert_close(axis["std"], torch.full_like(a, (.5 + 1e-6)**.5))
        torch.testing.assert_close(axis["contrast"], (a-b).abs())
        x = torch.stack([a, b, .4*a+.6*b, 2*b-a])
        expected = torch.tensor([0., 1., .6, 2.])
        torch.testing.assert_close(pe.universal_phi(x, axis), expected)
        np.testing.assert_allclose(pe.universal_phi(x.numpy(), axis), expected, atol=1e-6)


@pytest.mark.parametrize("extra", [(), (3,), (2, 3)])
def test_w1_per_replica_draw_and_channel(extra):
    md = torch.arange(2*24*18).view(2, 24, 18).float()
    wm = md.flip(1).view(2, *(1,)*len(extra), 24, 18).expand(2, *extra, 24, 18)
    contrast = torch.arange(1, 19).float()
    assert all(v == 0 for v in pe.gpu_w1_errors(wm, md, contrast).values())
    assert all(v == 100 for v in pe.gpu_w1_errors(wm+contrast, md, contrast).values())
    for name, ids in (("kin", [0, 1, 2, 3, 9, 10, 11, 12]), ("q123", [4, 5, 6, 13, 14, 15]),
                      ("q46", [7, 8, 16, 17])):
        shift = torch.zeros(18)
        shift[ids] = contrast[ids]
        result = pe.gpu_w1_errors(wm+shift, md, contrast)
        assert result.pop("W1_all9_err").item() == pytest.approx(100*len(ids)/18)
        assert result.pop(f"W1_{name}_err") == 100
        assert all(v == 0 for v in result.values())


def history(side=5, batch=1):
    return dict(hists=torch.randn(batch, 16, side**3, 2, 44).numpy()*.15,
                pitches=np.linspace(1.2, 1.4, batch, dtype="f"))


@pytest.mark.parametrize("mode", ["multirate", "free_energy", "fe_hybrid", "flow_step"])
@torch.inference_mode()
def test_two_packet_parity_with_single_naive_rollout(mode):
    cfg = Config(dynamics=mode, multi_rate=True, width=8, environment=5, physical=True,
                 conserve_mass=True, micro_noise=True, flow_stride=4, flow_ode_steps=2,
                 conditional_prior=True, free_energy_width=9)
    if mode == "multirate":
        cfg = replace(cfg, allocation="time", bits=64., quiet_phase_prior=True)
    if mode == "fe_hybrid":
        cfg = replace(cfg, scalars=12, chem_fields=True)
    model, reader = WorldModel(cfg).eval(), meter.Meter().eval()
    runner = pe.RolloutRunner(model, reader, 5, tile=2)
    a, b = history(), history()
    b["pitches"][:] = 1.55
    h = torch.from_numpy(np.concatenate([a["hists"], b["hists"]]))
    if cfg.chem_fields:
        h = torch.cat([h[..., :4], torch.zeros_like(h[..., :2]), h[..., 4:]], -1)
    times = (40,) if mode == "multirate" else (4, 8)
    torch.manual_seed(88)
    st = model.initialize(h, torch.tensor([1.2, 1.55]), atoms=torch.full((2,), 8192.))[0]
    assert isinstance(st, TimeState) == (mode == "multirate")
    seq = [s for s, _ in model.rollout(st, times[-1]*10)]
    expected = []
    for t in times:
        window = torch.stack([s.z for s in seq[10*t-5:10*t]], dim=1)
        full = model.decode(st._replace(z=window))
        mass, loc = reader.observe(full, st.geometry)
        counts = meter.components_gpu(loc.half(), 5)[:, 0, 0]
        profile = mass.view(2, 5, 5, 5).sum((1, 2))
        x = full[:, -1]
        if cfg.chem_fields:
            x = torch.cat((x[..., :4], x[..., 6:]), -1)
        expected.append((counts, profile, pe.universal_invariants(x)))
    rng = torch.get_rng_state()
    torch.manual_seed(88)
    with patch.object(model, "decode", wraps=model.decode) as decode, \
            patch.object(model, "rollout", wraps=model.rollout) as rollout:
        results = list(runner.evaluate([dict(proj={5: a}), dict(proj={5: b})], times, 1))
    assert torch.equal(torch.get_rng_state(), rng)
    assert [c.args[1] for c in rollout.call_args_list] == [40]*(times[-1]//4)
    assert decode.call_count == len(times)
    for i, call in enumerate(rollout.call_args_list[1:], 1):
        state = call.args[0]
        assert torch.equal(state.z, seq[40*i-1].z)
        if isinstance(state, TimeState):
            assert state.bank.any() and torch.equal(state.bank, seq[40*i-1].bank)
    for j, call in enumerate(decode.call_args_list):
        end = times[j]*10
        assert torch.equal(call.args[0].z, torch.stack([s.z for s in seq[end-5:end]], 1))
    for k, values in enumerate(zip(*expected), 2):
        actual = torch.cat([out[k] for out in results])
        assert torch.equal(actual, torch.stack(values, 1))


def test_tiling_reassembly_oom_retry_and_stride_guard(monkeypatch):
    model = WorldModel(Config(dynamics="flow_step", flow_stride=4))
    with pytest.raises(ValueError, match="stride"):
        pe.RolloutGraph(model, chunk=38)
    runner = pe.RolloutRunner(model, meter.Meter(), 5, tile=6)
    sizes = []

    def tile(h, pitch, times):
        sizes.append(len(h))
        if len(h) > 3:
            raise torch.cuda.OutOfMemoryError()
        return (torch.as_tensor(pitch),)

    monkeypatch.setattr(runner, "_tile", tile)
    packets = [dict(proj={5: history(batch=n)}) for n in (1, 3)]
    result = list(runner.evaluate(packets, (40,), 2))
    assert sizes == [6, 3, 3, 2]
    for (pitches,), packet in zip(result, packets, strict=True):
        np.testing.assert_array_equal(pitches, packet["proj"][5]["pitches"].repeat(2))
    with pytest.raises(ValueError, match="boundaries"):
        runner.evaluate(packets, (6,), 1)


def test_schedule_preserves_material_offsets_when_filtered():
    cases = list(pe._schedule(pe.BENCHMARK_SPECS))
    assert len(cases) == 51
    assert pe.SEEDS_EVAL == [777, 42, 137, 2025]
    for i, mat in enumerate(["Fe", "Ni", "Al"]):
        subset = list(pe._schedule([mat]))
        assert subset == cases[i*17:(i+1)*17]
        assert [x[-1] for x in subset] == [
            base + 1000*i + stride*j
            for base, stride, count in [(10000, 50, 8), (50000, 70, 3), (90000, 90, 6)]
            for j in range(count)]
        assert [x[-2] for x in subset] == [6]*8 + [8]*3 + [4]*6
        assert [x[2] for x in subset] == ["sphere"]*8 + [
            "1_sphere", "4_droplets", "8_droplets"] + ["slab_z"]*6
    assert cases[0] == ("A", "Fe", "sphere", 0., 1180., 6, 10000)
    assert cases[-1] == ("C", "Al", "slab_z", 2.6, 1040., 4, 92450)


@pytest.mark.parametrize("test", ["A", "C"])
def test_cache_exact_burst_clock_and_layout(test, tmp_path, monkeypatch):
    from fibwm import gpu_fields
    from tools.md import fast_eam_gpu as md

    class Engine:
        def __init__(self, mat, atoms, *, batches, seed, device):
            assert seed == 18

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def set_state(self, q, v, box, **kwargs):
            self.elapsed_steps = 0

        def step_block(self, n, **kwargs):
            self.elapsed_steps += n

        def get_state(self):
            return dict(q=np.full((2, 4, 3), self.elapsed_steps), box=np.full((2, 3), 1e5))

    def project(positions, boxes, *, r0, side):
        steps = positions[:, 0, 0]
        np.testing.assert_array_equal(np.diff(steps), 100)
        t = torch.as_tensor((steps[1:]-2000)/1000).float()
        return t[:, None, None, None].expand(-1, side**3, 2, 44)

    case = (test, "Ni", "slab_z" if test == "C" else "sphere", 0., 700., 2, 7)
    monkeypatch.setattr(pe, "_schedule", lambda materials: [case])
    monkeypatch.setattr(pe, "_template", lambda *a: (None, None, 0))
    monkeypatch.setattr(md, "FastEAMBatchedGPU", Engine)
    monkeypatch.setattr(md, "thermal_velocities", lambda *a, **k: np.zeros((2, 4, 3)))
    monkeypatch.setattr(gpu_fields, "estimate_r0", lambda *a, **k: 2.)
    monkeypatch.setattr(gpu_fields, "project_trajectory", project)
    path = tmp_path / "sym.pkl"
    pe.main(["cache", "--out", str(path), "--sides", "5", "6", "--materials", "Ni"])
    cache = pickle.loads(path.read_bytes())
    assert cache["sides"] == (5, 6)
    packet, = cache[test]
    keys, score = ((8, 12, 16, 24, 32), 12) if test == "C" else ((20, 40), 40)
    assert packet["forecast_steps"] == keys[-1]*10 and packet["history_fields"] == 16
    for side, p in packet["proj"].items():
        assert p["key_ps"] == keys and p["meter_ps"] == score
        assert p["t0_inv"].shape == (2, side**3, 18)
        assert not p["t0_inv"][..., 0].any()
        assert p["key_inv"].dtype == np.float16
        np.testing.assert_array_equal(p["key_inv"][0, :, 0, 0], keys)
        assert p["meter_ang5"].shape == (2, 5, side**3, 2, 22)
        np.testing.assert_allclose(p["meter_ang5"][0, :, 0, 0, 0], score+np.arange(-4, 1)*.1, atol=.02)


def caches(tmp_path):
    legacy, symmetric = {}, {}
    for test, kind, param in [("A", "sphere", 0.), ("B", "4_droplets", 6.6), ("C", "slab_z", 2.6)]:
        keys, score = (pe.FRONT, 12) if test == "C" else ((20, 40), 40)
        common = dict(material="Ni", kind=kind, param=param, T_hold=1280., box_L=48.)
        pr = history(side=6)
        legacy[test] = [dict(common, md_t0_tot=np.array([100.]), proj={6: pr},
                             md_fut_tot=100+np.arange(1, keys[-1]//2+1)[None, :])]
        inv = np.zeros((1, 216, 18), np.float16)
        inv[:, 3::6] = 1
        future = np.stack([inv+np.float16(t/64) for t in keys], 1)
        sym = dict(pitches=pr["pitches"], t0_inv=inv, key_ps=keys, key_inv=future, meter_ps=score,
                   meter_ang5=pr["hists"][:, -5:, ..., 19:41].astype(np.float16))
        symmetric[test] = [dict(common, proj={6: sym})]
    for name, pack in [("old", legacy), ("sym", symmetric)]:
        (tmp_path/name).write_bytes(pickle.dumps(pack))


def checkpoint(tmp_path, name, cfg, reader):
    path = tmp_path / name
    torch.save(dict(model=WorldModel(cfg).state_dict(), graph=reader.state_dict(), config=asdict(cfg),
                    format=data.FORMAT, sources=[dict(side=6)], **timing(16, 16)), path)
    return str(path)


def test_cli_symmetric_reuse_landscapes_and_saved_scores(tmp_path, capsys, monkeypatch):
    caches(tmp_path)
    cfg = Config(dynamics="free_energy", width=8, free_energy_width=7)
    reader = meter.Meter()
    first = checkpoint(tmp_path, "one.pt", cfg, reader)
    other = checkpoint(tmp_path, "two.pt", replace(cfg, dist_loss_weight=1.5), reader)
    specs = [dict(model="base", seed=5, path=first), dict(model="candidate", seed=5, path=other, side=6)]
    manifest = tmp_path/"manifest.json"
    manifest.write_text(json.dumps(specs))
    counts = []
    measure = pe.ObserveGraph.measure

    def track(self, x, geo):
        counts.append((len(x), x.size(-1)))
        return measure(self, x, geo)

    monkeypatch.setattr(pe.ObserveGraph, "measure", track)
    shared = ["--tag", "trial", "--out", str(tmp_path), "--baseline", "base"]
    with patch.object(pe, "RolloutRunner", wraps=pe.RolloutRunner) as runner:
        pe.main(["run", "--manifest", str(manifest), "--cache", str(tmp_path/"old"),
                 "--sym-cache", str(tmp_path/"sym"), "--draws", "1", *shared])
    assert runner.call_count == 1
    assert counts.count((1, 22)) == 3  # once per MD packet across both checkpoints
    assert counts.count((2, 44)) == 4  # A and B share initialization and a single observation
    assert counts.count((1, 44)) == 12  # C has initial fields and five forecasts per model
    assert not list(tmp_path.glob("trial_law_*.csv"))
    output = capsys.readouterr().out
    assert "Relative Error vs MD (%)" in output and "Error Reduction Factor" in output

    def csv(name):
        return pd.read_csv(tmp_path/f"trial_{name}.csv")

    a, b, c = map(csv, pe.FILES)
    for frame in (a, b, c):
        assert frame.model.tolist() == ["base", "candidate"]
        assert (frame.side == 6).all() and (frame.operator_step_ps == .1).all()
        assert frame.filter(regex="^W1_").shape == (2, 4)
        assert np.isfinite(frame.select_dtypes("number")).all().all()
    np.testing.assert_allclose(a.md_dPhi_40ps, .625)
    np.testing.assert_allclose(c.md_v_univ, .375, atol=1e-7)
    np.testing.assert_allclose(c.md_v, 12/8192.)
    assert (b.topology == "4_droplets").all()
    assert "md_meter_v" in c and "md_meter_dN_40ps" in a
    profiles = json.loads((tmp_path/"trial_testC_spatial_z_profiles.json").read_text())
    assert len(profiles) == 2
    for entry in profiles.values():
        assert entry["t_ps"] == [0, 8, 12, 16, 24, 32]
        for field in ("profiles", "md_phi_univ_z", "wm_phi_univ_z"):
            assert np.shape(entry[field]) == (6, 6)
        np.testing.assert_allclose(entry["md_phi_univ_z"][0], [0, 0, 0, 1, 0, 0], atol=1e-6)
    curves = csv("emergent_free_energy_landscapes")
    assert len(curves) == 122
    assert (curves[curves.phi == 0].dV == 0).all() and curves.dV.abs().max() > 0
    pe.main(["score", *shared])
    assert capsys.readouterr().out == output


def test_cli_legacy_models_explicit_paths(tmp_path, capsys):
    caches(tmp_path)
    cfg = Config(dynamics="flow_step", flow_stride=4, flow_ode_steps=1, width=8)
    path = checkpoint(tmp_path, "flow.pt", cfg, meter.Meter())
    pe.main(["run", "--cache", str(tmp_path/"old"), "--models", f"plain:42:{path}", "--draws", "1",
             "--side", "6", "--out", str(tmp_path)])
    text = capsys.readouterr().out
    assert "Relative Error vs MD" in text and "plain" in text
    assert not (tmp_path/"emergent_free_energy_landscapes.csv").exists()
    args = ["score"]
    for test, name in zip("ABC", pe.FILES):
        file = tmp_path/f"{name}.csv"
        frame = pd.read_csv(file)
        assert "W1_all9_err" not in frame and frame.operator_step_ps.item() == .4
        args.extend(["--test"+test, str(file)])
    pe.main(args)
    assert capsys.readouterr().out == text


def test_scorecard_averages_seeds_before_curve_error(capsys):
    rows = dict(material=["Fe"]*4, model=["old", "old", "new", "new"])
    a = pd.DataFrame(dict(rows, R_A=[5.]*4, dN_40ps=[5., 7., 7., 9.], md_dN_40ps=[10.]*4))
    b = a.rename(columns={"R_A": "topology"})
    c = a.rename(columns={"R_A": "T_K", "dN_40ps": "v_front_A_ps", "md_dN_40ps": "md_v"})
    errors = pe.relative_error_scorecard(a, b, c, baseline="old")
    np.testing.assert_allclose(errors.loc[("Fe", "old")], [40]*3)
    np.testing.assert_allclose(errors.loc[("Fe", "new")], [20]*3)
    factors = capsys.readouterr().out.split("Error Reduction Factor")[1]
    assert "2.0" in factors and "1.0" in factors


def test_energy_rms_point_masses_and_guards():
    x = torch.zeros(3, 4, 2)
    y = torch.tensor([[3., 4.]]).repeat(5, 1)
    expected = 2 * 5 / np.sqrt(2)
    assert pe.energy_u(x.flatten(0, 1), y) == pytest.approx(expected)
    assert pe.energy_u(y, y) == 0
    for paired, target in [(True, y[:3]), (False, y)]:
        ed, fair = pe.clustered_energy(x, target, paired)
        assert ed == pytest.approx(expected)
        if paired:
            torch.testing.assert_close(fair, torch.full((3,), expected / 2, dtype=torch.double))
        else:
            assert fair is None
        assert pe.clustered_energy(x, target * 0, paired)[0] == 0
    for bad_x, bad_y, paired in [(x[:1], y, False), (x, y[:1], False), (x[:, :1], y, False),
                                 (x, y, True), (x, y[:, :1], False)]:
        with pytest.raises(ValueError):
            pe.clustered_energy(bad_x, bad_y, paired)
    with pytest.raises(ValueError):
        pe.energy_u(y, y[:1])
    with pytest.raises(ValueError):
        pe._offdiag(torch.ones(2, 3))


def test_exact_binary_expectations_and_cluster_exclusion():
    # Enumerate the full Bernoulli(1/2) sample space, without Monte Carlo tolerances.
    scores = []
    for sample in torch.tensor(list(product([0., 1.], repeat=7))):
        x, y = sample[:4].view(2, 2), sample[4:]
        paired, fair = pe.clustered_energy(x, y[:2])
        independent, _ = pe.clustered_energy(x, y, paired=False)
        scores.append([pe.energy_u(x.flatten(), y), paired, independent, fair.mean()])
    np.testing.assert_allclose(np.mean(scores, axis=0), [0, 0, 0, .25], atol=1e-14)
    y = torch.tensor([0., 1., 3.])
    x = y[:, None].expand(-1, 4)
    ed, fair = pe.clustered_energy(x, y)
    assert ed == 0 and not fair.any()
    assert pe.energy_u(y, y) < 0  # Reusing a nonconstant sample violates independence.
    assert pe.clustered_energy(x.roll(1, 0), y)[1].min() > 0
    other = torch.tensor([2., 4.])
    assert pe.clustered_energy(x, other, False)[0] == pe.energy_u(y, other)


def test_fixed_scales_and_regime_boundaries():
    symmetric = {}
    parts = []
    for i, t in enumerate("ABC", 1):
        x = torch.randn(i, 8, 18).half() + i
        x[..., 0] = 4
        parts.append(x)
        symmetric[t] = [dict(proj={2: dict(t0_inv=x.numpy())}), dict(proj={})]
    scale = pe.fit_law_scales(symmetric, 2)
    expected = torch.cat(parts).float().flatten(0, 1).std(0, unbiased=False).clamp_min(1e-4)
    torch.testing.assert_close(scale, expected)
    assert scale[0] == pytest.approx(1e-4) and pe.fit_law_scales(symmetric, 5) is None
    for key in ("T_K", "T_hold"):
        p = dict(material="Ni", kind="slab_z", param=1, **{key: 1728.})
        assert pe.classify_regime(p) == "G2_front"
        assert pe.classify_regime(dict(p, kind="sphere")) == "G1_saddle"
        p[key] += .1
        assert pe.classify_regime(p) == "G3_melting"
        assert pe.classify_regime(dict(p, kind="sphere", param="0")) == "G0_quiescent"


def law_case(x, y, *, side=1, offset=0., scale=None, pitches=None):
    """Scalar phase increments, optionally spatial, also used as fractional count changes."""
    b, m = x.shape[:2]
    b2 = len(y)
    runner = SimpleNamespace(side=side, model=SimpleNamespace(cfg=Config()))
    h = torch.zeros(b, pe.HISTORY, side**3, 2, 44)
    initial = pe.universal_invariants(h[:1, -1]).expand(b2, -1, -1).clone()
    initial[..., 0] = offset
    future = initial.clone()
    future[..., 0] += y.reshape(b2, -1)
    pred = pe.universal_invariants(h[:, -1]).repeat_interleave(m, 0)
    pred[..., 0] = x.reshape(b*m, -1)
    pr = dict(hists=h.numpy(), pitches=np.ones(b))
    sp = dict(pitches=np.ones(b2) if pitches is None else pitches, t0_inv=initial, key_ps=(40,),
              key_inv=future[:, None])
    p = dict(material="Fe", kind="sphere", param=5., T_hold=1180., proj={side: pr})
    counts = pred[..., 0].mean(1, keepdim=True) * pe.ATOMS
    if b == b2:
        target = (future[..., 0].mean(1) - offset) * pe.ATOMS
        p.update(md_t0_tot=np.zeros(b), md_fut_tot=target[:, None].repeat(1, 20).numpy())
    axis = dict(mu_l=torch.zeros(18), std=torch.ones(18), w=torch.eye(18)[0])
    result = (torch.zeros(b*m), None, counts, None, pred[:, None])
    return pe.law_packet(runner, p, dict(proj={side: sp}), result, (40,), {}, axis,
                         torch.ones(18) if scale is None else scale)


def test_branching_beats_deterministic_half_growth_despite_matching_mean():
    y = torch.arange(100).float() % 2
    x = torch.tensor([[0., 1.]]).expand(len(y), -1)
    (branch,), histories = law_case(x, y)
    (average,), _ = law_case(x * 0 + .5, y)
    assert len(histories) == len(y) and x.mean() == y.mean() == .5
    for name in ("ED_phi_template", "ED_count_template"):
        assert branch[name] == pytest.approx(0, abs=.006)
        assert average[name] == pytest.approx(.5, abs=.006)
    assert branch["p_grow"] == branch["md_p_grow"] == .5


def test_voxel_scrambling_invisible_to_w1():
    y = (torch.arange(64) >= 32).float().repeat(2, 1)
    x = y[:, torch.randperm(64)][:, None].expand(-1, 3, -1)
    md, wm = (a[..., None].expand(*a.shape, 18) for a in (y, x))
    assert all(v == 0 for v in pe.gpu_w1_errors(wm, md, torch.ones(18)).values())
    (row,), _ = law_case(x, y, side=4)
    assert row["ED_field_template"] > 0 and row["ED_summary_template"] > 0
    assert row["ED_phi_template"] == 0


def test_fair_brier_recovers_true_probability_score():
    # Average across every draw sequence for p=.5 and both possible outcomes.
    values = torch.tensor(list(product([0., 1.], repeat=4)))
    x, y = values[:, :-1], values[:, -1]
    (row,), histories = law_case(x, y)
    assert row["fair_brier"] == pytest.approx(.25)
    assert ((x.mean(1) - y)**2).mean() > row["fair_brier"]
    df = pd.DataFrame(histories)
    np.testing.assert_allclose(df.p_grow, x.mean(1))
    np.testing.assert_array_equal(df.md_grow, y)
    np.testing.assert_allclose(df.groupby("md_grow").fair_brier.mean(), [.25, .25], atol=1e-7)
    assert law_case(y[:, None].expand(-1, 2), y)[0][0]["fair_brier"] == 0


def test_independent_origins_missing_scores_and_bad_calibration():
    x, y = torch.ones(2, 3), torch.ones(2)
    for target, kwargs in [(y, dict(offset=3.)), (y, dict(pitches=[1., 1.1])),
                           (torch.ones(5), dict(offset=4.))]:
        (row,), histories = law_case(x, target, **kwargs)
        assert not histories and not row["paired_replicas"] and row["B_md"] == len(target)
        assert row["ED_phi_template"] == 0 and "ES_phi" not in row
        if len(target) == 2:
            assert row["ES_count"] == row["fair_brier"] == 0
    for scale in [torch.ones(17), torch.zeros(18), torch.full((18,), torch.nan), -torch.ones(18)]:
        with pytest.raises(ValueError, match="calibration"):
            law_case(x, y, scale=scale)
    for a, b in [(x[:1], y), (x, y[:1]), (x[:, :1], y)]:
        assert law_case(a, b) == ([], [])
    with pytest.raises(FloatingPointError):
        law_case(x * torch.inf, y)


@pytest.mark.parametrize("chem,vel", list(product([False, True], repeat=2)))
def test_packet_layouts_and_missing_horizons(chem, vel):
    cfg = Config(chem_fields=chem, vel_fields=vel, scalars=18)
    runner = SimpleNamespace(model=SimpleNamespace(cfg=cfg), side=2)
    h = torch.randn(2, pe.HISTORY, 8, 2, 40 + cfg.obs_scalars)
    inv = pe.universal_invariants(h[:, -1])
    pr = dict(hists=h.numpy(), pitches=[1., 1.1])
    if vel:
        pr.update(hists_vel=h[..., -46:-40].numpy(),
                  hists=torch.cat([h[..., :-46], h[..., -40:]], -1).numpy())
    sp = dict(pitches=pr["pitches"], t0_inv=inv, key_ps=(40,), key_inv=inv[:, None])
    p = dict(material="Fe", kind="sphere", param=0., T_hold=1180., proj={2: pr})
    sym = dict(proj={2: sp})
    axis = dict(mu_l=torch.zeros(18), std=torch.ones(18), w=torch.ones(18))
    forecasts = torch.stack([inv+1, inv], 1).repeat_interleave(2, 0)
    result = (None, None, None, None, forecasts)
    for ref, direction, scale in [(None, axis, torch.ones(18)), (sym, None, torch.ones(18)), (sym, axis, None)]:
        assert pe.law_packet(runner, p, ref, result, (20, 40), {}, direction, scale) == ([], [])
    (row,), histories = pe.law_packet(runner, p, sym, result, (20, 40), {}, axis, torch.ones(18))
    assert row["horizon_ps"] == 40 and len(histories) == 2
    for key in ("field", "summary", "phi"):
        assert row[f"ED_{key}_template"] == pytest.approx(0, abs=1e-6)
        assert row[f"ES_{key}"] == pytest.approx(0, abs=1e-6)


def test_pareto_retention_matches_clusters_before_bootstrap():
    rows = []
    def add(regime, t, model, *scores):
        for seed, score in enumerate(scores):
            rows.append(dict(material="Fe", regime=regime, kind="slab_z" if regime == "G2_front" else "sphere",
                             param=0., T_K=1100., horizon_ps=t, model=model, seed=seed, ED_summary_template=score))
    add("G0_quiescent", 40, "base", .08, .12)
    add("G0_quiescent", 40, "growth", .15)
    add("G0_quiescent", 40, "steady", .11)
    add("G2_front", 8, "base", .2)
    add("G2_front", 12, "base", .2, .6)
    add("G2_front", 8, "growth", .1, .2, .3)
    add("G2_front", 12, "growth", .2)
    add("G2_front", 16, "growth", 99.)
    df = pd.DataFrame(rows)
    assert pe.pareto_retention_table(df[df.model == "base"], "base").empty
    table = pe.pareto_retention_table(df, "base", n_boot=200, seed=3)
    pd.testing.assert_frame_equal(table, pe.pareto_retention_table(df.sample(frac=1, random_state=5),
                                                                 "base", n_boot=200, seed=3))
    result = table.set_index(["regime", "model"])
    assert len(result) == 3 and result.loc[("G0_quiescent", "steady"), "status"] == "PASS"
    quiet = result.loc[("G0_quiescent", "growth")]
    assert quiet.n_clusters == 1 and quiet.status == "FAIL" and quiet.tol == .015
    assert quiet.ci95_upper == pytest.approx(.05)
    front = result.loc[("G2_front", "growth")]
    assert front.n_clusters == 2 and front.status == "PASS"
    np.testing.assert_allclose([front.baseline_mean, front.candidate_mean, front.delta_mean,
                                front.ci95_upper, front.tol], [.3, .2, -.1, 0, .03], atol=1e-14)


@pytest.mark.parametrize("chem,vel", list(product([False, True], repeat=2)))
@torch.no_grad()
def test_closure_deterministic_layouts_and_operator_perturbation(chem, vel):
    cfg = Config(chem_fields=chem, vel_fields=vel, scalars=18, width=8, micro_noise=True)
    model = WorldModel(cfg).eval()
    pitch, atoms = torch.ones(2), torch.full((2,), pe.ATOMS)
    h = torch.randn(2, pe.HISTORY, 125, 2, model.obs_width)
    model.center.fill_(1.)
    model.scale.fill_(2.)

    def simulate():
        state = model.initialize(h, pitch, atoms=atoms, sample=False)[0]
        future = [model.decode_latent(st.z, st.geometry, noise=False) * model.scale + model.center
                  for st, _ in model.rollout(state, 3, sample=False)]
        return torch.cat([h, torch.stack(future, 1)], 1)

    # A real lossy encoder need not recover the generating latent, even on a perfect rollout.
    fields = simulate()
    rng = torch.get_rng_state()
    for row in pe.closure_audit(model, fields, pitch, atoms, [1, 3]):
        assert row["rollout_rel"].max() < 1e-6
    assert torch.equal(rng, torch.get_rng_state())

    # Use an invertible last-frame encoder/decoder to check all reset errors as well.
    def encode(history, sample):
        assert not sample and history.shape[1] == pe.HISTORY
        return history[:, -1].flatten(-2), torch.zeros(2, cfg.environment), None, None

    increment = .25
    def step(state, *, sample, constants):
        assert not sample
        return state._replace(z=state.z + increment), None

    model.encoder.forward = encode
    model.decoder.forward = lambda z, geo: z.unflatten(-1, (2, model.obs_width))
    model.step = step
    fields = simulate()
    results = list(pe.closure_audit(model, fields, pitch, atoms, [3, 1]))
    assert [r["steps"] for r in results] == [1, 3]
    for row in results:
        assert row["ps"] == pytest.approx(.1 * row["steps"])
        for key in ("latent_rel", "latent_cos", "rollout_rel", "reset_rms", "rec_rms"):
            assert row[key].shape == (2,) and row[key].abs().max() < 1e-6
    increment = .5
    changed, = pe.closure_audit(model, fields, pitch, atoms, [3])
    assert changed["latent_rel"].min() > 0 and changed["latent_cos"].min() > 0
    torch.testing.assert_close(changed["reset_rms"], torch.full((2,), .75))
    torch.testing.assert_close(changed["rollout_rel"], torch.ones(2))
    for horizons in [[], [0], [1, 4]]:
        with pytest.raises(ValueError, match="histories"):
            list(pe.closure_audit(model, fields, pitch, atoms, horizons))
    model.cfg = replace(cfg, velocity="full")
    with pytest.raises(ValueError, match="velocity"):
        list(pe.closure_audit(model, fields, pitch, atoms, [1]))


def test_cli_law_paired_independent_and_saved_retention(tmp_path, capsys):
    caches(tmp_path)
    old, sym = (pd.read_pickle(tmp_path/name) for name in ("old", "sym"))
    for t in "ABC":
        packet = old[t][0]
        pr, sp = packet["proj"][6], sym[t][0]["proj"][6]
        pr.update(history(6, batch=2))
        for key in ("md_t0_tot", "md_fut_tot"):
            packet[key] = packet[key].repeat(2, axis=0)
        # A and C share origins. B uses three independent MD replicas for two WM histories.
        source = history(6, batch=3) if t == "B" else pr
        inv = pe.universal_invariants(torch.from_numpy(source["hists"][:, -1])).half().numpy()
        sp.update(pitches=source["pitches"], t0_inv=inv,
                  key_inv=np.stack([inv + np.float16(h/64) for h in sp["key_ps"]], 1),
                  meter_ang5=source["hists"][:, -5:, ..., 19:41].astype(np.float16))
    pd.to_pickle(old, tmp_path/"old")
    pd.to_pickle(sym, tmp_path/"sym")
    cfg = Config(dynamics="flow_step", flow_stride=4, flow_ode_steps=1, width=8, chem_fields=True, scalars=12)
    path = checkpoint(tmp_path, "law.pt", cfg, meter.Meter())
    shared = ["--tag", "law", "--out", str(tmp_path), "--baseline", "base"]
    pe.main(["run", "--models", f"base:1:{path}", f"candidate:1:{path}", "--cache", str(tmp_path/"old"),
             "--sym-cache", str(tmp_path/"sym"), "--draws", "2", *shared])
    output = capsys.readouterr().out
    assert "Law-Eval Retention" in output
    packets, histories, retention = (pd.read_csv(tmp_path/f"law_law_{name}.csv")
                                     for name in ("packets", "by_history", "retention"))
    assert len(packets) == 18 and len(histories) == 28 and len(retention) == 3
    assert set(retention.status) == {"PASS"} and (retention.delta_mean == 0).all()
    assert (packets.B == 2).all() and (packets.M == 2).all()
    assert (packets.history_fields == 16).all() and (packets.history_ps == 1.6).all()
    assert (packets.step_ps == .1).all() and (packets.operator_step_ps == .4).all()
    assert (packets.horizon_steps == packets.horizon_ps * 10).all()
    assert set(packets.horizon_ps) == {20, 40, *pe.FRONT}
    assert np.isfinite(packets[["ED_field_template", "ED_summary_template", "ED_phi_template"]]).all().all()
    independent = packets[~packets.paired_replicas]
    assert len(independent) == 4 and (independent.B_md == 3).all()
    assert independent[["ES_field", "ES_summary", "ES_phi"]].isna().all().all()
    assert histories.paired_replicas.all() and set(histories.replica_id) == {0, 1}
    counts = ["ES_count", "fair_brier", "p_grow", "md_p_grow", "ED_count_template"]
    assert np.isfinite(packets.loc[packets.horizon_ps == 40, counts]).all().all()
    assert packets.loc[packets.horizon_ps != 40, counts].isna().all().all()
    keys = ["model", "kind", "horizon_ps"]
    shared_scores = ["ES_field", "ES_summary", "ES_phi", "ES_count", "fair_brier", "p_grow", "md_p_grow"]
    means = histories.rename(columns={"md_grow": "md_p_grow"}).groupby(keys)[shared_scores].mean()
    pd.testing.assert_frame_equal(means, packets[packets.paired_replicas].set_index(keys)[shared_scores].sort_index())
    pe.main(["score", *shared])
    assert capsys.readouterr().out == output
