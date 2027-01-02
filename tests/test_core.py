"""Standalone CPU contracts for EmergentWM v1.0."""
from itertools import permutations, product
import math
from pathlib import Path

import pytest
import torch

import emergentwm as ew

torch.set_num_threads(1)


def _prefix(frames=17):
    lattice = 1. + 3 * torch.cartesian_prod(*[torch.arange(4)] * 3).double()
    q = lattice + .1 * torch.randn(frames, len(lattice), 3, dtype=torch.double)
    return q, torch.randn_like(q), q.new_full((frames, 3), 12.)


def test_standalone_purity_and_mdl_kraft_coding():
    root = Path(ew.__file__).parent
    forbidden = ("phasewm", "lagwm", "gpu_labels", "ovito", "ptm", "q4", "q6", "harmonic", ".mass")
    for path in root.glob("*.py"):
        text = path.read_text(encoding="utf-8").lower()
        assert not any(token in text for token in forbidden), path
    assert not any(isinstance(m, torch.nn.Linear) for m in ew.ExplicitSPDE().modules())
    assert b"\r" not in (root.parent / "tools/liquid/run_emergent_overnight.sh").read_bytes()
    assert ew.mdl_equation_bits([0, 0, 0]) == 1
    assert ew.mdl_equation_bits([.01, 0, -.02]) == 3 + 2 + 2 + 4
    for width in (1, 2, 3):
        lengths = [ew.mdl_equation_bits(w, step=1) for w in product(range(-4, 5), repeat=width)]
        assert sum(2.**-length for length in lengths) <= 1.


def test_spatial_tsc_operators_and_projector_identifiability():
    torch.manual_seed(7)
    assert [ew.grid_cells(n) for n in (12, 1024, 2048, 16384)] == [4, 6, 8, 16]
    x, v, box = _prefix(2)
    q = x / box[:, None]
    swapped = q[..., [1, 0, 2]].clone()
    swapped[..., 0] = 1 - swapped[..., 0]

    def transform(field):
        return field.transpose(1, 2).flip(1)

    bands = ew.structural_descriptors(q)
    assert bands.shape == (2, 64, 23) and (bands >= 0).all()
    torch.testing.assert_close(ew.structural_descriptors(swapped), bands)
    mean, rho = ew.deposit_tsc(q, v)
    raw = ew.deposit_raw(q, v)
    field = torch.randn_like(mean)
    torch.testing.assert_close(ew.deposit_tsc(swapped, v), (transform(mean), transform(rho)))
    torch.testing.assert_close(raw.sum((1, 2, 3)), v.sum(1))
    torch.testing.assert_close((raw * field).sum(), (v * ew.gather_tsc(q, field)).sum())
    for axes in permutations(range(3)):
        for signs in product((1., -1.), repeat=3):
            mirrors = [i+1 for i, sign in enumerate(signs) if sign < 0]
            mapped = raw.permute(0, *(a+1 for a in axes), 4).flip(mirrors)
            torch.testing.assert_close(ew.deposit_raw(q[..., list(axes)]*q.new_tensor(signs), v), mapped)
    assert rho.sum((1, 2, 3)).abs().max() < 1e-12
    s, d, thermal, length = ew.observe_frame(x, v, 12.)
    torch.testing.assert_close(d, rho)
    torch.testing.assert_close(length, x.new_full((2, 1), 3.))
    # Independently compute the peculiar kinetic energy at a single cell.
    indicator = torch.zeros_like(d)
    indicator[:, 0, 0, 0] = 1
    weights = ew.gather_tsc(q, indicator)
    local = (weights * (v - mean[:, 0, 0, 0, None]).square()).sum((1, 2)) / weights.sum((1, 2))
    global_ke = (v - v.mean(1, True)).square().sum(2).mean(1)
    torch.testing.assert_close(thermal[:, 0, 0, 0, 0], (local/global_ke).log())
    for op in (ew.metric_laplacian, ew.metric_grad_sq):
        torch.testing.assert_close(op(transform(field), 2.), transform(op(field, 1.)) / 4)
    assert ew.metric_laplacian(field, 1.).sum((1, 2, 3)).abs().max() < 1e-12
    for original, rotated in zip(ew.radial_spectral(field, 64), ew.radial_spectral(transform(field), 64)):
        assert original.is_floating_point() and original.mean((1, 2, 3)).abs().max() < 1e-12
        torch.testing.assert_close(rotated, transform(original))
    wave = field.new_tensor([1., 0., -1., 0.])[None, :, None, None, None].expand_as(field).contiguous()
    for band, width in zip(ew.radial_spectral(wave, 64), (.5, 1.2, 2.5)):
        torch.testing.assert_close(band, wave*math.exp(-.5*(math.pi/2/width)**2))

    # Inject five nuisance directions into time-correlated observations.
    s = x.new_empty(2, 12, 4, 4, 4, 23).normal_()
    for i in range(1, 12):
        s[:, i] += .8 * s[:, i-1]
    d, th = torch.randn_like(s[..., :1]), torch.randn_like(s[..., :1])
    z = ew.nuisance_coordinates(d, th)
    s += z @ x.new_empty(5, 23).normal_()
    for rank in (1, 2, 3):
        p = ew.CollectiveProjector(rank).fit(s, d, th)
        c = p(s)
        torch.testing.assert_close(p(s[:, 4]), c[:, 4])
        cov = torch.cov(torch.cat((c, z), -1).flatten(0, -2).T)
        torch.testing.assert_close(cov[:rank, :rank], torch.eye(rank, dtype=s.dtype))
        assert cov[:rank, rank:].abs().max() < 1e-10
        assert (c.var((2, 3, 4)).mean((0, 1)) > 1e-3).all()
        assert (p.eigenvalues.diff() > 0).all() and (p.tau_ps.diff() > 0).all()
        assert (p.A[17:].sum(0) > 0).all()
        assert p.observables(c, d, th).shape == (*s.shape[:-1], 25)


@torch.no_grad()
def test_explicit_spde_conservation_memory_and_printable_laws():
    torch.manual_seed(11)
    assert ew.STRIDE == 8 and 120 * ew.DT_PS == 96.
    law = ew.ExplicitSPDE(2, True, memory_ps=[.8, 3.2]).double()
    rho, thermal, c = (.1 * torch.randn(2, 3, 4, 4, 4, k, dtype=torch.double) for k in (1, 1, 2))
    rho -= rho.mean((2, 3, 4), True)
    state = law.initialize(rho, thermal, c, rho.new_full((2, 3, 1), 3.),
                           rho.new_tensor([[-.5, 0], [.5, 1]]), 64)
    decay = torch.exp(-.8/law.memory_ps)
    torch.testing.assert_close(state.memory, decay*c[:, 0] + (1-decay)*c[:, 1])
    phi, glob = ew.build_library(state)
    assert phi.shape[-1] == len(law.terms) and glob.shape[-1] == len(law.box_terms)
    assert {"c1*c2", "c1*(1-c2)", "mem(1)", "mem(2)", "fft_low(u)", "|grad(u)|^2"} <= set(law.terms)
    law.W[0, law.terms.index("rho")] = .03
    law.W[2, law.terms.index("mem(1)")] = .1
    law.box_W[0] = .5
    nxt = law(state, stochastic=False)
    torch.testing.assert_close(nxt.rho, state.rho + .8*.03*ew.metric_laplacian(state.rho, 1.))
    torch.testing.assert_close(nxt.memory, decay*state.memory + (1-decay)*state.c)
    torch.testing.assert_close(nxt.log_length, rho.new_tensor([[0.], [.008]]))
    law.W[2:, law.terms.index("u^3")] = 2.
    for step, frame in enumerate(law.rollout(state), 1):
        assert frame.fields.isfinite().all() and frame.log_length.isfinite().all()
        assert frame.log_length[0] == 0 and frame.rho.sum((1, 2, 3)).abs().max() < 1e-11
    assert step == 120
    equations = law.format_equations()
    for term in ("delta rho", "div(", "lap(", "delta th", "delta c2", "delta ell", "3.2 ps",
                 "# active terms", f"B_struct = {law.structural_bits()} bits"):
        assert term in equations


class _MockMD:
    """Static positions, unit native force norm and a known linear pressure response."""
    def __init__(self):
        self.starts, self.guides, self.steps = [], [], []

    def set_state(self, q, v, box, types=None):
        self.q, self.v, self.box = q, v, box
        self.starts.append((q, v, box))

    def get_state(self):
        return dict(q=self.q, v=self.v, box=self.box, ke=5., press_xyz=(12.-self.box)*1602176.634)

    def eval_forces(self):
        return torch.ones_like(self.q)/math.sqrt(3), None, None

    def step_block(self, n, **controls):
        assert controls == dict(mode=1, temp_start=500., tau_t=.1)
        self.steps.append(n)

    def step_guided(self, n, guide_force, **controls):
        self.guides.append(guide_force)
        self.step_block(n, **controls)


def test_guided_md_descent_and_precursor_surgery_physics():
    torch.manual_seed(881)
    q, v, box = _prefix()
    md = _MockMD()
    probe = ew.probe_softness(md, q, v, box, 500.)
    assert md.steps == [200]*3 and float(probe) == pytest.approx(math.log(5./12**4))
    cage = ew.cage_diffusivity(q, box)
    offsets = q.new_tensor([-1., 0., 1.])
    calibration = ew.ControlCalibration.fit(probe + offsets, cage + 2*offsets)
    torch.testing.assert_close(calibration.prefix(cage + 2*offsets), calibration.probe(probe + offsets))

    projector = ew.CollectiveProjector(2).double()
    projector.D[-2, 16] = 1.
    s, d, th, length = ew.observe_frame(q[:1], v[:1], box[:1])
    c = projector(s)
    target = ew.EmergentState(d, th, c, c, length.new_full((1, 1), math.log(.99)),
                              length.new_zeros(1, 2), 64, length)
    guides = {}
    for arm in ew.GUIDANCE_ARMS:
        md = _MockMD()
        goal = target._replace(thermal=th + 2.) if arm == "true_future_field" else target
        ew.guided_md_descent(md, q, v, box, 500., projector, goal, arm,
                             guided_blocks=16, block_steps=100, relax_steps=400)
        torch.testing.assert_close(md.starts[0], (.99*q[16:], v[16:], .99*box[16:]))
        assert md.steps == [100]*16 + [400] and len(md.guides) == 16
        force = torch.stack(md.guides)
        assert force.sum(-2).abs().max() < 1e-12 and force.norm(dim=-1).max() <= .35 + 1e-12
        guides[arm] = force
    assert not guides["unguided_md"].any() and guides["predicted_field"].any()
    assert not torch.allclose(guides["predicted_field"], guides["true_future_field"])
    overlap = q.clone()
    overlap[16, 0] = overlap[16, 1]
    with pytest.raises(ValueError, match="distance"):
        ew.guided_md_descent(_MockMD(), overlap, v, box, 500., projector, target)

    md = _MockMD()
    paths = ew.precursor_surgery(md, q[16], v[16], box[16], 500., projector)
    assert md.steps == [100]*(128*3) and paths["control"][0].shape == (128, 64, 3)
    assert not torch.isin(paths["hot_ids"], paths["cold_ids"]).any()
    torch.testing.assert_close(md.starts[0][1][0], v[16])
    for arm, (_, velocities, _) in zip(("hot", "cold"), md.starts[1:]):
        ids = paths[arm + "_ids"]
        assert ids.unique().numel() == 32 and paths[arm][0].shape == (128, 64, 3)
        before, after = v[16, ids], velocities[0, ids]
        torch.testing.assert_close(after.sum(0), before.sum(0), atol=1e-12, rtol=0.)
        torch.testing.assert_close(after.square().sum(), before.square().sum(), atol=1e-12, rtol=0.)
        assert abs(((before-before.mean(0))*(after-after.mean(0))).sum()) < 1e-12


def test_hypothesis_ladder_discovery_and_cli_pipeline(tmp_path):
    from tools.liquid import emergent_experiment as ex

    assert ew.HYPOTHESIS_LADDER == {
        "H1_CNT_Markov": (1, False), "H2_1Field_MZ": (1, True), "H3_2Step_Markov": (2, False),
        "H4_2Step_MZ": (2, True), "H5_3Field_MZ": (3, True),
    }
    torch.manual_seed(52)
    frames = 33
    q, v, box = (a.reshape(6, frames, *a.shape[1:]).float() for a in _prefix(6*frames))
    clock = torch.arange(frames, dtype=torch.double)*.1
    train = dict(q=q[:4], v=v[:4], box=box[:4], time_ps=clock, probe_log_ratio=torch.arange(4.))
    test = dict(q=q[4:], v=v[4:], box=box[4:], time_ps=clock.repeat(2, 1),
                temps=torch.full((2, frames), 500.), species=torch.zeros(64, dtype=torch.long))
    file = tmp_path/"bank.pt"
    torch.save(dict(train=train, test=test), file)
    argv = ["--bank", str(file), "--out", str(tmp_path), "--device", "cpu", "--control", "prefix",
            "--updates", "3", "--draws", "2", "--batch", "1"]
    result = ex.main(["run", *argv])
    resumed = ex.main(["train", *argv])
    assert result["selected"] == min(resumed["ladder"], key=lambda k: resumed["ladder"][k]["B_total"])
    assert (tmp_path/"summary.json").is_file() and result["timing"]["horizon_ps"] == 1.6
    assert result["field"].keys() == ew.HYPOTHESIS_LADDER.keys()
    assert len(result["lead_auc"]) == 7
    for name, stats in result["field"].items():
        assert 0 <= stats["P10"] <= 1 and 0 <= stats["MAE"] <= 100
        assert 0 < stats["RMST10"] <= 1.6 and stats["ms_per_96ps"] is None
        model, projector, calibration = ex.load_rung(tmp_path, name, "cpu")
        assert projector.rank == model.rank and calibration.scale > 0
        for w in model.parameters():
            torch.testing.assert_close(w*100, (w*100).round())
    # Verify both the held-out readout and physical lead time independently of fit.
    x = torch.randn(3, 5, 2)
    y = torch.rand(3, 5)*50
    read = ex.leave_one_parent_out(x, x[None], y, [0, 0, 1])
    y[:2] += 10
    torch.testing.assert_close(ex.leave_one_parent_out(x, x[None], y, [0, 0, 1])[:, :2], read[:, :2])
    phase = torch.zeros(frames, 64, dtype=torch.long)
    phase[24, :20] = 1
    report = ex.precursor_analysis(q[0], v[0], box[0], phase, projector, "Al")
    assert report["onset_frame"] == 24 and 0 <= report["lead_auc"][0]["c2"] <= 1
    test["time_ps"][1, 17:] += .1
    torch.save(dict(train=train, test=test), file)
    with pytest.raises(ValueError, match="0.1 ps"):
        ex.load_split(file, "test")
