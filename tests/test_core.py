"""Five fast core contract tests covering PhaseWM v8.3, LagWM v7.0, and experiment pipelines."""
import ast
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import lagwm
import phasewm as pw
from phasewm import graph
from phasewm.graph import image
from phasewm.objectives import _box_drift, _cage_ratio
from tools.liquid import v83_experiment as experiment
from tools.liquid import v83_hypotheses as hypotheses
from tools.liquid.v70_eval import load_any_simulator


class _BallisticEngine:
    """Minimal restart engine with exact clock and strict force-label seal."""
    def __init__(self, material, atoms, batches, device, seed):
        self.elapsed_steps = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def set_state(self, q, v, box, types=None):
        self.q, self.v, self.box = q, v, box

    def step_block(self, n, dt, **controls):
        self.q = (self.q + self.v * n * dt) % self.box[:, None]
        self.elapsed_steps += n

    def get_state(self):
        return dict(q=self.q, v=self.v, box=self.box)

    def eval_forces(self):
        raise AssertionError("Trajectory arms must never request force labels")


def _sample(b=2, n=12, **kwargs):
    torch.manual_seed(83)
    model = pw.PhaseOperator(pw.PhaseConfig(hidden=16, **kwargs)).double()
    grid = torch.cartesian_prod(*[torch.arange(3, dtype=torch.double)] * 3)[:n]
    q = 4.0 * grid + 1.0 + 0.3 * torch.rand(b, n, 3, dtype=torch.double)
    v = torch.randn_like(q)
    s = model.initialize(q, v - v.mean(1, True), 12.0, torch.arange(n) % 2, force_scale=0.003)
    eps = q.new_empty(b, n + 1, model.noise_width).normal_()
    return model, s, eps


def test_clean_boundaries_and_label_seal():
    forbidden = ("atomwm", "fibwm", "hypowm", "cleanwm")
    for file in Path(pw.__file__).parent.glob("*.py"):
        src = file.read_text(encoding="utf-8").lower()
        for word in (*forbidden, "lagwm", "gpu_labels", "q4", "q6", "harmonic", ".mass"):
            assert word not in src, (file.name, word)
    runner = ast.parse(Path(experiment.__file__).read_text(encoding="utf-8"))
    labels = [n for n in ast.walk(runner) if isinstance(n, (ast.Import, ast.ImportFrom))
              and "gpu_labels" in ast.unparse(n)]
    sealed = next(n for n in runner.body if getattr(n, "name", "") == "sealed_evaluation")
    assert len(labels) == 1 and labels[0] in list(ast.walk(sealed))
    suite = ast.parse(Path(hypotheses.__file__).read_text(encoding="utf-8"))
    allowed = {node for fn in suite.body if getattr(fn, "name", "") in ("_label_al_trajectories", "_ttt88_row")
               for node in ast.walk(fn)}
    assert all(n in allowed for n in ast.walk(suite) if isinstance(n, (ast.Import, ast.ImportFrom))
               and "gpu_labels" in ast.unparse(n))


@torch.no_grad()
def test_phasewm_symmetries_reversibility_and_code_absorption():
    model, s, eps = _sample(multi_law=True, use_memory=False)
    model.field.local.weight.zero_()
    model.field.local.bias[0] = -1000.0
    p = pw.ProtocolControl(mode=0)
    z = torch.randn(2, model.cfg.z_law_dim, dtype=s.q.dtype) * 0.1

    # Conservative K=10 OBABO time-reversibility & skin_rebuild=3 exactness
    end = model.step(s, p, noise=eps * 0.0, z_law=z)
    rev = model.step(end._replace(v=-end.v), p, noise=eps * 0.0, z_law=z)
    torch.testing.assert_close(image(rev.q - s.q), torch.zeros_like(s.q), atol=1e-12, rtol=0)
    torch.testing.assert_close(rev.v, -s.v, atol=1e-11, rtol=0)

    # O(3) reflection + atom permutation equivariance & Newton 3rd-law momentum conservation
    rot = torch.linalg.qr(torch.randn(3, 3, dtype=s.q.dtype)).Q
    rot[:, 0].neg_()
    perm = torch.randperm(s.q.size(1))
    s_loc = s._replace(q=0.42 + 0.16 * s.q)
    s_rot = s_loc._replace(q=(s_loc.q[:, perm] @ rot).remainder(1),
                           v=s_loc.v[:, perm] @ rot, types=s_loc.types[:, perm])
    eps_rot = eps.clone()
    eps_rot[:, :-1] = (eps[:, perm].unflatten(-1, (-1, 3)) @ rot).flatten(-2)
    a, b = model.step(s_loc, p, eps, z), model.step(s_rot, p, eps_rot, z)
    torch.testing.assert_close(b.v, a.v[:, perm] @ rot, atol=1e-10, rtol=1e-10)
    forces, _, _ = model.predict_mechanics(s_loc, z)
    assert forces.sum(1).abs().max() < 1e-12

    # Exact MDL mean-code absorption invariance
    shift = z.mean(0)
    z_shifted = z.clone()
    model.absorb_code_(shift, z_shifted)
    after = model.step(s_loc, p, eps, z_shifted)
    torch.testing.assert_close(after.v, a.v, atol=1e-11, rtol=1e-11)


def test_phasewm_loss_spread_and_twenty_fs_probe():
    model, s, _ = _sample(n=8, substeps=10)
    # A later window keeps the trajectory reference in its state and radial memory.
    ref = s.length[:, 0].expand(-1, 3)*.99
    later = model.initialize(*pw.state_to_physical(s), l_ref=ref)
    torch.testing.assert_close(later.l_ref, .99*s.length)
    assert not torch.allclose(later.m, s.m)
    env = s.q.new_zeros(2, 8)
    later.length.requires_grad_()
    later.l_ref.requires_grad_()
    pressure = model.field(later, env).pressure
    summary = model._summary(env, pressure, later, (2*s.v+7.).requires_grad_())
    assert pressure.requires_grad and summary.requires_grad
    assert summary.shape == (2, 41)

    p = pw.ProtocolControl(mode=0)
    # A single particle moves ballistically, with the same memory target at both resolutions.
    with torch.no_grad():
        one = model.initialize(s.q[:1, :1]*12., s.v[:1, :1], 12.)
        zero = s.q.new_zeros(1, 2, model.noise_width)
        coarse = model.step(one, p, zero, substeps=4, full_step=True)
        fine = model.step(one, p, zero)
        probe = model.step(one, p, zero, substeps=2)
        speed = one.v*one.v_ref/one.length
        torch.testing.assert_close(image(coarse.q-one.q), .1*speed)
        torch.testing.assert_close(image(probe.q-one.q), .02*speed)
        assert not torch.allclose(one.m, fine.m)
        torch.testing.assert_close(coarse.m, fine.m)
        torch.testing.assert_close(probe.m, one.m.lerp(fine.m, .2))

    oracle = pw.FastEAMOracle(engine=_BallisticEngine)
    forks = oracle.branch_short(*pw.state_to_physical(s), p, replicas=2, probe_substeps=2)
    assert forks.valid.all() and forks.probe_time_ps.tolist() == [0.0, 0.02] and forks.time_ps.tolist() == [0.0, 0.1]
    loss = pw.phase_loss(
        model, s,
        forks.path.select(slice(0, None, 2)), (0.1, 1.0, 0.01), p,
        paired=forks.path.select(slice(1, None, 2)),
        probe_substeps=2, rollout_substeps=4,
        probe_target=forks.probe_path.select(slice(0, None, 2)),
        probe_paired=forks.probe_path.select(slice(1, None, 2)),
    )
    loss.backward()
    assert torch.isfinite(loss) and model.field.read.weight.grad[:13].norm() > 0

    # Deterministic coherent drift omits direct box-drift penalties; collective score supervises box paths.
    error = s.q.new_tensor(.5, requires_grad=True)
    det = s._replace(length=s.length*error.exp())
    with patch.object(model, "rollout", side_effect=[[det], [s.select([0, 1, 0, 1])]]) as roll:
        score = pw.phase_loss(model, s, pw.state_path([s, s]), protocol=p, rollout_substeps=4)
    assert [call.kwargs["substeps"] for call in roll.call_args_list] == [4, 4]
    grad_err = torch.autograd.grad(score, error, allow_unused=True)[0]
    assert grad_err is None or grad_err.abs().item() == 0.

    # Check per-step and cumulative log strains and the detached ratio of batch means.
    q = torch.zeros(2, 3, 32, 3)
    length = torch.tensor([0., .01, .03]).exp().view(1, 3, 1, 1).expand(2, -1, -1, -1)
    path = pw.Path(q, q, length)
    torch.testing.assert_close(_box_drift(path, .01, 2), torch.tensor([[1., 2., 1., 3.]]).expand(2, 4))
    a = path._replace(length=torch.ones_like(length))
    b = pw.Path(q.clone(), q.clone(), a.length)
    b.q[:, 1] = torch.tensor([.1, .2])[:, None, None]
    b.v[:, 1] = 2.
    spread = torch.tensor([[.1, 1.], [.5, 1.]], requires_grad=True)
    ratio = _cage_ratio(a, b, (1., 1., 1.), spread)
    assert not ratio.requires_grad
    torch.testing.assert_close(ratio, torch.tensor([.5, 1.5]))


def test_experiment_train_and_shared_simulator(tmp_path):
    with patch.object(experiment, "run_bank", side_effect=lambda args: args):
        cli = ["run-clean476", "--bank", "unused", "--out", str(tmp_path)]
        defaults = experiment.main(cli)
        enabled = experiment.main([*cli, "--multi-fidelity", "--hidden", "160", "--cutoff", "2.28",
                                   "--max-neighbors", "104", "--substeps", "20", "--probe-substeps", "4"])
    assert not defaults.multi_fidelity and enabled.multi_fidelity and defaults.strain_probe == 0.
    assert (defaults.hidden, defaults.cutoff, defaults.substeps) == (96, 2.05, 10)
    assert (enabled.hidden, enabled.cutoff, enabled.max_neighbors, enabled.substeps, enabled.probe_substeps) == (
        160, 2.28, 104, 20, 4)
    assert (defaults.updates, defaults.max_h) == (180, 6)
    full = pw.PhaseConfig(max_h=defaults.max_h)
    assert experiment._training_fidelity(full, enabled, 108) == (2, None)
    assert experiment._training_fidelity(full, enabled, 109) == (6, None)
    assert experiment._training_fidelity(full, defaults, 1) == (6, None)

    t = torch.arange(19, dtype=torch.float64) * 0.1
    grid = torch.cartesian_prod(*[torch.arange(2.0)] * 3) * 5.0 + 2.0
    data = dict(q=grid + 0.1 * torch.rand(2, 19, 8, 3), v=torch.randn(2, 19, 8, 3),
                box=torch.full((2, 19, 3), 12.0), time_ps=t,
                material=["Al", "Ni"], temp_K=[476.0, 960.0])
    cfg = pw.PhaseConfig(hidden=12, max_h=2, substeps=4, multi_law=True)
    m = pw.PhaseOperator(cfg)
    args = SimpleNamespace(out=tmp_path, arm="raw", updates=1, seed=83, batch=5, micro_batch=3, fork_batch=3,
                           fork_every=1, cont_every=20, probe_substeps=1, audit_updates=0,
                           lr=5e-4, mdl_beta=1e-3, mdl_decay=0.04, proto_tangents=False)
    _, _, rows = experiment.train(data, m, pw.FastEAMOracle(engine=_BallisticEngine), args, "cpu")
    assert rows[0]["live"] > 0 and rows[0]["fork_parents"] == 3
    assert (rows[0]["archive_frames"], rows[0]["archive_ps"], rows[0]["rollout_substeps"]) == (2, .2, 4)
    assert json.loads((tmp_path/"metrics.jsonl").read_text(encoding="utf-8")) == rows[0]

    start = m.initialize(*(data[k][:, 0] for k in ("q", "v", "box"))).select([0, 1, 0, 1])
    controls = experiment.HOLD.features(4)
    controls[2] = pw.ProtocolControl(mode=1).features(1)[0]
    assert experiment._strain_probe(start, controls, 83, amp=defaults.strain_probe) is start
    probed = experiment._strain_probe(start, controls, 83, amp=.012)
    torch.testing.assert_close(probed.length, experiment._strain_probe(start, controls, 83, amp=.012).length)
    assert torch.equal(probed.length[:3], start.length[:3])
    assert 0 < (probed.length[3]/start.length[3]).log().abs().item() <= .012
    assert torch.equal(probed.q, start.q) and torch.equal(probed.l_ref, start.l_ref)

    ckpt = tmp_path / "v83.pt"
    torch.save(dict(version=m.version, config=asdict(cfg), model=m.state_dict()), ckpt)
    loaded, sim = load_any_simulator(ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    dev = next(loaded.parameters()).device
    q_out = sim(data["q"][:1, :17].to(dev), data["v"][:1, :17].to(dev),
                data["box"][:1, :17].to(dev), steps=4, chunk=2)[0]
    assert q_out.shape == (1, 4, 8, 3) and q_out.isfinite().all()

    m.eval().requires_grad_(False)
    prefix = tuple(data[k][:, :17] for k in ("q", "v", "box"))
    cpu_sim = pw.PhaseSimulator(m, graphs=False)
    codes = m.encode_law(*prefix)
    inferred = cpu_sim(*prefix, steps=1, draws=2, seed=7)
    with patch.object(m, "encode_law", side_effect=AssertionError("Ignored explicit code")):
        explicit = cpu_sim(*prefix, steps=1, draws=2, seed=7, z_law=codes.double())
        torch.testing.assert_close(explicit, inferred)
        shared = pw.chunked_rollout(m, *prefix, steps=1, simulator=cpu_sim, z_law=codes[0])
        torch.testing.assert_close(shared, cpu_sim(*prefix, steps=1, z_law=codes[:1]))

    p = experiment.HOLD.features(1)
    s = m.initialize(*(x[:1] for x in prefix), protocol=p)
    target = pw.physical_path(*(data[k][:1, 16:18] for k in ("q", "v", "box")))
    window = hypotheses._window(m, s, p, target, 83)
    scales = tuple(torch.tensor(x) for x in (.1, 1., .01))
    fit, metrics = hypotheses.optimize_code(lambda z, _: window.loss(m, z, scales), codes[0], steps=1)
    assert fit.shape == (16,) and fit.norm() <= cfg.z_max
    assert metrics["loss_otp"] <= min(metrics["loss_encoder"], metrics["loss_zero"])
    batched, _, _ = hypotheses._score(m, window, torch.stack((codes[0], fit)), scales)
    torch.testing.assert_close(batched, torch.tensor([metrics["loss_encoder"], metrics["loss_otp"]]))
    points = torch.zeros(4, cfg.z_law_dim)
    points[:, 0] = torch.tensor([-.51, -.49, .49, .51])
    assert hypotheses.ward_labels(points, 2).tolist() == [0, 0, 1, 1]
    sweep = list(hypotheses.dictionary_sweep(m, points, points, targets=[4, 2, 1], steps=[.1]))
    assert [r["K_eff"] for r, _, _ in sweep[2:]] == [2, 2, 1]
    assert sweep[-1][0]["total_mdl_bits"] < sweep[-2][0]["total_mdl_bits"]


@torch.no_grad()
def test_lagwm_v70_and_radius_graph_parity():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    q_unit = torch.rand(2, 65, 3, device=dev)
    ref = graph.cell_list(q_unit.cpu(), 1.8, 32, whole_shells=True)
    got = graph.radius_graph(q_unit, 1.8, 32, check_overflow=True).cpu()
    torch.testing.assert_close(got, ref)

    wm = lagwm.LagrangianWorldModel().to(dev).eval()
    sim = lagwm.LagrangianSimulator(wm)
    q = torch.rand(1, 17, 16, 3, device=dev) * 7.0
    v = torch.randn(1, 17, 16, 3, device=dev)
    box = torch.full((1, 17, 3), 7.0, device=dev)
    q_f, v_f, b_f = sim(q, v, box, steps=2, draws=1)
    assert q_f.shape == v_f.shape == (1, 2, 16, 3) and b_f.shape == (1, 2, 3) and q_f.isfinite().all()
