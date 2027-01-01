"""Five core contracts for atomic, temporal and legacy trajectory operators."""
import ast
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import pytest

import lagwm
import phasewm as pw
from phasewm import graph
from phasewm.graph import image
from phasewm.objectives import _box_drift, _cage_ratio
from phasewm.simulate import LEGACY_ROUTING_KEY
from tools.liquid import v83_experiment as experiment
from tools.liquid import v83_hypotheses as hypotheses
from tools.liquid import v90_hmz as hmz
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
    for module, allowed in ((experiment, {"sealed_evaluation"}), (hmz, {"sealed_evaluation"}),
                            (hypotheses, {"_label_al_trajectories", "_ttt88_row"})):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imports = {n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                   and "gpu_labels" in ast.unparse(n)}
        sealed = {n for fn in tree.body if getattr(fn, "name", "") in allowed for n in ast.walk(fn)}
        assert imports and imports <= sealed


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

    clone = pw.PhaseOperator(model.cfg).double()
    assert clone.box.in_features == 41 and clone.field.read.out_features == 37
    clone.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(clone.step(s_loc, p, eps, z_shifted), after, atol=0, rtol=0)

    high_mod = pw.PhaseOperator(pw.PhaseConfig(hidden=12, multi_law=True, rank=8, mod_gain=4., use_memory=False)).double()
    z_hi = z.clone()
    out_hi = high_mod.step(s_loc, p, eps, z_hi)
    high_mod.absorb_code_(z_hi.mean(0), z_hi)
    torch.testing.assert_close(high_mod.step(s_loc, p, eps, z_hi).v, out_hi.v, atol=1e-11, rtol=1e-11)

    hierarchy = pw.HMZPhaseWM(e0=model).double()
    controls = p.features(2, dtype=s.q.dtype)

    def project(state):
        path = pw.state_path([state._replace(q=(state.q+(i-16)*.0001*state.v).remainder(1))
                              for i in range(17)])
        w = hierarchy.pi1(path)
        c = hierarchy.pi2(pw.stack_records([w]*4))
        return w, c

    w, c = project(s_loc)
    for op, record, width in ((hierarchy.e1, w, 36), (hierarchy.e2, c, 44)):
        noise = torch.randn(2, len(perm)+1, 23, dtype=s.q.dtype)
        mem = op.observe(record, z_law=z)
        assert mem.shape == (2, len(perm), width)
        nxt = op(record, mem, controls, z, noise=noise)
        torch.testing.assert_close(nxt.D.sum(1), torch.zeros_like(nxt.D[:, 0]), atol=1e-12, rtol=0)
        # Test the edge scatter before centering, with a directed neighbor list.
        idx = graph.radius_graph(record.q, op.cfg.cutoff, 3)
        node = torch.randn(*record.q.shape[:2], op.node.out_features, dtype=s.q.dtype)
        pair, local, _ = op._interaction(record.q, idx, node, noise[:, :-1, :3], z)
        assert pair.norm() > 0 and local.size(-1) == 24 and pair.sum(1).abs().max() < 1e-12
        for transform in (rot, -rot):
            state = s_rot._replace(q=(s_loc.q[:, perm] @ transform).remainder(1),
                                   v=s_loc.v[:, perm] @ transform)
            transformed = project(state)[op.level-1]
            torch.testing.assert_close(transformed.A, record.A[:, perm], atol=1e-12, rtol=1e-12)
            altered = noise.clone()
            altered[:, :-1] = noise[:, perm]
            altered[:, :-1, :3] = noise[:, perm, :3] @ transform
            other = op(transformed, op.observe(transformed, z_law=z), controls, z, noise=altered)
            torch.testing.assert_close(other.D, nxt.D[:, perm] @ transform, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(other.A, nxt.A[:, perm], atol=1e-12, rtol=1e-12)
    guided = hierarchy.guided_step(s_loc, controls, eps, z_shifted, w, hierarchy.e1.observe(w),
                                   c, hierarchy.e2.observe(c))
    torch.testing.assert_close(guided, after, atol=0, rtol=0)

    field = hierarchy.e0.field
    proposal = c._replace(D=torch.zeros_like(c.D))
    with patch.object(field, "skin_graph", wraps=field.skin_graph) as skin, \
            patch.object(field, "conservative_forces", wraps=field.conservative_forces) as forces:
        hierarchy.polish(c, proposal, s_loc.l_ref, z, hierarchy.spacing_floor(c))
    assert skin.call_count == 1 and forces.call_count == 5
    assert all(call.kwargs["idx"] is forces.call_args_list[0].kwargs["idx"] for call in forces.call_args_list)

    # One exactly coincident proposal triggers the fallback. The distant pair
    # can travel farther than half its original clearance without a collision.
    grid = torch.cartesian_prod(*[torch.arange(4, dtype=s.q.dtype)]*3)
    previous = (grid/4).repeat(2, 1, 1)
    previous[1, 16, 0] -= .04
    floor = hierarchy.spacing_floor(w._replace(q=previous))
    torch.testing.assert_close(floor, previous.new_tensor([.77, .90*.84]).view(2, 1, 1)/4)
    motion = torch.zeros_like(previous)
    motion[0, 0, 0], motion[0, 16, 0] = .5, -.5
    motion[:, 10, 0], motion[:, 26, 0] = -.17, .17
    proposed = (previous+motion/4).remainder(1)
    result = hierarchy._separate(previous, proposed, motion, proposed, floor)
    torch.testing.assert_close(result[:, [10, 26]], motion[:, [10, 26]])
    torch.testing.assert_close(result[0, 0, 0], result.new_tensor(.115))
    endpoint = (previous+result/4).remainder(1)
    stats = hmz._path_stats(torch.stack((previous, endpoint), 1)*4, previous.new_full((2, 2, 3), 4))
    assert (stats[:, 2] == 0).all()

    # A third atom proposes to occupy a site that the clamped pair will reclaim.
    # Only the resulting chain of contacts should be affected.
    proposed[0, [0, 16]] = 1.5/4
    proposed[0, 1] = previous[0, 0]
    proposed[0, 2] = previous[0, 1]
    raw = 4*image(proposed-previous)
    mixed = hierarchy._separate(previous, proposed, raw, proposed, floor)
    endpoint = (previous+mixed/4).remainder(1)
    assert hmz._path_stats(torch.stack((previous, endpoint), 1), previous.new_ones(2, 2, 3))[0, 2] == 0
    torch.testing.assert_close(mixed[0, 26]-mixed[0, 10], raw[0, 26]-raw[0, 10])
    if torch.cuda.is_available():
        gpu = hierarchy._separate(*(x.float().cuda() for x in (previous, proposed, raw, proposed, floor)))
        torch.testing.assert_close(gpu.cpu(), mixed.float(), atol=1e-6, rtol=1e-6)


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

    # Exact expectation over two independent draws and one binary observation.
    def risk(prob):
        forecast = torch.tensor([1-prob, prob])
        weights = forecast[:, None, None]*forecast[None, :, None]*torch.tensor([.3, .7])
        outcomes = torch.cartesian_prod(*[torch.arange(2.)]*3)
        scores = pw.multiscale_kernel_score(*outcomes.T, per_window=True)
        return weights.flatten() @ scores

    assert risk(.7) < min(risk(.4), risk(.9))
    from phasewm.scoring import patch_embedding
    grid = torch.cartesian_prod(*[torch.arange(4.)]*3)
    clustered = (grid[:, 0] == 0).float()
    scattered = (grid.sum(1) % 4 == 0).float()
    assert clustered.sum() == scattered.sum() == 16
    features = patch_embedding(grid.expand(2, -1, -1)/4, torch.stack((clustered, scattered)))
    assert (features[0]-features[1]).norm() > .01
    # Two periodic lattices with opposite neighbor pairs at radii (13,16)/29
    # and (11,18)/29 of the cutoff. The switch satisfies w(t)+w(1-t)=1.
    n = 96
    directions = torch.tensor([[1, 7, 36], [1, 4, 15]])
    lattice = ((torch.arange(n)[:, None]*directions[:, None]) % n).double()/n
    cfg = pw.PhaseConfig(cutoff=29*2**.5/n**(2/3), max_neighbors=4)
    _, dr, r, weights = graph.geometry(lattice, cfg)
    assert weights.sum(2).sub(2).abs().max() < 1e-12 and (dr*weights).sum(2).abs().max() < 1e-12
    assert not torch.allclose(r[0], r[1])
    shells = patch_embedding(lattice, lattice.new_zeros(2, n, 1), cfg)
    assert (shells[0]-shells[1]).norm() > .01
    draws = [pw.state_path([s, model.step(s, p, substeps=1, calibrate_noise=True)]) for _ in range(2)]
    proper = pw.multiscale_kernel_score(*draws, pw.state_path([s, s]))
    assert torch.autograd.grad(proper, model.field.sigma_v.weight)[0].norm() > 0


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
    legacy = {**asdict(cfg), LEGACY_ROUTING_KEY: 1, "obsolete_field": True}
    weights = m.state_dict()
    key = "E_law.temporal.weight_ih_l0"
    weights[key] = torch.nn.functional.pad(weights[key], (0, 1), value=5.)
    torch.save(dict(version=m.version, config=legacy, model=weights), ckpt)
    bad = tmp_path/"unsupported.pt"
    torch.save(dict(version=m.version, config={**legacy, LEGACY_ROUTING_KEY: 4}, model=weights), bad)
    with pytest.raises(ValueError, match="multi-expert"):
        pw.load_model(bad)
    loaded, sim = load_any_simulator(ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    dev = next(loaded.parameters()).device
    q_out = sim(data["q"][:1, :17].to(dev), data["v"][:1, :17].to(dev),
                data["box"][:1, :17].to(dev), steps=4, chunk=2)[0]
    assert q_out.shape == (1, 4, 8, 3) and q_out.isfinite().all()

    m.eval().requires_grad_(False)
    prefix = tuple(data[k][:, :17] for k in ("q", "v", "box"))
    cpu_sim = pw.PhaseSimulator(m, graphs=False)
    codes = m.encode_law(*prefix)
    assert m.E_law.temporal.input_size == 29
    torch.testing.assert_close(m.encode_law(*prefix, pw.ProtocolControl(compressibility=.5)), codes)
    torch.testing.assert_close(pw.load_model(ckpt).encode_law(*prefix), codes)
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

    # A real 6.4 ps block through all five stages and the sealed evaluator.
    split = dict(q=grid+.1*torch.rand(1, 81, 8, 3), v=torch.randn(1, 81, 8, 3),
                 box=torch.full((1, 81, 3), 12.), time_ps=torch.arange(81, dtype=torch.double)*.1)
    bank, out = tmp_path/"tiny.pt", tmp_path/"hmz"
    torch.save(dict(train=split, test=split), bank)
    shared = ["--gpu", "-1", "--bank", str(bank), "--out", str(out)]
    with patch.object(hmz, "_loss", wraps=hmz._loss) as losses:
        trained = hmz.main(["train", *shared, "--batch", "2", "--micro-batch", "2",
                            "--batch-long", "1", "--micro-batch-long", "1", "--proj-updates", "2",
                            "--updates", "1", "--hidden", "6", "--substeps", "1", "--max-h", "1",
                            "--multi-law", "--mod-gain", "4"])
    assert trained["updates"] == dict(A=1, B1=2, B2=2, C=1, D=1, E=1)
    assert [(call.args[1], len(call.args[3])) for call in losses.call_args_list] == [
        ("A", 2), ("B1", 2), ("B1", 2), ("B2", 2), ("B2", 2), ("C", 2), ("D", 1), ("E", 1)]
    metrics = [json.loads(row) for row in (out/"metrics.jsonl").read_text().splitlines()]
    assert [row["micro_batch"] for row in metrics] == [2]*6+[1]*2
    for flag in ("--batch-long", "--micro-batch-long", "--proj-updates"):
        with pytest.raises(SystemExit):
            hmz.main(["train", *shared, flag, "0"])
    checkpoint = out/"checkpoint.pt"
    summary = hmz.main(["eval", *shared, "--draws", "1", "--ckpt", str(checkpoint),
                        "--modes", "meso", "macro"])
    assert [s["forecast_frames"] for s in summary.values()] == [4, 1]
    assert all(s["forecast_ps"] == 6.4 for s in summary.values())
    assert summary["macro"]["u065"] == summary["meso"]["u065"] == 0
    restored = hmz.load_hierarchy(checkpoint)
    assert restored.cfg.mod_gain == 4.
    assert restored.b0.net[-1].weight.norm() > 0 and restored.b1.net[-1].weight.norm() > 0
    with torch.no_grad():
        restored.b0.net[-1].weight.zero_()
        restored.b0.net[-1].bias.zero_()
    micro, coupled = (pw.HierarchicalSimulator(restored, mode)(*prefix, steps=17, seed=3)
                      for mode in ("micro", "coupled"))
    torch.testing.assert_close(coupled, micro, atol=0, rtol=0)
    for mode in ("meso", "macro"):
        _, v, _ = pw.HierarchicalSimulator(restored, mode)(*prefix, steps=2, seed=4)
        torch.testing.assert_close(v.mean(2), torch.zeros_like(v[:, :, 0]), atol=1e-6, rtol=0)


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
