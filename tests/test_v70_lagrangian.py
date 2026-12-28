"""CPU contract tests and optional accelerator parity tests for LagWM."""
import json
import math
import numpy as np
import pytest
import torch

from atomwm.neighbors import reference
from lagwm import LagConfig, LagrangianWorldModel, LagrangianSimulator, ParticleState
from lagwm.neighbors import cell_list_radius_graph, image
from lagwm.state import zero_momentum, zero_mean
from lagwm.memory import CoMovingMemory, EquivariantOUIB, expand_channels
from lagwm.replay import philox_noise, replay_rollout, ReplaySegment
from lagwm.partition import (particle_twoview_descriptors, ParticlePrefixPartition,
                             HierarchicalLawSampler, spatial_weights_at)
from lagwm.score import archive_multiscale_score, unbiased_local_psr_loss


@pytest.fixture(autouse=True)
def deterministic():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7000)
        yield
    torch.set_num_threads(threads)


def history(n=32, b=1, frames=17):
    length = 2.6*n**(1/3)
    box = length*(1+torch.randn(b, frames, 1)*.0004)
    v = torch.randn(b, frames, n, 3)*1.3
    x = torch.rand(b, 1, n, 3)
    q = (x + .03*v.cumsum(1)/length).remainder(1)*box[:, :, None]
    return q, v, box.expand(-1, -1, 3)


def init(model, hist, tags=None, eps=None):
    if eps is None:
        eps = hist[0].new_zeros(len(hist[0]), hist[0].size(2), 64)
    return model.initialize(*hist, tags, eps)[0]


def close(x, y, tol=2e-5):
    torch.testing.assert_close(x, y, atol=tol, rtol=0)


def rotate(x, matrix):
    return (x.unflatten(-1, (-1, 3)) @ matrix).flatten(-2)


def score(model, s, end, tags=None):
    path = torch.cat((end.dx*end.rms*.1, end.v*end.rms, end.dl.expand(-1, end.q.size(1), -1)), -1)
    target = path[:, None]
    # Two distinct perturbed paths and all seven components.
    pred = torch.cat((target*.95, target*1.04))
    return archive_multiscale_score(pred, target, s, types=tags, model=model)


@torch.no_grad()
@pytest.mark.parametrize("reflection", [False, True])
def test_o3_rotation_and_reflection_equivariance(reflection):
    m = LagrangianWorldModel()
    q, v, L = history()
    R = torch.linalg.qr(torch.randn(3, 3))[0]
    if reflection:
        R[:, 0].neg_()
    for matrix, patch in ((R, True), (torch.eye(3)[[1, 2, 0]]*(-1 if reflection else 1), False)):
        box = L[:, :, None]
        x = (q/box-.5)*(.24 if patch else 1.)
        first = init(m, ((x+.5)*box, v, L))
        second = init(m, (((x@matrix+.5)%1)*box, v@matrix, L))
        noise = torch.randn(1, 33, 90)
        eps = noise.clone()
        for sl in (slice(0, 12), slice(13, 25), slice(66, 90)):
            eps[:, :-1, sl] = rotate(noise[:, :-1, sl], matrix)
        a, ka, ra, pa, _ = m.step(first, noise, True)
        b, kb, rb, pb, _ = m.step(second, eps, True)
        close(image((a.q-.5)@matrix+.5-b.q), torch.zeros_like(b.q), 6e-5)
        for u, z in ((a.v, b.v), (a.dx, b.dx), (a.h[..., 40:], b.h[..., 40:])):
            close(rotate(u, matrix), z, 6e-5)
        for u, z in ((a.h[..., :40], b.h[..., :40]), (ka, kb), (ra, rb), (pa, pb),
                     (a.length, b.length), (a.dl, b.dl), (score(m, first, a), score(m, second, b))):
            close(u, z, 5e-5)


@torch.no_grad()
def test_torus_shift_and_permutation_equivariance():
    m = LagrangianWorldModel()
    q, v, L = history(64)
    p, shift = torch.randperm(64), torch.rand(3)
    x = ((q[:, :, p]/L[:, :, None]+shift)%1)*L[:, :, None]
    s, z = init(m, (q, v, L)), init(m, (x, v[:, :, p], L))
    close(s.h[:, p], z.h)
    e = torch.randn(1, 65, 90)
    a, _, ra, pa, _ = m.step(s, e, True)
    b, _, rb, pb, _ = m.step(z, torch.cat((e[:, p], e[:, -1:]), 1), True)
    close(image(a.q[:, p]+shift-b.q), torch.zeros_like(b.q))
    for u, w in ((a.h, b.h), (a.v, b.v), (a.dx, b.dx), (ra, rb), (pa, pb)):
        close(u[:, p], w)
    d, g = particle_twoview_descriptors(q, v, L)
    d2, g2 = particle_twoview_descriptors(x, v[:, :, p], L)
    close(d[:, p], d2)
    close(g, g2)
    part = ParticlePrefixPartition().fit(d, g)
    close(part.cells(g), part.cells(g2))
    close(part.spatial_weights(d)[:, p], part.spatial_weights(d2))
    close(score(m, s, a), score(m, z, b))


@torch.no_grad()
def test_strict_n_independence_and_extensive_barostat():
    m = LagrangianWorldModel()
    q, v, L = history(64)
    s = init(m, (q, v, L))
    for n in (128, 256):
        state = init(m, history(n))
        assert m.step(state, torch.zeros(1, n+1, 90))[0].q.shape == (1, n, 3)
    axis = torch.arange(2)
    # Follow the same particle across primitive-cell faces. Tiling independently
    # wrapped frames would swap particle identities whenever a face is crossed.
    frac = q / L[:, :, None]
    continuous = torch.cat((frac[:, :1], image(frac.diff(dim=1))), 1).double().cumsum(1)
    tiled = continuous[:, :, None] + torch.cartesian_prod(axis, axis, axis)[:, None]
    x = (tiled.remainder(2)*L[:, :, None, None]).float()
    big = init(m, (x.flatten(2, 3), v.repeat(1, 1, 8, 1), 2*L))
    close(m.context(s), m.context(init(m, (4*q, 4*v, 4*L))))
    close(m.context(s), m.context(big))
    def run(state, eps):
        e = torch.zeros(1, state.q.size(1)+1, 90)
        e[:, -1, 0] = eps
        return m.step(state, e)[0]
    a, b = run(s, 0), run(big, 0)
    for u, z in ((s.h, big.h), (a.h, b.h), (a.v, b.v), (a.dx, b.dx)):
        close(u.repeat(1, 8, 1), z, 5e-5)
    close(a.dl/m.barostat.s_L_drift, b.dl/m.barostat.s_L_drift, 1e-5)
    ratio = (run(big, 1).dl-b.dl)/(run(s, 1).dl-a.dl)
    torch.testing.assert_close(ratio, torch.full_like(ratio, 8**-.5), rtol=1e-4, atol=0)


def test_batch_independence():
    m = LagrangianWorldModel()
    hist = history(32, 2)
    e = torch.randn(2, 33, 90)
    def run(k):
        s = init(m, [x[:k] for x in hist])
        z, _, rate, pred, _ = m.step(s, e[:k], True)
        loss = z.v[0].square().mean()+z.h[0].mean()+pred[0].mean()+rate[0].mean()
        return z.v[0], z.h[0], pred[0], *torch.autograd.grad(loss, (m.current.steer_log_scale,
            m.proposed.steer_log_scale, m.prefix.encode[-1].weight, m.transport.log_noise_scale))
    for x, y in zip(run(1), run(2)):
        close(x, y, 1e-5)


def test_causal_equilibrium_mz_memory_init():
    mem = CoMovingMemory()
    x = torch.randn(2, 32, 64)
    z = mem.init_from_drives(x[:, None].expand(-1, 17, -1, -1))
    close(x, z, 1e-6)
    close(mem(z, x), z, 1e-6)
    y = torch.randn(1, 17, 32, 64)
    lam = expand_channels(mem.base_retention()[0]).double()
    expected = sum(lam**(16-i)*y[:, i] for i in range(17))*(1-lam)/(1-lam**17)
    close(mem.init_from_drives(y), expected.float(), 1e-6)


def test_ou_persistence_ib_zero_holding_cost_and_diagonal_jacobian():
    ib, mem = EquivariantOUIB(), CoMovingMemory()
    old = torch.randn(1, 1, 64, requires_grad=True)
    u = torch.zeros_like(old)
    g, g0 = mem.gates(u)
    with torch.no_grad():
        ib.r_scalar.bias.zero_()
        ib.r_vector.bias.zero_()
    def step(h):
        return ib.step_ib(h, u, g, g0, u)
    _, kl, rate = step(old)
    assert kl.item() == rate.item() == 0
    assert torch.autograd.grad(rate.sum(), old, allow_unused=True)[0] is None
    jac = torch.autograd.functional.jacobian(lambda h: step(h)[0], old).reshape(64, 64)
    close(jac, torch.diag(1-expand_channels(g).flatten()), 1e-7)
    assert (jac.diag() > 0).all() and (jac.diag() < 1).all()
    costs = []
    for i in (0, 39):
        with torch.no_grad():
            ib.r_scalar.bias.zero_()
            ib.r_scalar.bias[i] = -1
        costs.append(step(old)[2]/g0[i])
    close(*costs, 1e-6)


def test_unbiased_psr_zero_variance_penalty():
    class LinearProbe:
        phi = staticmethod(lambda x: x)
    # Exact quadrature over all independent pairs of symmetric two-point innovations.
    eps = torch.cartesian_prod(torch.tensor([-1., 1.]), torch.tensor([-1., 1.])).T.reshape(8, 1, 1, 1)
    mu, sigma = torch.tensor(.8, requires_grad=True), torch.tensor(.7, requires_grad=True)
    h = torch.zeros(8, 1, 1, 1, 1, requires_grad=True)
    loss = unbiased_local_psr_loss(h, mu+sigma*eps, torch.zeros(4, 1, 1, 1), LinearProbe(),
                                   [0], [1], torch.ones(4, 1))
    loss.backward()
    assert abs(sigma.grad) < .001 and mu.grad > 0
    assert h.grad.norm() > 0 and h.grad.isfinite().all()


@pytest.mark.parametrize("detach_geom", [True, False])
def test_replay_exact_gradients_and_philox_parity(detach_geom):
    m = LagrangianWorldModel()
    hist = history()
    tags = torch.arange(32)[None]%2
    eps = torch.cat([philox_noise(13+i, (2, 1, 33, 90), "cpu") for i in range(4)])
    def run(mode):
        m.zero_grad(set_to_none=True)
        s = init(m, hist, tags)
        s.h.retain_grad()
        if mode is None:
            out = m.unroll(s, 8, eps, True, detach_geom=detach_geom)
        else:
            out = replay_rollout(m, s, 8, segment=2, seed=13, use_philox_seeds=mode,
                                 return_psr=True, detach_geom=detach_geom,
                                 grad_h_clip=1 if detach_geom else 0)
        terminal = torch.autograd.grad(out.state.h.square().mean(), s.h, retain_graph=True)[0]
        assert terminal.isfinite().all() and terminal.norm() > 0
        loss = (out.path.square().mean()+out.rate.mean()*.01+out.psr.square().mean()
                + out.obs.mean()*.01+out.state.h.square().mean())
        loss.backward()
        grads = {k: p.grad.clone() for k, p in m.named_parameters()}
        for name in ("prefix", "current", "proposed", "memory", "step_ib", "transport", "barostat", "psr_head"):
            assert any(g.norm() > 0 for k, g in grads.items() if k.startswith(name+"."))
        return out.path.detach(), grads
    path, grad = run(None)
    for mode in (True, False):
        other, g = run(mode)
        close(path, other, 1e-6)
        torch.testing.assert_close(grad, g, rtol=2e-4, atol=2e-6)
    from lagwm.replay import _clip
    x = torch.randn(64, requires_grad=True)
    _clip(x, .05).sum().backward()
    assert x.grad.norm().item() == pytest.approx(.05)


def test_eps_net_cover_and_nonvanishing_spatial_weights():
    d = torch.zeros(2, 128, 68)
    d[1, :3] = 4
    g = d.mean(1)
    part = ParticlePrefixPartition().fit(d, g)
    ids = [0]*50+[1]
    other = ParticlePrefixPartition().fit(d[ids], g[ids])
    close(part.mean, other.mean, 0)
    close(part.std, other.std, 0)
    a, b = other.cells(g).tolist()
    assert a != b
    sampler = HierarchicalLawSampler([(128, a, i, 0, 4) for i in range(50)]+
                                    [(128, b, 50, 0, 4), (128, b, 50, 1, 4)], 4)
    samples = sampler.sample(5000)
    assert abs(sum(p == 50 for p, _ in samples)/5000-.5) < .03 and not any(t for _, t in samples)
    w = part.spatial_weights(d)
    close(w.mean(1), torch.ones(2))
    assert w.max() <= 8
    late = spatial_weights_at(w, 960)
    assert late.min() >= .35 and late[1, 0] > 1


def test_joint_energy_all_sixteen_steps_and_parent_reduction():
    m = LagrangianWorldModel(LagConfig(graph_capacity=32))
    with torch.no_grad():
        s = init(m, history(32, 2))
    units = torch.tensor([.03]*3+[1.]*3+[.0002])
    pred = (torch.randn(4, 16, 32, 7)*units).requires_grad_()
    truth = (torch.randn(2, 16, 32, 7)*units).requires_grad_()
    loss, terms = archive_multiscale_score(pred, truth, s, model=m, return_terms=True)
    assert len(terms) == 7 and all(x.shape == (2, 3) for x in terms.values())
    loss.backward()
    for x in pred, truth:
        assert x.grad.isfinite().all() and (x.grad.abs().sum(2) > 0).all()
    with torch.no_grad():
        separate = []
        for i in range(2):
            single = ParticleState(*(x[i:i+1] if x is not None else None for x in s))
            separate.append(archive_multiscale_score(pred[i::2], truth[i:i+1], single, model=m))
        close(loss, torch.stack(separate).mean(), 1e-5)


@torch.no_grad()
def test_rk2_stream_reproducibility_and_prefix_causality():
    from lagwm.state import compute_prefix_species_sig
    from lagwm.simulate import chunked_rollout
    q, v, L = history(frames=21)
    tags = torch.arange(32)[None]%3
    prefix = q[:, :17], v[:, :17], L[:, :17]
    sig = compute_prefix_species_sig(*prefix, tags)
    v[:, 17:] *= 100
    close(compute_prefix_species_sig(q, v, L, tags), sig, 0)
    m = LagrangianWorldModel(LagConfig(stochastic_mode="rk2_flow", substeps=1))
    start = torch.get_rng_state()
    args = dict(steps=5, draws=2, types=tags, chunk=2, seed=40)
    x = chunked_rollout(m, *prefix, **args)
    chunks = list(chunked_rollout(m, *prefix, stream=True, **args))
    for a, blocks in zip(x, zip(*chunks)):
        close(a, torch.cat(blocks, 1), 0)
    assert not torch.equal(x[0][0], x[0][1])
    assert torch.equal(torch.get_rng_state(), start)


def test_archive_training_resume_and_no_md_forks(tmp_path):
    from lagwm.data import read_archive, write_archive, check_clock
    from lagwm.train import train_stage, main
    cfg = LagConfig(graph_capacity=32, fast_kernels=False)
    assert LagConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    data = tmp_path/"data"
    data.mkdir()
    for n, ext in ((64, ".npy"), (128, ".npz")):
        path = data/(str(n)+ext)
        q, v, box = [x[0] for x in history(n, frames=21)]
        tags = torch.arange(n)%3
        write_archive(path, q, v, box, tags)
        sample = read_archive(path)
        assert torch.equal(sample.types, tags)
        assert image((sample.q-q)/box[:, None]).abs().max() < 8e-6
        assert sample.window(0, 4).q.shape == (21, n, 3)
    with pytest.raises(ValueError):
        check_clock([0, .1, .2, .4], 4)
    out = tmp_path/"run"
    train_stage(data, out, horizons=(1, 4), updates=1, batch=1, seed=7, device="cpu", config=cfg)
    def load():
        return torch.load(out/"latest.pt", weights_only=True)
    expected = load()
    config = tmp_path/"config.json"
    config.write_text(json.dumps(cfg.to_dict()))
    main(["--archives", str(data), "--out", str(out), "--horizons", "1", "4", "--batch", "1",
          "--updates", "1", "--device", "cpu", "--config", str(config), "--resume", str(out/"step_001.pt")])
    actual = load()
    for key in ("model", "optimizer", "scheduler", "rng", "partition", "sampler"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert actual["operator_step_ps"] == .1 and actual["forecast_steps"] == 4
    records = [json.loads(row) for row in (out/"metrics.jsonl").read_text().splitlines()]
    assert len(records) == 2 and {row["n"] for row in records} == {64, 128}


@torch.no_grad()
def test_law_eval_and_ttt40_adapter_smoke():
    from tools.liquid.v70_eval import LagrangianRolloutRunner, pe, ttt_rows
    runner = LagrangianRolloutRunner(LagrangianWorldModel(), side=5)
    q, v, L = history(128, 2)
    scales, fields = runner.initial(q, v, L, 5)
    times = (.6,)
    windows = runner.windows(q, v, L, times, draws=2)
    assert windows[.6][0].shape == (4, 6, 128, 3)
    result, diag = runner.measure(windows, "Al", times, scales, 5, 2)
    inv = pe.universal_invariants(fields)
    vel = fields[..., 4:10].flatten(-2)
    assert inv.shape == (2, 125, 18) and result[5].shape == (4, 1, 125, 12)
    packet = dict(material="Al", kind="sphere", param=0., T_hold=600.,
                  proj={5: dict(t0_inv=inv, hists=fields[:, None], pitches=np.ones(2),
                                key_ps=times, key_inv=inv[:, None])})
    axis = pe.fit_universal_axes([packet], 5)["Al"]
    rows, histories = pe.law_packet(runner.adapter(5), packet, packet, result, times, {}, axis,
                                   pe.fit_law_scales({"A": [packet]}, 5))
    assert len(histories) == 2
    coords = inv, result[4][:, 0]
    coupling = pe.velocity_coord_coupling(coords, (vel, result[5][:, 0]),
                                        [pe.universal_phi(x, axis) for x in coords])
    for key in ("ED_field_template", "ED_summary_template", "ED_phi_template", "W1_vel_err",
                "VC_corr_r", "steinhardt_dN_40ps"):
        assert math.isfinite({**rows[0], **coupling, **diag}[key])
    rows = list(ttt_rows(np.ones((2, 8))*80, np.ones((2, 2, 4))*80, "Al", 600, 5, 7, 2, 128))
    assert len(rows) == 5 and len(rows[0]) == 24 and rows[0]["total_mae_pct"] == 0
    assert rows[-1]["wm_t_hit_ps"] == pytest.approx(.2)


def _cell(device):
    for n, radius, k in ((32, .75, 64), (128, .41, 32), (256, .19, 64), (64, .25, 32)):
        q = torch.rand(2, n, 3, device=device)
        q[:, :2] = 0
        q[:, 2] = q.new_tensor([.25, 0., 0.])
        idx, over = cell_list_radius_graph(q, radius, k)
        expected, overflow = reference(q, radius, k)
        assert idx.dtype == torch.int32 and torch.equal(idx, expected) and torch.equal(over, overflow)


def test_cpu_cell_list_reference():
    _cell("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_triton_cell_list_and_graph_capture():
    from lagwm.train import objective

    _cell("cuda")
    cfg = LagConfig(replay_segment=2, psr_max_anchors=2)
    m = LagrangianWorldModel(cfg).cuda()
    data = [x.cuda() for x in history(64, frames=21)]
    hist = [x[:, :17] for x in data]
    s = init(m, hist)
    eps = philox_noise(74, (2, 1, 65, 90), "cuda")
    # Leave both the prefix and an eager transition live on the legacy stream.
    # Request every dynamic state cotangent, including the unused previous dl.
    s = ParticleState(*(x.requires_grad_() for x in s[:7]), *s[7:])
    opts = dict(detach_geom=False, return_psr=True)
    sparse = dict(anchors=(0,), observe=(1,))
    eager = ReplaySegment(m, graphs=False, **opts)(s, eps, **sparse)
    segment = ReplaySegment(m, **opts)
    captured = segment(s, eps, **sparse)
    assert segment.graph is not None, "CUDA capture fell back to eager"
    # Overwrite all static buffers before consuming the first result.
    segment(s, -eps)
    torch.testing.assert_close(eager, captured, rtol=2e-4, atol=2e-6)

    def gradients(out):
        loss = (out.path.square().mean() + out.state.h.square().mean() + .01*out.rate.mean()
                + .001*out.kl.mean() + out.psr.square().mean() + .01*out.obs.mean())
        return torch.autograd.grad(loss, (*s[:7], *m.parameters()), allow_unused=True,
                                   retain_graph=True)

    expected = gradients(eager)
    actual = gradients(captured)
    assert actual[5] is None  # The barostat reads dl_ema, not the previous raw dl.
    assert all(actual[i] is not None and actual[i].isfinite().all() for i in (0, 1, 2, 3, 4, 6))
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-6)

    # Reuse the same graph for two blocks, including regenerated and stored noise.
    fields = torch.cat((eps, philox_noise(75, eps.shape, "cuda")))
    direct = m.unroll(s, 4, fields, True, detach_geom=False, anchors=(0, 3), observe=(1, 2))
    expected = gradients(direct)
    cache = {}
    for seeded in (True, False):
        result = replay_rollout(m, s, 4, segment=2, seed=74, use_philox_seeds=seeded,
                                graphs=True, cache=cache, grad_h_clip=0., anchors=(0, 3),
                                observe=(1, 2), **opts)
        assert all(block.graph is not None for block in cache.values())
        torch.testing.assert_close(result, direct, rtol=2e-4, atol=2e-6)
        torch.testing.assert_close(gradients(result), expected, rtol=2e-4, atol=2e-6)

    torch.testing.assert_close(LagrangianSimulator(m).block(s, eps)[1:],
        LagrangianSimulator(m, False).block(s, eps)[1:], rtol=2e-4, atol=2e-6)

    # Reproduce update one with a fresh capture after initialize(), then reuse
    # that graph after AdamW has changed the shared current weights in place.
    m.train()
    tags = torch.arange(64, device="cuda", dtype=torch.int32)[None] % 2
    partition = ParticlePrefixPartition(cfg).fit(*particle_twoview_descriptors(*hist, tags))
    optimizer = torch.optim.AdamW(m.parameters(), lr=1e-4)
    cache = {}
    first_graph = None
    for update in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = objective(m, (*data, tags), partition, cfg.ib_beta, graphs=True, cache=cache)
        assert loss.isfinite() and len(cache) == 1
        graph = next(iter(cache.values())).graph
        assert graph is not None
        if update == 0:
            first_graph = graph
        else:
            assert graph is first_graph
        loss.backward()
        for name in ("prefix", "prefix_ib", "current", "proposed", "memory", "step_ib",
                     "draft", "condition", "basis", "drift", "transport", "barostat", "psr_head"):
            grads = [p.grad for p in getattr(m, name).parameters()]
            assert all(g is not None and g.isfinite().all() for g in grads), name
            assert any(g.norm() > 0 for g in grads), name
        assert m.velocity_retention.grad.isfinite() and m.velocity_retention.grad.abs() > 0
        optimizer.step()


@pytest.mark.parametrize("k", [2, 3])
def test_multispecies_permutation_invariance_and_stoichiometry(k):
    m = LagrangianWorldModel()
    hist = history(32)
    tags = torch.arange(32)[None]%k
    tags[:, :7] = 0
    hist[1].mul_((tags[:, None, :, None]+1)**-.5)
    eps = torch.randn(1, 33, 90)
    with torch.no_grad():
        pure = init(m, hist)
        same = init(m, hist, torch.zeros_like(tags))
        close(pure.h, same.h, 0)
        assert same.species_sig.count_nonzero() == 0
        close(m.step(pure, eps)[0].v, m.step(same, eps)[0].v, 0)
        close(zero_mean(pure.v), zero_momentum(pure.v, same.species_sig), 0)
        a = init(m, hist, tags)
        b = init(m, hist, torch.tensor([54, -10, 7])[tags])
        close(a.species_sig, b.species_sig, 0)
        z, _, rate, psr, _ = m.step(a, eps, True)
        y, _, rt, pred, _ = m.step(b, eps, True)
        for x, w in ((z.q, y.q), (z.v, y.v), (z.h, y.h), (z.dl, y.dl), (rate, rt), (psr, pred),
                     (score(m, a, z), score(m, b, y))):
            close(x, w, 1e-6)
        for _ in range(4):
            z = m.step(z, torch.randn_like(eps))[0]
            assert torch.equal(z.types, tags)
            momentum = ((-2*z.species_sig[..., :1]).exp()*z.v).sum(1)
            close(momentum, torch.zeros_like(momentum), 1e-5)
    z = m.step(a, eps)[0]
    (z.v.square().mean()+z.h.square().mean()).backward()
    for layer in (m.current, m.proposed):
        grad = layer.unlike_filter.read[-1].weight.grad
        assert grad.isfinite().all() and grad.norm() > 0
