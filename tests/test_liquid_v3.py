"""Regression, symmetry, clock and queue tests for the isolated v3 arms."""
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch, call

import numpy as np
import torch

from fibwm import timing
from fibwm.correlation import irrep_dot, spatial_coherence_score
from fibwm.fields import pair_harmonics, SH_NORMS
from fibwm.geometry import geometry
from fibwm.liquid import CAGE_DIM, cage_features
from fibwm.model import Config, WorldModel
from fibwm.train import METRICS, objective, restore
from tools.liquid import v3_suite as suite
from tools.liquid.full import COMBINED
from tools.liquid.pilot import config


def rotations():
    """Recover real irrep matrices from rotated unit bonds in the project's basis."""
    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(64, 3))
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rot[:, 0] *= np.linalg.det(rot)
    pairs = np.column_stack((np.zeros(len(xyz), dtype=int), np.arange(1, len(xyz)+1)))

    def bonds(x):
        return pair_harmonics(np.vstack((np.zeros(3), x)), np.full(3, 10.), pairs, SH_NORMS)[1:]

    a, b = bonds(xyz), bonds(xyz @ rot)
    blocks = []
    for ell in (1, 2, 3, 4, 6, 1):
        block = slice(ell**2, (ell+1)**2)
        blocks.append(torch.tensor(np.linalg.lstsq(a[:, block], b[:, block], rcond=None)[0],
                                   dtype=torch.float))
    return (torch.block_diag(torch.eye(4), *blocks),
            torch.block_diag(torch.eye(8), *blocks, *blocks))


class LiquidV3(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.obs, cls.latent = rotations()

    def setUp(self):
        torch.manual_seed(138)
        self.x = torch.randn(2, 33, 125, 2, 44)
        self.pitch = torch.tensor([1.51, 1.59])
        self.geo = geometry(5, self.pitch, 3.6, 2.8, .75)

    def test_defaults_and_legacy_checkpoint(self):
        flags = ("cage_env", "kinetic_gate", "bistable", "coherence_loss")
        for flag in flags:
            self.assertFalse(getattr(Config(), flag))
            with self.assertRaises(ValueError):
                Config(**{flag: True})
        with self.assertRaises(ValueError):
            config(kinetic_gate=True)
        self.assertEqual(METRICS, tuple(("loss reconstruction energy state_bpc env_bits op_bpc_step "
            "state_memory_bpc op_memory_bpc_step trace_error tempo_error correlation distribution "
            "increment_score increment_corr increment_cross initial_motion_bpc op_motion_bpc_step "
            "shell_error collective_error global_state_bits global_env_bits").split()))
        old = WorldModel(config(**COMBINED))
        legacy = {k: v for k, v in vars(old.cfg).items() if k not in flags}
        self.assertEqual(vars(old.cfg), legacy)
        with TemporaryDirectory() as d:
            path = Path(d) / "legacy.pt"
            torch.save(dict(format=suite.data.FORMAT, config=legacy, model=old.state_dict(),
                            **timing(16, 960)), path)
            loaded, _ = restore(path)
        self.assertEqual(old.cfg, loaded.cfg)
        self.assertFalse(any("solid" in k or "bistable" in k or "cage" in k for k in old.state_dict()))
        # Zero heads must preserve both the base initialization and its random stream.
        torch.manual_seed(91)
        base = WorldModel(Config(**legacy))
        torch.manual_seed(91)
        augmented = WorldModel(Config(**legacy, cage_env=True, bistable=True))
        for key, value in base.state_dict().items():
            self.assertTrue(torch.equal(value, augmented.state_dict()[key]))
        with torch.no_grad(), patch("fibwm.train.spatial_coherence_score", side_effect=AssertionError):
            def run(m):
                torch.manual_seed(12)
                st = m.initialize(self.x[:, :16], self.pitch)[0]
                out = m.step(st)[0].z
                return out, objective(m, self.x[:, :19], self.pitch, 16, correlation_weight=.3)
            for x, y in zip(run(old), run(loaded)):
                self.assertTrue(torch.equal(x, y))
            for x, y in zip(run(base), run(augmented)):
                self.assertTrue(torch.equal(x, y))

    def test_cage_symmetries_and_window(self):
        x = self.x[:, :18]
        f = cage_features(x)
        self.assertEqual(f.shape, (2, CAGE_DIM))
        torch.testing.assert_close(f, cage_features(x @ self.obs))
        reflected = x.unflatten(2, (5,)*3).permute(0, 1, 4, 2, 3, 5, 6).flip(3).flatten(2, 4)
        torch.testing.assert_close(f, cage_features(reflected))
        self.assertTrue(torch.equal(f, cage_features(x[:, -16:])))
        with self.assertRaises(ValueError):
            cage_features(x[:, :15])
        with self.assertRaises(ValueError):
            cage_features(x[:, :, :-1])
        uniform = torch.zeros_like(x)
        uniform[..., 41] = 1
        uniform[:, -16, ..., 41] = -100
        torch.testing.assert_close(cage_features(uniform)[:, 24:26], torch.ones(2, 2))

    @torch.no_grad()
    def test_nonzero_bistable_and_kinetic_equivariance(self):
        z, env = torch.randn(2, 125, 88), torch.randn(2, 5)
        for innovation in (False, True):
            op = WorldModel(config(kinetic_gate=True, cap_only=True, bistable=True,
                                   environment=5, innovation=innovation)).operator
            self.assertEqual(op.couplings(z, self.geo).count_nonzero(), 0)
            for head in (op.couplings.bistable[-1], op.solid_head, op.speed):
                head.weight.normal_(std=.15)
            rz = z @ self.latent
            change = op.couplings(z, self.geo, env)
            self.assertGreater(float(change[..., 23:45].norm()), 0)
            torch.testing.assert_close(change @ self.latent, op.couplings(rz, self.geo, env))
            center, ls = op.reference(z, env, self.geo)
            self.assertEqual(ls.shape, z.shape)
            self.assertGreater(float(ls.std(1).mean()), 0)
            rc, rs = op.reference(rz, env, self.geo)
            torch.testing.assert_close(center @ self.latent, rc)
            torch.testing.assert_close(ls, rs)
            y, r = op(z, env, self.geo, sample=False)
            ry, rr = op(rz, env, self.geo, sample=False)
            torch.testing.assert_close(y @ self.latent, ry, atol=3e-5, rtol=2e-5)
            torch.testing.assert_close(r.total, rr.total, atol=1e-4, rtol=2e-5)
            self.assertLess(float(r.total.max()), 64.002)
            price = op.fixed_price(z, env, self.geo)
            self.assertEqual(price.shape, z.shape[:2])
            self.assertTrue(torch.isfinite(price).all())

    @torch.no_grad()
    def test_bounded_fdt_and_drift(self):
        op = WorldModel(config(kinetic_gate=True, cap_only=True)).operator
        z, env = torch.ones(2, 125, 88), torch.randn(2, 8)
        for bias, rate in ((0, 1.005), (-100, .015), (100, 1.5)):
            op.speed.bias.fill_(bias)
            center, ls = op.reference(z, env)
            torch.testing.assert_close(center, torch.exp(-.1 * rate * z))
            torch.testing.assert_close(center.square() + (2*ls).exp(), z)
            if bias == -100:
                self.assertTrue(torch.equal(op.parameters_at(z, env, self.geo)[0], z))

    @torch.no_grad()
    def test_prefix_and_transition_ignore_future(self):
        m = WorldModel(config(**suite.FULL))
        for head in (m.encoder.cage, m.operator.speed, m.operator.solid_head,
                     m.operator.couplings.bistable[-1]):
            head.weight.normal_(std=.1)
        other = self.x.clone()
        other[:, 16:] = 100 * torch.randn_like(other[:, 16:])

        def run(x):
            prefix = x[:, :16]
            state = m.initialize(prefix, self.pitch, sample=False)[0]
            return [cage_features(prefix), state.env, state.z,
                    *(s.z for s, _ in m.rollout(state, 3, sample=False))]
        for a, b in zip(run(self.x), run(other)):
            self.assertTrue(torch.equal(a, b))

    def test_coherence_rotation_translation_chunks_and_macro(self):
        y = self.x[:, :17]
        pred = torch.randn_like(y.repeat(2, 1, 1, 1, 1))
        self.assertEqual(irrep_dot(y, y).shape, (*y.shape[:-1], 10))
        def score(t, p):
            return spatial_coherence_score(t, p, self.geo, lambda x: x)
        s = score(y, pred)
        self.assertEqual(s.shape, (2,))
        torch.testing.assert_close(s, score(y @ self.obs, pred @ self.obs))
        moved = pred.unflatten(2, (5,)*3).roll(2, 3).flatten(2, 4)
        moved[:, 0] = 1000
        torch.testing.assert_close(s, score(y, moved))
        short = score(y[:, :2], pred[:, :2])
        def repeat(x):
            return x[:, 1:2].expand(-1, 66, -1, -1, -1)
        long_pred = repeat(pred).clone().requires_grad_()
        long_score = score(repeat(y), long_pred)
        torch.testing.assert_close(2 * short, long_score)
        long_score.sum().backward()
        self.assertTrue(torch.isfinite(long_pred.grad).all())
        self.assertEqual(long_pred.grad[:, 0].count_nonzero(), 0)
        self.assertGreater(float(long_pred.grad[:, -1].norm()), 0)

    def test_explicit_coherence_override_and_sample_weights(self):
        model = WorldModel(config(**COMBINED))
        weights = torch.tensor([.1, 1.9])
        def loss(weight):
            torch.manual_seed(31)
            return objective(model, self.x[:, :18], self.pitch, 16, sample_weight=weights,
                             coherence_weight=weight)
        def known_score(truth, predicted, geo, reduce):
            return reduce(torch.tensor([1., 3.]))
        with torch.no_grad(), patch("fibwm.train.spatial_coherence_score", known_score):
            plain, scored = loss(0.), loss(.2)
        torch.testing.assert_close(scored[0] - plain[0], .2 * (weights * torch.tensor([1., 3.])).mean())
        self.assertTrue(torch.equal(plain[1:], scored[1:]))

    def test_identical_mass_different_domains(self):
        y = torch.zeros(1, 3, 8, 8, 8, 2, 44)
        y[:, 1:, :4, :4, :4, :, 28] = 3
        scattered = torch.zeros_like(y)
        scattered[:, 1:, ::2, ::2, ::2, :, 28] = 3
        y, scattered = (v.flatten(2, 4) for v in (y, scattered))
        self.assertTrue(torch.equal(y.sort(2).values, scattered.sort(2).values))
        geo = geometry(8, self.pitch[:1], 3.6, 2.8, .75)
        def score(x):
            return spatial_coherence_score(y, torch.cat((x, x)), geo)
        self.assertEqual(score(y), 0)
        self.assertGreater(score(scattered), 5 * score(.99 * y))

    def test_full_chunk_bptt_and_loss_weight(self):
        m = WorldModel(config(**suite.FULL))
        x = self.x[:1, :32]
        def run(weight):
            torch.manual_seed(448)
            return objective(m, x, self.pitch[:1], 16, checkpoint_steps=5,
                             sample_weight=torch.ones(1), coherence_weight=weight)
        metrics = run(0.)
        metrics[0].backward()
        self.assertEqual(len(metrics), 21)
        self.assertTrue(torch.isfinite(metrics).all())
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        for head in (m.encoder.cage, m.operator.speed, m.operator.solid_head,
                     m.operator.couplings.bistable[-1]):
            self.assertGreater(float(head.weight.grad.norm()), 0.)
        with torch.no_grad():
            torch.testing.assert_close(metrics, run(.35))
            doubled = run(.70)
            self.assertGreater(doubled[0], metrics[0])
            torch.testing.assert_close(metrics[1:], doubled[1:])


class Queue(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "liquid"
        self.packets = self.root / "liquid_v3" / "packets"
        self.packets.mkdir(parents=True)
        for folder in ("fields", "packets"):
            (self.base / folder).mkdir(parents=True)
        p = patch.multiple(suite, P=self.base, PACKETS=self.packets, PREVIOUS=(), BASE_COUNT=2)
        p.start()
        self.addCleanup(p.stop)

    def test_stratified_origin_and_local_without_future(self):
        rows = [dict(parent=i, material="Ni", T=500, split="train", pool=suite.B)
                for i in range(6)]
        specs = [dict(seed=i) for i in range(6)]
        def sample(future):
            for i, mass in enumerate((0, 0, 0, 0, 15, 16)):
                targets = np.zeros((997, 7), dtype=int)
                targets[36 if i != 4 else 3, 0] = mass
                targets[37:, 0] = future
                np.savez(self.packets / f"{i}.npz", targets=targets, forecast_origin=36)
            s = suite.Sampler([], specs, 777, rows=rows)
            self.assertEqual(list(s.groups.values()), [[0, 1, 2, 3], [4], [5]])
            s.begin_stage("origin", 60)
            origins = s.indices(60, 960, "origin", True)
            self.assertEqual(origins.count((4, 0)), 20)
            self.assertEqual(origins.count((5, 0)), 20)
            self.assertEqual(set(origins), {(i, 0) for i in range(6)})
            s.begin_stage("mixed", 60)
            local = s.indices(60, 80, "mixed", True)
            self.assertTrue(all(0 <= t <= 880 for _, t in local))
            return origins, local
        self.assertEqual(sample(0), sample(1999))

    def make_packet(self, seed, pool, split, initial=None, broken=False):
        hold = 20 if pool == suite.B else 200
        root = self.packets if pool in (suite.A, suite.B) else self.base / "packets"
        ticks = np.arange(hold + 977) * 100
        if broken:
            ticks[hold] += 1
        row = dict(parent=seed, pool=pool, material="Al", T=500, split=split)
        np.savez_compressed(root / f"{seed}.npz", seed=seed, pool=pool, block=pool,
            source=f"source{seed}", material="Al", T=500, n_atoms=2048, cooling_ps=hold//10,
            split=split, initial=initial or f"{seed:064x}", strict=True, pre8=False,
            targets=np.zeros((len(ticks), 7), np.int16), target_ticks=ticks, timesteps=ticks[hold:],
            local=np.zeros((976, 512, 3), np.int16), md_step_ps=.001, hold_index=hold,
            forecast_origin=hold+16, box=np.ones((977, 3)), positions=np.zeros((977, 2048, 3), np.int8),
            **timing(16, 960))
        return row

    def test_prepare_protocols_collisions_and_clocks(self):
        cases = [self.make_packet(1, "fresh", "train"), self.make_packet(2, "valid", "test")]
        for name in ("cases.json", "data.json"):
            (self.base / name).write_text(json.dumps(cases))
        self.make_packet(3, suite.A, "train")
        self.make_packet(4, suite.B, "train")
        self.make_packet(5, suite.B, "test")
        np.savez(self.packets / "6.npz", block="C_r20_train8192")
        (self.packets / "7.part.npz").write_bytes(b"partial")

        def fake_prepare(md, path, *, history, forecast):
            path.parent.mkdir(exist_ok=True, parents=True)
            self.assertEqual(md["positions"].shape, (977, 2048, 3))
            self.assertEqual(md["timesteps"][0], 2000 if md["seed"] in (4, 5) else 20000)
            with path.open("xb") as f:
                np.savez(f, md_steps=md["timesteps"][None], side=8, split=md["split"],
                         seed=md["seed"], n_atoms=2048, format=suite.data.FORMAT,
                         **timing(history, forecast))

        def fake_load(path, **kw):
            with np.load(path) as a:
                return None, dict(side=8), a["md_steps"]

        with patch.object(suite.data, "prepare", side_effect=fake_prepare) as prepare, \
                patch.object(suite.data, "load", side_effect=fake_load):
            suite.prepare(workers=1)
            suite.prepare(workers=1)
            self.assertEqual(prepare.call_count, 5)
            self.assertEqual([r["parent"] for r in suite.read(self.base/"v3_data.json")], [1, 2, 3])
            rows = suite.read(self.base/"v3_quench_data.json")
            self.assertEqual([r["forecast_origin"] for r in rows], [36, 36])
            self.assertTrue((self.base / "quench_fields/5.npz").is_file())
            self.make_packet(7, suite.A, "train", initial=f"{2:064x}")
            with self.assertRaisesRegex(ValueError, "initial"):
                suite.prepare(workers=1)
            self.make_packet(7, suite.A, "train", broken=True)
            with self.assertRaisesRegex(ValueError, "consecutive"):
                suite.prepare(workers=1)
            self.make_packet(2, suite.A, "train")
            with self.assertRaisesRegex(ValueError, "seed"):
                suite.prepare(workers=1)

    def test_queue_and_individual_arms(self):
        names = ["v3_full96", "v3_coh_kin96", "v3_coherence96", "v3_kinetic96"]
        self.assertEqual([n for n, _, _ in suite.jobs()], names)
        expected = [(1, 1, 1, 1), (1, 1, 1, 0), (1, 0, 0, 0), (0, 1, 1, 0)]
        for (name, steps, flags), switches in zip(suite.jobs(), expected):
            self.assertEqual(steps, 960)
            cfg = config(**flags)
            self.assertEqual((cfg.coherence_loss, cfg.kinetic_gate, cfg.cage_env, cfg.bistable), switches)
            self.assertTrue(all(getattr(cfg, k) == v for k, v in COMBINED.items()))
        normal = [dict(parent=1, split="train", initial="a", pool=suite.A),
                  dict(parent=2, split="test", initial="b", pool="valid")]
        quench = [dict(r, pool=suite.B) for r in normal]
        suite.publish(self.base/"v3_data.json", normal)
        suite.publish(self.base/"v3_quench_data.json", quench[:1])
        self.assertEqual(len(suite.jobs()), 4)
        suite.publish(self.base/"v3_quench_data.json", quench)
        with patch.object(suite, "arm") as arm:
            suite.run(1)
            self.assertEqual(arm.call_args_list, [call(n, 137) for n in names + ["v3_quench96"]])
        with patch.object(suite, "locked", side_effect=lambda name: nullcontext()), \
                patch.object(suite, "ensure_readers"), patch.object(suite, "fit", return_value="ck") as fit, \
                patch.object(suite.evaluation, "evaluate") as evaluate, \
                patch.object(suite, "evaluate_quench") as test, \
                patch.object(torch.cuda, "set_per_process_memory_fraction"):
            suite.main(["arm", "v3_full96", "777"])
            fit.assert_called_once_with("v3_full96-777", suite.FULL, 777, normal[:1])
            self.assertEqual(evaluate.call_args_list, [
                call("v3_full96-777", "ck", panel=p, draws=d, connected=True)
                for p, d in (("valid", 16), ("legacy", 4))])
            suite.arm("v3_quench96", 137)
            fit.assert_called_with("v3_quench96-137", suite.FULL, 137, quench[:1])
            test.assert_called_once_with("v3_quench96-137", "ck", quench[1:], draws=16)

    def test_cpu_training_checkpoint(self):
        row = dict(parent=12, pool=suite.B, split="train", material="Ni", T=450, strict=True)
        specs = [dict(seed=12, n_atoms=2048, **timing(16, 960))]
        bank = {8: [(torch.randn(1, 18, 512, 2, 44), 1.52)]}
        with patch.object(suite, "training_panels", return_value=(specs, bank)):
            path = suite.fit("smoke", suite.FULL, 777, [row], device="cpu",
                             stages=[(2, 1, 1, "origin")])
        model, ck = restore(path)
        self.assertEqual(model.cfg, config(**suite.FULL))
        self.assertEqual((ck["step_ps"], ck["trained_steps"], ck["trained_ps"]), (.1, 2, .2))
        self.assertEqual(ck["plan"][0]["history_ps"], 1.6)
        self.assertTrue(ck["loss_all_steps"])

    def test_quench_test_panel_and_frozen_reader_outputs(self):
        row = dict(parent=21, pool=suite.B, split="test", material="Ni", T=350, strict=True)
        ticks = np.arange(20, 997) * 100
        targets = np.zeros((997, 7), np.int16)
        targets[37:42, 0] = 100
        np.savez(self.packets / "21.npz", forecast_origin=36, targets=targets, timesteps=ticks)
        panel = (np.zeros((1, 16, 512, 2, 44), np.float16),
                 dict(seed=21, pitch_r0=1.5, split="test"), ticks[None])
        ck = dict(seed=137, sources=[dict(seed=20)], trained_steps=960, trained_ps=96.)
        fake = (np.zeros((1, 16, 960, 8)), np.zeros((1, 5)), np.zeros((1, 16, 960, 5)))
        with patch.object(suite.data, "load", return_value=panel), \
                patch.object(suite, "restore", return_value=(None, ck)), \
                patch.object(torch, "load", return_value=dict(sources=[1, 2])), \
                patch.object(suite.evaluation, "restore_meter"), \
                patch.object(suite.evaluation.readout, "restore"), patch.object(suite.meter, "restore"), \
                patch.object(suite.evaluation, "simulate", return_value=fake) as simulate:
            suite.evaluate_quench("trial", "ck", [row], device="cpu")
            self.assertEqual(simulate.call_args.args[5], 16)
            np.testing.assert_array_equal(simulate.call_args.args[1][0][5], targets[37:])
        out = self.base / "eval/trial/quench"
        self.assertEqual(suite.read(out / "done.json")["test_parents"], [21])
        with np.load(out / "21.npz") as a:
            self.assertEqual(a["graph"].shape, (16, 960, 5))
            self.assertEqual(a["step_ps"], .1)
        for name in ("scores", "parents", "points", "prices"):
            self.assertTrue((out / f"{name}.csv").is_file())
