"""Motion must cost information, remain equivariant, and never leak into decoding."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
from fibwm.codes import DIMS
from fibwm.model import Config, WorldModel
from fibwm.train import Beta, objective, train, restore, METRICS, epoch_windows, epoch_batches
from fibwm.motion import increment_variance
from fibwm import timing
from fibwm.collective import train_collective, Collective, CHANNELS
from tools.motion.fit import JOBS, UPDATES, EPOCHS, BATCH, config
from fibwm.schedule import stage_schedule
from tools.motion.evaluate import first_steps
from tools.motion.post import tasklist
from tools.motion.learning import paired
import pandas as pd


class MotionTest(unittest.TestCase):
    def test_blind_assessment(self):
        x = np.zeros((3, 12))
        x[0, :4] = 0.2
        x[1, -5:] = 0.2
        x[2, :5] = 0.02
        np.testing.assert_array_equal(first_steps(x)[:, 2], [-1, 8, -1])
        self.assertEqual(len(set(d for _, _, _, d in tasklist())), 28)
        a = pd.DataFrame(dict(parent=[1, 2], score80=[1.0, 2.0]))
        b = pd.DataFrame(dict(parent=[2, 1], score80=[1.9, 0.9]))
        test = paired(a, b, "score80")
        self.assertAlmostEqual(test["change"], -0.1)
        self.assertLess(test["hi"], 0.0)

    def setUp(self):
        torch.manual_seed(439)
        torch.set_num_threads(1)
        self.x = torch.randn(1, 32, 125, 2, 44) * 0.3
        self.pitch = torch.tensor([1.51])

    def model(self, mode):
        m = WorldModel(
            Config(
                motion=mode,
                adaptive_memory=True,
                local_clock=True,
                spatial_decode=True,
                reference="persistence",
                width=16,
                bits=None,
            )
        )
        m.calibrate([self.x])
        return m

    def test_motion_charged_and_decoder_blind(self):
        for mode in ("control", "signed", "equivariant"):
            m = self.model(mode)
            a, r, _ = m.initialize(self.x[:, :16], self.pitch, sample=False)
            self.assertTrue((r.motion > 0).all())
            modified = a.z.clone()
            modified[..., -m.cfg.motion_size :] *= -1
            b = a._replace(z=modified)
            torch.testing.assert_close(m.decode(a), m.decode(b))
            drive = m.operator.coarse(a.z)
            y, cost = m.step(a, sample=False, driving=drive)
            out = m.step(b, sample=False, driving=drive)[0]
            self.assertGreater((y.z[..., :48] - out.z[..., :48]).abs().max(), 0.0)
            torch.testing.assert_close(cost.total, sum(cost))
            self.assertTrue((cost.motion > 0).all())
            self.assertGreater(float(cost.total.detach().mean()), 16)

    def test_equivariance(self):
        m = self.model("equivariant")
        rotation = torch.block_diag(*[torch.linalg.qr(torch.randn(n, n)).Q for n in DIMS])

        def rotate(x):
            return torch.cat((x[..., :4], x[..., 4:] @ rotation), -1)

        out = []
        for x in (self.x, rotate(self.x)):
            state, r, _ = m.initialize(x[:, :16], self.pitch, sample=False)
            state, t = m.step(state, sample=False)
            out.append((m.decode(state), r.total, t.total))
        for a, b in zip((rotate(out[0][0]), *out[0][1:]), out[1]):
            torch.testing.assert_close(a, b, rtol=3e-4, atol=5e-5)

    def test_change_targets(self):
        m = self.model("signed")
        x = self.x.clone().requires_grad_()
        values = objective(m, x, self.pitch, 16, Beta(0, 0, 0), change_weights=(0.15, 0.15, 0.1))
        for key in ("increment_score", "increment_corr", "increment_cross"):
            g = torch.autograd.grad(values[METRICS.index(key)], x, retain_graph=True)[0]
            self.assertTrue(torch.isfinite(g).all())
            self.assertTrue((g[:, 16:].abs().flatten(2).sum(-1) > 0).all())
        values[0].backward()
        self.assertTrue(
            all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        )
        z = torch.cat([self.x[:, :16] * 0, self.x[:, :16] * 0 + 3], 0)
        self.assertEqual(increment_variance(z).max(), 0.0)

    def test_unique_and_complete(self):
        groups = {5: [(torch.empty(2, 100), 1.0), (torch.empty(1, 121), 1.0)]}
        layout = epoch_windows(groups, 16, 80)
        for seed in range(2):
            rows = list(epoch_batches(layout, 6, np.random.default_rng(seed)))
            found = [tuple(t) for _, arr in rows for t in arr]
            self.assertEqual(len(found), 36)
            self.assertEqual(len(set(found)), 36)
            self.assertIn((1, 0, 25), found)
        self.assertEqual(len(JOBS), 14)
        for source, tag, seed in JOBS:
            self.assertEqual(seed, 42)
            cfg, _, _ = config(tag)
            self.assertIsNone(cfg.bits)
            self.assertEqual(cfg.allocation, "none")
            lens = ([1000] * 9 + [2000] * 9) if source == "metals" else [616] * 18
            count = sum((sum(v - 16 - k + 1 for v in lens) + BATCH - 1) // BATCH for k in EPOCHS)
            self.assertEqual(UPDATES[source], count)

    def test_lr(self):
        plan = [(16, 878)] * 10 + [(80, 782)] * 2
        lr = list(stage_schedule(plan, 0.002))
        self.assertEqual(len(lr), 10344)
        self.assertAlmostEqual(lr[0], 0.0002)
        self.assertEqual(max(lr), 0.002)
        self.assertAlmostEqual(lr[8779], lr[8780])
        self.assertAlmostEqual(max(lr[8780:]), 0.001)
        self.assertAlmostEqual(lr[-1], 0.0001)

    def test_short_final_batches(self):
        def loader(path, training):
            return (
                self.x.numpy(),
                dict(seed=83, side=5, target_pitch=1.5, pitch_r0=1.52, **timing(16, 16)),
                None,
            )

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "trial"
            train(
                ["source"],
                root,
                cfg=Config(width=12, motion="signed", bits=None),
                device="cpu",
                loader=loader,
                epoch_steps=(12, 16),
                batch=3,
                cosine_lr=True,
                change_weights=(0.1, 0.1, 0.1),
            )
            for k, expected in [(1, 2), (2, 3)]:
                m, ck = restore(root / f"epoch-{k}.pt")
                self.assertEqual(ck["updates"], expected)
                self.assertEqual(ck["epochs_completed"], k)
            self.assertEqual(ck["samples_per_epoch"], [5, 1])
            torch.testing.assert_close(
                m.encoder.delta_scale, restore(root / "weights.pt")[0].encoder.delta_scale
            )
        v = torch.randn(3, 25, 2 * CHANNELS)
        logs = train_collective(
            v,
            torch.tensor([25, 24, 24]),
            16,
            Collective(),
            epochs=2,
            rolling_min_steps=8,
            beta=0.0,
            batch=2,
            cosine_lr=True,
        )
        self.assertEqual(logs[-1]["samples_per_epoch"], 4)
        self.assertEqual(logs[-1]["update"], 4)
