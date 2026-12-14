"""Causality, charged dynamics and independent atomic audit controls."""

import unittest
import numpy as np
import pandas as pd
import torch

from fibwm.collective import origin_windows
from fibwm.model import Config, WorldModel
from fibwm.train import objective, METRICS
from fibwm.codes import DIMS
from tools.dynamics.mapping import auc, fit_stats, ridge
from tools.dynamics.order_report import risk
from tools.dynamics.precursor import markers, sustained
from tools.dynamics.probe import turn_memory
from tools.dynamics.updates import changes


class TestDynamics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(394)
        self.x = torch.rand(1, 32, 125, 2, 44)
        self.pitch = torch.tensor([1.51])

    def model(self, **kw):
        cfg = Config(
            width=16, reference="persistence", adaptive_memory=True, local_clock=True, **kw
        )
        return WorldModel(cfg)

    def test_origin_history_and_mask(self):
        x = torch.arange(40.0).view(2, 10, 2).requires_grad_()
        prefix, y, w = origin_windows(x, torch.tensor([7, 10]), 3, torch.tensor([1, 5]))
        torch.testing.assert_close(prefix[0], x[0, 1:4])
        torch.testing.assert_close(prefix[1], x[1, 5:8])
        torch.testing.assert_close(y[1, :2], x[1, 8:])
        torch.testing.assert_close(w.sum(-1), torch.ones(2))
        (w * y[..., 0]).sum().backward()
        self.assertEqual(torch.where(x.grad[0, :, 0])[0].tolist(), [4, 5, 6])
        self.assertEqual(torch.where(x.grad[1, :, 0])[0].tolist(), [8, 9])

    def test_kinetic_heads_and_all_16_steps(self):
        m = self.model()
        m.calibrate([self.x])
        x = self.x.clone().requires_grad_()
        values = objective(m, x, self.pitch, 16)
        self.assertEqual(len(values), len(METRICS))
        self.assertTrue(torch.isfinite(values).all())
        values[0].backward()
        self.assertTrue((x.grad[:, 16:].abs().sum((2, 3, 4)) > 0).all())
        for layer in (m.operator.clock, m.operator.retention):
            self.assertGreater(layer.weight.grad.norm(), 0)
        with self.assertRaises(ValueError):
            Config(memory=False, adaptive_memory=True)

    def test_initialization_and_clock(self):
        torch.manual_seed(11)
        m = self.model()
        torch.manual_seed(11)
        base = WorldModel(Config(width=16, reference="persistence"))
        s = m.initialize(self.x[:, :16], self.pitch, sample=False)[0]
        a = m.step(s, sample=False)[0]
        b = base.step(s, sample=False)[0]
        torch.testing.assert_close(a.z, b.z)
        with torch.no_grad():
            m.operator.clock.weight[:, 0] = 2.0
            m.operator.retention.weight[:, 0] = 0.2
        tempo = m.operator.log_tempo(s.z).exp()
        self.assertTrue(((tempo >= 0.25) & (tempo <= 4.0)).all())
        self.assertGreater(tempo.std(), 0)
        signs = s.z.new_tensor(
            [(-1.0) ** i for n in DIMS for i in range(-int(n / 2), int(n / 2) + 1)]
        )
        signs = torch.cat([torch.ones(m.cfg.scalars), signs, signs])
        a = m.step(s, sample=False)[0]
        b = m.step(s._replace(z=s.z * signs), sample=False)[0]
        torch.testing.assert_close(a.z * signs, b.z)

    def test_charged_turn(self):
        m = self.model(allocation="flat", bits=16.0)
        state, _, _ = m.initialize(self.x[:, :16], self.pitch)
        changed = turn_memory(state, m.cfg)
        torch.testing.assert_close(state.z[..., :-40], changed.z[..., :-40])
        torch.testing.assert_close(state.z, turn_memory(changed, m.cfg).z)
        self.assertFalse(torch.equal(state.z, changed.z))
        for _, r in m.rollout(changed, 16):
            self.assertTrue((r.total <= 16.001).all())
            self.assertTrue((r.memory > 0).any())

    def test_masks_and_periodic_order(self):
        motif = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
        grid = np.indices((4, 4, 4)).reshape(3, -1).T
        x = (grid[:, None] + motif).reshape(-1, 3)
        liq = np.ones(len(x), bool)
        a, _ = markers(x, np.full(3, 4.0), 0.8, liq)
        self.assertTrue(a["pre"].all() and (a["degree"] == 12).all())
        liq[:10] = False
        b, _ = markers(x, np.full(3, 4.0), 0.8, liq)
        self.assertFalse(b["pre"][:10].any())
        self.assertFalse(b["masked"][:10].any())
        self.assertTrue((b["clean_degree"][b["remote"]] == 12).all())
        self.assertLess(b["remote"].sum(), liq.sum())
        np.testing.assert_array_equal(
            sustained(np.array([30] * 5 + [29, 30]), np.array([1, 2, 3, 4, 5, 6, -1]), 30),
            [True, False, False, False, False, False, False],
        )

    def test_matching_and_ties(self):
        v = np.array([0.0, 1.0, 1.0])
        self.assertEqual(auc(v, v, 1 - v), 1.0)
        self.assertEqual(auc(np.ones(3), v, 1 - v), 0.5)
        self.assertTrue(np.isnan(auc(v, v, v * 0)))
        self.assertGreater(ridge([fit_stats(v[:, None], v, np.ones(3))])[0], 0)
        r = pd.DataFrame(
            dict(
                parent=[1, 2],
                material=["Ni", "Ni"],
                lag=[4, 4],
                eligible=[100, 100],
                exposed=[10, 90],
                hits=[1, 45],
                events=[10, 50],
            )
        )
        row = risk(r, ["material", "lag"]).iloc[0]
        self.assertAlmostEqual(row.rr, 1.0)
        self.assertGreater(row.fraction, row.other)
        self.assertAlmostEqual(changes(v, 1 - v, v, 1 - v, np.ones(3))["skill"], 1.0)
        self.assertAlmostEqual(changes(v, 1 - v, v, v, np.ones(3))["skill"], 0.0)
