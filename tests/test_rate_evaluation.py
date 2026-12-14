import unittest
import numpy as np
import pandas as pd
import torch
from fibwm.geometry import geometry
from tools.rate.ensemble import pooled_times
from tools.rate.report import capture
from tools.rate.train import matrix, config, FITS
from tools.rate.evaluate import rate_check
from ttt.meter import Meter


class RateEvaluationTests(unittest.TestCase):
    def test_fixed_comparison_matrix(self):
        items = list(matrix())
        self.assertEqual(len(set(items)), len(items))
        self.assertEqual(len(items), 100)
        for tag, seed in items:
            cfg, _ = config(tag)
            self.assertIn(seed, FITS)
            self.assertEqual(cfg.reference, "persistence")
            self.assertIn(cfg.bits, (4, 8, 16, 32, 64))

    def test_meters_and_prefix_geometry(self):
        geo = geometry(5, torch.tensor([1.51, 1.56]), 3.6, 2.8, 0.75)
        x = torch.randn(2, 3, 7, 125, 2, 44)
        spatial = Meter(spatial=True)
        self.assertEqual(spatial.features(x, geo).shape, (*x.shape[:-2], 68))
        with self.assertRaises(ValueError):
            spatial(x, 800)
        for m in (Meter(), spatial):
            y = m(x, 800, geo)
            self.assertTrue((y[..., 2] <= y[..., 1]).all())
            self.assertTrue((y[..., :2].sum((-2, -1)) <= 800.01).all())

    def test_budget_audit(self):
        cfg, _ = config("time16")
        bits = torch.zeros(1, 2, 3, 3)
        bits[..., 0] = torch.tensor([14.0, 18.0, 16.0])
        bank = torch.tensor([[[0.0, 2.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]])
        rate_check(cfg, bits, bank)
        with self.assertRaises(ValueError):
            rate_check(cfg, bits, bank.zero_())

    def test_ensemble_requires_complete_cohort(self):
        rows = [
            dict(
                tag="base",
                fit=f,
                material="Al",
                density=0,
                n_atoms=2048,
                level=0.1,
                meter="joint",
                T_K=450,
                parent=7,
                md_ps=30,
                pred_ps=10 * i,
                md_p=1.0,
                pred_p=1.0,
            )
            for i, f in enumerate(FITS[:3])
        ]
        self.assertIsNone(pooled_times(pd.DataFrame(rows[:2]), 3))
        self.assertAlmostEqual(pooled_times(pd.DataFrame(rows), 3).pred_ps.iloc[0], 10.0)
        c = capture(np.ones((3, 512)), np.arange(512))
        np.testing.assert_allclose(c, 51 / 512)
