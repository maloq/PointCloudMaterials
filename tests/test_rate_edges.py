import unittest
import pandas as pd
import numpy as np
from tools.rate.edges import cohort, BOUNDS
from tools.rate.edge_run import jobs
from tools.rate.train import matrix
from tools.rate.report import curve_scores


class EdgeTests(unittest.TestCase):
    def test_only_strictly_outside(self):
        for m, (low, high) in BOUNDS.items():
            side = "metal" if m in ("Ni", "Al") else "other"
            self.assertEqual(cohort(m, low - 1), side)
            self.assertEqual(cohort(m, low), "interior")
            self.assertEqual(cohort(m, high), "interior")
            self.assertEqual(cohort(m, high + 1), side)

    def test_jobs_do_not_overlap(self):
        a, b = jobs(0), jobs(1)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(len(a) + len(b), 124)
        self.assertEqual({(t, s) for t, s, group in a + b if group == "metal"}, set(matrix()))

    def test_unobserved_curve_has_no_minimum_or_correlation(self):
        data = pd.DataFrame(
            [
                dict(
                    tag="base",
                    fit=42,
                    material="Carbon",
                    density=rho,
                    n_atoms=2000,
                    level=0.1,
                    meter="joint",
                    T_K=t,
                    md_ps=98.0,
                    pred_ps=98.0 - i,
                    md_p=0.0,
                    pred_p=0.0,
                )
                for rho in (2.25, 3.05)
                for i, t in enumerate((1500, 3000, 5400))
            ]
        )
        curves, scores = curve_scores(data)
        self.assertEqual(len(curves), 6)
        self.assertEqual(len(scores), 2)
        self.assertTrue(np.isnan(scores.md_min).all() and np.isnan(scores["shape"]).all())
