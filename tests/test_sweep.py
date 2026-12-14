import unittest
from collections import Counter
import numpy as np
from tools.paired_md import lj, lj_data
from tools.paired_md.lj_order import masses
from tools.rate.slopes import POINTS, REPEATS, spec, group
from tools.rate.edges import check_group, SLOPES
from tools.rate.edge_run import jobs


class SweepTests(unittest.TestCase):
    def test_slopes(self):
        counts = Counter()
        seeds = set()
        for i, (mat, t, d) in enumerate(POINTS):
            for r in range(REPEATS):
                _, c = spec(i, r)
                check_group(dict(material=mat, T_K=t, density=d, rep=r, seed=c["seed"]), group(mat))
                seeds.add(c["seed"])
                counts[group(mat)] += 1
        self.assertEqual(len(seeds), 248)
        self.assertEqual(dict(counts), SLOPES)
        self.assertIn(("Ni", 125, 0.0), POINTS)
        self.assertEqual(len(set(jobs(0, True) + jobs(1, True))), 24)

    def test_splits(self):
        cases = [lj.spec(i) for i in range(lj_data.TOTAL)]
        self.assertEqual(len({p for p, m in cases}), 2640)
        self.assertEqual(
            len({seed for p, m in cases for seed in [m["seed"], *m["bath_seeds"]]}), 10560
        )
        self.assertEqual(len({m["T_star"] for p, m in cases}), 66)
        self.assertEqual(lj.spec(24)[1]["T_star"], 0.475)
        self.assertEqual(lj.spec(1760)[1]["T_star"], 0.005)
        for t in lj.TEMPS:
            self.assertEqual(
                Counter(m["split"] for p, m in cases if m["T_star"] == t / 1000),
                {"train": 12, "validation": 4, "test": 24},
            )
        with self.assertRaises(ValueError):
            lj_data.load_fields(1760, training=True)

    def test_reduced_clock(self):
        steps = lj.MELT + np.arange(lj.END + 1) * lj.STRIDE
        tau = (steps - lj.MELT) * lj.DT
        lj.validate_clock(steps, tau)
        for k in (lj.QUENCH, lj.START, lj.ORIGIN, lj.END):
            ticks = steps.copy()
            ticks[k:] += 1
            with self.assertRaises(ValueError):
                lj.validate_clock(ticks, (ticks - lj.MELT) * lj.DT)
        with self.assertRaises(ValueError):
            lj.validate_clock(steps, tau * 4.0)
        self.assertEqual(tau[lj.END] - tau[lj.ORIGIN], 60.0)
        self.assertAlmostEqual(tau[lj.ORIGIN] - tau[lj.START], 1.6)
        self.assertTrue(np.isnan(lj_data.event(np.r_[np.zeros(596), np.ones(4)], 0.1)))
        self.assertAlmostEqual(lj_data.event(np.r_[np.zeros(595), np.ones(5)], 0.1), 59.6)

    def test_immobile_and_mobile(self):
        from tools.paired_md.glass import unwrap, relaxation

        b = np.full(3, 10.0)
        x = np.array([[[9.9, 0, 1.0], [2.0, 1.0, 0.0]], [[0.1, 0.0, 1.0], [1.8, 1.0, 0.0]]])
        np.testing.assert_allclose(unwrap(x, b)[1, :, 0], [0.2, -0.2])
        stopped = np.zeros((601, 32, 3))
        self.assertTrue(relaxation(stopped, b)["slow"])
        walk = np.random.default_rng(42).normal(0, 0.1, stopped.shape).cumsum(0) % b
        self.assertFalse(relaxation(walk, b)["slow"])
        np.testing.assert_allclose(
            relaxation(walk, b)["w40_fs200"], relaxation((walk + 2.4) % b, b)["w40_fs200"]
        )

    def test_crystal_and_periodic_invariance(self):
        basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
        scale = (4 / 0.99) ** (1 / 3)
        pos = (np.indices((3, 3, 3)).reshape(3, -1).T[:, None, :] + basis).reshape(-1, 3) * scale
        box = np.full(3, 3 * scale)
        full = masses(pos, box)
        self.assertGreater(full[0], 0.99 * len(pos))
        np.testing.assert_allclose(full, masses((pos[::-1] + 3.3) % box, box), atol=1.0e-6)
