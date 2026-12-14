import unittest
import numpy as np
from tools.spatial.score import ranks, shifts
from tools.spatial.targets import first, growing, link


class SpatialAuditTests(unittest.TestCase):
    def test_persistent_melt_identity(self):
        v = frozenset(range(30))
        other = frozenset(range(31, 61))
        self.assertEqual(first([[v], [v], [other], [v], [v]], 30)[0], -1)
        self.assertTrue(link(v, frozenset(range(15, 45))))
        self.assertFalse(link(v, frozenset(range(16, 46))))
        self.assertEqual(first([[]] + [[v]] * 5, 30)[0], 1)

    def test_backward_lineage_ignores_dissolving_cluster(self):
        small = frozenset(range(30))
        embryo = frozenset(range(60, 90))
        large = frozenset(range(60, 160))
        frames = [[small]] * 5 + [[], [embryo], [embryo]] + [[large]] * 11
        self.assertEqual(first(frames, 30)[0], 0)
        start, paths, peak = growing(frames)
        self.assertEqual((start, peak), (6, 8))
        self.assertEqual(paths[0][0], embryo)
        self.assertEqual(growing(frames[:-1])[0], -1)

    def test_tied_areas_and_exact_periodic_null(self):
        y = np.zeros(512)
        w = np.eye(1, 512, 511).ravel()
        scores = shifts(y, w)
        np.testing.assert_allclose(scores[0], 0.5)
        np.testing.assert_allclose(scores[1], 51 / 512)
        y[-1] = 1.0
        self.assertAlmostEqual(ranks(y)[1].sum(), 51)
        scores = shifts(y, w)
        self.assertAlmostEqual(scores[1, 0], 1)
        self.assertAlmostEqual(scores[0, 0], 511.5 / 512)
        self.assertAlmostEqual(scores[1].mean(), 51 / 512)
        y = np.random.default_rng(42).normal(size=(8, 8, 8))
        w = np.arange(512).reshape(y.shape)
        a = shifts(y.ravel(), w.ravel())
        b = shifts(np.roll(y, 1, axis=0).ravel(), np.roll(w, 1, axis=0).ravel())
        np.testing.assert_allclose(a, b)
