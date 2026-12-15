import tempfile
from pathlib import Path
import unittest
import numpy as np
from fibwm.data import check_clock, read_segments, prepare, load
from fibwm.fields import grid, weights, partition, project
from ttt.observations import masses


def trajectory(fields=32):
    rng = np.random.default_rng(445)
    n = 4 * 5**3
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    lat = np.indices((5, 5, 5)).reshape(3, -1).T
    q = (lat[:, None] + basis).reshape(n, 3)
    x = (q[None] + rng.normal(0, 0.01, (fields + 1, n, 3))) % 5
    return dict(
        positions=x,
        box=np.full((fields + 1, 3), 5.0),
        timesteps=np.arange(fields + 1) * 100,
        md_step_ps=0.001,
        seed=13,
        split="train",
        source="fixture",
    )


class SphereTests(unittest.TestCase):
    def test_corner_conservation_and_direct_periodic_images(self):
        for g in (8, 12, 16):
            q = np.r_[[[0, 0, 0], [1, 0.5 / g, 1]], np.random.default_rng(4).random((20, 3))]
            w = weights(q, [1.0] * 3, g)
            p = partition(w).toarray()
            np.testing.assert_allclose(p.sum(0), 1.0, atol=1e-14)
            np.testing.assert_allclose(p[p[:, 0] > 0, 0], np.full(8, 0.125))
            sites = (np.indices((g, g, g)).reshape(3, -1).T + 0.5) / g
            dr = q[None] - sites[:, None]
            d2 = ((dr - np.rint(dr)) ** 2).sum(-1) * g * g
            expected = np.maximum(1 - d2, 0.0) ** 2
            np.testing.assert_allclose(w.toarray(), expected, atol=1e-12)
            np.testing.assert_allclose(
                partition(weights(q + [1, -2, 3], np.ones(3), g)).toarray(), p, atol=1e-12
            )
        with self.assertRaises(ValueError):
            weights(q, np.ones(3), 8, support=np.sqrt(0.75))
        with self.assertRaises(ValueError):
            grid([1, 1, 1.2], 0.1)

    def test_soft_phase_maps_and_ages(self):
        q = np.random.default_rng(7).random((40, 3))
        age = np.zeros(len(q), int)
        groups = [np.arange(2), np.arange(2, 7), np.arange(7, 38)]
        for k in range(5):
            out = masses(q, np.ones(3), groups, age, 8)
            np.testing.assert_allclose(out.sum(0), [2, 36, 31, 36 if k == 4 else 0], atol=1.0e-5)
        self.assertTrue(((out > 0) & (out < 1)).any())
        self.assertFalse(masses(q, np.ones(3), [], age, 8).any())
        self.assertFalse(age.any())

    def test_causal_prefix_and_density(self):
        md = trajectory()
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.npz"
            prepare(md, f)
            x, a, _ = load(f, training=True)
            self.assertEqual(x.shape, (1, 32, 125, 2, 44))
            density = x[0, ..., 1].astype(float)
            np.testing.assert_allclose(density.sum(1) * a["pitch_r0"] ** 3, 500.0, rtol=0.001)
            md["positions"][17:] *= 0.5
            md["box"][17:] *= 1.2
            prepare(md, Path(d) / "b.npz", forecast=0)
            prefix, b, _ = load(Path(d) / "b.npz")
            self.assertEqual(a["pitch_r0"], b["pitch_r0"])
            np.testing.assert_array_equal(x[:, :16], prefix)
            with self.assertRaises(ValueError):
                load(Path(d) / "b.npz", training=True)
            md["timesteps"][17:] += 1
            with self.assertRaises(ValueError):
                prepare(md, Path(d) / "bad.npz")

    def test_real_bond_rotation_and_translation(self):
        a = trajectory(2)
        q, p = a["positions"][:2]
        box = a["box"][0]
        field = project(q, p, box, 0.7, 5).reshape(5, 5, 5, 2, 44)
        shift = project(q + [1, 0, 0], p + [1, 0, 0], box, 0.7, 5).reshape(field.shape)
        np.testing.assert_allclose(shift, np.roll(field, 1, axis=0), atol=1.0e-5)

        def rotate(x):
            return np.stack([-x[:, 1], x[:, 0], x[:, 2]], 1)

        result = project(rotate(q), rotate(p), box, 0.7, 5).reshape(field.shape)
        expected = np.rot90(field, axes=(0, 1)).copy()
        i = 4
        for ell in (1, 2, 3, 4, 6, 1):
            for m in range(1, ell + 1):
                a, b = i + ell + m, i + ell - m
                x, y = expected[..., a].copy(), expected[..., b].copy()
                c, s = np.cos(m * np.pi / 2), np.sin(m * np.pi / 2)
                expected[..., a] = c * x - s * y
                expected[..., b] = s * x + c * y
            i += 2 * ell + 1
        np.testing.assert_allclose(result, expected, atol=2.0e-5)

    def test_custom_clock(self):
        ticks = [0, 20, 40, 60]
        check_clock(ticks, .01, step_ps=.2)
        with self.assertRaises(ValueError):
            check_clock(ticks, .01)
        with self.assertRaises(ValueError):
            check_clock([0, 20, 41, 61], .01, step_ps=.2)

    def test_segments(self):
        with tempfile.TemporaryDirectory() as d:
            parts = []
            for k in (0, 3):
                root = Path(d) / str(k)
                root.mkdir()
                parts.append(dict(first_frame=k, stop_frame=k + 3, raw_start=0, path=str(root)))
                np.save(root / "positions.npy", np.ones((3, 2, 3)))
                np.save(root / "box_low.npy", np.zeros((3, 3)))
                np.save(root / "box_high.npy", np.ones((3, 3)))
                np.save(root / "atom_ids.npy", [1, 2])
                np.save(root / "timesteps.npy", np.arange(k, k + 3) * 100)
            src = dict(
                frames=6,
                parts=parts,
                stride_md_steps=100,
                first_step=0,
                dt_ps=0.1,
                source="x",
                seed=3,
                split="train",
            )
            good = read_segments(src, 0, 6)
            check_clock(good["timesteps"], good["md_step_ps"])
            np.save(root / "timesteps.npy", [400, 500, 600])
            with self.assertRaises(ValueError):
                read_segments(src, 0, 6)
            np.save(root / "atom_ids.npy", [2, 1])
            with self.assertRaises(ValueError):
                read_segments(src, 0, 6)
