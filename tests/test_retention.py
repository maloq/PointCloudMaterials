import unittest
import torch
import numpy as np
from fibwm.model import Config, WorldModel
from fibwm.simulate import simulate
from tools.spatial.retention import blocks, gram, solve, relative_error, trajectory, OBS
from tools.spatial.trace import MeanControl, fraction


class RetentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(38)
        self.model = WorldModel(Config(width=20, reference="persistence"))
        self.x = torch.randn(2, 16, 125, 2, 44)
        self.pitch = torch.tensor([1.51, 1.56])

    def test_exact_angular_recovery_and_site_centering(self):
        x = torch.randn(3, 5, 4, 125, 13)
        target = x[:, 0, 2].clone()
        x[:, :, 2] = target[:, None]
        g = gram(x, target).double()
        weights = solve(g.sum(0), ridge=0)
        self.assertEqual(weights.shape, (5, 2, 4))
        self.assertTrue((relative_error(g, weights) < 1.0e-6).all())
        f = gram(x + torch.randn(3, 5, 4, 1, 13), target)
        torch.testing.assert_close(g[:, :, 0].float(), f[:, :, 0], atol=2.0e-6, rtol=2.0e-6)
        self.assertTrue(torch.isfinite(solve(gram(x * 0, target))).all())

    def test_tap_does_not_change_trajectory(self):
        before = torch.get_rng_state()
        raw = list(simulate(self.model, self.x, self.pitch, 7, draws=2, chunk=3))
        after = torch.get_rng_state()
        torch.set_rng_state(before)
        observed = list(trajectory(self.model, None, self.x, self.pitch, 7, 3, 382, draws=2))
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        self.assertEqual(len(observed), len(raw) + 1)
        for (z, y, r, _), (decoded, _, _, rates) in zip(observed[1:], raw):
            torch.testing.assert_close(decoded.flatten(0, 1), y, atol=0, rtol=0)
            torch.testing.assert_close(rates, r, atol=0, rtol=0)
            u, v = blocks(self.model, z, y)
            torch.testing.assert_close(v[:, :, 1], y[..., 1, OBS])
            torch.testing.assert_close(u[:, :, 1], z.z[..., 72:85])
            self.assertEqual(v.shape[2:], (4, 125, 13))

    def test_interventions_preserve_rng(self):
        before = torch.get_rng_state()
        outcomes = []
        for choice in ("full", "mean_start", "mean_steps"):
            torch.set_rng_state(before)
            op = MeanControl(self.model, choice)
            outputs = list(trajectory(op, None, self.x, self.pitch, 4, 2, 58, draws=2))
            outcomes.append((outputs[0][0], outputs[-1][0], torch.get_rng_state()))
        for i in [1, 2]:
            torch.testing.assert_close(outcomes[0][0].env, outcomes[i][0].env)
            self.assertTrue(torch.equal(outcomes[0][2], outcomes[i][2]))
            self.assertFalse(torch.equal(outcomes[0][1].z, outcomes[i][1].z))
        torch.testing.assert_close(outcomes[0][0].z, outcomes[2][0].z)
        self.assertFalse(torch.equal(outcomes[0][0].z, outcomes[1][0].z))

    def test_fraction_ties(self):
        from tools.spatial.score import ranks

        x = torch.randint(5, (4, 512)).float()
        mass = torch.rand(512)
        mass /= mass.sum()
        expected = np.array([ranks(v.numpy())[1] @ mass.numpy() for v in x])
        np.testing.assert_allclose(fraction(x, mass), expected, atol=1.0e-6)
