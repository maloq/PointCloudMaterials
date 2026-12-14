import unittest
from unittest.mock import patch
import torch
from fibwm.collective import Collective, measure, realize, train_collective
from fibwm.model import Config, WorldModel
from fibwm.simulate import simulate
from fibwm.train import objective, METRICS


class CollectiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(187)
        self.fast = WorldModel(Config(width=20, reference="persistence"))
        self.slow = Collective(width=12, scalar_control=True)
        self.x = torch.rand(2, 8, 125, 2, 44)
        self.p = torch.tensor([1.51, 1.52])

    def test_spherical_statistics_and_scan(self):
        x = self.x
        y = measure(x)
        torch.testing.assert_close(y.shape[-1], 40)
        torch.testing.assert_close(realize(x, y), x, atol=2.0e-6, rtol=1.0e-5)
        state, rs, re = self.slow.initialize(y, False)
        self.assertTrue((rs > 0).all() and (re > 0).all())
        all_steps, _ = self.slow.advance(state, 16, False)
        early, after = self.slow.advance(state, 6, False)
        late, _ = self.slow.advance(after, 10, False)
        torch.testing.assert_close(all_steps, torch.cat((early, late), 1))

    def test_driving_changes_operator_rate_and_field_before_decoding(self):
        start, _, _ = self.fast.initialize(self.x, self.p, sample=False)
        _, baseline = self.fast.step(start, sample=False)
        changed, rate = self.fast.step(start, sample=False, driving=torch.ones(2, 14))
        free, _ = self.fast.step(start, sample=False)
        self.assertFalse(torch.allclose(changed.z, free.z))
        self.assertFalse(torch.allclose(baseline.total, rate.total))
        self.assertTrue(torch.isfinite(rate.total).all())
        self.slow.bind(
            dict(
                center=torch.zeros(40),
                scale=torch.ones(40),
                linear=torch.zeros(40, 14),
                offset=torch.ones(14),
                lo=torch.zeros(14),
                hi=torch.ones(14),
            )
        )
        out = {}
        with patch("fibwm.simulate.realize", side_effect=AssertionError("Postprocessing bypass")):
            runs = list(
                simulate(
                    self.fast,
                    self.x,
                    self.p,
                    4,
                    draws=2,
                    chunk=2,
                    collective=self.slow,
                    collective_rates=out,
                    collective_seed=19,
                )
            )
        self.assertEqual(len(runs), 2)
        self.assertEqual(set(out), {"global_state_bits", "global_env_bits"})
        self.assertTrue(all(v.shape == (2, 2) and torch.isfinite(v).all() for v in out.values()))

    def test_padded_trajectories(self):
        y = measure(self.x)

        def run(y):
            torch.manual_seed(18)
            model = Collective(width=12)
            train_collective(y, torch.tensor([8, 6]), 3, model, updates=2, resample=True)
            return model.state_dict()

        a = run(y)
        y[1, 6:] = 1.0e3
        b = run(y)
        for k in a:
            torch.testing.assert_close(a[k], b[k])

    def test_distribution_all_steps(self):
        x = self.x.requires_grad_(True)
        score = objective(self.fast, x, self.p, 4, distribution_weight=0.45)
        score[METRICS.index("distribution")].backward()
        self.assertTrue((x.grad[:, 4:].abs().flatten(2).sum(-1) > 0).all())
