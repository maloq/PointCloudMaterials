import math
import unittest
import torch
from fibwm.budget import invert_variance
from fibwm.codes import DIMS
from fibwm.correlation import correlations
from fibwm.model import Config, WorldModel
from fibwm.train import objective, METRICS


class BudgetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(931)
        torch.set_num_threads(1)
        self.x = torch.randn(2, 5, 125, 2, 44) * 0.4
        self.pitch = torch.tensor([1.51, 1.56])

    def model(self, mode, **kw):
        return WorldModel(Config(reference="persistence", width=16, allocation=mode, **kw))

    def test_inverse_variance(self):
        u = torch.linspace(-7, 7, 5001, requires_grad=True)
        w = 2 * invert_variance(u)
        torch.testing.assert_close(torch.expm1(w) - w, u.square(), rtol=2.0e-5, atol=2.0e-6)
        w.sum().backward()
        self.assertTrue(torch.isfinite(u.grad).all())
        self.assertTrue((u.grad > 0).all())

    def test_budget_and_zero_initial_bank(self):
        for mode in ("flat", "channel", "space", "time"):
            for budget in (4.0, 16.0, 64.0):
                m = self.model(mode, bits=budget)
                state = m.initialize(self.x, self.pitch)[0]
                total = 0.0
                for k in range(1, 7):
                    prev = state
                    state, r = m.step(state)
                    total = total + r.total.mean(-1)
                    if mode == "time":
                        self.assertTrue((state.bank >= 0).all())
                        self.assertTrue((state.bank <= 8 * budget).all())
                        self.assertTrue(
                            (r.total.mean(1) <= budget + prev.bank[:, 0] + 1.0e-4).all()
                        )
                    self.assertTrue((total <= k * budget + 1.0e-4).all())
                    if mode in ("flat", "channel"):
                        torch.testing.assert_close(
                            r.total.mean(1), torch.full((2,), budget), atol=0.03, rtol=0.001
                        )
                self.assertGreater(float(total.mean().detach()), 0.7 * k * budget)

    def test_time_grants_with_per_sample_bank(self):
        for unified in (True, False):
            m = self.model("time", unified=unified, memory=not unified)
            a = m.operator.allocation
            features = torch.randn(2, 125, a.policy.in_features)
            bank = torch.tensor([[1.], [7.]], requires_grad=True)
            grant, carry = a.grants(features, bank)
            self.assertEqual(carry.shape, bank.shape)
            spent = grant.sum(-1).mean(1, keepdim=True)
            torch.testing.assert_close(spent + carry, bank + m.cfg.bits)
            spent.sum().backward()
            self.assertTrue((bank.grad > 0).all())
            torch.testing.assert_close(a.grants(features, None),
                                       a.grants(features, torch.zeros_like(bank)))

    def test_gaussian_cost_in_white_coordinates(self):
        m = self.model("space")
        z = m.initialize(self.x, self.pitch)[0]
        op = m.operator
        center = op.keep * z.z
        ls = op.log_reference_std
        torch.manual_seed(34)
        noise = torch.randn_like(z.z)
        from unittest.mock import patch

        with patch("torch.randn_like", return_value=noise):
            state, r = m.step(z)
        avg, _ = m.step(z, sample=False)
        # Reconstruct the marginal mean in white coordinates and check the
        # exact joint KL by intercepting the signed variance root.
        logs = []

        def record(u):
            v = invert_variance(u)
            logs.append(v)
            return v

        with patch("fibwm.budget.invert_variance", side_effect=record):
            m.step(z, sample=False)
        log = logs[0].clamp(-12.0, 3.0) @ op.allocation.blocks.T
        expected = avg.z + z.geometry.color_noise((log + ls).exp() * noise)
        torch.testing.assert_close(state.z, expected, rtol=1.0e-5, atol=1.0e-5)
        white = z.geometry.whiten(avg.z - center) * torch.exp(-ls)
        cost = (white.square() + torch.expm1(2 * log) - 2 * log).sum(-1) / (2 * math.log(2.0))
        torch.testing.assert_close(r.total, cost, rtol=2.0e-5, atol=2.0e-5)

    def test_separate_thermal_draw(self):
        m = self.model("time", thermal=0.25)
        state = m.initialize(self.x, self.pitch)[0]
        from unittest.mock import patch

        with patch(
            "torch.randn_like", side_effect=[torch.zeros_like(state.z), torch.ones_like(state.z)]
        ):
            y, r = m.step(state)
        mean, q = m.step(state, sample=False)
        expected = state.geometry.color_noise(
            0.5 * torch.ones_like(state.z) * m.operator.log_reference_std.exp()
        )
        torch.testing.assert_close(y.z - mean.z, expected, rtol=1.0e-5, atol=1.0e-6)
        torch.testing.assert_close(r.total, q.total)
        torch.testing.assert_close(y.bank, mean.bank)

    def test_rotation_roll_and_no_cross_melt_communication(self):
        m = self.model("time", spatial_decode=True)
        rot = torch.block_diag(*(torch.linalg.qr(torch.randn(d, d)).Q for d in DIMS))

        def transform(t):
            t = torch.cat((t[..., :4], t[..., 4:] @ rot), -1)
            return t.unflatten(-3, (5, 5, 5)).roll((1, 2), (-5, -4)).flatten(-5, -3)

        def run(x):
            z = m.initialize(x, self.pitch, sample=False)[0]
            y, r = m.step(z, sample=False)
            return m.decode(y), y.bank, r.total.mean(1)

        a, b, c = run(self.x)
        f, g, h = run(transform(self.x))
        torch.testing.assert_close(transform(a), f, atol=1.0e-5, rtol=1.0e-4)
        torch.testing.assert_close(b, g)
        torch.testing.assert_close(c, h)
        changed = self.x.clone()
        changed[1] *= 10.0
        for x, y in zip((a, b, c), run(changed)):
            torch.testing.assert_close(x[0], y[0])

    def test_correlations_and_all_80_targets(self):
        m = self.model("time", spatial_decode=True)
        geo = m.initialize(self.x, self.pitch)[0].geometry
        y = self.x[:, -1:]
        c = correlations(y[:, 0], y, geo)
        self.assertEqual(c.shape, (2, 1, 3, 2, 10))
        torch.testing.assert_close(c[:, :, 0], torch.ones_like(c[:, :, 0]))
        x = torch.randn(1, 96, 125, 2, 44, requires_grad=True)
        stats = objective(m, x, self.pitch[:1], 16, correlation_weight=0.3)
        lag_grads = torch.autograd.grad(stats[METRICS.index("correlation")], x, retain_graph=True)[
            0
        ][0, 16:]
        self.assertEqual(
            (lag_grads.abs().flatten(1).sum(1) > 0).nonzero().flatten().tolist(), [0, 3, 15, 79]
        )
        stats[0].backward()
        self.assertTrue((x.grad[:, 16:].abs().flatten(2).sum(-1) > 0).all())
        self.assertTrue(
            all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        )
        self.assertGreater(float(m.operator.allocation.policy.weight.grad.abs().sum()), 0.0)

    def test_bad_config(self):
        for kwargs in (dict(bits=0), dict(thermal=1), dict(emphasis="fast")):
            with self.assertRaises(ValueError):
                self.model("time", **kwargs)
