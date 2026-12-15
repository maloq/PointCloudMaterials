import unittest

import torch

from fibwm.codes import DIMS, gaussian
from fibwm.model import WorldModel
from fibwm.train import objective
from tools.liquid.local_70_30 import ARMS, config


class RecurrentField(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2732)
        torch.set_num_threads(1)
        self.x = torch.randn(1, 32, 125, 2, 44)
        self.pitch = torch.tensor([1.51])

    def model(self, arm):
        return WorldModel(config(**ARMS[arm]))

    def test_equivariance(self):
        # The two vector blocks use the same basis for l=1.
        qs = [torch.linalg.qr(torch.randn(n, n))[0] for n in DIMS[:-1]]
        rotation = torch.block_diag(torch.eye(4), *qs, qs[0])
        for arm in ("base96", "v4_full96"):
            model = self.model(arm)

            def apply(x):
                s, initial, env = model.initialize(x, self.pitch, sample=False)
                s, op = model.step(s, sample=False)
                return model.decode_latent(s.z, s.geometry, noise=False), torch.stack([initial.total, op.total]), env

            a, r, e = apply(self.x[:, :16])
            b, t, f = apply(self.x[:, :16] @ rotation)
            torch.testing.assert_close(a @ rotation, b, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(r, t, atol=3e-4, rtol=1e-5)
            torch.testing.assert_close(e, f)

    def test_rate_and_no_side_input(self):
        for arm in ("base96", "v4_full96", "v4_nocap96"):
            m = self.model(arm)
            s, start, env = m.initialize(self.x[:, :16], self.pitch)
            self.assertEqual(s._fields, ("z", "env", "geometry"))
            self.assertEqual(s.z.shape[-1], 88)
            self.assertEqual(s.env.shape[-1], 8)
            self.assertTrue((env > 0).all() and (start.angular > 0).all())
            after, rate = m.step(s)
            self.assertIs(after.env, s.env)
            torch.testing.assert_close(rate.total, rate.scalar + rate.angular)
            op = m.operator
            mu, ls, _ = op.parameters_at(*s)
            _, full = gaussian(mu, ls, False, color=s.geometry, prior=op.reference(*s))
            torch.testing.assert_close(rate.total, full)
            with self.assertRaises(TypeError):
                m.step(s, driving=s.env)

    def test_gradients_and_coverage(self):
        for arm in ("base96", "v4_full96"):
            m = self.model(arm)
            x = self.x.clone().requires_grad_()
            loss = objective(
                m, x, self.pitch, 16, correlation_weight=0.3
            )
            loss[0].backward()
            self.assertTrue(
                all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            )
            self.assertTrue((x.grad.abs().flatten(2).sum(2) > 0).all())

    @torch.no_grad()
    def test_free_ensemble(self):
        for arm in ("base96", "v4_full96"):
            model = self.model(arm)
            state, _, _ = model.initialize(self.x[:, :16].expand(4, -1, -1, -1, -1),
                                           self.pitch.expand(4))
            seq, costs = zip(*model.rollout(state, 16))
            obs = model.decode(seq[-1]._replace(z=torch.stack([s.z for s in seq], 1)))
            self.assertEqual(obs.shape, (4, 16, 125, 2, 44))
            self.assertTrue(obs.isfinite().all() and torch.stack([c.total for c in costs]).isfinite().all())
            self.assertFalse(torch.equal(obs[0], obs[1]))
