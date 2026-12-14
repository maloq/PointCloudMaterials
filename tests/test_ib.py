import unittest
from unittest.mock import patch
import torch
from fibwm.codes import gaussian, DIMS
from fibwm.model import Config, WorldModel
from fibwm.geometry import geometry
from fibwm.train import Beta, objective

torch.set_num_threads(1)


class CodeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(164)
        self.model = WorldModel(Config(width=20))
        self.p = torch.tensor([1.51, 1.56])
        self.x = torch.randn(2, 4, 125, 2, 44) * 0.3

    def test_colored_joint_kl_vs_dense(self):
        n = 125
        geo = geometry(5, self.p[:1], 3.6, 2.8, 0.75)
        transform = geo.color_noise(torch.eye(n)[None])[0].double()
        torch.testing.assert_close(transform, transform.T, atol=1.0e-6, rtol=0.0)
        torch.testing.assert_close(
            transform.square().sum(1), torch.ones(n, dtype=torch.double), atol=1.0e-6, rtol=0.0
        )
        mu, log = torch.randn(1, n, 1), torch.randn(1, n, 1) * 0.15
        _, bits = gaussian(mu, log, False, color=geo)
        prior = transform @ transform.T
        factor = transform * log.double().exp().flatten()
        posterior = factor @ factor.T
        a = torch.distributions.MultivariateNormal(mu.double().flatten(), posterior)
        b = torch.distributions.MultivariateNormal(torch.zeros(n, dtype=torch.double), prior)
        reference = torch.distributions.kl_divergence(a, b) / torch.log(torch.tensor(2.0)).double()
        torch.testing.assert_close(bits.double().sum(), reference, rtol=2.0e-6, atol=1.0e-5)
        torch.testing.assert_close(mu, geo.whiten(geo.color_noise(mu)), rtol=2.0e-5, atol=2.0e-6)
        unit = torch.zeros_like(mu)
        _, kl = gaussian(unit, unit, True, color=geo)
        self.assertEqual(kl.sum().item(), 0.0)

    def test_physical_shell_and_noise(self):
        geo = geometry(5, self.p, 2.5, 2.5, 0.7)
        impulse = torch.zeros(2, 125, 1)
        impulse[:, 0] = 1
        response = geo.neighbors(impulse).reshape(2, 5, 5, 5)
        torch.testing.assert_close(response[:, 1, 0, 0], response[:, 0, -1, 0])
        torch.testing.assert_close(response.sum((1, 2, 3)), torch.ones(2))
        self.assertTrue((response[:, 1, 1, 1].abs() < 1e-6).all())
        self.assertFalse(torch.allclose(response[0], response[1]))
        axis = torch.arange(5.0)
        d = torch.minimum(axis, 5 - axis)
        dist = sum(a * a for a in torch.meshgrid(d, d, d, indexing="ij"))
        for k, r in enumerate(self.p):
            ref = (1 - dist * (r / 2.5) ** 2).clamp_min(0).square()
            ref[0, 0, 0] = 0
            torch.testing.assert_close(response[k], ref / ref.sum())
        white = geometry(5, self.p, 2.5, 2.5, 0.0)
        torch.testing.assert_close(white.color_noise(impulse), impulse)

    def test_reference_only_changes_price(self):
        alt = WorldModel(Config(width=20, reference="persistence"))
        alt.load_state_dict(self.model.state_dict())
        state = self.model.initialize(self.x, self.p)[0]
        rng = torch.get_rng_state()
        a, ka = self.model.step(state)
        torch.set_rng_state(rng)
        b, kb = alt.step(state)
        torch.testing.assert_close(a.z, b.z, atol=0, rtol=0)
        self.assertFalse(torch.allclose(ka.total, kb.total))
        mu = state.z * alt.operator.keep
        ls = alt.operator.log_reference_std.expand_as(mu)
        _, bits = gaussian(mu, ls, False, color=state.geometry, prior=(mu, ls))
        self.assertEqual(float(bits.detach().abs().max()), 0.0)
        self.assertTrue((kb.memory > 0).all())

    def test_no_hidden_bypass(self):
        init = self.model.initialize

        def zero(*args, **kw):
            code, rate = gaussian(*args, **kw)
            return code * 0, rate

        with patch("fibwm.encoders.gaussian", side_effect=zero):
            a = init(self.x, self.p)[0]
            b = init(-self.x, self.p)[0]
        self.assertEqual(a._fields, ("z", "env", "geometry"))
        torch.testing.assert_close(a.z, b.z)
        torch.testing.assert_close(a.env, b.env)
        torch.testing.assert_close(
            self.model.step(a, sample=False)[0].z, self.model.step(b, sample=False)[0].z
        )
        with patch("fibwm.operator.gaussian", side_effect=zero):
            start = init(self.x, self.p)[0]
            full, r = self.model.step(start)
            self.assertTrue((r.memory > 0).all())
            self.assertEqual(full.z.count_nonzero(), 0)

    def test_all_steps_and_kl_price(self):
        x = torch.randn(1, 32, 125, 2, 44, requires_grad=True)
        rng = torch.get_rng_state()
        f = objective(self.model, x, self.p[:1], 16, Beta(0, 0, 0))
        f[0].backward()
        self.assertTrue((x.grad[:, 16:].abs().flatten(2).sum(-1) > 0).all())
        for param in self.model.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
        torch.set_rng_state(rng)
        g = objective(self.model, x, self.p[:1], 16, Beta(1.0, 2.0, 3.0))
        torch.testing.assert_close(f[1:], g[1:])
        torch.testing.assert_close(g[0] - f[0], f[3] + 2 * f[4] + 3 * f[5])

    def test_independent_rotation_and_periodic_roll(self):
        # Orthogonal change of basis within each irrep includes the physical rotation.
        rot = torch.block_diag(*(torch.linalg.qr(torch.randn(d, d)).Q for d in DIMS))

        def transform(x):
            y = torch.cat((x[..., :4], x[..., 4:] @ rot), -1)
            return y.unflatten(-3, (5, 5, 5)).roll((1, 2), (-5, -4)).flatten(-5, -3)

        def run(x):
            state, r, env = self.model.initialize(x, self.p, sample=False)
            last, k = self.model.step(state, sample=False)
            return self.model.decode(last), r.total.mean(), k.total.mean(), env

        a = run(self.x)
        b = run(transform(self.x))
        torch.testing.assert_close(transform(a[0]), b[0], rtol=1.0e-4, atol=1.0e-5)
        for u, v in zip(a[1:], b[1:]):
            torch.testing.assert_close(u, v)

    def test_resolution_and_memory_controls(self):
        for mem in (True, False):
            model = WorldModel(Config(memory=mem, width=16))
            for g in (8, 12, 16, 8):
                x = torch.randn(1, 2, g**3, 2, 44)
                state, rate, _ = model.initialize(x, self.p[:1])
                y, r = model.step(state)
                self.assertEqual(y.z.shape[-1], 88 if mem else 48)
                self.assertEqual(model.decode(y).shape, x[:, 0].shape)
                self.assertEqual(bool(rate.memory.any()), mem)
                self.assertEqual(bool(r.memory.any()), mem)
