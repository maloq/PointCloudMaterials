import unittest

import torch
import pandas as pd

from fibwm.codes import DIMS, gaussian
from fibwm.model import Config, WorldModel
from fibwm.train import objective
from tools.field.fit import configuration, jobs
from tools.field.probes import interventions, local_spectrum
from tools.field.report import summary
from tools.information.simulate import roll


class RecurrentField(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2732)
        torch.set_num_threads(1)
        self.x = torch.randn(1, 32, 125, 2, 44)
        self.pitch = torch.tensor([1.51])

    def model(self, arm="unified"):
        return WorldModel(configuration(arm)[0])

    def test_equivariance(self):
        # The two vector blocks use the same basis for l=1.
        qs = [torch.linalg.qr(torch.randn(n, n))[0] for n in DIMS[:-1]]
        rotation = torch.block_diag(torch.eye(4), *qs, qs[0])
        for arm in ("unified", "ib16"):
            model = self.model(arm)

            def apply(x):
                s, initial, env = model.initialize(x, self.pitch, sample=False)
                s, op = model.step(s, sample=False)
                return model.decode(s), torch.stack([initial.total, op.total]), env

            a, r, e = apply(self.x[:, :16])
            b, t, f = apply(self.x[:, :16] @ rotation)
            torch.testing.assert_close(a @ rotation, b, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(r, t, atol=3e-4, rtol=1e-5)
            torch.testing.assert_close(e, f)

    def test_rate_and_no_side_input(self):
        for arm in ("unified", "ib16", "ib64"):
            m = self.model(arm)
            s, start, env = m.initialize(self.x[:, :16], self.pitch)
            self.assertEqual(s._fields, ("z", "env", "geometry"))
            self.assertEqual(s.z.shape[-1], 88)
            self.assertEqual(s.env.shape[-1], 8)
            self.assertTrue((env > 0).all() and (start.angular > 0).all())
            after, rate = m.step(s)
            self.assertIs(after.env, s.env)
            self.assertTrue((rate.memory == 0).all())
            if arm == "unified":
                op = m.operator
                mu, ls, _ = op.parameters_at(*s)
                _, full = gaussian(
                    mu, ls, False, color=s.geometry, prior=(s.z * op.keep, op.log_reference_std)
                )
                torch.testing.assert_close(rate.total, full)
            else:
                self.assertLessEqual(float(rate.total.detach().max()), m.cfg.bits + 0.001)
                self.assertGreater(float(rate.total.detach().mean()), m.cfg.bits * 0.99)
            with self.assertRaises(ValueError):
                m.step(s, driving=s.env)
        for kw in [
            dict(memory=True),
            dict(memory=False, motion="signed"),
            dict(memory=False, local_clock=True),
            dict(memory=False, forcing_share=0.1),
        ]:
            with self.assertRaises(ValueError):
                Config(unified=True, **kw)

    def test_gradients_and_coverage(self):
        for arm in ("unified", "ib16"):
            m = self.model(arm)
            x = self.x.clone().requires_grad_()
            loss = objective(
                m, x, self.pitch, 16, beta=configuration(arm)[1], correlation_weight=0.3
            )
            loss[0].backward()
            self.assertTrue(
                all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            )
            self.assertTrue((x.grad.abs().flatten(2).sum(2) > 0).all())

    @torch.no_grad()
    def test_free_ensemble(self):
        def meter(y, n, geo):
            return torch.sigmoid(y[..., 0, :3])

        for arm in ("unified", "trace"):
            result = roll(
                self.model(arm),
                None,
                [meter, meter],
                self.x[:, :16],
                self.pitch,
                932,
                steps=16,
                growth=True,
            )
            self.assertEqual(result["growth"].shape, (1, 4, 16, 2))
            self.assertEqual(result["context"].shape[-1], 8)
            self.assertTrue((result["rates"][:, -2:] == 0).all())
            self.assertTrue(all(torch.isfinite(y).all() for y in result.values()))

    def test_diagnostics(self):
        model = self.model().requires_grad_(False)
        scores = interventions(model, self.x.repeat(1, 3, 1, 1, 1), self.pitch, 191)
        self.assertEqual(len(scores), 18)
        self.assertTrue(
            all(
                (s["displacement"] == 0) == (s["intervention"] == "intact")
                for s in scores
                if s["steps"] == 1
            )
        )
        spec = local_spectrum(model, self.x, self.pitch, 9)
        self.assertEqual(len(spec), 88)
        self.assertTrue(spec.modulus.between(0, float("inf"), inclusive="left").all())

    def test_paired_jobs(self):
        for schedule, n in [("full", 8), ("short", 40)]:
            runs = jobs(schedule)
            self.assertEqual(len(set(runs)), n)
        runs = jobs("short")
        for (src, a, seed), (other, b, k) in zip(runs[::2], runs[1::2]):
            self.assertEqual((src, seed, a, b), (other, k, "unified", "trace"))

    def test_paired_summary(self):
        x = pd.DataFrame(
            dict(
                seed=list(range(10)),
                improvement=range(1, 11),
                source="lj",
                target="lj",
                material="LJ",
                reader="lj",
                cut=0.1,
                metric="centered_rmse",
            )
        )
        row = summary(x).iloc[0]
        self.assertEqual(row.wins, 10)
        self.assertLess(row.lo, row.improvement)
        self.assertLess(row.p, 0.01)
        self.assertTrue(pd.isna(summary(x.iloc[:9]).iloc[0].p))
