"""Event clocks, blind probes and the information cost of colored innovations."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
import pandas as pd
from fibwm import timing
from fibwm.model import Config, WorldModel
from fibwm.train import train, restore, Beta
from tools.information.predict import spatial_auc, forecasts, spatial_model, truth
from tools.information.simulate import summaries
from tools.information.noise import spectrum, residual, rollout
from tools.information.summary import residual_scores
from fibwm.collective import Collective, CHANNELS


class InformationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(876)
        self.x = torch.rand(2, 16, 125, 2, 44)
        self.pitch = torch.tensor([1.51, 1.52])

    def model(self, **kw):
        cfg = Config(
            width=12,
            reference="persistence",
            allocation="flat",
            adaptive_memory=True,
            local_clock=True,
            forcing_share=0.25,
            **kw,
        )
        return WorldModel(cfg)

    def test_driver_is_exogenous_and_paid(self):
        model = self.model(forcing_ps=0.4)
        torch.manual_seed(37)
        a = model.initialize(self.x, self.pitch)[0]
        torch.manual_seed(37)
        b = model.initialize(2 * self.x, self.pitch)[0]
        torch.testing.assert_close(a.driver, b.driver)
        self.assertFalse(torch.equal(a.z, b.z))
        x, r = model.step(a)
        c = torch.corrcoef(torch.stack([a.driver.flatten(), x.driver.flatten()]))
        self.assertLess(abs(float(c[0, 1]) - np.exp(-0.25)), 0.025)
        self.assertLessEqual(float(r.total.detach().max()), 16.001)
        s, rs = model.step(a._replace(driver=-a.driver), sample=False)
        t, rt = model.step(a, sample=False)
        self.assertFalse(torch.equal(s.z, t.z))
        self.assertLessEqual(float(rt.total.detach().max()), 16.001)
        self.assertLessEqual(float(rs.total.detach().max()), 16.001)
        plain = self.model()
        q = plain.operator.advance_driver(a.driver, True)
        self.assertLess(
            abs(torch.corrcoef(torch.stack([a.driver.flatten(), q.flatten()]))[0, 1]), 0.025
        )
        with self.assertRaises(ValueError):
            Config(forcing_ps=0.4)
        with self.assertRaises(ValueError):
            Config(forcing_share=1.0)

    def test_units_do_not_mix(self):
        def loader(path, training):
            self.assertTrue(training)
            return (
                self.x[:1].numpy(),
                dict(seed=7, side=5, target_pitch=1.52, pitch_r0=1.52, **timing(8, 8, unit="tau")),
                None,
            )

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "lj"
            train(
                ["source"],
                path,
                loader=loader,
                plan=((4, 1),),
                batch=1,
                device="cpu",
                beta=Beta(operator=0.0),
                cfg=self.model(forcing_ps=0.4).cfg,
            )
            with self.assertRaises(ValueError):
                restore(path / "weights.pt")
            m, ck = restore(path / "weights.pt", unit="tau")
            self.assertEqual(ck["trained_tau"], 0.4)
            self.assertNotIn("step_ps", ck)
            self.assertEqual(m.cfg.forcing_ps, 0.4)

    def test_event_requires_confirmation_and_has_no_survivor_leakage(self):
        mass = torch.zeros(1, 3, 12, 4)
        mass[0, 0, :4, 1] = 35.0
        mass[0, 1, 7:, 2] = 30.0
        mass[0, 2, :5, 3] = 34.0
        detail, site = summaries(mass)
        self.assertEqual(detail[0, :, 0].tolist(), [9.0, 8.0, 1.0])
        self.assertEqual(detail[0, :, 1].tolist(), [0.0, 1.0, 1.0])
        self.assertEqual(site[0, :, :, 0].argmax(1).tolist(), [1, 2, 3])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.npz"
            np.savez(p, site30=np.zeros(4))
            g = pd.DataFrame(dict(time30=[-1, 0, 16, 17, 24, 25], forecast_steps=12, path=[p] * 6))
            risk, hits, t, _ = truth(g)
            self.assertEqual(risk.tolist(), [True, False, False, True, True, True])
            self.assertEqual(hits.tolist(), [False, False, False, True, True, False])
            self.assertEqual(t.tolist(), [8, 8, 8, 1, 8, 8])

    def test_frozen_fit_does_not_read_test_answers(self):
        rng = np.random.default_rng(44)
        x = rng.normal(size=(8, 512, 3))
        y = rng.normal(size=(8, 3))
        targets = rng.normal(size=(8, 512))
        keep = np.arange(8) < 5
        a = forecasts([x.mean(1)], keep, y)
        b = spatial_model(x, targets, keep)
        y[~keep] *= 1.0e7
        targets[~keep] = 0
        np.testing.assert_array_equal(a, forecasts([x.mean(1)], keep, y))
        np.testing.assert_array_equal(b, spatial_model(x, targets, keep))
        freq = np.ones((1, 512)) / 512
        self.assertEqual(spatial_auc(np.zeros_like(freq), freq).item(), 0.5)
        self.assertEqual(spatial_auc(np.arange(512)[None], freq).item(), 0.5)

    def test_memory_features_and_conditioned_paths(self):
        m = self.model(forcing_ps=0.4)
        c = Collective()
        c.bind(
            dict(
                center=torch.zeros(2 * CHANNELS),
                scale=torch.ones(2 * CHANNELS),
                linear=torch.zeros(2 * CHANNELS, 14),
                offset=torch.zeros(14),
                lo=-torch.ones(14),
                hi=torch.ones(14),
            )
        )
        x = torch.rand(1, 96, 512, 2, 44)
        with torch.no_grad():
            gram, ns = residual(m, c, x, self.pitch[:1], 137)
            y = x.clone()
            y[:, 89:] = 777.0
            other, _ = residual(m, c, y, self.pitch[:1], 137)
            torch.testing.assert_close(gram, other)
            self.assertEqual(gram.shape[-1], sum(ns) + 6)
            a, r, t = rollout(m, c, x, self.pitch[:1], torch.ones(1, 512, 3), 137)
            self.assertTrue((a["spread16"] > 0).all())
            self.assertTrue((t[0] > 0).all())
            self.assertTrue(torch.isfinite(r["time_high"]).all())

    def test_temporal_spectrum_and_residual(self):
        x = torch.arange(80.0)[None, None, :, None, None]
        y = torch.randn(1, 1, 1, 512, 1)
        high = spectrum(torch.cos(x * torch.pi) * y)
        low = spectrum(torch.cos(x * 0.1) * y)
        self.assertGreater(high["time_high"], low["time_high"])
        rng = np.random.default_rng(214)
        x = rng.normal(size=(6, 200, 9))
        x[:, :, 3] = x[:, :, 1] + 0.01 * rng.normal(size=(6, 200))
        a = np.einsum("bni,bnj->bij", x, x) / 200
        vals = residual_scores(a, np.arange(6) < 4, [1, 1, 1])
        self.assertLess(vals["q6", "recent"].mean(), vals["q6", "current"].mean() * 0.005)
