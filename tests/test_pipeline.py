from pathlib import Path
import tempfile
import unittest
import os
from unittest.mock import patch
import numpy as np
import torch

from fibwm.data import prepare, load
from fibwm.simulate import predict, simulate
from fibwm.train import train, restore
from fibwm.model import Config, WorldModel
from ttt.evaluate import crossings, evaluate
from ttt.meter import fit, Meter
from ttt.observations import CATEGORIES
from test_spheres import trajectory


class Pipeline(unittest.TestCase):
    def make(self, root, split, seed):
        data = trajectory()
        data.update(split=split, seed=seed, source="fixture" + str(seed))
        path = Path(root) / split / "fields.npz"
        prepare(data, path)
        x, m, t = load(path)
        # Synthetic labels are only used by the independent readout.
        np.savez(
            path.with_name("labels.npz"),
            mass=np.zeros((1, 32, 125, 4)),
            support=1.0,
            categories=CATEGORIES,
            material="fixture",
            md_steps=t,
            **m,
        )
        return path

    def test_isolation_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = self.make(d, "train", 123)
            test = self.make(d, "test", 456)
            out = root / "model"
            with self.assertRaises(ValueError):
                train([source, test], out, plan=((16, 1),), device="cpu")
            with self.assertRaises(ValueError):
                train([source, source], out, plan=((16, 1),), device="cpu")
            model = train(
                [source], out, plan=((16, 1),), cfg=Config(width=12), batch=1, device="cpu"
            )
            w = out / "weights.pt"
            loaded, ck = restore(w)
            self.assertEqual(ck["step_ps"], 0.1)
            self.assertEqual(ck["forecast_ps"], 1.6)
            self.assertEqual(ck["history_raw_frames"], 17)
            for x, y in zip(model.parameters(), loaded.parameters(), strict=True):
                torch.testing.assert_close(x, y)
            with self.assertRaises(ValueError):
                predict(w, source, root / "bad.npz", steps=1)
            predict(w, test, root / "prediction.npz", steps=17, draws=2)
            with np.load(root / "prediction.npz") as a:
                self.assertEqual(a["fields"].shape, (2, 17, 125, 2, 44))
                self.assertEqual(a["op_bpc_step"].shape, (2, 17, 3))
                np.testing.assert_allclose(np.diff(a["time_ps"]), 0.1)
            fit([source], root / "meter.pt", device="cpu", iterations=2)
            evaluate(w, root / "meter.pt", [test], root / "report", device="cpu", draws=2)
            self.assertTrue((root / "report" / "metrics.csv").exists())
            with np.load(root / "report" / "456.npz") as a:
                self.assertEqual(a["generated"].shape, (2, 16, 4))
                self.assertTrue(np.isfinite(a["scores"]).all())

    def test_chunking_is_not_a_state_reset(self):
        model = WorldModel(Config(width=16))
        x = torch.randn(1, 3, 125, 2, 44)

        def run(k):
            torch.manual_seed(19)
            rows = list(simulate(model, x, torch.tensor([1.52]), 9, draws=2, chunk=k))
            return torch.cat([y[0] for y in rows], 2), torch.cat([y[3] for y in rows], 2)

        a, b = run(4)
        c, d = run(9)
        torch.testing.assert_close(a, c)
        torch.testing.assert_close(b, d)

    def test_sustained_crossings_and_censoring(self):
        curves = np.array([[0.2] * 4 + [0] * 3, [0, 0] + [0.1] * 5, [0.8] * 7])
        np.testing.assert_allclose(crossings(curves, 0.1), [np.nan, 0.3, 0.1], equal_nan=True)
        self.assertTrue(np.isnan(crossings(curves[:, :4], 0.1)).all())
        with self.assertRaises(ValueError):
            crossings(np.array([1.0, np.nan]), 0.1)
        m = Meter()
        x = torch.randn(1, 125, 2, 44)
        y = m(x, 500)
        self.assertTrue((y[..., :2].sum() <= 500.001).item())
        self.assertTrue((y[..., 2:] <= y[..., 1:2]).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA only")
    def test_cuda_graph(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, FIBWM_CUDA_GRAPHS="on"):
            root = Path(d)
            source = self.make(d, "train", 123)
            train([source], root / "out", plan=((16, 4),), batch=1, device="cuda")
            _, ck = restore(root / "out/weights.pt")
            self.assertEqual(ck["graph_steps"], [16])
