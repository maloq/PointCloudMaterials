"""Paired rollout, batch balance, physical objectives and separate dev-based selection."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch

from fibwm import timing
from fibwm.batches import MixedBatches, activity, epoch_windows, horizon_order, stratified
from fibwm.collective import Collective, restore_collective
from fibwm.data import FORMAT
from fibwm.geometry import geometry
from fibwm.joint import Coupling, forecast, response
from fibwm.model import Config, WorldModel
from fibwm.motion import shell_statistics, shell_score
from fibwm.train import Beta, METRICS, objective, restore, train
from tools.motion.selection import ranking
from tools.motion.validation import decode_series
from tools.motion.evaluate import rates


class MixedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_exact_budget_and_no_parent_repetition(self):
        groups = {8: [(torch.empty(1, n), 1.0) for n in [1000] * 9 + [2000] * 9]}
        layouts = {k: epoch_windows(groups, 16, k)[8] for k in (16, 80)}
        plan = [(16, 2204)] * 10 + [(80, 2108)] * 2
        order = horizon_order(plan, 0.05)
        whole = np.concatenate(order)
        self.assertEqual(len(whole), 26256)
        self.assertEqual((whole == 80).sum(), 4216)
        self.assertTrue(all(set(e) == {16, 80} for e in order))
        self.assertTrue((whole[:1102] == 16).all())
        labels = [str(i // 3) for i in range(18)]
        a = [np.arange(2000)[None] for _ in range(18)]
        for layout in layouts.values():
            starts, w, high = stratified(layout, labels, a, 12, np.random.default_rng(42))
            np.testing.assert_array_equal(np.sort(starts, axis=0), np.sort(layout, axis=0))
            self.assertEqual(set(map(tuple, starts)), set(map(tuple, layout)))
            n = len(starts) // 12 * 12
            self.assertTrue(
                (np.diff(np.sort(starts[:n, 0].reshape(-1, 12), axis=1), axis=1) > 0).all()
            )
            self.assertGreater((high[:n].reshape(-1, 12).sum(1) == 6).mean(), 0.95)
            np.testing.assert_allclose(np.bincount(starts[:, 0] // 3, weights=w), len(starts) / 6)

    def test_causal_activity_and_coverage(self):
        x = torch.randn(1, 31, 125, 2, 44)
        act = activity(x, 16)
        x[:, 16:] *= 10
        self.assertEqual(act[0, 0], activity(x, 16)[0, 0])
        groups = {5: [(x, 1.5)]}
        layouts = {k: epoch_windows(groups, 16, k) for k in [3, 4]}
        specs = [dict(source="Al-rho0.00-T360-p00", side=5)]
        for balanced in (True, False):
            mix = MixedBatches(
                [(3, 4), (3, 4), (4, 3)],
                layouts,
                groups,
                specs,
                16,
                4,
                np.random.default_rng(81),
                balanced,
            )
            self.assertEqual(sum(mix.samples), 38)
            parts = [p for block in mix.epochs for p in block]
            for k, passes in [(3, 2), (4, 1)]:
                t = np.concatenate([p[2] for p in parts if p[0] == k])
                np.testing.assert_array_equal(np.bincount(t[:, 2]), [passes] * (16 - k))

    def test_neighbor_increments(self):
        x = torch.randn(2, 17, 125, 2, 44, requires_grad=True)
        geo = geometry(5, torch.full((2,), 1.5), 3.6, 2.8, 0.75)
        z = shell_statistics(x, geo)
        self.assertEqual(z.shape, (2, 6, 20))
        shift = x.unflatten(2, (5, 5, 5)).roll((2, 3), (2, 4)).flatten(2, 4)
        torch.testing.assert_close(z, shell_statistics(shift, geo), atol=2e-6, rtol=2e-5)
        score = shell_score(x, torch.randn_like(x[:1]), geo)
        score.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((x.grad.abs().flatten(2).sum(-1) > 0).all())
        static = x.detach()[:, :1].expand_as(x)
        self.assertEqual(shell_statistics(static, geo).abs().max().item(), 0.0)

    def test_feedback_gradient_without_collective_loss(self):
        x = torch.randn(2, 22, 125, 2, 44)
        pitch = torch.tensor([1.51, 1.53])
        model = WorldModel(Config(width=16, bits=None))
        slow = Collective()
        slow.bind(response(model, {5: [(x, 1.5)]}, 16))
        history = x[:, :16]
        # Keep the synthetic slow predictions inside the regressor's support.
        slow.feedback["lo"].fill_(-1e3)
        slow.feedback["hi"].fill_(1e3)
        slow.feedback["linear"].normal_(0, 1e-3)
        torch.manual_seed(54)
        before = forecast(slow, history, 6)[0]
        x[:, 16:] *= 2
        torch.manual_seed(54)
        torch.testing.assert_close(before, forecast(slow, history, 6)[0])
        vals = objective(
            model, x, pitch, 16, Beta(0, 0, 0), shell_weight=0.15, slow=slow, slow_weight=0.0
        )
        vals[METRICS.index("energy")].backward()
        self.assertGreater(slow.axes.grad.abs().sum().item(), 0.0)
        self.assertTrue(torch.isfinite(slow.axes.grad).all())
        with self.assertRaises(ValueError):
            next(model.rollout(model.initialize(history, pitch)[0], 5, driving=before))

    def test_weights_and_stages(self):
        cfg = Config(width=12, bits=None, adaptive_memory=True, local_clock=True, motion="signed")
        model = WorldModel(cfg)
        x = torch.randn(2, 21, 125, 2, 44) * 0.3
        pitch = torch.tensor([1.48, 1.56])

        def result(w):
            torch.manual_seed(4)
            return objective(
                model,
                x,
                pitch,
                16,
                Beta(0, 0, 0),
                correlation_weight=0.3,
                change_weights=(0.15, 0.15, 0.1),
                shell_weight=0.15,
                sample_weight=w,
            )

        torch.testing.assert_close(
            result(None), (result(torch.tensor([2.0, 0.0])) + result(torch.tensor([0.0, 2.0]))) / 2
        )

        def loader(path, training):
            i = int(path.name)
            return (
                x[i : i + 1].numpy(),
                dict(
                    seed=i,
                    side=5,
                    source=f"Al-T{i + 1}-pp",
                    target_pitch=1.5,
                    pitch_r0=1.5,
                    **timing(16, 5),
                ),
                None,
            )

        with TemporaryDirectory() as temp:
            path = Path(temp)
            y = Collective()
            torch.save(
                dict(
                    format=FORMAT,
                    time_unit="ps",
                    config={},
                    beta=0.0,
                    seed=42,
                    **timing(16, 5),
                    model=y.state_dict(),
                ),
                path / "slow.pt",
            )
            coupling = Coupling(
                path / "slow.pt", "joint", unit="ps", device="cpu", start=2, unfreeze=3
            )
            train(
                ["0", "1"],
                path / "local",
                loader=loader,
                device="cpu",
                cfg=cfg,
                beta=Beta(0, 0, 0),
                epoch_steps=(3, 3, 4),
                batch=2,
                cosine_lr=True,
                mixed=True,
                balanced=True,
                coupling=coupling,
                shell_weight=0.15,
            )
            for i, phase in enumerate(["local", "frozen", "joint"], 1):
                loc = path / "local" / f"epoch-{i}.pt"
                _, ck = restore(loc)
                s, sc = restore_collective(path / "global" / f"epoch-{i}.pt", "cpu", loc)
                self.assertEqual(sc["phase"], phase)
                self.assertEqual(ck["step_ps"], 0.1)
                self.assertEqual(sc["local_epoch"], i)
                self.assertEqual(torch.equal(y.axes, s.axes), i < 3)
            self.assertEqual(ck["updates"], 8)
            self.assertEqual(sum(ck["samples_per_epoch"]), 16)
            with self.assertRaises(ValueError):
                restore_collective(path / "global/epoch-1.pt", "cpu", path / "local/epoch-3.pt")
            logs = [json.loads(s) for s in (path / "local/metrics.jsonl").read_text().splitlines()]
            self.assertTrue(
                all(r["slow_lr"] > 0 if r["phase"] == "joint" else r["slow_lr"] == 0 for r in logs)
            )

    def test_chunked_validation_and_large_diagnostics(self):
        model = WorldModel(Config(width=16, spatial_decode=True))
        x = torch.randn(2, 16, 125, 2, 44)
        state = model.initialize(x, torch.full((2,), 1.5))[0]
        series = state.z[:, None].expand(-1, 17, -1, -1)
        expected = model.decoder(series, state.geometry)
        torch.testing.assert_close(decode_series(model, series, state.geometry), expected)
        group = pd.DataFrame(dict(material=["LJ"], parent=[321], temperature=[0.1], blind=[1]))
        data = {"rates": np.ones((1, 9)), "view": np.array([[1.3e6]], dtype=np.float32)}
        audit = rates(group, data)
        self.assertTrue(audit.outside_fp16[0])
        self.assertTrue(np.isfinite(audit.peak_diagnostic[0]))

    def test_validation_only(self):
        d = pd.DataFrame(
            [
                dict(
                    parent=p,
                    material="Al",
                    split="dev",
                    epoch=i,
                    phase="local",
                    score16=i,
                    score80=i,
                    score320=i,
                    rmse80=i,
                    spread80=1.0,
                    space_high=i,
                    md_high=1.0,
                )
                for i in [1, 2]
                for p in [42, 43]
            ]
        )
        self.assertEqual(ranking(d)[0], 1)
        with self.assertRaises(ValueError):
            ranking(d.iloc[:-1])
        with self.assertRaises(ValueError):
            ranking(d.assign(split="blind"))
