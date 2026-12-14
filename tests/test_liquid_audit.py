import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np
import torch

from fibwm.model import WorldModel
from tools.audit.branches import evaluate
from tools.audit.events import (
    D,
    committor,
    distribution,
    group_skill,
    passage,
    spatial,
    survival,
    times,
    transitions,
)
from tools.audit.fieldscore import correlation, cubic, morphology
from tools.audit.intervene import rotate
from tools.audit.roll import prices
from tools.audit.split import split
from tools.audit.tracks import follow, summarize
from tools.liquid.pilot import config
from tools.liquid.v3_suite import FULL


class CheckAudit(TestCase):
    def test_partition(self):
        rows = [
            {
                "parent": i + 1,
                "initial": str(i),
                "material": "Ni" if i % 2 else "Al",
                "split": "train" if i < 9 else "test",
                "T": i % 3,
            }
            for i in range(20)
        ]
        a = split(rows)
        self.assertEqual(sum(r["split"] == "train" for r in a), 14)
        self.assertTrue(all(r["split"] == "train" for r in a[:9]))
        self.assertEqual(a, split(rows[::-1])[::-1])
        with self.assertRaises(ValueError):
            split(rows + [rows[0]])

    def test_confirm(self):
        v = np.zeros((3, 960, 7))
        v[0, -5:, 0] = 103
        v[1, -4:, 0] = 103
        v[2, :5, 6] = 30
        np.testing.assert_array_equal(times(v)["p5"], [960, 0, 0])
        np.testing.assert_array_equal(times(v)["core30"], [0, 0, 5])
        s, h = survival(np.array([5, 0, 960]))
        self.assertAlmostEqual(s[-1], 1 / 3)
        self.assertEqual(h[-1], 0.5)
        self.assertEqual(distribution([5, 0], [0, 5])[0]["w1_ps"], 0.0)
        x = np.zeros((1, 85))
        x[:, :5] = 8
        x[:, -5:] = 30
        self.assertEqual(passage(x, 8, 30)["grow"], 1)
        self.assertEqual(passage(x[:, :-1], 8, 30)["at_risk"], 0)
        self.assertEqual(transitions(x, 16).sum(), 69)

    def test_probability(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(group_skill(y, y, 16)["gain"].mean(), 0.5)
        self.assertAlmostEqual(group_skill(y, np.full(4, 0.25), 16)["gain"].mean(), 0.0)
        t = np.array([[[0] * 5, [5] * 5, [10] * 5]])
        r = committor(t, t, 1, 8)
        self.assertTrue(np.isnan(r["md_q"][0]))
        self.assertAlmostEqual(r["md_upper"][0], 2 / 3)
        with self.assertRaises(ValueError):
            committor(t[:, :1], t, 1, 8)
        with tempfile.TemporaryDirectory() as root:
            a = Path(root) / "branches.npz"
            with a.open("wb") as stream:
                np.savez(
                    stream,
                    md=t,
                    sim=t,
                    condition="matched_history",
                    md_dt_ps=0.1,
                    sim_dt_ps=0.1,
                    md_ticks=np.broadcast_to(np.arange(5), t.shape),
                    sim_ticks=np.broadcast_to(np.arange(5), t.shape),
                    md_branch=[[1, 2, 3]],
                    sim_branch=[[4, 5, 6]],
                    md_start=[1],
                    sim_start=[1],
                )
            self.assertAlmostEqual(evaluate(a, 1, 8, 5).sim_lower.iloc[0], 1 / 3)

    def test_localization(self):
        graph = np.zeros((3, 16, 5))
        graph[0, 4, 2] = 30
        graph[0, 4, 4] = 7
        out = spatial(graph, 0, 5, np.ones((512, 13)), np.zeros(512))
        self.assertEqual(out["pred_dist"], 1)
        self.assertAlmostEqual(out["near_all"], 1 / 3)
        self.assertAlmostEqual(out["q610"], 51 / 512)
        self.assertEqual(D[0, 511], np.sqrt(3))
        occ = np.zeros(512, bool)
        occ[[0, 7]] = True
        self.assertEqual(morphology(occ)["n_components"], 1)
        self.assertEqual(morphology(occ)["surface"], 10)
        values = np.random.default_rng(42).normal(size=(3, 512, 3))
        self.assertAlmostEqual(correlation(values, values)[0], 1)

    def test_censor(self):
        frames = [[], [([1, 2], 2)], [([1, 2, 3, 4], 4)], [], [([1, 2, 3, 4], 4)]]
        a = follow(frames, overlap=2)
        r = list(summarize(a, steps=len(frames)))
        self.assertEqual(len(a), 2)
        self.assertEqual([x["censored"] for x in r], [0, 0, 1])
        self.assertEqual(r[0]["increase1"], 1)

    def test_pricing(self):
        torch.set_num_threads(1)
        m = WorldModel(config(**FULL))
        with torch.no_grad():
            s, _, _ = m.initialize(torch.randn(1, 16, 512, 2, 44) * 0.1, torch.tensor([1.62]))
            _, cost = m.step(s)
            parts = prices(m.operator, *s)
            torch.testing.assert_close(parts[..., :5].sum(-1), cost.total, atol=0.001, rtol=0.0002)
            torch.testing.assert_close(
                parts[..., 5:].sum(-1), m.operator.fixed_price(*s), atol=0.001, rtol=0.0002
            )
            a = rotate(s.z, torch.rand_like(s.z[..., 0]))
            for i, j in [(23, 32), (32, 45), (63, 72), (72, 85)]:
                torch.testing.assert_close(a[..., i:j].norm(dim=-1), s.z[..., i:j].norm(dim=-1))
            for i, j, l in [(23, 32, 4), (32, 45, 6)]:
                np.testing.assert_allclose(
                    cubic(a[..., i:j].numpy(), l), cubic(s.z[..., i:j].numpy(), l), atol=2e-6
                )
