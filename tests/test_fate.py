import unittest

import numpy as np
from tools.fate.lineage import analyze, center, disorientation, links, near, track_fate
from tools.fate.origins import choose
from tools.fate.stages import events, fate, first


class KineticsTests(unittest.TestCase):
    def test_onset(self):
        self.assertEqual(first([True] * 4 + [False] + [True] * 5), 5)
        self.assertEqual(first([True] * 4), -1)
        self.assertEqual(first([False, True], 1), 1)
        y = np.zeros((120, 4))
        y[:4, 1] = 0.1
        y[8:13, 1] = 0.05
        y[88:93, 1] = 0.10
        x = events(y)
        self.assertEqual((x["t5"], x["t10"], x["up"], x["hit8"]), (9, 89, 80, 1))
        self.assertEqual((x["first_exit"], x["drop8"], x["return8"]), ("drop", 1, 1))
        self.assertEqual(events(y[:92])["first_exit"], "partial")
        self.assertTrue(np.isnan(events(y[:92])["hit8"]))

    def test_window(self):
        y = np.full(100, 0.05)
        y[81:] = 0.1
        self.assertEqual(fate(y, 0)["hit8"], 0)
        self.assertEqual(fate(y, 0)["first_exit"], "between")
        y[10:14] = 0.0
        self.assertEqual(fate(y, 0)["stay16"], 1)
        y[14] = 0.0
        self.assertEqual(fate(y, 0)["stay16"], 0)
        y[5:10] = 0.1
        self.assertEqual(fate(y, 0)["first_exit"], "rise")
        self.assertEqual(fate(y, 0)["drop8"], 1)
        self.assertTrue(np.isnan(fate(y[:12], 0)["hit8"]))
        self.assertEqual(fate(y[:12], 0)["up"], 5)
        self.assertFalse(fate(y, -1)["complete"])

    def test_lineage(self):
        a, b = {0: [10, 11, 12, 13], 1: [0, 1, 2, 3]}, {2: [1, 2, 3, 10, 11]}
        self.assertEqual(list(links(a, b)), [(1, 2, True), (0, 2, False)])
        self.assertEqual(list(links(b, a)), [(2, 1, True), (2, 0, False)])
        self.assertEqual(list(links({0: [0, 2, 3, 5]}, {1: [0, 1, 4, 8]})), [])
        count = np.array([9] * 6 + [31] * 5)
        nxt = np.array([*range(1, 11), -1])
        inc = np.array([0] * 6 + [2] * 5)
        out = np.zeros(len(count), int)
        x = track_fate(0, count, nxt, inc, out, 85)
        self.assertEqual((x["alive4"], x["alive16"], x["hit30"], x["via_merge"]), (1, 0, 1, 1))
        self.assertEqual((x["hit20"], x["single30"], x["hit50"]), (1, 1, 0))
        self.assertTrue(np.isnan(track_fate(0, count, nxt, inc, out, 11)["hit30"]))
        out[-1] = 1
        self.assertEqual(track_fate(0, count, nxt, inc, out, 85)["stop"], "absorbed")

    def test_reappearance(self):
        times = np.zeros(110, int)
        times[17] = times[33] = 8
        data = dict(
            offsets=np.r_[0, np.cumsum(times > 0)],
            size=np.array([8, 8]),
            ids=np.tile(np.arange(8), 2),
            xyz=np.zeros((16, 3)),
            phase=np.ones(16, int),
            quat=np.tile([0.0, 0.0, 0.0, 1.0], (16, 1)),
            mass=np.tile(times[:, None], (1, 4)),
        )
        parent, trials = analyze(data)
        self.assertEqual((parent["birth4"], parent["entry8"]), (2, 2))
        r = trials[0]
        self.assertEqual(
            (r["alive16"], r["core_back"], r["site_back"], r["orient_type"]), (0, 1, 1, 1)
        )
        self.assertEqual((r["clear4"], r["after_clear"]), (1, 1))
        data["ids"][8:] += 8
        r = analyze(data)[1][0]
        self.assertEqual((r["site_back"], r["site_disjoint"], r["core_back"]), (1, 1, 0))

    def test_sites_and_symmetry(self):
        xyz = np.array([[0.99, 0, 0], [0.01, 0, 0]] * 3)
        self.assertTrue(near(xyz, center(xyz)))
        self.assertFalse(near(xyz, [0.5, 0.5, 0.5]))
        a = np.array([[0, 0, 0, 1]])
        for phase, angle, want in [(1, 90, 0), (2, 60, 0), (1, 15, 15), (3, 90, 0)]:
            k = np.radians(angle / 2)
            b = np.array([[0, 0, np.sin(k), np.cos(k)]])
            self.assertAlmostEqual(float(disorientation(a, b, phase)[0]), want, places=5)

    def test_restart_no_future(self):
        sizes = np.array([2] * 16 + [10, 31] + [103] * 5 + [0])
        times = np.arange(len(sizes) + 1)
        self.assertEqual(list(choose(sizes, times, sizes)), [("small", 16), ("five", 22)])
        sizes[16] = 31
        self.assertEqual(list(choose(sizes, times, sizes)), [("five", 22)])
