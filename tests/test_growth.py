from collections import deque
from unittest import TestCase

import numpy as np
import torch

from fibwm.geometry import geometry
from tools.growth.readout import descriptors, GrowthMeter
from tools.growth.reference import groups, COLUMNS, N
from tools.growth.repeat import JOBS, SEEDS, ARMS
from tools.growth.report import endpoints
from tools.field.fit import folder
from tools.motion.evaluate import first_steps


class TestGrowth(TestCase):
    def test_protocol(self):
        self.assertEqual(len(JOBS), 12)
        self.assertEqual(set(JOBS), {(k,a) for k in SEEDS for a in ARMS})
        for k, arm in JOBS:
            if arm.startswith("ib"):
                self.assertEqual(folder("full", "metals", arm, k).name, f"metals-{arm}-{k}")

    def test_identity_and_disconnected_groups(self):
        recent = deque(maxlen=5)
        for t in range(5):
            # Two groups of 30 merge at t=4. Four more atoms join only at t=4.
            active = ([np.arange(30), np.arange(30,60)] if t < 4 else [np.arange(64)])
            row = groups(active + [np.arange(100,103), np.arange(120,126)], recent)
            if t < 4:
                self.assertEqual(row, (66,3,6,60,30,0,0))
        self.assertEqual(row, (70,3,6,64,64,66,30))
        self.assertEqual(groups([], recent), (0,)*len(COLUMNS))

    def test_descriptor_windows(self):
        g = geometry(5,torch.tensor([1.52]),3.6,2.8,0.75)
        x = torch.randn(1,13,125,2,44)
        z = descriptors(x,g)
        self.assertEqual(z.shape,(1,9,125,22))
        by_chunk = torch.cat([descriptors(x[:,:9],g),descriptors(x[:,5:],g)],1)
        torch.testing.assert_close(z,by_chunk)
        control = x.clone()
        control[...,:19] = 100
        control[...,41:] = -100
        control[:,9:] *= 10
        torch.testing.assert_close(z[:,:5],descriptors(control,g)[:,:5])
        pred = GrowthMeter()(z)
        total,tiny,small,large,largest,persistent,core = pred.unbind(-1)
        torch.testing.assert_close(total,small+large)
        self.assertTrue(((tiny+total <= N+0.001) & (total >= largest)
                         & (total>=persistent) & (core<=largest) & (core<=persistent)).all())

    def test_no_off_by_one(self):
        samples = np.zeros((3,960))
        samples[0,:5] = .05
        samples[1,-5:] = .05
        samples[2,-4:] = .05
        np.testing.assert_array_equal(first_steps(samples)[:,1],[1,956,-1])

    def test_component_survival_is_separate_from_size(self):
        y = np.zeros((2, 960, len(COLUMNS)), dtype=np.float32)
        y[:, -5:, COLUMNS.index("largest")] = 35
        y[:, -5:, COLUMNS.index("total")] = 80
        y[0, -1, COLUMNS.index("core5")] = 30
        y[1, :4, COLUMNS.index("core5")] = 30
        steps = endpoints(y, COLUMNS)
        np.testing.assert_array_equal(steps["structural", "largest30"], [956, 956])
        np.testing.assert_array_equal(steps["structural", "core30"], [956, -1])
        np.testing.assert_array_equal(steps["structural", "5%"], [-1, -1])
