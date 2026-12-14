import unittest

import torch

from fibwm.train import clip_gradients


class GradientTests(unittest.TestCase):
    def test_large_finite_gradient(self):
        p = torch.nn.Parameter(torch.zeros(2))
        p.grad = torch.tensor([3e24, 4e24])
        norm = clip_gradients([p])
        self.assertTrue(torch.isfinite(norm))
        torch.testing.assert_close(p.grad, torch.tensor([1.5, 2.0]))

    def test_reject_invalid_gradients(self):
        for value in (float("nan"), float("inf")):
            p = torch.nn.Parameter(torch.zeros(1))
            p.grad = torch.tensor([value])
            with self.assertRaises(FloatingPointError):
                clip_gradients([p])
