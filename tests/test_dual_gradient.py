"""Synthetic CPU verification of the archived, model-independent collector."""
import unittest

import torch

from easynano_duo.dual_gradient import collect_serial_gradients


class SerialGradientTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)
        self.mask = torch.tensor([True, True, False])
        self.weights = {"first": 3.0, "second": 1.0}
        self.callbacks = {
            "first": lambda x: ((x ** 2).sum(), {}),
            "second": lambda x: ((x * x.new_tensor([-4, 1, 2])).sum(), {}),
        }

    def test_weighted_matches_direct_autograd(self):
        first, _ = self.callbacks["first"](self.x)
        second, _ = self.callbacks["second"](self.x)
        expected, = torch.autograd.grad((3 * first + second) / 4, self.x)
        got, _, diagnostic = collect_serial_gradients(
            self.x, self.callbacks, self.weights, self.mask
        )
        torch.testing.assert_close(got, expected.masked_fill(~self.mask, 0))
        self.assertTrue(diagnostic["conflicting"])
        self.assertIsNone(self.x.grad)
        torch.testing.assert_close(self.x, torch.tensor([1.0, -2.0, 3.0]))

    def test_normalized_and_order_independent(self):
        got, _, _ = collect_serial_gradients(
            self.x, self.callbacks, self.weights, self.mask, "unit_norm_mean"
        )
        components = [torch.tensor([2., -4., 0.]), torch.tensor([-4., 1., 0.])]
        expected = sum(w * g / g.norm() for w, g in zip((.75, .25), components))
        reversed_callbacks = dict(reversed(list(self.callbacks.items())))
        reversed_g, _, _ = collect_serial_gradients(
            self.x, reversed_callbacks, self.weights, self.mask, "unit_norm_mean"
        )
        torch.testing.assert_close(got, expected)
        torch.testing.assert_close(got, reversed_g)

    def test_nonfinite_is_rejected(self):
        self.callbacks["first"] = lambda x: (x.sum() * float("nan"), {})
        with self.assertRaises(FloatingPointError):
            collect_serial_gradients(self.x, self.callbacks, self.weights, self.mask)


if __name__ == "__main__":
    unittest.main()
