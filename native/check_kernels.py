"""The compiled kernels against the plain functions: python -m unittest native.check_kernels"""
import copy
import random
import unittest

from native import patch
from plaingrad.autograd import ops
from plaingrad.autograd.tensor import Param, Tensor
from plaingrad.training.optim import Adam


def table(rng, rows, cols):
    return [[rng.choice([0.0, rng.gauss(0, 1)]) for _ in range(cols)] for _ in range(rows)]


class NativeTest(unittest.TestCase):
    def assertClose(self, a, b):
        for row_a, row_b in zip(a, b, strict=True):
            for x, y in zip(row_a, row_b, strict=True):
                self.assertAlmostEqual(x, y, places=12)

    def test_linear_matches_plain(self):
        rng = random.Random(0)
        for n_out in (1, 9):
            data = table(rng, 7, 5), table(rng, 5, n_out), table(rng, 1, n_out)
            upstream = table(rng, 7, n_out)
            plain, fast = (f(*map(Tensor, data)) for f in (patch._plain_linear, ops.linear))
            self.assertIs(ops.linear, patch.linear)
            self.assertClose(plain.data, fast.data)
            for plain_grad, fast_grad in zip(plain._grad_fns, fast._grad_fns, strict=True):
                self.assertClose(plain_grad(upstream), fast_grad(upstream))

    def test_adam_matches_plain_and_keeps_snapshots(self):
        rng = random.Random(1)
        for decoupled in (True, False):
            tensor = Tensor(table(rng, 6, 4))
            tensor.grad = table(rng, 6, 4)
            adam = Adam([Param("w", "weight", tensor)], 0.1, decoupled)
            for _ in range(3):
                before = adam.snapshot()
                kept = copy.deepcopy(before)
                adam.step(0.01, 0.5)
                self.assertEqual(before, kept)
                rows = [adam._update_row(*values, 0.01, 0.5, 0.1) for values
                        in zip(kept[1][0], tensor.grad, kept[2][0], kept[3][0])]
                for plain, fast in zip(zip(*rows), (tensor.data, adam.means[0], adam.variances[0])):
                    self.assertClose(plain, fast)

    def test_ragged_rows_still_raise(self):
        x = Tensor.constant([[1.0, 2.0], [1.0]])
        with self.assertRaises(ValueError):
            ops.linear(x, Tensor([[1.0], [1.0]]), Tensor([[0.0]]))


if __name__ == "__main__":
    unittest.main()
