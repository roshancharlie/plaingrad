"""TensorMLP against the original engine, sparse against dense kernels, and gradients."""
import random
import unittest
from itertools import product

from puregrad import TensorMLP, gradient_check
from puregrad.autograd.matrix import flatten
from tests import reference_v1

ACTIVATIONS = ("tanh", "relu", "leaky_relu")
LAYER_SIZES = ([7, 5, 1], [12, 8, 6, 1])
CASES = list(product(ACTIVATIONS, LAYER_SIZES))


def random_table(rng, n_rows, n_features, filled=1.0):
    X = [[rng.gauss(0, 1) if rng.random() < filled else 0.0 for _ in range(n_features)]
         for _ in range(n_rows)]
    return X, [int(rng.random() < 0.5) for _ in range(n_rows)]


def max_difference(matrices_a, matrices_b):
    return max(abs(a - b) for rows_a, rows_b in zip(matrices_a, matrices_b, strict=True)
               for a, b in zip(flatten(rows_a), flatten(rows_b), strict=True))


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(0)

    def test_matches_reference_engine(self):
        for activation, sizes in CASES:
            with self.subTest(activation=activation, sizes=sizes):
                X, y = random_table(self.rng, 33, sizes[0])
                old = reference_v1.TensorMLP(sizes, seed=3, activation=activation)
                new = TensorMLP(sizes, seed=3, activation=activation)
                old._forward_tensor(X).bce_logits(y).backward()
                new.loss(X, y).backward()
                self.assertLess(max_difference([p.grad for p in old.params],
                                               [p.tensor.grad for p in new.params]), 1e-9)
                for model in (old, new):
                    model.fit(X, y, epochs=3, batch_size=8, validation_data=(X, y))
                self.assertLess(max_difference([p.data for p in old.params],
                                               [p.tensor.data for p in new.params]), 1e-9)

    def test_sparse_and_dense_kernels_agree(self):
        for activation, sizes in CASES:
            with self.subTest(activation=activation, sizes=sizes):
                X, y = random_table(self.rng, 200, sizes[0], filled=0.15)
                X[3] = [0.0] * sizes[0]
                weights = []
                for sparse in (True, False):
                    model = TensorMLP(sizes, seed=5, activation=activation, sparse_inputs=sparse)
                    model.fit(X, y, epochs=3, batch_size=32, validation_data=(X[:40], y[:40]))
                    weights.append([p.tensor.data for p in model.params])
                self.assertLess(max_difference(*weights), 1e-9)

    def test_gradients(self):
        for activation, sizes in CASES:
            with self.subTest(activation=activation, sizes=sizes):
                X, y = random_table(self.rng, 33, sizes[0])
                model = TensorMLP(sizes, seed=3, activation=activation)
                result = gradient_check(model.params, lambda: model.loss(X, y), samples=100)
                self.assertLess(result["max_abs_error"], 1e-6)


if __name__ == "__main__":
    unittest.main()
