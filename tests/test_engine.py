"""TensorMLP against the original engine, sparse against dense kernels, and gradients."""
import random
import unittest
from contextlib import nullcontext
from itertools import product
from unittest import mock

from plaingrad import Tensor, TensorMLP, gradient_check
from plaingrad.autograd import ops
from plaingrad.autograd.matrix import flatten
from plaingrad.autograd.ops import activate, linear, softmax_cross_entropy
from plaingrad.autograd.sparse import density
from plaingrad.autograd.tensor import Param
from tests import reference_v1

ACTIVATIONS = ("tanh", "relu", "leaky_relu")
LAYER_SIZES = ([7, 5, 1], [12, 8, 6, 1])
CASES = list(product(ACTIVATIONS, LAYER_SIZES))


def random_table(rng, n_rows, n_features, filled=1.0):
    X = [[rng.gauss(0, 1) if rng.random() < filled else 0.0 for _ in range(n_features)]
         for _ in range(n_rows)]
    return X, [int(rng.random() < 0.5) for _ in range(n_rows)]


def all_dense():
    """linear() then never switches to the sparse kernels on its own."""
    return mock.patch.object(ops, "SPARSE_BELOW", 0.0)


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
                    with all_dense() if not sparse else nullcontext():
                        model.fit(X, y, epochs=3, batch_size=32, validation_data=(X[:40], y[:40]))
                    weights.append([p.tensor.data for p in model.params])
                self.assertLess(max_difference(*weights), 1e-9)

    def test_skipping_relu_zeros_changes_nothing(self):
        x = Tensor(random_table(self.rng, 40, 6)[0])
        params = [Tensor([[self.rng.gauss(0, 1) for _ in range(cols)] for _ in range(rows)])
                  for rows, cols in ((6, 128), (1, 128), (128, 128), (1, 128))]
        targets = [self.rng.randrange(3) for _ in range(40)]

        def run():
            hidden = activate(linear(x, *params[:2]), "relu")
            loss = softmax_cross_entropy(linear(hidden, *params[2:]), targets)
            loss.backward()
            return hidden.data, loss.data, [t.grad for t in (x, *params)]

        hidden, *sparse_results = run()
        self.assertLess(density(hidden), ops.sparse_below(128))  # the sparse paths really ran
        with all_dense():
            _, *dense_results = run()
        self.assertEqual(sparse_results, dense_results)

    def test_gradients(self):
        for activation, sizes in CASES:
            with self.subTest(activation=activation, sizes=sizes):
                X, y = random_table(self.rng, 33, sizes[0])
                model = TensorMLP(sizes, seed=3, activation=activation)
                for param in model.params:  # zero biases can put a unit on ReLU's corner
                    if param.kind == "bias":
                        param.tensor.data = [[self.rng.uniform(-0.1, 0.1)
                                              for _ in param.tensor.data[0]]]
                result = gradient_check(model.params, lambda: model.loss(X, y))
                self.assertLess(result["max_abs_error"], 1e-6)

    def test_gradient_check_catches_one_wrong_value(self):
        X, y = random_table(self.rng, 33, 12)
        model = TensorMLP([12, 8, 1], seed=3)
        weight = model.params[0].tensor

        def loss():
            result = model.loss(X, y)
            first = result.backward

            def backward():
                first()
                weight.grad[5][3] += 1e-4

            result = mock.Mock(data=result.data, backward=backward)
            return result

        before = weight.data
        self.assertGreater(gradient_check(model.params, loss)["by_kind"]["weight"], 1e-6)
        self.assertIs(weight.data, before)  # the weights are put back

    def test_gradient_check_forgives_a_relu_crossing(self):
        w = Tensor([[5e-9]])  # so close to the corner that only the smallest nudge stays clear
        result = gradient_check([Param("w", "weight", w)], lambda: activate(w, "relu"))
        self.assertLess(result["max_abs_error"], 1e-6)

    def test_narrow_outputs_need_more_zeros(self):
        self.assertLess(ops.sparse_below(2), 0.01)
        self.assertLess(ops.sparse_below(8), ops.sparse_below(128))


if __name__ == "__main__":
    unittest.main()
