"""DeepTabularNet: gradients of every operation, saving, and multi-process training."""
import random
import tempfile
import unittest
from itertools import product
from pathlib import Path

from puregrad import DeepTabularNet, Split, gradient_check, train
from tests.test_engine import max_difference

RESULTS = Path(__file__).resolve().parent.parent / "results"


def random_split(n_rows, seed=0):
    """5 numeric columns, categories of size 4 and 7, and 3 classes."""
    rng = random.Random(seed)
    return Split([[rng.gauss(0, 1) for _ in range(5)] for _ in range(n_rows)],
                 [[rng.randrange(size) for _ in range(n_rows)] for size in (4, 7)],
                 [rng.randrange(3) for _ in range(n_rows)])


def small_net(**options):
    return DeepTabularNet(5, [4, 7], 3, **{"width": 8, "depth": 2, "emb_dim": 3, "dropout": 0.0,
                                           "seed": 1, **options})


class GradientTest(unittest.TestCase):
    data = random_split(24)

    def assert_gradients_match(self, net, class_weights=None):
        # With zero biases a unit can sit exactly on ReLU's corner, where slopes are undefined.
        rng = random.Random(5)
        for param in net.params:
            if param.kind == "bias":
                param.tensor.data = [[rng.uniform(-0.1, 0.1) for _ in param.tensor.data[0]]]

        def loss():
            net.dropout_rng.seed(99)  # same dropout mask on every call
            return net.loss(self.data, class_weights, train=True)

        self.assertLess(gradient_check(net.params, loss, samples=400)["max_abs_error"], 1e-6)

    def test_every_architecture_and_activation(self):
        for arch, activation in product(("resnet", "mlp"), ("relu", "tanh", "gelu")):
            with self.subTest(arch=arch, activation=activation):
                self.assert_gradients_match(small_net(arch=arch, activation=activation))

    def test_dropout(self):
        self.assert_gradients_match(small_net(dropout=0.3))

    def test_class_weights(self):
        self.assert_gradients_match(small_net(), class_weights=[1.0, 2.0, 0.5])


class OptionsTest(unittest.TestCase):
    def test_unknown_or_invalid_options_are_rejected(self):
        data = random_split(8)
        for error, action in (
            (TypeError, lambda: small_net(activaton="relu")),
            (ValueError, lambda: small_net(activation="sigmoid")),
            (ValueError, lambda: small_net(arch="cnn")),
            (TypeError, lambda: train(small_net(), data, data, patiense=3)),
        ):
            with self.assertRaises(error):
                action()


class SavingTest(unittest.TestCase):
    def test_round_trip_without_numeric_columns(self):
        categorical = random_split(24).categorical
        net = DeepTabularNet(0, [4, 7], 3, width=8, depth=1, emb_dim=3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            net.save(path)
            loaded = DeepTabularNet.load(path)
        self.assertEqual(net.predict_proba(None, categorical),
                         loaded.predict_proba(None, categorical))

    def test_published_model_loads(self):
        net = DeepTabularNet.load(RESULTS / "final_resnet_model.json")
        self.assertEqual(net.n_parameters(), 36_471)
        for param in net.params:
            rows = param.tensor.data
            self.assertEqual((len(rows), len(rows[0])), param.tensor.shape)


class ParallelTrainingTest(unittest.TestCase):
    def test_worker_count_does_not_change_the_weights(self):
        # 65 rows in batches of 16 leave one row, fewer than there are workers.
        data = random_split(65)
        weights = []
        for workers in (1, 2, 3):
            net = small_net()
            train(net, data, data.head(20), epochs=2, batch_size=16, workers=workers,
                  class_weights=[1.0, 2.5, 0.5], verbose=False)
            weights.append([param.tensor.data for param in net.params])
        self.assertLess(max_difference(weights[0], weights[1]), 1e-9)
        self.assertLess(max_difference(weights[0], weights[2]), 1e-9)


if __name__ == "__main__":
    unittest.main()
