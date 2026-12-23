"""DeepTabularNet: gradients of every operation, saving, and multi-process training."""
import multiprocessing
import os
import random
import sys
import tempfile
import unittest
from contextlib import nullcontext
from itertools import product
from pathlib import Path

from plaingrad import DeepTabularNet, Split, evaluate, evaluate_groups, gradient_check, train
from plaingrad.training.cpu import throttling_state
from plaingrad.training.parallel import BatchGradients
from tests.test_engine import max_difference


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

        self.assertLess(gradient_check(net.params, loss)["max_abs_error"], 1e-6)

    def test_every_architecture_and_activation(self):
        for arch, activation in product(("resnet", "mlp", "linear"), ("relu", "tanh", "gelu")):
            with self.subTest(arch=arch, activation=activation):
                self.assert_gradients_match(small_net(arch=arch, activation=activation))

    def test_dropout(self):
        self.assert_gradients_match(small_net(dropout=0.3))

    def test_class_weights(self):
        self.assert_gradients_match(small_net(), class_weights=[1.0, 2.0, 0.5])


class GroupScoresTest(unittest.TestCase):
    def test_each_group_is_scored_on_its_own_rows(self):
        data, net = random_split(20), small_net()
        predicted = net.predict(data.numeric, data.categorical)
        groups = ["right" if i % 3 else "wrong" for i in range(20)]
        data = data._replace(targets=[p if group == "right" else (p + 1) % 3
                                      for p, group in zip(predicted, groups)])
        scores = evaluate_groups(net, data, groups)
        self.assertEqual({group: (s["rows"], s["accuracy"]) for group, s in scores.items()},
                         {"right": (13, 1.0), "wrong": (7, 0.0)})

    def test_one_label_per_row_is_required(self):
        with self.assertRaises(ValueError):
            evaluate_groups(small_net(), random_split(5), ["a"] * 4)


class LinearTest(unittest.TestCase):
    def test_logistic_regression_learns_a_linear_boundary(self):
        rng = random.Random(0)
        numeric = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(400)]
        colour = [rng.randrange(2) for _ in range(400)]
        labels = [int(a - b + 2 * c > 1) for (a, b), c in zip(numeric, colour)]
        data = Split(numeric, [colour], labels)
        net = DeepTabularNet(2, [2], 2, arch="linear", seed=1)
        train(net, data, data, epochs=20, batch_size=32, lr=0.05, verbose=False)
        self.assertGreater(evaluate(net, data)["accuracy"], 0.95)


class OptionsTest(unittest.TestCase):
    def test_unknown_or_invalid_options_are_rejected(self):
        data = random_split(8)
        for error, action in (
            (TypeError, lambda: small_net(activaton="relu")),
            (ValueError, lambda: small_net(activation="sigmoid")),
            (ValueError, lambda: small_net(arch="cnn")),
            (ValueError, lambda: small_net(cat_dropout=1.0)),
            (TypeError, lambda: train(small_net(), data, data, patiense=3)),
        ):
            with self.assertRaises(error):
                action()


class HiddenCategoriesTest(unittest.TestCase):
    def unknown_rows_after_training(self, **options):
        """The "unknown" embedding rows before and after training on known categories only."""
        data = random_split(64)
        data = data._replace(categorical=[[max(1, i) for i in c] for c in data.categorical])
        net = small_net(**options)
        before = [table.data[0] for table in net.embeddings]
        train(net, data, data, epochs=2, batch_size=16, verbose=False)
        return before, [table.data[0] for table in net.embeddings]

    def test_hiding_trains_the_unknown_embedding(self):
        for before, after in zip(*self.unknown_rows_after_training(cat_dropout=0.2)):
            self.assertNotEqual(before, after)
        before, after = self.unknown_rows_after_training(cat_dropout=0.0)
        self.assertEqual(before, after)

    def test_predictions_never_hide_categories(self):
        data, net = random_split(24), small_net(cat_dropout=0.9)
        plain = small_net(cat_dropout=0.0)
        self.assertEqual(net.predict_proba(*data[:2]), plain.predict_proba(*data[:2]))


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

    def test_checkpoint_holds_the_best_weights(self):
        net = small_net()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best.json"
            history = train(net, random_split(48), random_split(16, seed=1), epochs=6,
                            batch_size=16, lr=0.02, checkpoint=path, verbose=False)
            loaded = DeepTabularNet.load(path)
            self.assertEqual([path], list(Path(folder).iterdir()))  # no temp file left
        val_losses = [record["val_loss"] for record in history]
        self.assertNotEqual(min(val_losses), val_losses[-1])  # else every-epoch saving passes too
        # train() ends on the best weights, the same ones the last checkpoint saved
        self.assertEqual([p.tensor.data for p in net.params],
                         [p.tensor.data for p in loaded.params])


@unittest.skipUnless(sys.platform == "win32", "power throttling is a Windows setting")
class FastCoresTest(unittest.TestCase):
    def train_and_watch(self, **options):
        """The throttling state seen during the one epoch of training."""
        seen = []

        class Probe:  # plugs into train() as its monitor
            def watch_step(self):
                return nullcontext()

            def on_epoch(self, epoch, record):
                seen.append(throttling_state())

        train(small_net(), random_split(32), random_split(8), epochs=1, batch_size=16,
              monitor=Probe(), verbose=False, **options)
        return seen

    def test_fast_cores_is_never_throttled_and_restores_the_setting(self):
        before = throttling_state()
        self.assertEqual(self.train_and_watch(fast_cores=True), [(1, 0)])  # never throttled
        self.assertEqual(throttling_state(), before)

    def test_default_leaves_the_setting_alone(self):
        before = throttling_state()
        self.assertEqual(self.train_and_watch(), [before])


class DyingNet(DeepTabularNet):
    """Kills the worker process that gets a slice starting with class 1."""

    def loss(self, data, class_weights=None, train=False):
        if multiprocessing.parent_process() and data.targets[0] == 1:
            os._exit(1)
        return super().loss(data, class_weights, train)


class ParallelTrainingTest(unittest.TestCase):
    def test_a_dead_worker_raises_instead_of_hanging(self):
        data = Split([[0.0]] * 6, [], [0, 0, 1, 1, 0, 0])  # the first of two workers dies
        with (self.assertRaises(EOFError),
              BatchGradients(DyingNet(1, [], 2, width=4, depth=1), data, workers=3) as gradients):
            gradients.compute(range(6))

    def test_worker_count_does_not_change_the_weights(self):
        # Dropout and hidden categories are on: masks must follow the rows, not the workers.
        # 65 rows in batches of 16 leave one row, fewer than there are workers.
        data = random_split(65)
        weights = []
        for workers, parallel_start in ((1, False), (2, False), (3, False), (3, True)):
            net = small_net(dropout=0.3, cat_dropout=0.2)
            train(net, data, data.head(20), epochs=2, batch_size=16, workers=workers,
                  class_weights=[1.0, 2.5, 0.5], parallel_start=parallel_start, verbose=False)
            weights.append([param.tensor.data for param in net.params])
        for other in weights[1:]:
            self.assertLess(max_difference(weights[0], other), 1e-9)


if __name__ == "__main__":
    unittest.main()
