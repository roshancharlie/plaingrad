"""Predicting numbers with DeepTabularNet."""
import random
import tempfile
import unittest
from pathlib import Path

from puregrad import (
    DeepTabularNet,
    TrainingConfig,
    build_dataset,
    evaluate,
    gradient_check,
    train,
)
from puregrad.metrics import regression_metrics
from tests.test_engine import max_difference


def price_table(n_rows):
    """Prices around 200 that depend on size and colour, with a little noise."""
    rng = random.Random(0)
    rows = []
    for _ in range(n_rows):
        size, colour = rng.gauss(0, 1), rng.choice(["red", "blue"])
        price = 200 + 40 * size + 30 * (colour == "red") + rng.gauss(0, 5)
        rows.append((size, colour, price))
    return build_dataset(rows, numeric=lambda row: [row[0]], categorical=lambda row: [row[1]],
                         target=lambda row: row[2])


def small_net(data, **options):
    return DeepTabularNet(1, data.cardinalities, None, target_scale=data.target_scale,
                          **{"width": 8, "depth": 1, "emb_dim": 3, "dropout": 0.0, **options})


class RegressionTest(unittest.TestCase):
    def test_gradients(self):
        data = price_table(100)
        batch = data.train.head(24)
        for arch in ("resnet", "mlp"):
            with self.subTest(arch=arch):
                net = small_net(data, arch=arch, activation="gelu")
                check = gradient_check(net.params, lambda net=net: net.loss(batch), samples=200)
                self.assertLess(check["max_abs_error"], 1e-6)

    def test_learns_and_reloads_in_real_units(self):
        data = price_table(1000)
        net = small_net(data)
        config = TrainingConfig(epochs=10, batch_size=32, lr=0.01)
        history = train(net, data.train, data.val, config, verbose=False)
        scores = evaluate(net, data.test)
        self.assertGreater(scores["r2"], 0.9)
        self.assertLess(scores["rmse"], 15)
        self.assertLess(history[-1]["val_loss"], history[0]["val_loss"])

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            net.save(path)
            loaded = DeepTabularNet.load(path)
        numeric, categorical, _ = data.test
        self.assertEqual(net.predict(numeric, categorical), loaded.predict(numeric, categorical))

    def test_worker_count_does_not_change_the_weights(self):
        data = price_table(93)  # 66 training rows: the last batch of 16 has 2, for 3 workers
        weights = []
        for workers in (1, 2, 3):
            net = small_net(data)
            config = TrainingConfig(epochs=2, batch_size=16, workers=workers)
            train(net, data.train, data.val, config, verbose=False)
            weights.append([param.tensor.data for param in net.params])
        self.assertLess(max_difference(weights[0], weights[1]), 1e-9)
        self.assertLess(max_difference(weights[0], weights[2]), 1e-9)

    def test_classification_only_features_are_rejected(self):
        data = price_table(50)
        net = small_net(data)
        with self.assertRaises(ValueError):
            net.predict_proba(data.test.numeric, data.test.categorical)
        with self.assertRaises(ValueError):
            net.loss(data.train, class_weights=[1.0, 2.0])

    def test_metrics(self):
        scores = regression_metrics([12.0, 18.0, 33.0], [10.0, 20.0, 30.0], scale=2.0)
        self.assertAlmostEqual(scores["rmse"], (17 / 3) ** 0.5)
        self.assertAlmostEqual(scores["mae"], 7 / 3)
        self.assertAlmostEqual(scores["r2"], 1 - 17 / 200)
        self.assertAlmostEqual(scores["loss"], 17 / 12)


if __name__ == "__main__":
    unittest.main()
