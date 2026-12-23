"""Dataset encoding and metrics."""
import random
import unittest
from collections import Counter
from statistics import fmean, pstdev

from plaingrad import build_dataset
from plaingrad.metrics import calibration_table, classification_metrics


class BuildDatasetTest(unittest.TestCase):
    def setUp(self):
        rows = [(float(i), f"group{i}", i % 2) for i in range(100)]
        self.data = build_dataset(rows, numeric=lambda row: [row[0]],
                                  categorical=lambda row: [row[1]],
                                  target=lambda row: row[2], class_names=["even", "odd"])

    def test_split_sizes(self):
        sizes = [len(split.targets) for split in (self.data.train, self.data.val, self.data.test)]
        self.assertEqual(sizes, [70, 10, 20])

    def test_scaling_uses_training_rows(self):
        column = [row[0] for row in self.data.train.numeric]
        self.assertAlmostEqual(fmean(column), 0.0)
        self.assertAlmostEqual(pstdev(column), 1.0)

    def test_unseen_categories_become_zero(self):
        # Every row has its own category, so none in the test split was seen in training.
        self.assertEqual(set(self.data.test.categorical[0]), {0})
        self.assertNotIn(0, self.data.train.categorical[0])

    def test_one_hot(self):
        rows = self.data.train.one_hot(self.data.cardinalities)
        self.assertEqual({len(row) for row in rows}, {1 + 71})
        self.assertEqual({sum(row[1:]) for row in rows}, {1.0})

    def test_classes_keep_their_share_in_every_split(self):
        rng = random.Random(0)
        rows = [(rng.random(), min(6, int(rng.expovariate(0.7)))) for _ in range(997)]
        for seed in range(10):
            data = build_dataset(rows, numeric=lambda row: [row[0]], target=lambda row: row[1],
                                 class_names=list(range(7)), seed=seed)
            overall = Counter(row[1] for row in rows)
            for split in (data.val, data.test):
                counts, n = Counter(split.targets), len(split.targets)
                for c in overall:  # within 2 rows: slicing the spread order can be off by 1 at each end
                    self.assertLess(abs(counts[c] - n * overall[c] / len(rows)), 2)

    def test_missing_numbers_become_the_mean_and_get_a_flag(self):
        # Row i lacks column 0 when i % 5 < 2 (None or NaN); the target i tells rows apart.
        rows = [([None, float("nan")][i % 5] if i % 5 < 2 else float(i), float(i))
                for i in range(100)]
        data = build_dataset(rows, numeric=list, target=lambda row: row[1], log_columns=[0])
        for split in (data.train, data.val, data.test):
            for (value, _, flag), i in zip(split.numeric, split.targets):
                self.assertEqual(flag, float(i % 5 < 2))
                if flag:
                    self.assertEqual(value, 0.0)  # the training mean, once scaled
        present = [row[0] for row in data.train.numeric if not row[2]]
        self.assertAlmostEqual(fmean(present), 0.0)  # scaled by the present values only
        self.assertEqual(len(data.train.numeric[0]), 3)  # the full column gets no flag

    def test_infinite_numbers_are_rejected(self):
        rows = [(float(i),) for i in range(20)] + [(float("-inf"),)]
        with self.assertRaisesRegex(ValueError, "infinite"):
            build_dataset(rows, numeric=list, target=lambda row: 0.0)

    def test_missing_categories_become_unknown(self):
        for missing in (None, float("nan")):
            rows = [(missing if i % 3 == 0 else "ab"[i % 2], i) for i in range(60)]
            data = build_dataset(rows, numeric=lambda row: [], categorical=lambda row: row[:1],
                                 target=lambda row: row[1])
            self.assertEqual(data.cardinalities, [3])  # unknown, a and b
            self.assertEqual(data.categories, [[None, "a", "b"]])
            for index, i in zip(data.train.categorical[0], data.train.targets):
                self.assertEqual(index == 0, i % 3 == 0)

    def test_log_columns_leave_the_callers_rows_alone(self):
        rows = [[float(i)] for i in range(1, 101)]
        expected = build_dataset(rows, numeric=list, target=lambda row: 0.0, log_columns=[0])
        for numeric in (lambda row: row, tuple):  # the row itself, or one that cannot be edited
            data = build_dataset(rows, numeric=numeric, target=lambda row: 0.0, log_columns=[0])
            self.assertEqual(data, expected)
        self.assertEqual(rows, [[float(i)] for i in range(1, 101)])

    def test_constant_column_scales_to_zero(self):
        # The mean of three 0.1s rounds to just above 0.1, so the computed std is tiny, not 0.
        data = build_dataset([(0.1,)] * 3, numeric=list, target=lambda row: 0.0,
                             val_frac=0.0, test_frac=0.0)
        self.assertEqual(data.train.numeric, [[0.0]] * 3)


class MetricsTest(unittest.TestCase):
    def test_known_values(self):
        probs = [[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.3, 0.7]]
        metrics = classification_metrics(probs, [0, 1, 1, 1])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["per_class_precision"][0], 0.5)
        self.assertAlmostEqual(metrics["per_class_recall"][1], 2 / 3)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 0.8) / 2)
        self.assertAlmostEqual(metrics["brier"], 0.25)
        self.assertAlmostEqual(metrics["calibration_error"], 0.3)

    def test_calibration_table(self):
        probs = [[1.0, 0.0], [0.04, 0.96], [0.72, 0.28], [0.26, 0.74]]
        (low, low_accuracy, low_rows), (high, high_accuracy, high_rows) = calibration_table(
            probs, [0, 1, 0, 0])
        self.assertAlmostEqual(low, 0.73)
        self.assertAlmostEqual(high, 0.98)  # a probability of exactly 1 is in the last bin
        self.assertEqual((low_accuracy, low_rows, high_accuracy, high_rows), (0.5, 2, 1.0, 2))

    def test_macro_f1_skips_absent_classes(self):
        probs = [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]]  # class 2 neither predicted nor present
        self.assertAlmostEqual(classification_metrics(probs, [0, 1])["macro_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
