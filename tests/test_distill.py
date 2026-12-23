"""The distillation example: its loss, mixed rows, teacher targets and multi-process training."""
import random
import unittest

from examples.distill import DistilledNet, mix_rows, teacher_targets
from plaingrad import DeepTabularNet, gradient_check, train
from tests.test_deep import random_split, small_net
from tests.test_engine import max_difference

OPTIONS = {"width": 8, "depth": 2, "emb_dim": 3, "dropout": 0.0, "seed": 1}


def student(n_classes=3, **options):
    return DistilledNet(5, [4, 7], n_classes, **{**OPTIONS, **options})


def with_teacher_targets(data, teachers, temperature=2.0, drop_labels=True):
    """With drop_labels, every third row loses its label, as a mixed row would."""
    soft = teacher_targets(teachers, data, (0.0, 1.0), temperature)
    labels = [None if drop_labels and i % 3 == 0 else t for i, t in enumerate(data.targets)]
    return data._replace(targets=list(zip(labels, soft)))


class DistillationLossTest(unittest.TestCase):
    def assert_gradients_match(self, net, data):
        rng = random.Random(5)  # nonzero biases keep units off ReLU's corner
        for param in net.params:
            if param.kind == "bias":
                param.tensor.data = [[rng.uniform(-0.1, 0.1) for _ in param.tensor.data[0]]]

        def loss():
            net.dropout_rng.seed(99)  # hide the same categories on every call
            return net.loss(data, train=True)

        check = gradient_check(net.params, loss)
        self.assertLess(check["max_abs_error"], 1e-6)

    def test_classification_gradients(self):
        net = student()
        net.distill_weight, net.temperature = 0.3, 2.5
        teachers = [small_net(seed=7), small_net(seed=8)]
        self.assert_gradients_match(net, with_teacher_targets(random_split(24), teachers))

    def test_regression_gradients(self):
        net = student(n_classes=None)
        data = random_split(24)
        data = data._replace(targets=[random.Random(i).gauss(0, 1) for i in range(24)])
        teachers = [DeepTabularNet(5, [4, 7], None, **{**OPTIONS, "seed": 7})]
        self.assert_gradients_match(net, with_teacher_targets(data, teachers))

    def test_weight_zero_with_labels_is_the_plain_loss(self):
        data, net = random_split(24), student()
        net.distill_weight = 0.0
        taught = with_teacher_targets(data, [small_net(seed=7)], drop_labels=False)
        self.assertAlmostEqual(net.loss(taught).data[0][0], net.loss(data).data[0][0], places=12)


class TeacherTargetsTest(unittest.TestCase):
    def test_two_teachers_are_averaged(self):
        data = random_split(10)
        a, b = small_net(seed=7), small_net(seed=8)
        both = teacher_targets([a, b], data, (0.0, 1.0), temperature=1.0)
        expected = [[(p + q) / 2 for p, q in zip(row_a, row_b)] for row_a, row_b
                    in zip(a.predict_proba(*data[:2]), b.predict_proba(*data[:2]))]
        self.assertLess(max_difference([both], [expected]), 1e-12)

    def test_mixed_rows_only_reuse_values_from_their_column(self):
        data = random_split(30)
        extra = mix_rows(data, 50, swap=0.5, seed=2)
        self.assertEqual(len(extra.numeric), 50)
        self.assertEqual(extra.targets, [None] * 50)
        for j in range(5):
            self.assertLessEqual({row[j] for row in extra.numeric}, {row[j] for row in data.numeric})
        for mixed, column in zip(extra.categorical, data.categorical):
            self.assertLessEqual(set(mixed), set(column))


class DistilledTrainingTest(unittest.TestCase):
    def test_worker_count_does_not_change_the_weights(self):
        data = random_split(40)
        taught = with_teacher_targets(data, [small_net(seed=7), small_net(seed=8)])
        weights = []
        for workers in (1, 3):
            net = student()
            train(net, taught, data.head(10), epochs=2, batch_size=16, workers=workers,
                  verbose=False)
            weights.append([param.tensor.data for param in net.params])
        self.assertLess(max_difference(*weights), 1e-9)


if __name__ == "__main__":
    unittest.main()
