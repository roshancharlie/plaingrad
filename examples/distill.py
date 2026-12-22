"""Teach a small network to copy one or more larger ones (knowledge distillation).

Run as `python -m examples.distill --dataset adult`. It trains the teachers, a student alone,
and a student taught by the teachers' averaged outputs, then prints the scores of each.

How the student learns, following the research in runs/research/ideas.md:
- Several teachers are averaged (in probabilities for classes), like the ensemble that beat
  single networks in our trials.
- The student also copies the teachers on extra rows, made by mixing each training row with
  feature values from other rows (a simple form of FAST-DAD's augmented distillation). Copying
  the teacher on more inputs is what makes distillation work (Beyer et al., 2022).
- On real rows the loss mixes the true label with the teachers' softened outputs; extra rows
  have only the teachers' outputs.

The student plugs into train() unchanged: each training target is a pair
(true label or None, teachers' target), and DistilledNet.loss reads those pairs.
"""
import argparse
import math
import random
import time

from examples.datasets import LOADERS
from examples.train_deep import as_json
from plaingrad import DeepTabularNet, Split, evaluate, train
from plaingrad.autograd.ops import mean_squared_error, softmax
from plaingrad.autograd.tensor import Tensor
from plaingrad.metrics import classification_metrics, regression_metrics


def distillation_cross_entropy(logits, labels, soft_targets, weight, temperature):
    """Mean over rows of (1 - weight) * CE(label) + weight * T² * CE(soft target, softmax(z/T)).

    A row whose label is None only copies its soft target, with full weight.
    """
    n, t = len(labels), temperature
    loss, grads = 0.0, []
    for z, label, q in zip(logits.data, labels, soft_targets):
        soft_weight = 1.0 if label is None else weight
        p_t, log_total_t = softmax([v / t for v in z])
        loss += soft_weight * t * t * (log_total_t - math.fsum(qi * v / t for qi, v in zip(q, z)))
        # d/dz of T² CE(q, softmax(z/T)) is T (softmax(z/T) - q).
        grad = [soft_weight * t * (pi - qi) for pi, qi in zip(p_t, q)]
        if label is not None:
            p, log_total = softmax(z)
            loss += (1.0 - weight) * (log_total - z[label])
            grad = [g + (1.0 - weight) * pi for g, pi in zip(grad, p)]
            grad[label] -= 1.0 - weight
        grads.append(grad)

    def logits_grad(u):
        scale = u[0][0] / n
        return [[g * scale for g in row] for row in grads]

    return Tensor.from_op([[loss / n]], (logits,), (logits_grad,))


class DistilledNet(DeepTabularNet):
    """A DeepTabularNet whose training targets are (label or None, teachers' target) pairs."""

    distill_weight = 0.5
    temperature = 1.0  # beat 2 and 4 on Covertype in our trial

    def loss(self, data, class_weights=None, train=False):
        numeric, categorical, targets = data
        if not targets or not isinstance(targets[0], tuple):
            return super().loss(data, class_weights, train)
        if class_weights:
            raise ValueError("class_weights are not supported with teacher targets")
        labels, soft_targets = zip(*targets)
        outputs = self.forward(numeric, categorical, train)
        if not self.is_regression:
            return distillation_cross_entropy(outputs, labels, soft_targets,
                                              self.distill_weight, self.temperature)
        # MSE against the blended target has the same gradient as the weighted sum of the
        # two MSE terms, so regression needs no new op. Temperature does not apply.
        mean, std = self.target_scale
        a = self.distill_weight
        blended = [teacher if y is None else (1 - a) * (y - mean) / std + a * teacher
                   for y, teacher in zip(labels, soft_targets)]
        return mean_squared_error(outputs, blended)


def mix_rows(split, n_rows, swap=0.3, seed=0):
    """New rows: copies of random training rows, each feature swapped with chance `swap`
    for that feature's value in another random row. Targets are left as None."""
    rng = random.Random(seed)
    size = len(split.targets)
    pick = lambda: rng.randrange(size)
    bases = [pick() for _ in range(n_rows)]
    numeric = split.numeric and [
        [split.numeric[pick()][j] if rng.random() < swap else value
         for j, value in enumerate(split.numeric[base])] for base in bases]
    categorical = [[column[pick()] if rng.random() < swap else column[base] for base in bases]
                   for column in split.categorical]
    return Split(numeric, categorical, [None] * n_rows)


def average(outputs):
    """Average over teachers: of numbers per row, or of probability lists per row."""
    k = len(outputs)
    if isinstance(outputs[0][0], float):
        return [sum(values) / k for values in zip(*outputs)]
    return [[sum(column) / k for column in zip(*rows)] for rows in zip(*outputs)]


def teacher_targets(teachers, split, target_scale, temperature, chunk=2048):
    """Per row, the teachers' average softened probabilities, or for regression their
    average prediction in the student's standardized units."""
    def outputs(teacher):
        n = len(split.targets)
        for start in range(0, n, chunk):
            numeric, categorical, _ = split.take(range(start, min(start + chunk, n)))
            if teacher.is_regression:
                mean, std = target_scale
                yield from ((y - mean) / std for y in teacher.predict(numeric, categorical))
            else:
                for row in teacher.forward(numeric, categorical).data:
                    yield softmax([v / temperature for v in row])[0]

    return average([list(outputs(teacher)) for teacher in teachers])


def ensemble_scores(teachers, data):
    """Scores of the teachers' averaged predictions."""
    numeric, categorical, targets = data
    if teachers[0].is_regression:
        predictions = average([t.predict(numeric, categorical) for t in teachers])
        return regression_metrics(predictions, targets, teachers[0].target_scale[1])
    probs = average([t.predict_proba(numeric, categorical) for t in teachers])
    return classification_metrics(probs, targets)


def train_student(teachers, data, net, extra_rows=1.0, swap=0.3, seed=0, **fit):
    """Train `net` (a DistilledNet) on the training rows plus extra_rows mixed rows per
    training row, all labelled by the teachers. `fit` goes to train()."""
    extra = mix_rows(data.train, int(extra_rows * len(data.train.targets)), swap, seed)
    rows = Split(data.train.numeric and data.train.numeric + extra.numeric,
                 [a + b for a, b in zip(data.train.categorical, extra.categorical)],
                 data.train.targets + extra.targets)
    soft = teacher_targets(teachers, rows, data.target_scale, net.temperature)
    return train(net, rows._replace(targets=list(zip(rows.targets, soft))), data.val,
                 seed=seed, **fit)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    option = parser.add_argument
    option("--dataset", choices=LOADERS, default="adult")
    option("--max-rows", type=int, help="use a random subset of the dataset")
    option("--teachers", type=int, default=4, help="number of teachers, averaged")
    option("--teacher-width", type=int, default=64)
    option("--width", type=int, default=16, help="student width")
    option("--depth", type=int, default=2)
    option("--epochs", type=int, default=10, help="teacher epochs")
    option("--student-epochs", type=int, default=20, help="students learn best from long runs")
    option("--extra-rows", type=float, default=1.0, help="mixed rows per training row")
    option("--swap", type=float, default=0.3, help="chance each feature of a mixed row swaps")
    option("--distill-weight", type=float, default=0.5, help="share of the teachers' loss")
    option("--temperature", type=float, default=1.0)
    option("--workers", type=int, default=1)
    option("--seed", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0.0 <= args.distill_weight <= 1.0 or args.temperature <= 0 or args.teachers < 1:
        raise SystemExit("need 0 <= --distill-weight <= 1, --temperature > 0, --teachers >= 1")
    data = LOADERS[args.dataset](max_rows=args.max_rows)
    n_classes = len(data.class_names) if data.class_names else None
    config = {"n_numeric": len(data.train.numeric[0]), "cat_cardinalities": data.cardinalities,
              "n_classes": n_classes, "depth": args.depth, "target_scale": data.target_scale}
    fit = {"batch_size": 256, "workers": args.workers, "verbose": False}
    # Every network picks its best epoch on validation; the test split is scored once.
    report = lambda name, net, seconds: print(
        f"{name:<16} params {net.n_parameters():>7,} {seconds:6.1f}s test",
        as_json(evaluate(net, data.test)))

    teachers, start = [], time.perf_counter()
    for i in range(args.teachers):
        teacher = DeepTabularNet(**config, width=args.teacher_width, seed=args.seed + i)
        train(teacher, data.train, data.val, epochs=args.epochs, seed=args.seed + i, **fit)
        teachers.append(teacher)
        report(f"teacher {i + 1}", teacher, time.perf_counter() - start)
    print(f"{'teacher average':<16} test", as_json(ensemble_scores(teachers, data.test)))

    start = time.perf_counter()
    alone = DeepTabularNet(**config, width=args.width, seed=args.seed)
    train(alone, data.train, data.val, epochs=args.student_epochs, seed=args.seed, **fit)
    report("student alone", alone, time.perf_counter() - start)

    start = time.perf_counter()
    taught = DistilledNet(**config, width=args.width, seed=args.seed)
    taught.distill_weight, taught.temperature = args.distill_weight, args.temperature
    train_student(teachers, data, taught, args.extra_rows, args.swap, args.seed,
                  epochs=args.student_epochs, **fit)
    report("student taught", taught, time.perf_counter() - start)


if __name__ == "__main__":
    main()
