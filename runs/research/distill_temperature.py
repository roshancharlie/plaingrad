"""Why distillation did not help classification: capacity, loss form and temperature, on Covertype.

The main trial (distill.jsonl): on Adult the teachers barely beat the student, so nothing could
transfer; on Covertype they led by 3-4.5 points but the width-8 student gained about nothing.
Per seed, with the main trial's 4 teachers (same seeds, so their scores should match it):
- width 8: alone; taught at temperature 1 and 4; taught by squared error on the teachers'
  averaged logits (Kim et al., IJCAI 2021: beats KL; high temperature only approaches it);
- width 16: alone and taught (temperature 2, the main trial's setting), for the capacity gap.
All taught students: 4 teachers, mixed rows 1.0, weight 0.5, 16 epochs.
Run from the repository root:
python runs/research/distill_temperature.py > runs/research/distill_temperature.jsonl
"""
import json
import sys
from multiprocessing import Pool

sys.path.insert(0, ".")
sys.path.insert(0, "runs/research")
from distill_trial import FIT, LOAD
from examples.distill import DistilledNet, average, mix_rows, train_student
from puregrad import DeepTabularNet, Split, evaluate, train
from puregrad.autograd.ops import softmax
from puregrad.autograd.tensor import Tensor


def logit_distillation_loss(logits, labels, teacher_logits, weight):
    """Mean over rows of (1 - weight) * CE(label) + weight * mean squared logit difference.
    A row without a label only matches the teachers, with full weight."""
    n, loss, grads = len(labels), 0.0, []
    for z, label, t in zip(logits.data, labels, teacher_logits):
        soft = 1.0 if label is None else weight
        diffs = [a - b for a, b in zip(z, t)]
        loss += soft * sum(d * d for d in diffs) / len(z)
        grad = [soft * 2.0 * d / len(z) for d in diffs]
        if label is not None:
            p, log_total = softmax(z)
            loss += (1.0 - weight) * (log_total - z[label])
            grad = [g + (1.0 - weight) * pi for g, pi in zip(grad, p)]
            grad[label] -= 1.0 - weight
        grads.append(grad)

    def logits_grad(u):
        return [[g * u[0][0] / n for g in row] for row in grads]

    return Tensor.from_op([[loss / n]], (logits,), (logits_grad,))


class LogitStudent(DistilledNet):
    def loss(self, data, class_weights=None, train=False):
        numeric, categorical, targets = data
        if not targets or not isinstance(targets[0], tuple):
            return super().loss(data, class_weights, train)
        labels, teacher_logits = zip(*targets)
        return logit_distillation_loss(self.forward(numeric, categorical, train), labels,
                                       teacher_logits, self.distill_weight)


def teacher_logits(teachers, split, chunk=2048):
    def outputs(teacher):
        n = len(split.targets)
        for start in range(0, n, chunk):
            numeric, categorical, _ = split.take(range(start, min(start + chunk, n)))
            yield from teacher.forward(numeric, categorical).data
    return average([list(outputs(t)) for t in teachers])


def train_logit_student(teachers, data, net, seed, **fit):
    extra = mix_rows(data.train, len(data.train.targets), 0.3, seed)
    rows = Split(data.train.numeric + extra.numeric,
                 [a + b for a, b in zip(data.train.categorical, extra.categorical)],
                 data.train.targets + extra.targets)
    soft = teacher_logits(teachers, rows)
    train(net, rows._replace(targets=list(zip(rows.targets, soft))), data.val, seed=seed, **fit)


def job(seed):
    data = LOAD["covertype"]()
    config = {"n_numeric": len(data.train.numeric[0]), "cat_cardinalities": data.cardinalities,
              "n_classes": len(data.class_names), "depth": 2, "target_scale": data.target_scale}
    score = lambda net: round(evaluate(net, data.test)["accuracy"], 4)

    teachers = []
    for i in range(4):
        teacher = DeepTabularNet(**config, width=32, seed=100 * seed + i)
        train(teacher, data.train, data.val, epochs=8, seed=100 * seed + i, **FIT)
        teachers.append(teacher)
    result = {"data": "covertype", "seed": seed, "teacher_accuracy": [score(t) for t in teachers]}

    for width in (8, 16):
        alone = DeepTabularNet(**config, width=width, seed=seed)
        train(alone, data.train, data.val, epochs=16, seed=seed, **FIT)
        result[f"w{width}_alone"] = score(alone)
    for width, temperature in ((8, 1.0), (8, 4.0), (16, 2.0)):
        net = DistilledNet(**config, width=width, seed=seed)
        net.temperature = temperature
        train_student(teachers, data, net, extra_rows=1.0, seed=seed, epochs=16, **FIT)
        result[f"w{width}_T{temperature:g}"] = score(net)
    net = LogitStudent(**config, width=8, seed=seed)
    train_logit_student(teachers, data, net, seed, epochs=16, **FIT)
    result["w8_logit_mse"] = score(net)
    return result


if __name__ == "__main__":
    with Pool(3) as pool:
        for result in pool.imap_unordered(job, (1, 2, 3)):
            print(json.dumps(result), flush=True)
