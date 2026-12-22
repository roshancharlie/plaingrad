"""Logistic regression from puregrad's engine, on the distillation trial's samples, to see how
much the deep network adds. Inputs: numeric columns + one-hot categories; the unchanged train()."""
import json, sys
sys.path.insert(0, "."); sys.path.insert(0, "runs/research")
from distill_trial import LOAD
from puregrad import Split, evaluate, train
from puregrad.autograd.ops import linear, softmax, softmax_cross_entropy
from puregrad.autograd.tensor import Param, Tensor
from puregrad.training.cpu import use_fast_cores
import random


class Logistic:
    is_regression = False

    def __init__(self, n_inputs, n_classes, cardinalities, seed=1):
        self.cardinalities = cardinalities
        rng = random.Random(seed)
        self.weight = Param("w", "weight", Tensor([[rng.gauss(0, 0.01) for _ in range(n_classes)]
                                                    for _ in range(n_inputs)]))
        self.bias = Param("b", "bias", Tensor([[0.0] * n_classes]))
        self.params = [self.weight, self.bias]

    def _inputs(self, numeric, categorical):
        return Tensor.constant(Split(numeric, categorical, None).one_hot(self.cardinalities))

    def forward(self, numeric, categorical, train=False):
        return linear(self._inputs(numeric, categorical), self.weight.tensor, self.bias.tensor)

    def loss(self, data, class_weights=None, train=False):
        return softmax_cross_entropy(self.forward(*data[:2]), data.targets, class_weights)

    def predict_proba(self, numeric, categorical):
        return [softmax(row)[0] for row in self.forward(numeric, categorical).data]


def main():
    use_fast_cores()
    teachers = {}
    for line in open("runs/research/distill.jsonl"):
        r = json.loads(line)
        teachers.setdefault(r["data"], []).extend(r.get("teacher_accuracy", []))
    for name in ("adult", "covertype"):
        data = LOAD[name]()
        n_inputs = len(data.train.numeric[0]) + sum(data.cardinalities)
        net = Logistic(n_inputs, len(data.class_names), data.cardinalities)
        train(net, data.train, data.val, epochs=16, batch_size=128, verbose=False)
        acc = evaluate(net, data.test)["accuracy"]
        deep = sum(teachers[name]) / len(teachers[name])
        print(f"{name:<10} logistic {acc:.2%}  deep net (width 32, 12 runs) {deep:.2%}  gap {100 * (deep - acc):+.2f} points")


if __name__ == "__main__":
    main()
