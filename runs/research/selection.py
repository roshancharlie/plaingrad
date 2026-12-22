"""Which validation number should pick the epoch we keep? One run per seed, chosen afterwards.

Each run trains every epoch without early stopping and records validation and test scores
after each one; every criterion then picks its epoch (last best on ties, as RealMLP does).
Arm "plain" trains without class weights, arm "weighted" with balanced ones (n / (C * n_c)).

    PYTHONPATH=. ./.venv/Scripts/python.exe -B runs/research/selection.py [EPOCHS]
"""
import json
import math
import sys
import time
from collections import Counter
from contextlib import nullcontext
from functools import partial
from multiprocessing import Pool

from examples.datasets import load_adult, load_covertype
from puregrad import DeepTabularNet, train
from puregrad.metrics import classification_metrics

LOADERS = {"adult": partial(load_adult, max_rows=12000),
           "covertype": partial(load_covertype, max_rows=30000)}
# name -> True if higher is better
CRITERIA = {"loss": False, "weighted_loss": False, "accuracy": True, "macro_f1": True}
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
OUT = "runs/research/selection.jsonl"


def balanced_weights(targets, n_classes):
    counts = Counter(targets)
    return [len(targets) / (n_classes * max(1, counts[c])) for c in range(n_classes)]


def scores(probs, targets, weights):
    result = classification_metrics(probs, targets)
    weighted = math.fsum(weights[t] * -math.log(max(row[t], 1e-15)) for row, t in zip(probs, targets))
    result["weighted_loss"] = weighted / math.fsum(weights[t] for t in targets)
    return {name: result[name] for name in CRITERIA}


class Recorder:
    """Plugs into train() as its monitor: scores validation and test after every epoch."""

    def __init__(self, net, data, weights):
        self.net, self.data, self.weights = net, data, weights
        self.epochs = []

    def watch_step(self):
        return nullcontext()

    def on_epoch(self, epoch, record):
        def score(split):
            return scores(self.net.predict_proba(split.numeric, split.categorical), split.targets,
                          self.weights)
        self.epochs.append({"val": score(self.data.val), "test": score(self.data.test)})


def pick_epoch(epochs, criterion):
    """Index of the last epoch with the best validation value."""
    sign = 1 if CRITERIA[criterion] else -1
    best = max(sign * e["val"][criterion] for e in epochs)
    return max(i for i, e in enumerate(epochs) if sign * e["val"][criterion] == best)


def run(job):
    name, arm, seed = job
    data = LOADERS[name]()
    n_classes = len(data.class_names)
    weights = balanced_weights(data.train.targets, n_classes)
    net = DeepTabularNet(len(data.train.numeric[0]), data.cardinalities, n_classes, width=32,
                         depth=2, seed=seed)
    recorder = Recorder(net, data, weights)
    start = time.perf_counter()
    train(net, data.train, data.val, epochs=EPOCHS, batch_size=128, seed=seed, verbose=False,
          monitor=recorder, class_weights=weights if arm == "weighted" else None)
    picks = {}
    for criterion in CRITERIA:
        i = pick_epoch(recorder.epochs, criterion)
        picks[criterion] = {"epoch": i + 1, **recorder.epochs[i]["test"]}
    return {"data": name, "arm": arm, "seed": seed, "epochs": EPOCHS, "picks": picks,
            "per_epoch": recorder.epochs, "secs": round(time.perf_counter() - start)}


def summarize(results):
    print(f"{'data':10} {'arm':9} {'picked by':18} {'epochs':>12} "
          f"{'test acc':>9} {'macro_f1':>9} {'loss':>7} {'w_loss':>7}")
    groups = {}
    for r in results:
        groups.setdefault((r["data"], r["arm"]), []).append(r)
    for (name, arm), runs in sorted(groups.items()):
        for criterion in CRITERIA:
            picks = [r["picks"][criterion] for r in runs]
            mean = {k: sum(p[k] for p in picks) / len(picks) for k in CRITERIA}
            epochs = ",".join(str(p["epoch"]) for p in picks)
            print(f"{name:10} {arm:9} {'val_' + criterion:18} {epochs:>12} {mean['accuracy']:9.4f} "
                  f"{mean['macro_f1']:9.4f} {mean['loss']:7.4f} {mean['weighted_loss']:7.4f}")


if __name__ == "__main__":
    jobs = [(name, arm, seed) for name in LOADERS for arm in ("plain", "weighted")
            for seed in (1, 2, 3)]
    with Pool(len(jobs)) as pool:
        results = pool.map(run, jobs, chunksize=1)
    with open(OUT, "w") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")
    summarize(results)
