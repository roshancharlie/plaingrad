"""Scores for predictions; "loss" is what training minimizes."""
import math
from collections import Counter

from .autograd.matrix import argmax, dot, mean_and_std


def classification_metrics(probs, targets):
    """probs has one row of class probabilities per target."""
    n, n_classes = len(targets), len(probs[0])
    predicted = list(map(argmax, probs))
    log_likelihood = math.fsum(math.log(max(row[t], 1e-15)) for row, t in zip(probs, targets))

    hits = Counter(t for p, t in zip(predicted, targets) if p == t)
    n_predicted, n_actual = Counter(predicted), Counter(targets)
    precision = [hits[c] / max(1, n_predicted[c]) for c in range(n_classes)]
    recall = [hits[c] / max(1, n_actual[c]) for c in range(n_classes)]
    f1 = [2 * p * r / max(1e-15, p + r) for p, r in zip(precision, recall)]
    present = n_predicted.keys() | n_actual.keys()  # as sklearn: a class in neither has no F1
    return {"loss": -log_likelihood / n, "accuracy": hits.total() / n,
            "macro_f1": sum(f1[c] for c in present) / len(present), "per_class_f1": f1,
            "per_class_precision": precision, "per_class_recall": recall}


def regression_metrics(predictions, targets, scale=1.0):
    """RMSE and MAE are in the targets' units; the loss is measured in units of `scale`."""
    n = len(targets)
    errors = [p - t for p, t in zip(predictions, targets)]
    mse = dot(errors, errors) / n
    _, target_std = mean_and_std(targets)
    return {"loss": mse / scale ** 2, "rmse": math.sqrt(mse),
            "mae": math.fsum(map(abs, errors)) / n,
            "r2": 1.0 - mse / max(target_std ** 2, 1e-15)}
