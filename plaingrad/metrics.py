"""Scores for predictions; "loss" is what training minimizes."""
import math
from collections import Counter, defaultdict

from .autograd.matrix import argmax, dot, mean_and_std


def classification_metrics(probs, targets):
    """probs has one row of class probabilities per target.

    brier sums the squared errors over all classes (0 to 2), so with two classes it is twice the
    score computed from one class alone.
    """
    n, n_classes = len(targets), len(probs[0])
    predicted = list(map(argmax, probs))
    log_likelihood = math.fsum(math.log(max(row[t], 1e-15)) for row, t in zip(probs, targets))

    brier = math.fsum(dot(row, row) - 2 * row[t] + 1 for row, t in zip(probs, targets)) / n
    calibration_error = math.fsum(abs(confidence - accuracy) * count for confidence, accuracy, count
                                  in calibration_table(probs, targets)) / n

    hits = Counter(t for p, t in zip(predicted, targets) if p == t)
    n_predicted, n_actual = Counter(predicted), Counter(targets)
    precision = [hits[c] / max(1, n_predicted[c]) for c in range(n_classes)]
    recall = [hits[c] / max(1, n_actual[c]) for c in range(n_classes)]
    f1 = [2 * p * r / max(1e-15, p + r) for p, r in zip(precision, recall)]
    present = n_predicted.keys() | n_actual.keys()  # as sklearn: a class in neither has no F1
    return {"loss": -log_likelihood / n, "accuracy": hits.total() / n,
            "brier": brier, "calibration_error": calibration_error,
            "macro_f1": sum(f1[c] for c in present) / len(present), "per_class_f1": f1,
            "per_class_precision": precision, "per_class_recall": recall}


def calibration_table(probs, targets, bins=10):
    """(mean confidence, accuracy, rows) per bin of confidence, the predicted class's probability.

    Bins without rows are left out.
    """
    groups = defaultdict(list)
    for row, target in zip(probs, targets):
        predicted = argmax(row)
        confidence = row[predicted]
        groups[min(int(confidence * bins), bins - 1)].append((confidence, predicted == target))
    return [(math.fsum(c for c, _ in group) / len(group), sum(hit for _, hit in group) / len(group),
             len(group)) for _, group in sorted(groups.items())]


def regression_metrics(predictions, targets, scale=1.0):
    """RMSE and MAE are in the targets' units; the loss is measured in units of `scale`."""
    n = len(targets)
    errors = [p - t for p, t in zip(predictions, targets)]
    mse = dot(errors, errors) / n
    _, target_std = mean_and_std(targets)
    return {"loss": mse / scale ** 2, "rmse": math.sqrt(mse),
            "mae": math.fsum(map(abs, errors)) / n,
            "r2": 1.0 - mse / max(target_std ** 2, 1e-15)}
