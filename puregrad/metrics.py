"""Classification metrics."""
import math
from collections import Counter


def classification_metrics(probs, targets):
    """probs holds one probability per class for each row; targets are class ids."""
    n, n_classes = len(targets), len(probs[0])
    predicted = [max(range(n_classes), key=row.__getitem__) for row in probs]
    log_likelihood = math.fsum(math.log(max(row[t], 1e-15)) for row, t in zip(probs, targets))

    hits = Counter(t for p, t in zip(predicted, targets) if p == t)
    n_predicted, n_actual = Counter(predicted), Counter(targets)
    precision = [hits[c] / max(1, n_predicted[c]) for c in range(n_classes)]
    recall = [hits[c] / max(1, n_actual[c]) for c in range(n_classes)]
    f1 = [2 * p * r / max(1e-15, p + r) for p, r in zip(precision, recall)]
    return {"logloss": -log_likelihood / n, "accuracy": hits.total() / n,
            "macro_f1": sum(f1) / n_classes, "per_class_f1": f1,
            "per_class_precision": precision, "per_class_recall": recall}
