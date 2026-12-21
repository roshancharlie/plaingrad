"""Compare autodiff gradients with finite differences."""
import random


def gradient_check(params, compute_loss, samples=40, eps=1e-6, seed=3):
    """compute_loss() must rebuild and return the loss Tensor from the current weights."""
    compute_loss().backward()
    entries = [(param, r, c) for param in params
               for r in range(param.tensor.shape[0]) for c in range(param.tensor.shape[1])]
    checked = random.Random(seed).sample(entries, min(samples, len(entries)))

    error_by_kind = {}
    for param, r, c in checked:
        slope = _numeric_slope(param.tensor.data[r], c, compute_loss, eps)
        error = abs(slope - param.tensor.grad[r][c])
        error_by_kind[param.kind] = max(error_by_kind.get(param.kind, 0.0), error)
    return {"checked": len(checked), "max_abs_error": max(error_by_kind.values()),
            "by_kind": error_by_kind}


def _numeric_slope(row, c, compute_loss, eps):
    original = row[c]
    losses = []
    for value in (original + eps, original - eps):
        row[c] = value
        losses.append(compute_loss().data[0][0])
    row[c] = original
    return (losses[0] - losses[1]) / (2 * eps)
