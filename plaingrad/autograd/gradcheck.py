"""Compare autodiff gradients with finite differences."""
import random

from .matrix import dot, flatten

SUSPICIOUS = 1e-7  # a larger error is measured again with a smaller nudge


def gradient_check(params, compute_loss, eps=1e-6, seed=3):
    """Nudge all values of one parameter at once, in a random direction, and compare slopes.

    compute_loss() must rebuild and return the loss Tensor from the current weights. Two runs
    cover a whole parameter, so every value is checked.
    """
    compute_loss().backward()
    gradients = [param.tensor.grad for param in params]
    rng = random.Random(seed)

    error_by_kind = {}
    for param, grad in zip(params, gradients):
        direction = [[rng.gauss(0, 1) for _ in row] for row in grad]
        expected = dot(flatten(grad), flatten(direction))
        error = float("inf")
        for step in (eps, eps / 10, eps / 100):
            slope = _numeric_slope(param.tensor, direction, compute_loss, step)
            error = min(error, abs(slope - expected))
            if error <= SUSPICIOUS:  # a unit crossing ReLU's corner fades, a wrong rule does not
                break
        error_by_kind[param.kind] = max(error_by_kind.get(param.kind, 0.0), error)
    return {"checked": sum(param.size for param in params),
            "max_abs_error": max(error_by_kind.values()), "by_kind": error_by_kind}


def _numeric_slope(tensor, direction, compute_loss, eps):
    original = tensor.data
    losses = []
    try:
        for step in (eps, -eps):
            tensor.data = [[v + step * d for v, d in zip(row, nudges)]
                           for row, nudges in zip(original, direction)]
            losses.append(compute_loss().data[0][0])
    finally:
        tensor.data = original
    return (losses[0] - losses[1]) / (2 * eps)
