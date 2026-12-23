"""Differentiable operations on Tensors."""
import math
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

from .matrix import add_rows, column_sums, dot, dot_products, multiply_rows, zeros
from .sparse import density, is_sparse, sparse_linear, sparse_weight_grad, to_sparse
from .tensor import Tensor


SPARSE_BELOW = 0.65  # share of non-zero values, for very wide outputs


def sparse_below(n_outputs):
    """Skipping zeros is faster below this share; fitted to benchmarks/benchmark_sparse.py."""
    return SPARSE_BELOW * (n_outputs - 2) / (n_outputs + 6)


def _sparse_if_mostly_zero(rows, n_outputs):
    """ReLU zeroes about half its outputs and their gradients; the sparse kernels give
    identical results with fewer multiplications."""
    if not is_sparse(rows) and density(rows, sample=16) < sparse_below(n_outputs):
        return to_sparse(rows)
    return rows


def linear(x, weight, bias):
    """x @ weight + bias"""
    w, b = weight.data, bias.data[0]
    if x.shape[1] not in (None, len(w)) or bias.shape != (1, len(w[0])):
        raise ValueError(f"linear shape mismatch: {x.shape} @ {weight.shape} + {bias.shape}")

    rows = _sparse_if_mostly_zero(x.data, len(b))  # a copy: other ops read dense x.data
    if is_sparse(rows):
        out = sparse_linear(rows, w, b)
    else:
        columns = list(zip(*w))
        out = [[dot(row, column) + bv for column, bv in zip(columns, b)] for row in rows]

    def x_grad(u):
        if len(w[0]) == 1:  # faster than dot() for one output
            return [[g * wv for (wv,) in w] for (g,) in u]
        u = _sparse_if_mostly_zero(u, len(w))
        if is_sparse(u):
            return sparse_linear(u, list(zip(*w)))  # u @ w^T
        return dot_products(u, w)

    def weight_grad(u):
        if is_sparse(rows):
            return sparse_weight_grad(rows, u, len(w))
        u = _sparse_if_mostly_zero(u, len(w))
        if is_sparse(u):
            return list(map(list, zip(*sparse_weight_grad(u, rows, len(w[0])))))  # (u^T @ x)^T
        return dot_products(zip(*rows), list(zip(*u)))

    return Tensor.from_op(out, (x, weight, bias),
                          (x_grad, weight_grad, lambda u: [column_sums(u)]))


def add(a, b):
    if a.shape != b.shape:
        raise ValueError(f"add shape mismatch: {a.shape} vs {b.shape}")
    return Tensor.from_op(add_rows(a.data, b.data), (a, b), (lambda u: u, lambda u: u))


def concat(tensors):
    """Join tensors side by side."""
    grad_fns, start = [], 0
    for tensor in tensors:
        stop = start + tensor.shape[1]
        grad_fns.append(lambda u, part=slice(start, stop): [row[part] for row in u])
        start = stop
    rows = [sum(parts, []) for parts in zip(*(tensor.data for tensor in tensors))]
    return Tensor.from_op(rows, tuple(tensors), grad_fns)


def embedding(indices, table):
    """One learned row of `table` per index."""
    def table_grad(u):
        grad = zeros(*table.shape)
        for i, row in zip(indices, u):
            grad[i] = [g + v for g, v in zip(grad[i], row)]
        return grad

    return Tensor.from_op([table.data[i] for i in indices], (table,), (table_grad,))


def dropout(x, p, rngs):
    """Inverted dropout: survivors are scaled up. rngs holds one generator per row."""
    if p <= 0.0:
        return x
    keep = 1.0 / (1.0 - p)
    mask = [[keep if rng.random() >= p else 0.0 for _ in row]
            for row, rng in zip(x.data, rngs)]
    return Tensor.from_op(multiply_rows(x.data, mask), (x,), (lambda u: multiply_rows(u, mask),))


def layer_norm(x, gain, shift, eps=1e-5):
    g, s = gain.data[0], shift.data[0]
    n = len(g)
    normed, inverse_stds = [], []
    for row in x.data:
        mean = math.fsum(row) / n
        centered = [v - mean for v in row]
        inverse_std = 1.0 / math.sqrt(dot(centered, centered) / n + eps)
        normed.append([v * inverse_std for v in centered])
        inverse_stds.append(inverse_std)
    out = [[v * gv + sv for v, gv, sv in zip(row, g, s)] for row in normed]

    def x_grad(u):
        grads = []
        for row, inverse_std, up in zip(normed, inverse_stds, u):
            d = [uv * gv for uv, gv in zip(up, g)]
            mean = math.fsum(d) / n
            projection = dot(d, row) / n
            grads.append([inverse_std * (dv - mean - v * projection) for dv, v in zip(d, row)])
        return grads

    def gain_grad(u):
        return [[dot(column, up) for column, up in zip(zip(*normed), zip(*u))]]

    return Tensor.from_op(out, (x, gain, shift),
                          (x_grad, gain_grad, lambda u: [column_sums(u)]))


class Activation(NamedTuple):
    forward: Callable  # inputs -> outputs
    slope: Callable    # (inputs, outputs) -> derivatives


def _relu(row, leak=0.0):
    return [v if v > 0.0 else leak * v for v in row]


def _relu_slope(row, _, leak=0.0):
    return [1.0 if v > 0.0 else leak for v in row]


def _tanh_slope(_, out):
    return [1.0 - t * t for t in out]


# tanh approximation of GELU
_GELU_SCALE, _GELU_CUBIC = math.sqrt(2.0 / math.pi), 0.044715


def _gelu_tanh(v):
    return math.tanh(_GELU_SCALE * (v + _GELU_CUBIC * v * v * v))


def _gelu(row):
    return [0.5 * v * (1.0 + _gelu_tanh(v)) for v in row]


def _gelu_slope(row, _):
    slopes = []
    for v in row:
        t = _gelu_tanh(v)
        inner_slope = _GELU_SCALE * (1.0 + 3.0 * _GELU_CUBIC * v * v)
        slopes.append(0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * inner_slope)
    return slopes


ACTIVATIONS = {
    "relu": Activation(_relu, _relu_slope),
    "leaky_relu": Activation(partial(_relu, leak=0.01), partial(_relu_slope, leak=0.01)),
    "tanh": Activation(lambda row: list(map(math.tanh, row)), _tanh_slope),
    "gelu": Activation(_gelu, _gelu_slope),
}


def activate(x, name):
    activation = ACTIVATIONS[name]
    out = [activation.forward(row) for row in x.data]

    def x_grad(u):
        return multiply_rows(map(activation.slope, x.data, out), u)

    return Tensor.from_op(out, (x,), (x_grad,))


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(max(z, -700.0))
    return e / (1.0 + e)


def softmax(row):
    """Return (probabilities, log of the summed exponentials)."""
    largest = max(row)
    exps = [math.exp(v - largest) for v in row]
    total = math.fsum(exps)
    return [e / total for e in exps], largest + math.log(total)


def binary_cross_entropy(logits, targets):
    """Mean loss for one logit per row and 0/1 targets."""
    if logits.shape != (len(targets), 1):
        raise ValueError("expected one logit per target")
    n = len(targets)
    z = [value for (value,) in logits.data]
    loss = math.fsum(max(v, 0.0) + math.log1p(math.exp(-abs(v))) - t * v
                     for v, t in zip(z, targets)) / n

    def logits_grad(u):
        scale = u[0][0] / n
        return [[(sigmoid(v) - t) * scale] for v, t in zip(z, targets)]

    return Tensor.from_op([[loss]], (logits,), (logits_grad,))


def mean_squared_error(predictions, targets):
    """Mean loss for one predicted number per row."""
    if predictions.shape != (len(targets), 1):
        raise ValueError("expected one prediction per target")
    n = len(targets)
    errors = [value - t for (value,), t in zip(predictions.data, targets)]

    def predictions_grad(u):
        return [[2.0 * error * u[0][0] / n] for error in errors]

    return Tensor.from_op([[dot(errors, errors) / n]], (predictions,), (predictions_grad,))


def softmax_cross_entropy(logits, targets, class_weights=None):
    """Mean loss over class ids, optionally weighted per class."""
    weights = [class_weights[t] if class_weights else 1.0 for t in targets]
    total_weight = sum(weights)
    probs, log_totals = zip(*map(softmax, logits.data))
    loss = sum(w * (log_total - row[t]) for w, log_total, row, t
               in zip(weights, log_totals, logits.data, targets)) / total_weight

    def logits_grad(u):
        grad = []
        for p, t, w in zip(probs, targets, weights):
            scale = w * u[0][0] / total_weight
            row = [v * scale for v in p]
            row[t] -= scale
            grad.append(row)
        return grad

    return Tensor.from_op([[loss]], (logits,), (logits_grad,))
