"""The slowest loops of plaingrad in plain Python, compiled to machine code by Codon."""
import math


def matmul(rows: list[list[float]], weight: list[list[float]]) -> list[list[float]]:
    """rows @ weight, skipping zero inputs."""
    n_out = len(weight[0])
    out = [[0.0] * n_out for _ in rows]
    for row, total in zip(rows, out):
        for value, weights in zip(row, weight):
            if value != 0.0:
                for j in range(n_out):
                    total[j] += value * weights[j]
    return out


def linear(rows: list[list[float]], weight: list[list[float]], bias: list[float]
           ) -> list[list[float]]:
    """rows @ weight + bias"""
    out = matmul(rows, weight)
    for total in out:
        for j in range(len(bias)):
            total[j] += bias[j]
    return out


def matmul_transposed(rows: list[list[float]], weight: list[list[float]]) -> list[list[float]]:
    """rows @ weight^T"""
    return matmul(rows, [[row[j] for row in weight] for j in range(len(weight[0]))])


def transposed_matmul(rows: list[list[float]], upstream: list[list[float]]) -> list[list[float]]:
    """rows^T @ upstream, skipping zero inputs."""
    n_out = len(upstream[0])
    out = [[0.0] * n_out for _ in rows[0]]
    for row, up in zip(rows, upstream):
        for value, total in zip(row, out):
            if value != 0.0:
                for j in range(n_out):
                    total[j] += value * up[j]
    return out


def adam_update(weights: list[list[float]], grads: list[list[float]], means: list[list[float]],
                variances: list[list[float]], beta1: float, beta2: float, eps: float,
                step_size: float, correction: float, grad_scale: float, l2: float, shrink: float
                ) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    """The new (weights, means, variances); same formula as Adam._update_row."""
    for w, g, m, v in zip(weights, grads, means, variances):  # copies: Codon converts arguments
        for j in range(len(w)):
            grad = g[j] * grad_scale + l2 * w[j]
            m[j] = beta1 * m[j] + (1.0 - beta1) * grad
            v[j] = beta2 * v[j] + (1.0 - beta2) * grad * grad
            w[j] -= step_size * m[j] / (math.sqrt(v[j] * correction) + eps) + shrink * w[j]
    return weights, means, variances
