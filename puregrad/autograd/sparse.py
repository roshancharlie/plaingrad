"""Exact kernels that skip zero inputs, e.g. in one-hot encoded tables."""
from typing import NamedTuple

from .matrix import dot


class SparseRow(NamedTuple):
    indices: tuple
    values: tuple


def is_sparse(rows):
    return isinstance(rows[0], SparseRow)


def to_sparse(rows):
    sparse = []
    for row in rows:
        indices = tuple(i for i, value in enumerate(row) if value)
        sparse.append(SparseRow(indices, tuple(row[i] for i in indices)))
    return sparse


def density(rows, sample=2000):
    """Share of non-zero values in the first `sample` rows."""
    values = [value for row in rows[:sample] for value in row]
    return sum(map(bool, values)) / max(1, len(values))


def sparse_linear(rows, weight, bias):
    out = []
    for indices, values in rows:
        columns = zip(*[weight[i] for i in indices])
        out.append([dot(values, column) + b for column, b in zip(columns, bias)]
                   if indices else list(bias))
    return out


def sparse_weight_grad(rows, upstream, n_features):
    """rows^T @ upstream, reading only the rows where each feature is non-zero."""
    touched = [([], []) for _ in range(n_features)]
    for row, up in zip(rows, upstream):
        for i, value in zip(*row):
            touched[i][0].append(value)
            touched[i][1].append(up)
    n_out = len(upstream[0])
    return [[dot(values, column) for column in zip(*ups)] if values else [0.0] * n_out
            for values, ups in touched]
