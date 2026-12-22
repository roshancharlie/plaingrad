"""Exact kernels that skip zero inputs, e.g. in one-hot encoded tables."""
from itertools import compress
from typing import NamedTuple

from .matrix import dot


class SparseRow(NamedTuple):
    indices: tuple
    values: tuple


def is_sparse(rows):
    return isinstance(rows[0], SparseRow)


def to_sparse(rows):
    # compress() keeps the entries whose row value is non-zero, looping in C.
    return [SparseRow(tuple(compress(range(len(row)), row)), tuple(compress(row, row)))
            for row in rows]


def density(rows, sample=2000):
    """Share of non-zero values in the first `sample` rows."""
    values = [value for row in rows[:sample] for value in row]
    return sum(map(bool, values)) / max(1, len(values))


def sparse_linear(rows, weight, bias=None):
    """rows @ weight (+ bias), reading only the weight rows of non-zero inputs."""
    empty = [0.0] * len(weight[0]) if bias is None else bias
    out = []
    for indices, values in rows:
        if not indices:
            out.append(list(empty))
            continue
        columns = zip(*[weight[i] for i in indices])
        if bias is None:
            out.append([dot(values, column) for column in columns])
        else:
            out.append([dot(values, column) + b for column, b in zip(columns, bias)])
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
