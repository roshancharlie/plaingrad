"""Helpers for matrices stored as lists of rows."""
import math
from itertools import chain
from operator import add, mul

dot = math.sumprod


def zeros(rows, cols):
    return [[0.0] * cols for _ in range(rows)]


def add_rows(a, b):
    return [list(map(add, row_a, row_b)) for row_a, row_b in zip(a, b)]


def multiply_rows(a, b):
    """Elementwise product."""
    return [list(map(mul, row_a, row_b)) for row_a, row_b in zip(a, b)]


def dot_products(rows, columns):
    """Matrix product, with the right-hand side given as columns."""
    return [[dot(row, column) for column in columns] for row in rows]


def column_sums(rows):
    return [math.fsum(column) for column in zip(*rows)]


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def flatten(rows):
    return list(chain.from_iterable(rows))


def l2_norm(rows):
    return math.sqrt(math.fsum(dot(row, row) for row in rows))


def mean_and_std(values):
    mean = math.fsum(values) / len(values)
    return mean, math.sqrt(math.fsum((v - mean) ** 2 for v in values) / len(values))
