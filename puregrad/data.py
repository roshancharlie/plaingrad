"""Split, scale and encode tables. Everything is fitted on training rows only."""
import math
import random
from typing import NamedTuple

from .matrix import mean_and_std


class Split(NamedTuple):
    numeric: list      # rows of floats, or None
    categorical: list  # columns of category indices; 0 means "unknown"
    targets: list      # class ids

    def take(self, ids):
        return Split(self.numeric and [self.numeric[i] for i in ids],
                     [[column[i] for i in ids] for column in self.categorical],
                     [self.targets[i] for i in ids])

    def head(self, n):
        return self.take(range(min(n, len(self.targets))))

    def one_hot(self, cardinalities):
        """Dense rows with each category index expanded into 0/1 columns."""
        rows = [row[:] for row in self.numeric]
        for column, size in zip(self.categorical, cardinalities):
            for row, index in zip(rows, column):
                row.extend(float(i == index) for i in range(size))
        return rows


class Dataset(NamedTuple):
    train: Split
    val: Split
    test: Split
    cardinalities: list  # number of categories per categorical column
    class_names: list


def build_dataset(rows, numeric, target, class_names, categorical=lambda row: [],
                  log_columns=(), seed=42, val_frac=0.1, test_frac=0.2):
    """Shuffle, split and encode raw rows of any table.

    numeric, categorical and target are functions that read their values from one row.
    log_columns are positions of heavy-tailed numeric columns.
    """
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    n_test, n_val = int(len(rows) * test_frac), int(len(rows) * val_frac)
    test, val, train = rows[:n_test], rows[n_test:n_test + n_val], rows[n_test + n_val:]

    def read_numeric(row):
        values = numeric(row)
        for j in log_columns:
            values[j] = math.copysign(math.log1p(abs(values[j])), values[j])
        return values

    scales = [mean_and_std(column) for column in zip(*map(read_numeric, train))]
    vocabularies = [{value: i for i, value in enumerate(sorted(set(column)), start=1)}
                    for column in zip(*map(categorical, train))]

    def encode(part):
        return Split([[(v - mean) / (std or 1.0)
                       for v, (mean, std) in zip(read_numeric(row), scales)] for row in part],
                     [[vocabulary.get(value, 0) for value in column] for vocabulary, column
                      in zip(vocabularies, zip(*map(categorical, part)))],
                     list(map(target, part)))

    return Dataset(encode(train), encode(val), encode(test),
                   [len(vocabulary) + 1 for vocabulary in vocabularies], class_names)
