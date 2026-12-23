"""Split, scale and encode tables. Everything is fitted on training rows only."""
import math
import random
from collections import Counter
from operator import itemgetter
from typing import NamedTuple

from .autograd.matrix import mean_and_std


class Split(NamedTuple):
    numeric: list      # rows of floats, or None
    categorical: list  # columns of category indices; 0 means "unknown"
    targets: list      # class ids or numbers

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
    cardinalities: list       # number of categories per categorical column
    class_names: list | None  # None for regression
    target_scale: tuple       # mean and std of the numbers to predict
    categories: list          # per categorical column, the value behind each index; None at 0


def build_dataset(rows, numeric, target, class_names=None, categorical=lambda row: [], *,
                  log_columns=(), seed=42, val_frac=0.1, test_frac=0.2):
    """Split and encode a table; numeric, categorical and target each read one row.

    Without class_names, target is a number to predict instead of a class id. A missing number
    (None or NaN) becomes its column's training mean, and each column with gaps in the training
    rows gains a 0/1 "was missing" column at the end of the numeric row. An infinite number raises
    ValueError. A missing category counts as unknown.
    """
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    if class_names is not None:  # stratify: spread each class evenly so every slice keeps its share
        spread = _class_spread(list(map(target, rows)))
        rows = [row for _, row in sorted(zip(spread, rows), key=itemgetter(0))]
    n_test, n_val = int(len(rows) * test_frac), int(len(rows) * val_frac)
    test, val, train = rows[:n_test], rows[n_test:n_test + n_val], rows[n_test + n_val:]

    def read_numeric(row):
        values = list(numeric(row))  # a copy: the caller may return the row itself
        if any(not _is_missing(v) and math.isinf(v) for v in values):
            raise ValueError(f"infinite number in a numeric column: {values}")
        for j in log_columns:  # heavy-tailed columns
            if not _is_missing(values[j]):
                values[j] = math.copysign(math.log1p(abs(values[j])), values[j])
        return values

    columns = list(zip(*map(read_numeric, train)))
    scales = [_mean_and_scale([v for v in column if not _is_missing(v)] or [0.0])
              for column in columns]
    flagged = [j for j, column in enumerate(columns) if any(map(_is_missing, column))]

    def encode_numeric(row):
        values = read_numeric(row)
        scaled = [0.0 if _is_missing(v) else (v - mean) / std  # 0.0 is the mean once scaled
                  for v, (mean, std) in zip(values, scales)]
        return scaled + [float(_is_missing(values[j])) for j in flagged]

    vocabularies = [{value: i for i, value in enumerate(
                        sorted({v for v in column if not _is_missing(v)}), start=1)}
                    for column in zip(*map(categorical, train))]

    def encode(part):
        return Split(list(map(encode_numeric, part)),
                     [[vocabulary.get(value, 0) for value in column] for vocabulary, column
                      in zip(vocabularies, zip(*map(categorical, part)))],
                     list(map(target, part)))

    target_scale = _mean_and_scale(list(map(target, train))) if class_names is None else (0.0, 1.0)
    return Dataset(encode(train), encode(val), encode(test),
                   [len(vocabulary) + 1 for vocabulary in vocabularies], class_names, target_scale,
                   [[None, *vocabulary] for vocabulary in vocabularies])


def _is_missing(value):
    return value is None or value != value  # NaN is the only value not equal to itself


def _class_spread(classes):
    """Each row's position within its class, as a fraction of the class size."""
    counts, seen = Counter(classes), Counter()
    for c in classes:
        seen[c] += 1
        yield (seen[c] - 0.5) / counts[c]


def _mean_and_scale(values):
    if min(values) == max(values):  # rounding can give a constant column a tiny std, not 0
        return values[0], 1.0
    mean, std = mean_and_std(values)
    return mean, std or 1.0
