"""Dataset loaders producing (numeric rows, categorical index columns, class ids).

Categorical vocabularies and numeric scaling are fitted on training rows only.
Unseen categories map to a reserved index 0 ("unknown").
"""
from __future__ import annotations

import csv
import gzip
import math
import random


def _split(rows, seed, val_frac, test_frac):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    n = len(rows)
    n_test, n_val = int(n * test_frac), int(n * val_frac)
    return rows[n_test + n_val:], rows[n_test:n_test + n_val], rows[:n_test]


def _encode(train, val, test, numeric_fn, categorical_fn, target_fn, log_cols=()):
    tr_num = [numeric_fn(r) for r in train]
    k = len(tr_num[0]) if tr_num else 0
    for j in log_cols:  # heavy-tailed columns: signed log1p
        for rows in (tr_num,):
            for row in rows:
                row[j] = math.copysign(math.log1p(abs(row[j])), row[j])
    means = [math.fsum(r[j] for r in tr_num) / len(tr_num) for j in range(k)]
    stds = [math.sqrt(math.fsum((r[j] - means[j]) ** 2 for r in tr_num) / len(tr_num)) or 1.0
            for j in range(k)]
    tr_cat = [categorical_fn(r) for r in train]
    n_cat = len(tr_cat[0]) if tr_cat else 0
    vocabs = [{v: i + 1 for i, v in enumerate(sorted({r[j] for r in tr_cat}))} for j in range(n_cat)]

    def enc(rows, num=None):
        num = num if num is not None else [numeric_fn(r) for r in rows]
        if num is not tr_num:
            for row in num:
                for j in log_cols:
                    row[j] = math.copysign(math.log1p(abs(row[j])), row[j])
        num = [[(v - m) / s for v, m, s in zip(row, means, stds)] for row in num]
        cats = [categorical_fn(r) for r in rows]
        cols = [[vocabs[j].get(c[j], 0) for c in cats] for j in range(n_cat)]
        return num, cols, [target_fn(r) for r in rows]

    cards = [len(v) + 1 for v in vocabs]
    return enc(train, tr_num), enc(val), enc(test), cards


ADULT_NUMERIC = [0, 2, 4, 10, 11, 12]
ADULT_CATEGORICAL = [1, 3, 5, 6, 7, 8, 9, 13]


def load_adult(path, seed=42, val_frac=0.1, test_frac=0.2):
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.reader(fh, skipinitialspace=True):
            if len(r) == 15 and r[14].strip().rstrip(".") in (">50K", "<=50K"):
                rows.append([v.strip() for v in r])
    # Same shuffle/split convention as the v2 benchmark: test = last 20% is
    # replaced by a seeded split here; val carved from the training part.
    train, val, test = _split(rows, seed, val_frac, test_frac)
    data = _encode(train, val, test,
                   lambda r: [float(r[c]) for c in ADULT_NUMERIC],
                   lambda r: [r[c] if r[c] != "?" else "Unknown" for c in ADULT_CATEGORICAL],
                   lambda r: 1 if r[14].rstrip(".") == ">50K" else 0,
                   log_cols=(3, 4))  # capital_gain, capital_loss
    return (*data, 2, ["<=50K", ">50K"])


COVTYPE_NAMES = ["Spruce/Fir", "Lodgepole Pine", "Ponderosa Pine", "Cottonwood/Willow",
                 "Aspen", "Douglas-fir", "Krummholz"]


def load_covertype(path, seed=42, val_frac=0.1, test_frac=0.2, max_rows=None):
    """UCI Covertype: 10 numeric columns, wilderness (4 one-hot) and soil (40 one-hot)
    are collapsed into two categorical columns for embeddings. Classes 1-7 -> 0-6."""
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with opener(path, "rt") as fh:
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) != 55 or not parts[0].lstrip("-").isdigit():
                continue  # skips a header row if present
            v = list(map(int, parts))
            rows.append((v[:10], v[10:14].index(1) if 1 in v[10:14] else -1,
                         v[14:54].index(1) if 1 in v[14:54] else -1, v[54] - 1))
    if max_rows:
        random.Random(seed + 7).shuffle(rows)
        rows = rows[:max_rows]
    train, val, test = _split(rows, seed, val_frac, test_frac)
    data = _encode(train, val, test,
                   lambda r: [float(x) for x in r[0]],
                   lambda r: [r[1], r[2]],
                   lambda r: r[3])
    return (*data, 7, COVTYPE_NAMES)
