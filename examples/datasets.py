"""Loaders for the example datasets. Fetch the files with `python -m examples.download_data`."""
import csv
import gzip
import random
import sys

from plaingrad.data import build_dataset

ADULT_CLASSES = ["<=50K", ">50K"]
ADULT_NUMERIC = [0, 2, 4, 10, 11, 12]
ADULT_CATEGORICAL = [1, 3, 5, 6, 7, 8, 9, 13]

COVERTYPE_CLASSES = ["Spruce/Fir", "Lodgepole Pine", "Ponderosa Pine", "Cottonwood/Willow",
                     "Aspen", "Douglas-fir", "Krummholz"]

BIKE_NUMERIC = ["temp", "atemp", "hum", "windspeed"]
BIKE_CATEGORICAL = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]


def load_adult(path="data/adult.data", max_rows=None):
    with open(path, newline="", encoding="utf-8") as file:
        rows = [[value.strip().replace("?", "Unknown") for value in row]
                for row in csv.reader(file) if len(row) == 15]
    return build_dataset(_sample(rows, max_rows),
                         numeric=lambda row: [float(row[c]) for c in ADULT_NUMERIC],
                         categorical=lambda row: [row[c] for c in ADULT_CATEGORICAL],
                         target=lambda row: ADULT_CLASSES.index(row[14].rstrip(".")),
                         class_names=ADULT_CLASSES,
                         log_columns=(3, 4))  # capital gain and loss


def load_covertype(path="data/covtype.data.gz", max_rows=None):
    """The one-hot wilderness (4) and soil (40) columns become two categorical columns."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as file:
        lines = [line for line in file if line[0].isdigit()]
    # Sampling picks by position only, so sampling lines first parses just the rows kept.
    return build_dataset(map(_parse_covertype, _sample(lines, max_rows)),
                         numeric=lambda row: list(map(float, row[0])),
                         categorical=lambda row: row[1:3],
                         target=lambda row: row[3],
                         class_names=COVERTYPE_CLASSES)


def load_bike_sharing(path="data/hour.csv", max_rows=None):
    """Predict hourly rentals. Skips `casual` and `registered`, which add up to the answer."""
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return build_dataset(_sample(rows, max_rows),
                         numeric=lambda row: [float(row[name]) for name in BIKE_NUMERIC],
                         categorical=lambda row: [int(row[name]) for name in BIKE_CATEGORICAL],
                         target=lambda row: float(row["cnt"]))


def load_synthetic(n_rows, seed=2026):
    """A nonlinear rule over 8 uniform features."""
    rng = random.Random(seed)
    rows = [[rng.uniform(-1.0, 1.0) for _ in range(8)] for _ in range(n_rows)]

    def target(x):
        return int(1.25 * x[0] - 0.95 * x[1] + 0.85 * x[2] * x[3] - 0.65 * x[4] ** 2
                   + 0.55 * x[5] + 0.45 * x[6] * x[7] > 0)

    return build_dataset(rows, numeric=list, target=target, class_names=["below", "above"])


def load_breast_cancer():
    try:
        from sklearn.datasets import load_breast_cancer as load
    except ImportError:
        sys.exit("This dataset needs scikit-learn: pip install scikit-learn")
    raw = load()
    return build_dataset(zip(raw.data.tolist(), raw.target.tolist()),
                         numeric=lambda row: row[0][:], target=lambda row: row[1],
                         class_names=raw.target_names.tolist())


def _sample(rows, max_rows):
    return random.Random(49).sample(rows, max_rows) if max_rows else rows


def _parse_covertype(line):
    values = list(map(int, line.split(",")))
    if len(values) != 55:
        raise ValueError(f"expected 55 columns, got {len(values)}")
    return values[:10], values[10:14].index(1), values[14:54].index(1), values[54] - 1


LOADERS = {"adult": load_adult, "covertype": load_covertype, "bike-sharing": load_bike_sharing}
