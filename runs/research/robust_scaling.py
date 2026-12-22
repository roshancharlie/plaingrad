"""Do heavy-tailed numeric columns hurt? Standard scaling vs smooth clipping vs a quantile-to-normal map.

robust_scaling.py job NAME SEED ARM   train one arm (base, clip or quantile) and print one JSON line
robust_scaling.py all                 every table, seed and arm, a fresh process per job, CAP at a time (default 1), one seed at a time
"""
import json, math, os, sys
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import NormalDist
from bench_data import load, read_results, run_jobs
from bench_fetch import TABLES
from puregrad import DeepTabularNet, evaluate, train

HERE = Path(__file__).resolve().parent
OUT = HERE / "robust_scaling.jsonl"
ARMS, EPOCHS = ("base", "clip", "quantile"), int(os.environ.get("EPOCHS", 12))


def smooth_clip(x):  # RealMLP (arXiv 2407.04491): about x near 0, tends to +-3
    return x / math.sqrt(1 + (x / 3) ** 2)


def quantile_maps(train_rows):
    """Per column: x -> normal score of its rank among the training values (fit on train only)."""
    inv = NormalDist().inv_cdf
    maps = []
    for column in zip(*train_rows):
        values, n = sorted(column), len(column)
        def to_normal(x, values=values, n=n):
            rank = (bisect_left(values, x) + bisect_right(values, x)) / 2  # ties share the middle rank
            return inv(min(max(rank / n, 0.5 / n), 1 - 0.5 / n))
        maps.append(to_normal)
    return maps


def transform(data, arm):
    if arm == "base" or not data.train.numeric or not data.train.numeric[0]:
        return data
    if arm == "clip":
        f = lambda rows: [[smooth_clip(x) for x in row] for row in rows]
    else:
        maps = quantile_maps(data.train.numeric)
        f = lambda rows: [[m(x) for m, x in zip(maps, row)] for row in rows]
    return data._replace(**{part: getattr(data, part)._replace(numeric=f(getattr(data, part).numeric))
                            for part in ("train", "val", "test")})


def job(name, seed, arm):
    data = load(name)
    extreme = max((abs(x) for row in data.train.numeric for x in row), default=0.0)
    data = transform(data, arm)
    classes = len(data.class_names) if data.class_names else None
    net = DeepTabularNet(len(data.train.numeric[0]), data.cardinalities, classes, width=32, depth=2,
                         target_scale=data.target_scale, seed=seed)
    train(net, data.train, data.val, epochs=EPOCHS, batch_size=128, seed=seed, verbose=False)
    s = evaluate(net, data.test)
    print(json.dumps({"data": name, "seed": seed, "arm": arm, "task": TABLES[name][0], "max_abs_scaled": extreme, "epochs": EPOCHS,
                      "loss": s["loss"], "main": s.get("rmse", s.get("accuracy"))}), flush=True)


def run_all():
    # rows from before "epochs" was recorded used the default 12; never mix epoch counts in one results file
    old = {r.get("epochs", 12) for r in read_results(OUT, "data", "seed", "arm")}
    assert old <= {EPOCHS}, f"{OUT.name} holds runs with {old} epochs, not {EPOCHS}"
    run_jobs(Path(__file__), OUT, ("data", "seed", "arm"), [[(n, seed, a) for n in TABLES for a in ARMS] for seed in (1, 2, 3)], prefix=("job",))


if __name__ == "__main__":
    if sys.argv[1] == "all":
        run_all()
    else:
        job(sys.argv[2], int(sys.argv[3]), sys.argv[4])
