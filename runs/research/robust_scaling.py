"""Do heavy-tailed numeric columns hurt? Standard scaling vs smooth clipping vs a quantile-to-normal map.

robust_scaling.py job NAME SEED ARM   train one arm (base, clip or quantile) and print one JSON line
robust_scaling.py all                 every table, seed and arm, 1 process at a time, one seed at a time
"""
import json, math, os, subprocess, sys, threading
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import NormalDist
from bench_data import load
from bench_fetch import TABLES
from puregrad import DeepTabularNet, evaluate, train

HERE = Path(__file__).resolve().parent
OUT, ERR, lock = HERE / "robust_scaling.jsonl", HERE / "robust_scaling.err", threading.Lock()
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
    print(json.dumps({"data": name, "seed": seed, "arm": arm, "task": TABLES[name][0], "max_abs_scaled": extreme,
                      "loss": s["loss"], "main": s.get("rmse", s.get("accuracy"))}), flush=True)


def run_all():
    def one(args):
        r = subprocess.run([sys.executable, "-B", __file__, "job", *map(str, args)], capture_output=True, text=True)
        with lock:
            if r.returncode:
                with open(ERR, "a") as file: file.write(f"{args}: {r.stderr[-1500:]}\n")
            else:
                with open(OUT, "a") as file: file.write(r.stdout)
    done = {(r["data"], r["seed"], r["arm"]) for r in map(json.loads, open(OUT))} if OUT.exists() else set()
    with ThreadPoolExecutor(1) as pool:  # one job at a time (user); each job is its own process, so no state is shared between arms
        for seed in (1, 2, 3):  # a whole seed at a time, so partial results already cover every table
            list(pool.map(one, [(n, seed, a) for n in TABLES for a in ARMS if (n, seed, a) not in done]))


if __name__ == "__main__":
    if sys.argv[1] == "all":
        run_all()
    else:
        job(sys.argv[2], int(sys.argv[3]), sys.argv[4])
