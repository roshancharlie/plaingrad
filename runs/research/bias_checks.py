"""Which of Grinsztajn et al. 2022's tabular biases costs DeepTabularNet most? (arXiv 2207.08815)

bias_checks.py TABLE SEED   one table and seed: base, noise, rotated and steps arms, one JSON line
bias_checks.py all          the first 10 classification and 10 regression bench tables, seeds 1-3, 3 at a time
bias_checks.py summary      the per-arm table from bias_checks.jsonl
"""
import json, os, random, subprocess, sys, threading
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean, median
from bench_data import load
from bench_fetch import TABLES
from puregrad import DeepTabularNet, evaluate, train

HERE = Path(__file__).resolve().parent
OUT, lock = HERE / "bias_checks.jsonl", threading.Lock()
CLASS = sorted(n for n, v in TABLES.items() if v[0] == "class")[:10]
NUMBER = sorted(n for n, v in TABLES.items() if v[0] == "number")[:10]
ARMS = ("noise", "rotated", "steps")


def with_numeric(data, change):
    """The same dataset with change(row) applied to every numeric row of every split."""
    return data._replace(**{part: getattr(data, part)._replace(numeric=[change(r) for r in getattr(data, part).numeric])
                            for part in ("train", "val", "test")})


def orthogonal(n, rng):
    """A random n x n orthogonal matrix: Gram-Schmidt on Gaussian vectors."""
    basis = []
    while len(basis) < n:
        v = [rng.gauss(0, 1) for _ in range(n)]
        for b in basis:
            d = sum(x * y for x, y in zip(v, b))
            v = [x - d * y for x, y in zip(v, b)]
        norm = sum(x * x for x in v) ** 0.5
        if norm > 1e-8:
            basis.append([x / norm for x in v])
    return basis


def arm(data, name, seed, table):
    n = len(data.train.numeric[0])
    rng = random.Random(f"{table}-{seed}-{name}")
    if name == "noise":
        k = max(4, n)
        return with_numeric(data, lambda row: row + [rng.gauss(0, 1) for _ in range(k)])
    if n == 0:
        return None  # no numeric columns to rotate or bin
    if name == "rotated":
        q = orthogonal(n, rng)
        return with_numeric(data, lambda row: [sum(x * w for x, w in zip(row, column)) for column in q])
    edges = [[sorted(col)[int(len(col) * i / 8)] for i in range(1, 8)] for col in zip(*data.train.numeric)]
    def steps(row):  # 8 quantile bins per number, one-hot, beside the number itself
        out = list(row)
        for x, e in zip(row, edges):
            hot = [0.0] * 8; hot[bisect_right(e, x)] = 1.0; out += hot
        return out
    return with_numeric(data, steps)


def fit(data, seed):
    classes = len(data.class_names) if data.class_names else None
    net = DeepTabularNet(len(data.train.numeric[0]), data.cardinalities, classes, width=32, depth=2,
                         target_scale=data.target_scale, seed=seed)
    train(net, data.train, data.val, epochs=12, batch_size=128, seed=seed, verbose=False)
    s = evaluate(net, data.test)
    return {"loss": s["loss"], "main": s.get("rmse", s.get("accuracy"))}


def one(table, seed):
    data = load(table)
    out = {"data": table, "seed": seed, "numeric": len(data.train.numeric[0]), "base": fit(data, seed)}
    for name in ARMS:
        changed = arm(data, name, seed, table)
        out[name] = fit(changed, seed) if changed else None
    print(json.dumps(out), flush=True)


def run_all():
    def job(args):
        r = subprocess.run([sys.executable, "-B", __file__, *map(str, args)], capture_output=True, text=True, cwd=HERE)
        if r.returncode:
            with lock, open(HERE / "bias_checks.err", "a") as file:
                file.write(f"{args}: {r.stderr[-1500:]}\n")
            return
        with lock, open(OUT, "a") as file:
            file.write(r.stdout)
    done = {(r["data"], r["seed"]) for r in map(json.loads, open(OUT))} if OUT.exists() else set()
    with ThreadPoolExecutor(int(os.environ.get("CAP", 3))) as pool:
        for seed in (1, 2, 3):  # a whole seed at a time, so partial results already cover every table
            list(pool.map(job, [(t, seed) for t in CLASS + NUMBER if (t, seed) not in done]))


def summary():
    rows = [json.loads(l) for l in open(OUT)]
    tables = sorted({r["data"] for r in rows})
    print(f"{len(rows)} runs, {len(tables)} tables, seeds {sorted({r['seed'] for r in rows})}")
    for name in ARMS:
        acc, err, ratio, hurt = [], [], [], 0
        for t in tables:
            rs = [r for r in rows if r["data"] == t and r[name]]
            if not rs: continue
            base = {k: fmean(r["base"][k] for r in rs) for k in ("loss", "main")}
            new = {k: fmean(r[name][k] for r in rs) for k in ("loss", "main")}
            ratio.append(new["loss"] / base["loss"])
            if TABLES[t][0] == "class":
                acc.append(100 * (new["main"] - base["main"])); hurt += new["main"] < base["main"]
            else:
                err.append(100 * (new["main"] / base["main"] - 1)); hurt += new["main"] > base["main"]
        n = len(acc) + len(err)
        print(f"{name:8} test loss vs base median {100 * (median(ratio) - 1):+.1f}% (mean {100 * (fmean(ratio) - 1):+.1f}%) | "
              f"accuracy mean {fmean(acc):+.2f} median {median(acc):+.2f} points ({len(acc)} tables) | "
              f"rmse mean {fmean(err):+.1f}% median {median(err):+.1f}% ({len(err)} tables) | score worse on {hurt}/{n}")


if __name__ == "__main__":
    if sys.argv[1] == "all": run_all()
    elif sys.argv[1] == "summary": summary()
    else: one(sys.argv[1], int(sys.argv[2]))
