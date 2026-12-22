"""Cautious AdamW against AdamW on the same 20 bench tables as bias_checks.py (lr 0.005 and 0.01).

cautious_adam20.py TABLE SEED [EPOCHS]   one table and seed, all 4 arms in a fresh process, one JSON line
cautious_adam20.py all                  20 tables x seeds 1-3, one process at a time
cautious_adam20.py summary              per-rate table from cautious_adam20.jsonl
"""
import json, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean, median
from bench_data import load
from bias_checks import CLASS, NUMBER
from cautious_adam import Cautious, check
from puregrad import DeepTabularNet, evaluate, train
from puregrad.training import trainer
from puregrad.training.optim import Adam

HERE = Path(__file__).resolve().parent
OUT, lock = HERE / "cautious_adam20.jsonl", threading.Lock()
ARMS = [(variant, rate) for rate in (0.005, 0.01) for variant in ("adam", "cautious")]


def fit(data, seed, variant, rate, epochs):
    trainer.Adam = Cautious if variant == "cautious" else Adam  # set for every arm: the earlier bug leaked it
    classes = len(data.class_names) if data.class_names else None
    net = DeepTabularNet(len(data.train.numeric[0]), data.cardinalities, classes, width=32, depth=2,
                         target_scale=data.target_scale, seed=seed)
    start = time.perf_counter()
    history = train(net, data.train, data.val, epochs=epochs, batch_size=128, lr=rate, seed=seed, verbose=False)
    s = evaluate(net, data.test)
    return {"loss": s["loss"], "main": s.get("rmse", s.get("accuracy")),
            "val": min(h["val_loss"] for h in history), "secs_per_epoch": (time.perf_counter() - start) / len(history)}


def one(table, seed, epochs=12):
    data = load(table)
    out = {"data": table, "seed": seed, **{f"{v}_{r}": fit(data, seed, v, r, epochs) for v, r in ARMS}}
    print(json.dumps(out), flush=True)


def run_all():
    def job(args):
        r = subprocess.run([sys.executable, "-B", __file__, *map(str, args)], capture_output=True, text=True, cwd=HERE)
        with lock, open(HERE / ("cautious_adam20.err" if r.returncode else OUT.name), "a") as file:
            file.write(f"{args}: {r.stderr[-1500:]}\n" if r.returncode else r.stdout)
    done = {(r["data"], r["seed"]) for r in map(json.loads, open(OUT))} if OUT.exists() else set()
    with ThreadPoolExecutor(1) as pool:  # one process at a time (user)
        for seed in (1, 2, 3):  # a whole seed at a time, so partial results already cover every table
            list(pool.map(job, [(t, seed) for t in CLASS + NUMBER if (t, seed) not in done]))


def summary():
    rows = [json.loads(l) for l in open(OUT)]
    tables = sorted({r["data"] for r in rows})
    print(f"{len(rows)} runs, {len(tables)} tables, seeds {sorted({r['seed'] for r in rows})}")
    for rate in (0.005, 0.01):
        a, c = f"adam_{rate}", f"cautious_{rate}"
        acc, err, ratio, won, speed = [], [], [], {"class": 0, "number": 0}, []
        for t in tables:
            rs = [r for r in rows if r["data"] == t]
            mean = lambda arm, k: fmean(r[arm][k] for r in rs)
            ratio.append(mean(c, "loss") / mean(a, "loss"))
            speed.append(mean(c, "secs_per_epoch") / mean(a, "secs_per_epoch"))
            if t in CLASS:
                acc.append(100 * (mean(c, "main") - mean(a, "main"))); won["class"] += mean(c, "main") > mean(a, "main")
            else:
                err.append(100 * (mean(c, "main") / mean(a, "main") - 1)); won["number"] += mean(c, "main") < mean(a, "main")
        print(f"lr {rate}: test loss vs Adam median {100 * (median(ratio) - 1):+.1f}% (lower on {sum(x < 1 for x in ratio)}/{len(ratio)}) | "
              f"accuracy median {median(acc):+.2f} points, better on {won['class']}/{len(acc)} | "
              f"rmse median {median(err):+.1f}%, better on {won['number']}/{len(err)} | time per epoch x{median(speed):.2f}")


if __name__ == "__main__":
    check()
    if sys.argv[1] == "all": run_all()
    elif sys.argv[1] == "summary": summary()
    else: one(sys.argv[1], int(sys.argv[2]), *map(int, sys.argv[3:]))
