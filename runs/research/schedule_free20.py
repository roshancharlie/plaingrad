"""Schedule-Free AdamW (arXiv 2405.15682) against puregrad's Adam on the 20 bias-check bench tables.

schedule_free20.py TABLE SEED ARM [EPOCHS]   one run in this process, one JSON line
schedule_free20.py all                       20 tables x seeds 1-3 x 3 arms, a fresh process per run, one at a time
schedule_free20.py summary                   the comparison table from schedule_free20.jsonl
"""
import json, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean, median
from bench_data import load
from bench_fetch import TABLES
from optimizers import use_schedule_free
from puregrad import DeepTabularNet, evaluate, train

HERE = Path(__file__).resolve().parent
OUT, lock = HERE / "schedule_free20.jsonl", threading.Lock()
CLASS = sorted(n for n, v in TABLES.items() if v[0] == "class")[:10]    # same tables as bias_checks.py
NUMBER = sorted(n for n, v in TABLES.items() if v[0] == "number")[:10]
ARMS = {"adam": 0.005, "sf0.0125": 0.0125, "sf0.03": 0.03}


def one(table, seed, arm, epochs=12):
    if arm != "adam":
        use_schedule_free()  # patches this process only; each run gets its own process
    data = load(table)
    classes = len(data.class_names) if data.class_names else None
    net = DeepTabularNet(len(data.train.numeric[0]), data.cardinalities, classes, width=32, depth=2,
                         target_scale=data.target_scale, seed=seed)
    history = train(net, data.train, data.val, epochs=epochs, batch_size=128, lr=ARMS[arm], seed=seed, verbose=False)
    s = evaluate(net, data.test)  # the unpatched evaluate: train() restored the best epoch's averaged weights
    print(json.dumps({"data": table, "seed": seed, "arm": arm, "loss": s["loss"], "main": s.get("rmse", s.get("accuracy")),
                      "best_val_loss": min(h["val_loss"] for h in history),
                      "epoch_seconds": fmean(h["epoch_seconds"] for h in history)}), flush=True)


def run_all():
    def job(args):
        r = subprocess.run([sys.executable, "-B", __file__, *map(str, args)], capture_output=True, text=True, cwd=HERE)
        with lock, open(HERE / "schedule_free20.err" if r.returncode else OUT, "a") as file:
            file.write(f"{args}: {r.stderr[-1500:]}\n" if r.returncode else r.stdout)
    done = {(r["data"], r["seed"], r["arm"]) for r in map(json.loads, open(OUT))} if OUT.exists() else set()
    with ThreadPoolExecutor(1) as pool:
        for seed in (1, 2, 3):  # a whole seed at a time, so partial results already cover every table
            list(pool.map(job, [(t, seed, a) for t in CLASS + NUMBER for a in ARMS if (t, seed, a) not in done]))


def summary():
    rows = [json.loads(l) for l in open(OUT)]
    print(f"{len(rows)} runs")
    for arm in ("sf0.0125", "sf0.03"):
        for kind in ("class", "number"):
            ratio, change, won, n = [], [], 0, 0
            for t in CLASS if kind == "class" else NUMBER:
                pairs = {r["seed"]: r for r in rows if r["data"] == t and r["arm"] == "adam"}
                rs = [(pairs[r["seed"]], r) for r in rows if r["data"] == t and r["arm"] == arm and r["seed"] in pairs]
                if not rs: continue
                base, new = (fmean(x[i]["main"] for x in rs) for i in (0, 1))
                bl, nl = (fmean(x[i]["loss"] for x in rs) for i in (0, 1))
                ratio.append(nl / bl); n += 1
                if kind == "class":
                    change.append(100 * (new - base)); won += new > base
                else:
                    change.append(100 * (new / base - 1)); won += new < base
            unit = "points accuracy" if kind == "class" else "% rmse"
            print(f"{arm:9} {kind:6} won {won}/{n} | {unit} mean {fmean(change):+.2f} median {median(change):+.2f} | "
                  f"test loss vs Adam median {100 * (median(ratio) - 1):+.1f}%")
    for arm in ARMS:
        print(f"{arm:9} seconds per epoch median {median(r['epoch_seconds'] for r in rows if r['arm'] == arm):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "all": run_all()
    elif sys.argv[1] == "summary": summary()
    else: one(sys.argv[1], int(sys.argv[2]), sys.argv[3], *map(int, sys.argv[4:]))
