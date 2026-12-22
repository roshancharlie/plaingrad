"""Schedule-Free AdamW (arXiv 2405.15682) against puregrad's Adam on the 20 bias-check bench tables.

schedule_free20.py TABLE SEED ARM [EPOCHS]   one run in this process, one JSON line
schedule_free20.py all                       20 tables x seeds 1-3 x 3 arms, a fresh process per run, CAP at a time (default 1)
schedule_free20.py summary                   the comparison table from schedule_free20.jsonl
"""
import json, sys
from pathlib import Path
from bench_data import fmean, load, median, read_results, run_jobs
from bench_fetch import TABLES
from optimizers import use_schedule_free
from puregrad import DeepTabularNet, evaluate, train

HERE = Path(__file__).resolve().parent
OUT = HERE / "schedule_free20.jsonl"
CLASS = sorted(n for n, v in TABLES.items() if v[0] == "class")[:10]    # same tables as bias_checks.py
NUMBER = sorted(n for n, v in TABLES.items() if v[0] == "number")[:10]
ARMS = {"adam": 0.005, "sf0.0125_b95": 0.0125, "sf0.03_b95": 0.03}  # Schedule-Free with beta2 0.95, as Adam; arms "sf0.0125" and "sf0.03" used 0.999


def one(table, seed, arm, epochs=12):
    if arm != "adam":
        use_schedule_free(beta2=0.95)  # patches this process only; each run gets its own process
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
    run_jobs(Path(__file__), OUT, ("data", "seed", "arm"), [[(t, seed, a) for t in CLASS + NUMBER for a in ARMS] for seed in (1, 2, 3)])


def summary():
    rows = [r for r in read_results(OUT, "data", "seed", "arm") if r["arm"] in ARMS]
    print(f"{len(rows)} runs")
    tables = {r["data"] for r in rows}
    missing = [t for t in CLASS + NUMBER if t not in tables]
    if missing: print("missing tables:", ", ".join(missing))
    for arm in [a for a in ARMS if a != "adam"]:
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
        print(f"{arm:9} seconds per epoch (comparable only with CAP=1) median {median(r['epoch_seconds'] for r in rows if r['arm'] == arm):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "all": run_all()
    elif sys.argv[1] == "summary": summary()
    else: one(sys.argv[1], int(sys.argv[2]), sys.argv[3], *map(int, sys.argv[4:]))
