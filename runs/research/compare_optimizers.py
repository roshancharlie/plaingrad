"""Tune each optimizer's rate on seed 1 by validation loss, then run seeds 2 and 3 at that rate.

Run from the repository root: PYTHONPATH=. python -B runs/research/compare_optimizers.py
Finished runs are kept in optimizers.jsonl and never repeated.
"""
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "optimizers.jsonl"
RATES = {"beta": [0.002, 0.005, 0.0125], "sfree": [0.005, 0.0125, 0.03], "muon": [0.01, 0.025, 0.0625]}
SLOWEST_FIRST = [(d, v) for v in ("muon", "sfree", "beta") for d in ("covertype", "adult", "bike")]
slots, lock = threading.Semaphore(16), threading.Lock()

done = {}
for line in open(HERE / "results.jsonl"):  # the earlier beta runs are the baseline at 0.002
    r = json.loads(line)
    if r["variant"] == "beta":
        done[r["data"], "beta", r["seed"], 0.002] = r
if OUT.exists():
    for line in open(OUT):
        r = json.loads(line)
        done[r["data"], r["variant"], r["seed"], r["rate"]] = r


def run(data, variant, seed, rate):
    key = data, variant, seed, rate
    if key not in done:
        with slots:
            result = subprocess.run([sys.executable, "-B", str(HERE / "trial.py"), data, variant, str(seed), str(rate)],
                                    capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "."})
        if result.returncode:
            raise RuntimeError(f"{key}: {result.stderr[-1500:]}")
        with lock:
            done[key] = json.loads(result.stdout)
            with open(OUT, "a") as file:
                file.write(result.stdout)
    return done[key]


def compare(case):
    data, variant = case
    with ThreadPoolExecutor(4) as pool:
        def tune(rates):
            return list(pool.map(lambda rate: run(data, variant, 1, rate), rates))
        rates = list(RATES[variant])
        runs = tune(rates)
        best = min(range(len(rates)), key=lambda i: runs[i]["val"])
        if best in (0, len(rates) - 1):  # best at the edge: try one rate further out
            extra = round(rates[best] * (2.5 if best else 0.4), 6)
            rates.append(extra)
            runs += tune([extra])
            best = min(range(len(rates)), key=lambda i: runs[i]["val"])
        rest = list(pool.map(lambda seed: run(data, variant, seed, rates[best]), (2, 3)))
    return data, variant, rates[best], {r: round(x["val"], 4) for r, x in zip(rates, runs)}, [runs[best], *rest]


with ThreadPoolExecutor(len(SLOWEST_FIRST)) as pool:
    for data, variant, rate, tuning, runs in sorted(pool.map(compare, SLOWEST_FIRST)):
        losses, scores = [r["test"] for r in runs], [r["main"] for r in runs]
        print(f"{data:10}{variant:6}rate {rate:<7} test loss {sum(losses)/3:.4f} {[round(x, 4) for x in losses]} "
              f"rmse/accuracy {sum(scores)/3:.4f} {[round(x, 4) for x in scores]} "
              f"{sum(r['secs'] for r in runs)/3:.0f}s  val by rate {tuning}")
