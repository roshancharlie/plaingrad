"""Summarise prune.jsonl: how pruning compares with networks that start small."""
import json, math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from bench_fetch import TABLES
rows = [json.loads(l) for l in open(Path(__file__).parent / "prune.jsonl")]
WAYS = ("cut", "tuned", "small_same_epochs", "small_same_time")
print("comparisons", len(rows), "seeds", sorted({r["seed"] for r in rows}))

def better(a, b, task):
    return a > b if task == "class" else a < b

for keep in (0.75, 0.5, 0.25):
    group = defaultdict(list)
    for r in rows:
        if r["keep"] == keep: group[r["data"]].append(r)
    mean = {d: {w: {k: fmean(r[w][k] for r in rs) for k in ("loss", "main")} for w in ("full", *WAYS)} for d, rs in group.items()}
    flat = [r for rs in group.values() for r in rs]
    print(f"\nkeep {keep:.0%}: {len(group)} tables, median training step {median(r['step_speedup'] for r in flat):.2f}x faster, prediction {median(r['predict_speedup'] for r in flat):.2f}x, matched epochs {median(r['matched_epochs'] for r in flat)}")
    for w in WAYS:
        ratio = [m[w]["loss"] / m["full"]["loss"] for m in mean.values()]
        acc = [100 * (m[w]["main"] - m["full"]["main"]) for d, m in mean.items() if TABLES[d][0] == "class"]
        err = [100 * (m[w]["main"] / m["full"]["main"] - 1) for d, m in mean.items() if TABLES[d][0] == "number"]
        print(f"  {w:18} test loss vs full: median {100 * (median(ratio) - 1):+.1f}%, lower on {sum(x < 1 for x in ratio)}/{len(ratio)};  accuracy median {median(acc):+.2f} points;  rmse median {median(err):+.1f}%")
    for rival in ("small_same_epochs", "small_same_time"):
        for task in ("class", "number"):
            ds = [d for d in mean if TABLES[d][0] == task]
            wins = sum(better(mean[d]["tuned"]["main"], mean[d][rival]["main"], task) for d in ds)
            loss_wins = sum(mean[d]["tuned"]["loss"] < mean[d][rival]["loss"] for d in ds)
            print(f"  pruned beats {rival:18}{task:7} score {wins}/{len(ds)}, loss {loss_wins}/{len(ds)}")
        k, n = sum(m["tuned"]["loss"] < m[rival]["loss"] for m in mean.values()), len(mean)
        p = min(1, 2 * sum(math.comb(n, i) for i in range(max(k, n - k), n + 1)) / 2 ** n)
        print(f"  -> loss wins {k}/{n}, chance of a split this uneven if equal: {p:.3f}")
