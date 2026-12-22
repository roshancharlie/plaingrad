"""Pruned + fine-tuned against the small network given the same training time, table by table."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from bench_fetch import TABLES
rows = [json.loads(l) for l in open(Path(__file__).parent / "prune.jsonl")]
for keep in (0.75, 0.5, 0.25):
    group = defaultdict(list)
    for r in rows:
        if r["keep"] == keep: group[r["data"]].append(r)
    mean = {d: {w: {k: fmean(r[w][k] for r in rs) for k in ("loss", "main")} for w in ("tuned", "small_same_time", "full")} for d, rs in group.items()}
    pairs = {t: [(m["tuned"], m["small_same_time"]) for d, m in mean.items() if TABLES[d][0] == t] for t in ("class", "number")}
    loss = [100 * (a["loss"] / b["loss"] - 1) for t in pairs.values() for a, b in t]
    acc = [100 * (a["main"] - b["main"]) for a, b in pairs["class"]]
    err = [100 * (a["main"] / b["main"] - 1) for a, b in pairs["number"]]
    print(f"keep {keep:.0%}: loss median {median(loss):+.2f}%  accuracy median {median(acc):+.2f} points (wins {sum(x > 0 for x in acc)}, ties {sum(x == 0 for x in acc)}, losses {sum(x < 0 for x in acc)})  rmse median {median(err):+.2f}% (wins {sum(x < 0 for x in err)}/{len(err)})")
