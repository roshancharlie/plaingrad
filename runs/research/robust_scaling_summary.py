"""Summarise robust_scaling.jsonl: each arm against standard scaling, per task and per extreme/plain tables."""
import math
from collections import defaultdict
from pathlib import Path
from bench_data import fmean, median, read_results
from bench_fetch import TABLES
rows = read_results(Path(__file__).parent / "robust_scaling.jsonl", "data", "seed", "arm")
runs = defaultdict(list)
for r in rows:
    runs[r["data"], r["arm"]].append(r)
tables = sorted({d for d, a in runs if all((d, x) in runs for x in ("base", "clip", "quantile"))})
mean = {(d, a): {k: fmean(r[k] for r in runs[d, a]) for k in ("loss", "main")} for d in tables for a in ("base", "clip", "quantile")}
task = {r["data"]: r["task"] for r in rows}
extreme = {r["data"]: r["max_abs_scaled"] > 10 for r in rows}
missing = [d for d in TABLES if d not in tables]
if missing: print("tables without all three arms:", ", ".join(missing))
print(f"{len(rows)} runs, {len(tables)} tables complete, extreme {sum(extreme[d] for d in tables)}, seeds {sorted({r['seed'] for r in rows})}")


def sign_p(k, n):
    return min(1, 2 * sum(math.comb(n, i) for i in range(max(k, n - k), n + 1)) / 2 ** n) if n else 1


for arm in ("clip", "quantile"):
    print(f"\n{arm} vs base")
    for label, group in (("all", tables), ("extreme", [d for d in tables if extreme[d]]), ("plain", [d for d in tables if not extreme[d]])):
        for t in ("class", "number"):
            ds = [d for d in group if task[d] == t]
            if not ds: continue
            if t == "class":
                change = [100 * (mean[d, arm]["main"] - mean[d, "base"]["main"]) for d in ds]; better = sum(c > 0 for c in change); unit = "points"
            else:
                change = [100 * (mean[d, arm]["main"] / mean[d, "base"]["main"] - 1) for d in ds]; better = sum(c < 0 for c in change); unit = "% rmse"
            ratio = [mean[d, arm]["loss"] / mean[d, "base"]["loss"] for d in ds]
            print(f"  {label:8}{t:7}{len(ds):3} tables: better score on {better}/{len(ds)} (p {sign_p(better, len(ds)):.3f}), "
                  f"median {median(change):+.2f} {unit}, mean {fmean(change):+.2f}; test loss median {100 * (median(ratio) - 1):+.1f}%, lower on {sum(x < 1 for x in ratio)}/{len(ds)}")
