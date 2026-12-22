"""load(name): one of the 40 benchmark tables as a puregrad Dataset, at most 10,000 training rows."""
import csv, io, json, math, os, random, statistics, subprocess, sys, threading, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
assert sys.version_info >= (3, 12), "puregrad needs Python 3.12 or newer"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench_fetch import ROOT, TABLES
from puregrad.data import build_dataset
csv.field_size_limit(10**7)

# Columns that name the answer, repeat it, or only number the rows.
TARGET = {"grid-stability": "stab", "tetouan-power": "Zone 1 Power Consumption", "steel-energy": "Usage_kWh", "bank-churn": "Exited", "stellar": "class",
          "airline-satisfaction": "satisfaction", "hotel-reservations": "booking_status", "co2-cars": "CO2 Emissions(g/km)", "szeged-weather": "Temperature (C)",
          "used-cars": "price", "melbourne-housing": "Price"}
DROP = {"grid-stability": ["stabf"], "tetouan-power": ["Zone 2  Power Consumption", "Zone 3  Power Consumption"], "bank-churn": ["RowNumber", "CustomerId", "Surname"],
        "stellar": ["obj_ID", "spec_obj_ID", "run_ID", "rerun_ID", "field_ID", "fiber_ID"], "airline-satisfaction": ["", "id"], "hotel-reservations": ["Booking_ID"],
        "szeged-weather": ["Apparent Temperature (C)"], "adult": ["fnlwgt"], "eye_movements": ["lineNo"]}
MEMBER = {"airline-satisfaction": "train.csv", "used-cars": "ford.csv"}
MISSING = {"", "?", "NA", "NaN", "nan", "null", "None"}


def fmean(xs):  # nan instead of an error, so a summary of partial results still prints
    xs = list(xs)
    return statistics.fmean(xs) if xs else math.nan


def median(xs):
    xs = list(xs)
    return statistics.median(xs) if xs else math.nan


def read_results(path, *key):
    """The rows of a results file, one per key (the last written); a line cut off by a kill is skipped."""
    rows = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[tuple(row[k] for k in key)] = row
    return list(rows.values())


def run_jobs(script, out, key, batches, prefix=()):
    """Run each job of each batch as a fresh process of script (CAP at a time, default 1), appending its JSON line to out.

    A job is its key values, passed to the script after prefix. Jobs already in out are skipped; a failed job, or one
    that printed something other than one JSON object, goes to the .err file next to out.
    """
    done = {tuple(r[k] for k in key) for r in read_results(out, *key)}
    lock, err = threading.Lock(), out.with_suffix(".err")

    def one(job):
        r = subprocess.run([sys.executable, "-B", str(script), *map(str, prefix + job)], capture_output=True, text=True, cwd=script.parent)
        line = r.stdout.strip()
        try:
            ok = not r.returncode and isinstance(json.loads(line), dict)
        except json.JSONDecodeError:
            ok = False
        with lock:
            target = out if ok else err
            fresh = not target.exists() or target.read_bytes()[-1:] in (b"", b"\n")  # after a cut-off line, start a new one
            with open(target, "a", encoding="utf-8", newline="\n") as file:
                file.write(("" if fresh else "\n") + (line if ok else f"{job}: {(r.stderr or r.stdout)[-1500:].strip()}") + "\n")

    with ThreadPoolExecutor(max(1, int(os.environ.get("CAP", 1)))) as pool:
        for batch in batches:  # one batch (a whole seed) at a time, so partial results already cover every table
            list(pool.map(one, [job for job in batch if job not in done]))


def read(name):
    folder = ROOT / name
    if TABLES[name][1] == "kaggle":
        with zipfile.ZipFile(folder / "table.zip") as archive:  # read one member; nothing is unpacked
            members = [m for m in archive.namelist() if m.endswith(".csv")]
            member = next(m for m in members if Path(m).name == MEMBER.get(name, Path(members[0]).name))
            text = archive.read(member).decode("utf-8-sig", errors="replace")
    else:
        text = (folder / "table.csv").read_bytes().decode("utf-8-sig", errors="replace")
    header, *rows = csv.reader(io.StringIO(text, newline=""))
    header = [h.strip() for h in header]
    return header, [[v.strip() for v in row] for row in rows if len(row) == len(header)]


def number(value):
    try:
        x = float(value)
    except ValueError:
        return None
    return x if abs(x) < 1e300 else None


def load(name, train_rows=10_000):
    task, source, _ = TABLES[name]
    header, rows = read(name)
    if name in TARGET: target = TARGET[name]
    elif source == "uci": target = next(v["name"] for v in json.loads((ROOT / name / "meta.json").read_text())["variables"] if v["role"] == "Target")
    else: target = header[-1]
    t = header.index(target)
    rows = [row for row in rows if row[t] not in MISSING]
    if name == "adult":
        for row in rows: row[t] = row[t].rstrip(".")
    random.Random(0).shuffle(rows)
    # 60/15/25 split, capped at 10,000 / 4,000 / 10,000 rows
    n_train, n_val, n_test = (min(int(len(rows) * share), cap) for share, cap in ((0.6, train_rows), (0.15, 4000), (0.25, 10_000)))
    n = n_train + n_val + n_test
    rows = rows[:n]
    numeric, categorical, fill = [], [], {}
    for c, column in enumerate(zip(*rows)):
        known = [v for v in column if v not in MISSING]
        if c == t or header[c] in DROP.get(name, ()) or len(set(known)) < 2: continue
        parsed = [number(v) for v in known]
        if None not in parsed:
            numeric.append(c); fill[c] = median(parsed)
        elif len(set(known)) <= 200:  # longer lists are dates, names or free text
            categorical.append(c)
    classes = sorted({row[t] for row in rows}) if task == "class" else None
    if classes: assert 2 <= len(classes) <= 30, (name, len(classes))
    return build_dataset(rows, numeric=lambda row: [fill[c] if row[c] in MISSING else float(row[c]) for c in numeric],
                         categorical=lambda row: [row[c] for c in categorical],
                         target=(lambda row: classes.index(row[t])) if classes else (lambda row: float(row[t])),
                         class_names=classes, val_frac=(n_val + 0.5) / n, test_frac=(n_test + 0.5) / n)


if __name__ == "__main__":
    from collections import Counter
    for name in sys.argv[1:] or TABLES:
        if not list((ROOT / name).glob("table.[cz]*")): print(f"{name:22}not downloaded"); continue
        try:
            d = load(name); y = d.test.targets
            base = f"{len(d.class_names)} classes, largest {max(Counter(y).values()) / len(y):.1%}" if d.class_names else f"target mean {d.target_scale[0]:.4g} std {d.target_scale[1]:.4g}"
            print(f"{name:22}{len(d.train.targets):6}{len(d.val.targets):6}{len(y):6}  numeric {len(d.train.numeric[0]):3}  categories {len(d.cardinalities):3}  {base}")
        except Exception as e: print(f"{name:22}ERROR {type(e).__name__}: {e}")
