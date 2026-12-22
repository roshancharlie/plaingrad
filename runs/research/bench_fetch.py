"""Download the 40 benchmark tables, each into its own folder. Archives are never unpacked."""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parent / "bench"
HF = "https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/main/"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"
UCI = "https://archive.ics.uci.edu/api/dataset?id="
TABLES = {  # name: (task, source, address)
    **{n: ("class", "hf", f"clf_cat/{n}.csv") for n in ("electricity", "eye_movements", "albert", "road-safety")},
    **{n: ("class", "hf", f"clf_num/{n}.csv") for n in ("MiniBooNE", "jannis", "heloc", "MagicTelescope")},
    "letter": ("class", "uci", 59), "pendigits": ("class", "uci", 81), "landsat": ("class", "uci", 146), "nursery": ("class", "uci", 76),
    "dry-bean": ("class", "uci", 602), "adult": ("class", "uci", 2), "online-shoppers": ("class", "uci", 468), "student-dropout": ("class", "uci", 697),
    "bank-churn": ("class", "kaggle", "shrutimechlearn/churn-modelling"), "stellar": ("class", "kaggle", "fedesoriano/stellar-classification-dataset-sdss17"),
    "airline-satisfaction": ("class", "kaggle", "teejmahal20/airline-passenger-satisfaction"), "hotel-reservations": ("class", "kaggle", "ahsan81/hotel-reservations-classification-dataset"),
    **{n: ("number", "hf", f"reg_cat/{n}.csv") for n in ("diamonds", "house_sales", "Brazilian_houses", "abalone", "medical_charges")},
    **{n: ("number", "hf", f"reg_num/{n}.csv") for n in ("Ailerons", "elevators", "cpu_act", "houses", "wine_quality")},
    "power-plant": ("number", "uci", 294), "grid-stability": ("number", "uci", 471), "appliances-energy": ("number", "uci", 374),
    "tetouan-power": ("number", "uci", 849), "steel-energy": ("number", "uci", 851), "metro-traffic": ("number", "uci", 492),
    "co2-cars": ("number", "kaggle", "debajyotipodder/co2-emission-by-vehicles"), "szeged-weather": ("number", "kaggle", "budincsevity/szeged-weather"),
    "used-cars": ("number", "kaggle", "adityadesai13/used-car-dataset-ford-and-mercedes"), "melbourne-housing": ("number", "kaggle", "dansbecker/melbourne-housing-snapshot"),
}

def get(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == 2: raise
            time.sleep(2)

def fetch(name):
    task, source, address = TABLES[name]
    folder = ROOT / name; folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("table.zip" if source == "kaggle" else "table.csv")
    if not path.exists():
        if source == "uci":
            meta = json.loads(get(UCI + str(address)))["data"]
            (folder / "meta.json").write_text(json.dumps({"name": meta["name"], "variables": [{k: v[k] for k in ("name", "role", "type")} for v in meta["variables"]]}))
            body = get(meta["data_url"])
        else:
            body = get((HF if source == "hf" else KAGGLE) + address)
        path.with_suffix(".part").write_bytes(body); path.with_suffix(".part").rename(path)
    return f"{task:7}{source:7}{name:22}{path.stat().st_size / 1e6:7.1f} MB"

if __name__ == "__main__":
    assert sum(t[0] == "class" for t in TABLES.values()) == 20 == sum(t[0] == "number" for t in TABLES.values())
    failed = 0
    with ThreadPoolExecutor(8) as pool:
        jobs = {pool.submit(fetch, n): n for n in TABLES}
        for job in as_completed(jobs):
            try: print(job.result(), flush=True)
            except Exception as e: failed += 1; print("FAILED", jobs[job], type(e).__name__, str(e)[:120], flush=True)
    print("failed:", failed)
