"""Download the example UCI datasets (all CC BY 4.0) into data/."""
import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
UCI = "https://archive.ics.uci.edu/static/public"
DATASETS = {
    "adult": (f"{UCI}/2/adult.zip", ["adult.data", "adult.test"]),
    "covertype": (f"{UCI}/31/covertype.zip", ["covtype.data.gz"]),
    "bike-sharing": (f"{UCI}/275/bike+sharing+dataset.zip", ["hour.csv"]),
}


def download(name):
    url, members = DATASETS[name]
    print(f"downloading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    DATA_DIR.mkdir(exist_ok=True)
    for member in members:
        target = DATA_DIR / member
        target.write_bytes(archive.read(member))
        print(f"wrote {target} ({target.stat().st_size:,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", metavar="dataset",
                        help=f"any of: {', '.join(DATASETS)} (default: all)")
    names = parser.parse_args().datasets or list(DATASETS)
    unknown = [name for name in names if name not in DATASETS]
    if unknown:
        parser.error(f"unknown dataset: {', '.join(unknown)}")
    for name in names:
        download(name)


if __name__ == "__main__":
    main()
