#!/usr/bin/env python3
"""Benchmark the optimized batch-level, pure-Python autodiff MLP.

Datasets:
  synthetic: reproducible nonlinear stress test (default, no network)
  breast-cancer: real 569-row scikit-learn dataset (requires scikit-learn)

Examples:
  python optimized_autodiff_benchmark.py --dataset synthetic --rows 20000 --epochs 5
  python optimized_autodiff_benchmark.py --dataset breast-cancer --epochs 100
  python optimized_autodiff_benchmark.py --dataset adult --adult-data adult.data --epochs 15
"""
from __future__ import annotations
import argparse, csv, io, math, random, time, urllib.request, zipfile
from pathlib import Path
from pure_python_tensor_autodiff_nn import TensorMLP, finite_difference_gradient_check


def synthetic_data(n, seed=2026, n_features=8):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        x = [rng.uniform(-1.0, 1.0) for _ in range(n_features)]
        score = (1.25*x[0] - .95*x[1] + .85*x[2]*x[3]
                 - .65*x[4]*x[4] + .55*x[5] + .45*x[6]*x[7])
        X.append(x)
        y.append(1.0 if score > 0 else 0.0)
    ids = list(range(n))
    random.Random(seed + 1).shuffle(ids)
    split = int(n * 0.8)
    train_ids, test_ids = ids[:split], ids[split:]
    return ([X[i] for i in train_ids], [y[i] for i in train_ids],
            [X[i] for i in test_ids], [y[i] for i in test_ids])


def breast_cancer_data(seed=42):
    try:
        from sklearn.datasets import load_breast_cancer
    except ImportError as exc:
        raise SystemExit("Install scikit-learn to run this dataset: pip install scikit-learn") from exc
    dataset = load_breast_cancer()
    X0 = [list(map(float, row)) for row in dataset.data]
    y0 = [float(v) for v in dataset.target]
    ids = list(range(len(y0)))
    random.Random(seed).shuffle(ids)
    split = int(len(ids) * 0.8)
    train_ids, test_ids = ids[:split], ids[split:]
    # Compute scaling parameters from training data only (no leakage).
    means, stds = [], []
    for j in range(len(X0[0])):
        vals = [X0[i][j] for i in train_ids]
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / len(vals)
        means.append(mu)
        stds.append(math.sqrt(var) or 1.0)
    def transform(i):
        return [(v - means[j]) / stds[j] for j, v in enumerate(X0[i])]
    return ([transform(i) for i in train_ids], [y0[i] for i in train_ids],
            [transform(i) for i in test_ids], [y0[i] for i in test_ids],
            list(dataset.feature_names))


def _read_adult_rows(lines):
    rows = []
    for row in csv.reader(lines, skipinitialspace=True):
        if len(row) != 15:
            continue
        row = [v.strip() for v in row]
        if row[14].rstrip(".") not in (">50K", "<=50K"):
            continue
        rows.append(row)
    return rows


def adult_data(zip_path=None, max_train=None, max_test=None, seed=42, data_path=None,
               test_fraction=0.2):
    """Load and preprocess the UCI Adult/Census Income benchmark (48,842 rows).

    Uses the official train/test split. If zip_path is omitted, looks for
    adult.zip beside this script, then attempts the official UCI download.
    Statistics/vocabulary are fitted on training rows only.

    If data_path points to a plain ``adult.data`` file (no official test
    file available), a seeded random ``test_fraction`` hold-out is used.
    """
    if data_path:
        with open(data_path, newline="", encoding="utf-8", errors="replace") as fh:
            all_rows = _read_adult_rows(fh)
        random.Random(seed).shuffle(all_rows)
        cut = int(len(all_rows) * (1 - test_fraction))
        return _encode_adult(all_rows[:cut][:max_train], all_rows[cut:][:max_test])
    archive_path = Path(zip_path) if zip_path else Path(__file__).with_name("adult.zip")
    if archive_path.exists():
        raw = archive_path.read_bytes()
    else:
        url = "https://archive.ics.uci.edu/static/public/2/adult.zip"
        request = urllib.request.Request(url, headers={"User-Agent": "Python autodiff benchmark"})
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read()
    archive = zipfile.ZipFile(io.BytesIO(raw))
    names = {Path(name).name.lower(): name for name in archive.namelist()}
    train_name = names.get("adult.data")
    test_name = names.get("adult.test")
    if not train_name or not test_name:
        raise ValueError("Expected adult.data and adult.test inside the UCI Adult zip")

    def parse(member):
        return _read_adult_rows(io.TextIOWrapper(archive.open(member), encoding="utf-8",
                                                 errors="replace"))

    train_rows, test_rows = parse(train_name), parse(test_name)
    rng = random.Random(seed)
    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    if max_train is not None:
        train_rows = train_rows[:max_train]
    if max_test is not None:
        test_rows = test_rows[:max_test]
    return _encode_adult(train_rows, test_rows)


def _encode_adult(train_rows, test_rows):
    if not train_rows or not test_rows:
        raise ValueError("Adult train/test subsets must both be non-empty")
    numeric = [0, 2, 4, 10, 11, 12]
    categorical = [1, 3, 5, 6, 7, 8, 9, 13]
    feature_labels = ["age", "fnlwgt", "education_num", "capital_gain",
                      "capital_loss", "hours_per_week"]

    vocab = {}
    for col in categorical:
        categories = sorted({r[col] if r[col] != "?" else "Unknown" for r in train_rows})
        vocab[col] = categories
        feature_labels.extend(f"col{col}={category}" for category in categories)
        feature_labels.append(f"col{col}=__OTHER__")

    means, stds = {}, {}
    for col in numeric:
        values = [float(r[col]) for r in train_rows]
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        means[col], stds[col] = mean, math.sqrt(variance) or 1.0

    def encode(rows):
        features, targets = [], []
        for row in rows:
            encoded = [(float(row[col]) - means[col]) / stds[col] for col in numeric]
            for col in categorical:
                value = row[col] if row[col] != "?" else "Unknown"
                known = vocab[col]
                encoded.extend(1.0 if value == category else 0.0 for category in known)
                encoded.append(1.0 if value not in known else 0.0)
            features.append(encoded)
            targets.append(1.0 if row[14].rstrip(".") == ">50K" else 0.0)
        return features, targets

    X_train, y_train = encode(train_rows)
    X_test, y_test = encode(test_rows)
    return X_train, y_train, X_test, y_test, feature_labels


def evaluate(model, X, y):
    probs = model.predict_proba_batch(X)
    eps = 1e-15
    loss = -sum(t*math.log(max(eps,p)) + (1-t)*math.log(max(eps,1-p))
                for p,t in zip(probs,y)) / len(y)
    pred = [int(p >= .5) for p in probs]
    acc = sum(a == int(t) for a,t in zip(pred,y)) / len(y)
    tp = sum(a == 1 and t == 1 for a,t in zip(pred,y))
    fp = sum(a == 1 and t == 0 for a,t in zip(pred,y))
    fn = sum(a == 0 and t == 1 for a,t in zip(pred,y))
    precision = tp / max(1, tp+fp)
    recall = tp / max(1, tp+fn)
    f1 = 2*precision*recall / max(1e-15, precision+recall)
    majority = max(sum(y), len(y)-sum(y)) / len(y)
    return {"logloss":loss, "accuracy":acc, "precision":precision,
            "recall":recall, "f1":f1, "majority":majority}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["synthetic", "breast-cancer", "adult"], default="synthetic")
    p.add_argument("--rows", type=int, default=20000, help="Total rows for synthetic stress test")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hidden", type=str, default="16",
                   help="Hidden layer sizes, e.g. 32 or 64,32")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--patience", type=int, default=None,
                   help="Early-stopping patience (default: 12 for breast-cancer, none otherwise)")
    p.add_argument("--activation", choices=["tanh", "relu", "leaky_relu"], default="tanh")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--adult-zip", type=str, default=None, help="Path to local UCI adult.zip; omitted means auto-download")
    p.add_argument("--adult-data", type=str, default=None,
                   help="Path to a plain UCI adult.data file (80/20 seeded hold-out split)")
    p.add_argument("--max-train", type=int, default=None, help="Optional row cap for Adult training split")
    p.add_argument("--max-test", type=int, default=None, help="Optional row cap for Adult official test split")
    args = p.parse_args()

    if args.dataset == "synthetic":
        Xtr, ytr, Xte, yte = synthetic_data(args.rows, args.seed)
        name = "Synthetic nonlinear stress test — not real-world data"
        feature_names = [f"x{i}" for i in range(len(Xtr[0]))]
    elif args.dataset == "breast-cancer":
        Xtr, ytr, Xte, yte, feature_names = breast_cancer_data(args.seed)
        name = "Wisconsin Diagnostic Breast Cancer (scikit-learn bundled dataset)"
    else:
        try:
            Xtr, ytr, Xte, yte, feature_names = adult_data(
                args.adult_zip, args.max_train, args.max_test, args.seed,
                data_path=args.adult_data)
        except Exception as exc:
            raise SystemExit(f"Could not load UCI Adult dataset: {type(exc).__name__}: {exc}. "
                             "Download adult.zip manually and pass --adult-zip PATH.") from exc
        name = ("UCI Adult Census Income (adult.data, seeded 80/20 hold-out split)"
                if args.adult_data else
                "UCI Adult Census Income (official 1994 Census-derived train/test split)")

    # Keep test rows completely out of training and early-stopping decisions.
    val_count = max(1, len(Xtr) // 10)
    Xfit, yfit = Xtr[:-val_count], ytr[:-val_count]
    Xval, yval = Xtr[-val_count:], ytr[-val_count:]
    hidden = [int(h) for h in str(args.hidden).split(",") if h.strip()]
    arch = "-".join(map(str, [len(Xtr[0]), *hidden, 1]))
    model = TensorMLP([len(Xtr[0]), *hidden, 1], seed=args.seed, activation=args.activation)
    patience = args.patience if args.patience is not None else (12 if args.dataset == "breast-cancer" else None)
    before = evaluate(model, Xte, yte)
    grad = finite_difference_gradient_check(model, Xfit[:min(32,len(Xfit))],
                                             yfit[:min(32,len(yfit))], samples=20)
    start = time.perf_counter()
    history = model.fit(Xfit, yfit, epochs=args.epochs, learning_rate=args.lr,
                        batch_size=args.batch_size, weight_decay=args.weight_decay,
                        gradient_clip=1.0, patience=patience,
                        min_delta=1e-5, validation_data=(Xval,yval), verbose=False)
    elapsed = time.perf_counter() - start
    after = evaluate(model, Xte, yte)
    print("PURE-PYTHON TENSOR AUTODIFF BENCHMARK")
    print("No NumPy/PyTorch/TensorFlow in the model implementation.")
    print(f"Dataset: {name}")
    print(f"Rows: {len(Xtr)+len(Xte):,} (fit={len(Xfit):,}, validation={len(Xval):,}, test={len(Xte):,})")
    print(f"Features: {len(feature_names)} | Architecture: {arch} | activation={args.activation}"
          f" | sparse kernels: {model._use_sparse(Xfit)}")
    print(f"Parameters: {sum(p.shape[0]*p.shape[1] for p in model.params):,}")
    print(f"Epochs run: {len(history)} | batch size: {args.batch_size}")
    print(f"Training time: {elapsed:.3f}s | throughput: {len(Xfit)*len(history)/max(elapsed,1e-9):,.0f} rows/sec")
    print(f"Gradient check: {grad['checked']} parameters | max abs error={grad['max_abs_error']:.3e}")
    print(f"Test BEFORE: loss={before['logloss']:.5f} accuracy={before['accuracy']:.3%} majority={before['majority']:.3%}")
    print(f"Test AFTER : loss={after['logloss']:.5f} accuracy={after['accuracy']:.3%} precision={after['precision']:.3%} recall={after['recall']:.3%} F1={after['f1']:.3%}")
    print(f"Activation diagnostics: {model.activation_diagnostics(Xfit[:min(2000,len(Xfit))])}")
    print(f"Final train loss: {history[-1]['loss']:.5f} | final validation loss: {history[-1]['val_loss']:.5f}")
    if grad['max_abs_error'] > 1e-5:
        raise AssertionError("Automatic differentiation gradient check failed")
    if after['logloss'] >= before['logloss']:
        print("WARNING: held-out log loss did not improve. Do not treat this configuration as optimized.")
    else:
        print("PASS: gradient check passed and held-out log loss improved.")

if __name__ == "__main__":
    main()
