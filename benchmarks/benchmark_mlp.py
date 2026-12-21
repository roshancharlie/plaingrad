"""Time TensorMLP and check that it learns.

    python -m benchmarks.benchmark_mlp --dataset synthetic --rows 20000
    python -m benchmarks.benchmark_mlp --dataset adult --epochs 15
    python -m benchmarks.benchmark_mlp --dataset breast-cancer --epochs 100   (needs scikit-learn)
"""
import argparse
import sys
import time
from collections import Counter

from examples.datasets import load_adult, load_breast_cancer, load_synthetic
from puregrad import TensorMLP, gradient_check
from puregrad.metrics import classification_metrics
from puregrad.training.monitor import activation_stats


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    option = parser.add_argument
    option("--dataset", choices=["synthetic", "adult", "breast-cancer"], default="synthetic")
    option("--rows", type=int, default=20000, help="rows of synthetic data")
    option("--hidden", default="16", help="hidden layer sizes, e.g. 32 or 64,32")
    option("--activation", choices=["tanh", "relu", "leaky_relu"], default="tanh")
    option("--epochs", type=int, default=5)
    option("--batch-size", type=int, default=128)
    option("--lr", type=float, default=0.01)
    option("--weight-decay", type=float, default=1e-5)
    option("--patience", type=int, help="stop after this many epochs without improvement")
    option("--seed", type=int, default=42)
    return parser.parse_args()


def score(model, X, y):
    return classification_metrics([(1.0 - p, p) for p in model.predict_proba(X)], y)


def print_score(label, metrics):
    print(f"{label}: loss={metrics['logloss']:.4f} accuracy={metrics['accuracy']:.2%} "
          f"precision={metrics['per_class_precision'][1]:.2%} "
          f"recall={metrics['per_class_recall'][1]:.2%} F1={metrics['per_class_f1'][1]:.2%}")


def main():
    args = parse_args()
    loaders = {"synthetic": lambda: load_synthetic(args.rows), "adult": load_adult,
               "breast-cancer": load_breast_cancer}
    data = loaders[args.dataset]()
    X, X_val, X_test = (split.one_hot(data.cardinalities) for split in data[:3])
    y, y_val, y_test = (split.targets for split in data[:3])

    sizes = [len(X[0]), *map(int, args.hidden.split(",")), 1]
    model = TensorMLP(sizes, seed=args.seed, activation=args.activation)
    print(f"{args.dataset}: train={len(X):,} validation={len(X_val):,} test={len(X_test):,}")
    print(f"layers={sizes} activation={args.activation} "
          f"parameters={sum(param.size for param in model.params):,}")

    check = gradient_check(model.params, lambda: model.loss(X[:32], y[:32]))
    print(f"gradient check: {check['checked']} values, max error {check['max_abs_error']:.1e}")
    before = score(model, X_test, y_test)

    start = time.perf_counter()
    history = model.fit(X, y, epochs=args.epochs, learning_rate=args.lr, patience=args.patience,
                        batch_size=args.batch_size, weight_decay=args.weight_decay,
                        validation_data=(X_val, y_val))
    seconds = time.perf_counter() - start
    print(f"{len(history)} epochs in {seconds:.2f}s, {len(X) * len(history) / seconds:,.0f} rows/s")

    after = score(model, X_test, y_test)
    print(f"most common class: {max(Counter(y_test).values()) / len(y_test):.2%}")
    print_score("test before", before)
    print_score("test after ", after)

    layers = {}
    model.forward(X[:2000], record=layers)
    for name, rows in layers.items():
        stats = activation_stats(rows, args.activation)
        print(name, {key: round(value, 3) for key, value in stats.items() if key != "hist"})

    if check["max_abs_error"] > 1e-5:
        sys.exit("FAILED: gradients do not match finite differences")
    if after["logloss"] >= before["logloss"]:
        sys.exit("FAILED: test loss did not improve")


if __name__ == "__main__":
    main()
