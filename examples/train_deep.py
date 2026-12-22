"""Train and evaluate a DeepTabularNet on one of the example datasets."""
import argparse
import json
import math
import time

from examples.datasets import LOADERS
from plaingrad import DeepTabularNet, WeightMonitor, evaluate, gradient_check, train


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    option = parser.add_argument
    option("--dataset", choices=LOADERS, default="adult")
    option("--path", help="data file (default: the one download_data.py writes)")
    option("--max-rows", type=int, help="use a random subset of the dataset")
    option("--max-train", type=int, help="use only this many training rows")

    option("--arch", choices=["resnet", "mlp", "linear"], default="resnet")
    option("--activation", choices=["relu", "tanh", "gelu"], default="relu")
    option("--width", type=int, default=64)
    option("--depth", type=int, default=3)
    option("--expansion", type=int, default=2, help="hidden width of a block / --width")
    option("--embedding", type=int, default=8, help="size of each category embedding")
    option("--dropout", type=float, default=0.1)

    option("--epochs", type=int, default=10)
    option("--batch-size", type=int, default=256)
    option("--lr", type=float, default=5e-3)
    option("--weight-decay", type=float, default=1e-4)
    option("--patience", type=int, help="stop after this many epochs without improvement")
    option("--max-seconds", type=float, default=math.inf,
           help="stop after the epoch that passes this time")
    option("--workers", type=int, default=1)

    option("--monitor", help="write weight and activation statistics to this JSON file")
    option("--save", help="write the trained model to this JSON file")
    option("--checkpoint", help="write the model to this JSON file whenever validation improves")
    option("--test", action="store_true", help="also evaluate on the test split")
    return parser.parse_args()


def as_json(metrics):
    return json.dumps({name: [round(v, 4) for v in value] if isinstance(value, list)
                       else round(value, 4) for name, value in metrics.items()})


def main():
    args = parse_args()
    load = LOADERS[args.dataset]
    options = {"path": args.path} if args.path else {}
    data = load(max_rows=args.max_rows, **options)
    train_split = data.train.head(args.max_train) if args.max_train else data.train
    print(f"train {len(train_split.targets):,} val {len(data.val.targets):,} "
          f"test {len(data.test.targets):,}")

    n_classes = len(data.class_names) if data.class_names else None
    net = DeepTabularNet(len(train_split.numeric[0]), data.cardinalities, n_classes,
                         width=args.width, depth=args.depth, emb_dim=args.embedding,
                         activation=args.activation, dropout=args.dropout, arch=args.arch,
                         block_expansion=args.expansion, target_scale=data.target_scale)
    print(f"{args.arch} {args.activation} width {args.width} depth {args.depth} "
          f"params {net.n_parameters():,}")
    batch = train_split.head(32)
    check = gradient_check(net.params, lambda: net.loss(batch))
    print(f"gradient check error {check['max_abs_error']:.1e}")

    monitor = WeightMonitor(net, data.val.head(1024)[:2]) if args.monitor else None
    start = time.perf_counter()
    history = train(net, train_split, data.val, epochs=args.epochs, batch_size=args.batch_size,
                    lr=args.lr, workers=args.workers, weight_decay=args.weight_decay,
                    patience=args.patience, max_seconds=args.max_seconds, monitor=monitor,
                    checkpoint=args.checkpoint)
    seconds = time.perf_counter() - start
    rows_per_second = len(train_split.targets) * len(history) / seconds
    print(f"trained in {seconds:.1f}s, {rows_per_second:,.0f} rows/s")
    print("BEST VAL", as_json(min(history, key=lambda record: record["val_loss"])))

    if args.test:
        print("TEST", as_json(evaluate(net, data.test)))
    if monitor:
        monitor.save(args.monitor)
    if args.save:
        net.save(args.save)


if __name__ == "__main__":
    main()
