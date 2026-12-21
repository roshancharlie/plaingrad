"""Train and evaluate a DeepTabularNet on one of the example datasets."""
import argparse
import json
import math
import time

from examples.datasets import LOADERS
from puregrad import (
    DeepTabularNet,
    TrainingConfig,
    WeightMonitor,
    evaluate,
    gradient_check,
    train,
)
from puregrad.autograd.ops import softmax_cross_entropy


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    option = parser.add_argument
    option("--dataset", choices=LOADERS, default="adult")
    option("--path", help="data file (default: the one download_data.py writes)")
    option("--max-rows", type=int, help="use a random subset of the dataset")
    option("--max-train", type=int, help="use only this many training rows")

    option("--arch", choices=["resnet", "mlp"], default="resnet")
    option("--activation", choices=["relu", "tanh", "gelu"], default="relu")
    option("--width", type=int, default=64)
    option("--depth", type=int, default=3)
    option("--expansion", type=int, default=2, help="hidden width of a block / --width")
    option("--embedding", type=int, default=8, help="size of each category embedding")
    option("--dropout", type=float, default=0.1)

    option("--epochs", type=int, default=10)
    option("--batch-size", type=int, default=256)
    option("--lr", type=float, default=2e-3)
    option("--weight-decay", type=float, default=1e-4)
    option("--patience", type=int, help="stop after this many epochs without improvement")
    option("--max-seconds", type=float, default=math.inf,
           help="stop after the epoch that passes this time")
    option("--workers", type=int, default=1)

    option("--monitor", help="write weight and activation statistics to this JSON file")
    option("--save", help="write the trained model to this JSON file")
    option("--test", action="store_true", help="also evaluate on the test split")
    return parser.parse_args()


def check_gradients(net, batch):
    def loss():
        return softmax_cross_entropy(net.forward(batch.numeric, batch.categorical), batch.targets)

    print(f"gradient check error {gradient_check(net.params, loss)['max_abs_error']:.1e}")


def as_json(metrics):
    return json.dumps(json.loads(json.dumps(metrics), parse_float=lambda v: round(float(v), 4)))


def main():
    args = parse_args()
    load = LOADERS[args.dataset]
    options = {"path": args.path} if args.path else {}
    data = load(max_rows=args.max_rows, **options)
    train_split = data.train.head(args.max_train) if args.max_train else data.train
    print(f"train {len(train_split.targets):,} val {len(data.val.targets):,} "
          f"test {len(data.test.targets):,} classes {len(data.class_names)}")

    net = DeepTabularNet(len(train_split.numeric[0]), data.cardinalities, len(data.class_names),
                         width=args.width, depth=args.depth, emb_dim=args.embedding,
                         activation=args.activation, dropout=args.dropout, arch=args.arch,
                         block_expansion=args.expansion)
    print(f"{args.arch} {args.activation} width {args.width} depth {args.depth} "
          f"params {net.n_parameters():,}")
    check_gradients(net, train_split.head(32))

    monitor = WeightMonitor(net, data.val.head(1024)[:2]) if args.monitor else None
    start = time.perf_counter()
    config = TrainingConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                            weight_decay=args.weight_decay, patience=args.patience,
                            max_seconds=args.max_seconds, workers=args.workers)
    history = train(net, train_split, data.val, config, monitor)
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
