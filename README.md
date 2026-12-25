# plaingrad

Deep learning for tables, written with only Python's standard library. It has a reverse-mode autodiff engine that works on whole batches, and on top of it a tabular network with category embeddings and residual blocks, AdamW, early stopping and multi-process training. No NumPy, no PyTorch. It predicts classes or numbers.

It is small enough to read and fast enough for real tables: a residual network trained with it reaches 91.47% test accuracy on the 581,012-row UCI Covertype dataset ([results and design notes](docs/results.md)).

## Install

Python 3.12 or newer:

```bash
git clone https://github.com/roshancharlie/plaingrad.git
cd plaingrad
pip install -e .
```

## Gradients

A `Tensor` is a matrix stored as a list of rows. Operations record how they were computed, and `backward()` fills `.grad` on every tensor that led to the result:

```python
from plaingrad import Tensor
from plaingrad.autograd.ops import linear, mean_squared_error

x = Tensor.constant([[1.0, 2.0], [3.0, 4.0]])  # 2 rows of input, no gradient
w = Tensor([[0.5], [-0.5]])                    # 2 inputs -> 1 output
b = Tensor([[0.0]])

loss = mean_squared_error(linear(x, w, b), [1.0, 2.0])
loss.backward()
print(loss.data)  # [[4.25]]
print(w.grad)     # [[-9.0], [-13.0]]
print(b.grad)     # [[-4.0]]
```

Each operation in [ops.py](plaingrad/autograd/ops.py) is one node for the whole batch, with its gradient written by hand: linear, embeddings, LayerNorm, dropout, ReLU, tanh, GELU, and three losses.

## Train on your own table

Tell `build_dataset` how to read one row. It shuffles, splits into train, validation and test (for classes, each class keeps its share in all three), scales the numbers and indexes the categories, fitting everything on training rows only. A missing number (`None` or NaN) becomes the training mean plus a 0/1 "was missing" column, and an infinite one raises `ValueError`.

```python
import random
from plaingrad import DeepTabularNet, build_dataset, evaluate, train

rng = random.Random(0)
rows = [(rng.gauss(0, 1), rng.choice(["red", "blue"])) for _ in range(2000)]

data = build_dataset(
    rows,
    numeric=lambda row: [row[0]],
    categorical=lambda row: [row[1]],
    target=lambda row: int(row[0] > 0 and row[1] == "red"),
    class_names=["no", "yes"],
)
net = DeepTabularNet(n_numeric=1, cat_cardinalities=data.cardinalities, n_classes=2,
                     width=16, depth=2)
history = train(net, data.train, data.val, epochs=5)
print(evaluate(net, data.test)["accuracy"])  # 0.995
```

`evaluate` also returns the loss, macro F1, per-class precision, recall and F1, the Brier score (`brier`, from 0 to 2) and `calibration_error`, the average gap between the predicted class's probability and how often it is right. `calibration_table` in [metrics.py](plaingrad/metrics.py) shows that gap by probability. `evaluate_groups(net, data.test, groups)` gives the scores per group, with one group label per row; small groups give noisy scores.

For new rows, `net.predict(numeric, categorical)` gives class ids and `net.predict_proba(...)` gives probabilities. `numeric` is a list of rows and `categorical` a list of columns, encoded the way `build_dataset` encodes them.

### Settings

The settings you are most likely to change are named arguments: `width`, `depth` and `dropout` for the network; `epochs`, `batch_size`, `lr` and `workers` for `train`. The rest are optional keywords, listed with their defaults in `NetOptions` ([deep.py](plaingrad/models/deep.py)) and `TrainOptions` ([trainer.py](plaingrad/training/trainer.py)):

```python
net = DeepTabularNet(n_numeric=1, cat_cardinalities=data.cardinalities, n_classes=2,
                     arch="mlp", activation="gelu", emb_dim=4)
train(net, data.train, data.val, epochs=30, patience=5, class_weights=[1.0, 2.0],
      weight_decay=1e-4, clip=1.0, max_seconds=600)
```

A misspelled option raises `TypeError` instead of being ignored.

Missing categories, and those that never appeared in the training rows, get index 0, "unknown". During training, `cat_dropout` (0.05 by default) hides that share of the known categories behind index 0, so the network learns what to do with an unknown one. `cat_dropout=0.0` turns this off, and index 0 then keeps its random starting values.

`arch="linear"` is logistic regression (linear regression with `n_classes=None`), a quick baseline to check a deep net is worth it. It has one layer, so it needs a higher learning rate:

```python
baseline = DeepTabularNet(n_numeric=1, cat_cardinalities=data.cardinalities, n_classes=2, arch="linear")
train(baseline, data.train, data.val, epochs=30, lr=0.05)
```

### What `train` keeps

`train` returns one record per epoch: `train_loss`, the validation scores (`val_loss`, `val_accuracy`, `val_brier`, `val_calibration_error`, `val_macro_f1`, or `val_rmse`, `val_mae`, `val_r2`), the share of clipped steps, the learning rate and the time taken.

When it finishes, the network holds the weights of the epoch with the lowest validation loss, not those of the last epoch. With `patience=5`, training stops after 5 epochs without improvement; with `max_seconds`, after the epoch that passes the time limit.

### Predicting a number

Leave out `class_names`, and `target` can be any number. Pass `target_scale` to the network; predictions and errors come back in the target's own units, such as a price.

```python
data = build_dataset(
    rows,
    numeric=lambda row: [row[0]],
    categorical=lambda row: [row[1]],
    target=lambda row: 200 + 40 * row[0] + 30 * (row[1] == "red"),
)
net = DeepTabularNet(n_numeric=1, cat_cardinalities=data.cardinalities, n_classes=None,
                     target_scale=data.target_scale, width=16, depth=2)
train(net, data.train, data.val, epochs=10)
print(evaluate(net, data.test))  # loss, rmse, mae, r2
print(net.predict([[0.0]], [[1]]))
```

### Several processes

`workers=4` splits every batch across 4 processes and adds up their gradients, so the weights come out the same as with one process, apart from rounding. Dropout masks belong to rows, not to processes, so this holds with dropout too. On Windows, put the training code under `if __name__ == "__main__":`.

Two options for Windows are off by default:

- `fast_cores=True` asks Windows not to slow training down to save power. Without it, a CPU with both performance and efficiency cores ran training on the efficiency cores whenever another program kept the fast cores busy, 1.5 to 3 times slower. The setting goes back to what it was when training ends.
- `parallel_start=True` starts the worker processes at the same time instead of one after another. Starting and stopping 7 workers took 0.4 s instead of 2.5 s.

### Compiled kernels (optional)

`native/` holds the slowest loops, the matrix products and the Adam update, as typed Python that [Codon](https://github.com/exaloop/codon) compiles to machine code. plaingrad itself does not change or need it. On synthetic data on Windows, a network of width 64 and depth 3 trained in 3.4 s instead of 13.2 s, with the same final loss to 12 decimals. Dropout, LayerNorm, activations and sparse inputs still run as plain Python, so other networks gain less.

Unpack a [Codon release](https://github.com/exaloop/codon/releases) (tested with 0.20.9 on Windows and Linux) into `native/codon`, or set `CODON_DIR` to its folder. Building needs `ld` on Linux or the MSVC Build Tools on Windows. Run from the repository root:

```bash
python native/build.py                                 # again after changing kernels.py or Python version
python -m unittest native.check_kernels                # compiled against plain functions
python -m native examples.train_deep --dataset adult   # any module, with the compiled kernels
```

`linear` and `Adam` in plaingrad and their copies in `native/` must change together.

## Save and load

```python
net.save("model.json")
net = DeepTabularNet.load("model.json")
```

To save during training as well, pass `checkpoint="best.json"` to `train` (`--checkpoint` in `examples/train_deep.py`). The model is written each time the validation loss improves, so a crash or Ctrl+C still leaves the best epoch so far on disk. Saving goes through a temporary file that then replaces the old one, so a crash while writing never leaves a half-written file.

The file is JSON and holds the network's settings and weights. It does not hold the scaling and category indexes from `build_dataset`; to predict on new rows, build them with the same `build_dataset` call, on the same rows and seed.

## Check and watch training

`gradient_check` compares the engine's gradients with finite differences. It nudges all values of one parameter at once, in a random direction, so two runs of the network are usually enough for a whole parameter. `WeightMonitor` records, after each epoch, the spread of weights and activations, gradient norms, update sizes and dead ReLU units:

```python
from plaingrad import WeightMonitor, gradient_check

batch = data.train.head(32)
print(gradient_check(net.params, lambda: net.loss(batch))["max_abs_error"])  # far below 1e-6

monitor = WeightMonitor(net, data.val.head(1024)[:2])  # rows used to measure activations
train(net, data.train, data.val, epochs=5, monitor=monitor)
monitor.save("monitor.json")
```

## Examples

Run these from the repository root. Dataset-specific code lives in `examples/`, not in the library.

```bash
python -m examples.download_data                  # Adult, Covertype and Bike Sharing, about 17 MB
python -m examples.train_deep --dataset adult --workers 2 --test
python -m examples.train_deep --dataset bike-sharing --width 32 --batch-size 128 --epochs 20 --test
python -m examples.train_deep --help              # every setting, plus --save and --monitor
python -m examples.distill --dataset adult        # small student taught by 4 averaged teachers
python -m examples.tune_adult                     # grid search of TensorMLP
python -m benchmarks.benchmark_mlp                # speed on synthetic data
python -m benchmarks.benchmark_sparse             # when skipping zeros pays off
```

## Tests

```bash
python -m unittest
```

The tests compare every operation's gradient with finite differences, `TensorMLP` with the project's first engine, sparse kernels with dense ones, and 1 worker with 2 and 3.

## License

MIT. The datasets are not included. All three are from the UCI Machine Learning Repository, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

- Blackard, J. (1998). *Covertype*. <https://doi.org/10.24432/C50K5N>
- Becker, B. and Kohavi, R. (1996). *Adult*. <https://doi.org/10.24432/C5XW20>
- Fanaee-T, H. (2013). *Bike Sharing*. <https://doi.org/10.24432/C5W894>
