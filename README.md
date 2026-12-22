# puregrad

Deep learning for tables, written with only Python's standard library. It has a reverse-mode autodiff engine that works on whole batches, and on top of it a tabular network with category embeddings and residual blocks, AdamW, early stopping and multi-process training. No NumPy, no PyTorch. It predicts classes or numbers.

It is small enough to read and fast enough for real tables: a residual network trained with it reaches 91.47% test accuracy on the 581,012-row UCI Covertype dataset ([results and design notes](docs/results.md)).

## Install

Python 3.12 or newer. From a clone of this repository:

```bash
pip install -e .
```

## Gradients

A `Tensor` is a matrix stored as a list of rows. Operations record how they were computed, and `backward()` fills `.grad` on every tensor that led to the result:

```python
from puregrad import Tensor
from puregrad.autograd.ops import linear, mean_squared_error

x = Tensor.constant([[1.0, 2.0], [3.0, 4.0]])  # 2 rows of input, no gradient
w = Tensor([[0.5], [-0.5]])                    # 2 inputs -> 1 output
b = Tensor([[0.0]])

loss = mean_squared_error(linear(x, w, b), [1.0, 2.0])
loss.backward()
print(loss.data)  # [[4.25]]
print(w.grad)     # [[-9.0], [-13.0]]
print(b.grad)     # [[-4.0]]
```

Each operation in [ops.py](puregrad/autograd/ops.py) is one node for the whole batch, with its gradient written by hand: linear, embeddings, LayerNorm, dropout, ReLU, tanh, GELU, and three losses.

## Train on your own table

Tell `build_dataset` how to read one row. It shuffles, splits into train, validation and test (for classes, each class keeps its share in all three), scales the numbers and indexes the categories, fitting everything on training rows only.

```python
import random
from puregrad import DeepTabularNet, build_dataset, evaluate, train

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
print(evaluate(net, data.test)["accuracy"])  # 0.9975
```

`evaluate` also returns the loss, macro F1 and per-class precision, recall and F1. For new rows, `net.predict(numeric, categorical)` gives class ids and `net.predict_proba(...)` gives probabilities. `numeric` is a list of rows and `categorical` a list of columns, encoded the way `build_dataset` encodes them.

### Settings

The settings you are most likely to change are named arguments: `width`, `depth` and `dropout` for the network; `epochs`, `batch_size`, `lr` and `workers` for `train`. The rest are optional keywords, listed with their defaults in `NetOptions` ([deep.py](puregrad/models/deep.py)) and `TrainOptions` ([trainer.py](puregrad/training/trainer.py)):

```python
net = DeepTabularNet(n_numeric=1, cat_cardinalities=data.cardinalities, n_classes=2,
                     arch="mlp", activation="gelu", emb_dim=4)
train(net, data.train, data.val, epochs=30, patience=5, class_weights=[1.0, 2.0],
      weight_decay=1e-4, clip=1.0, max_seconds=600)
```

A misspelled option raises `TypeError` instead of being ignored.

`arch="linear"` is logistic regression (linear regression with `n_classes=None`), a quick baseline to check a deep net is worth it. It has one layer, so it needs a higher learning rate:

```python
baseline = DeepTabularNet(n_numeric=1, cat_cardinalities=data.cardinalities, n_classes=2, arch="linear")
train(baseline, data.train, data.val, epochs=30, lr=0.05)
```

### What `train` keeps

`train` returns one record per epoch: `train_loss`, the validation scores (`val_loss`, `val_accuracy`, `val_macro_f1`, or `val_rmse`, `val_mae`, `val_r2`), the share of clipped steps, the learning rate and the time taken.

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

`workers=4` splits every batch across 4 processes and adds up their gradients, so the weights come out the same as with one process. On Windows, put the training code under `if __name__ == "__main__":`.

Two options for Windows are off by default:

- `fast_cores=True` asks Windows not to slow training down to save power. Without it, a CPU with both performance and efficiency cores ran training on the efficiency cores whenever another program kept the fast cores busy, 1.5 to 3 times slower. The setting goes back to what it was when training ends.
- `parallel_start=True` starts the worker processes at the same time instead of one after another. Starting and stopping 7 workers took 0.4 s instead of 2.5 s.

## Save and load

```python
net.save("model.json")
net = DeepTabularNet.load("model.json")
```

To save during training as well, pass `checkpoint="best.json"` to `train` (`--checkpoint` in `examples/train_deep.py`). The model is written each time the validation loss improves, so a crash or Ctrl+C still leaves the best epoch so far on disk. Saving goes through a temporary file that then replaces the old one, so a crash while writing never leaves a half-written file.

The file is JSON and holds the network's settings and weights. It does not hold the scaling and category indexes from `build_dataset`; to predict on new rows, build them with the same `build_dataset` call, on the same rows and seed.

## Check and watch training

`gradient_check` compares the engine's gradients with finite differences. `WeightMonitor` records, after each epoch, the spread of weights and activations, gradient norms, update sizes and dead ReLU units:

```python
from puregrad import WeightMonitor, gradient_check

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
```

## What's inside

Start with the function in the middle column; the file has the rest.

| File | Start with | Contents |
|---|---|---|
| `data.py` | `build_dataset(rows, numeric, target, class_names)` | Split, scale and encode a table |
| `models/deep.py` | `DeepTabularNet(n_numeric, cat_cardinalities, n_classes)` | Residual, plain or linear network for classes or numbers |
| `models/mlp.py` | `TensorMLP(...).fit(...)` | Smaller two-class network with its own fit loop |
| `training/trainer.py` | `train(net, data.train, data.val)`, `evaluate(net, data.test)` | Training loop, early stopping, checkpoints |
| `training/parallel.py` | `train(..., workers=4)` | Each batch split across processes |
| `training/cpu.py` | `train(..., fast_cores=True)` | Keep Windows training on the fast cores |
| `training/optim.py`, `training/loop.py` | `Adam(params).step(lr)`, `warmup_cosine(step, total, lr, warmup)` | AdamW, schedule, clipping, early stopping |
| `training/monitor.py` | `WeightMonitor(net, rows)` | Per-epoch statistics for weights, gradients and activations |
| `metrics.py` | `classification_metrics(probs, targets)` | Accuracy, loss, macro F1; RMSE, MAE, R² for numbers |
| `autograd/tensor.py` | `Tensor(rows)`, `loss.backward()` | One graph node per batch operation |
| `autograd/ops.py` | `linear(x, w, b)`, `mean_squared_error(pred, y)` | Layers, activations and losses, each with its gradient |
| `autograd/matrix.py`, `autograd/sparse.py` | used by `ops.py` | Row-list math on `math.sumprod`; kernels that skip zeros |
| `autograd/gradcheck.py` | `gradient_check(params, loss_fn)` | Compare gradients with finite differences |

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
