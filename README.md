# puregrad

Deep learning for tables, written with only Python's standard library. It predicts classes or numbers. No NumPy, no PyTorch: the autodiff engine, layers, optimizer, data handling and multi-process training are all plain Python.

It is small enough to read, and it works at real scale. A 36,471-parameter residual network reaches **91.08% test accuracy on UCI Covertype** (581,012 rows, 7 classes), where always guessing the most common class gets 48.8%. It also predicts hourly bike rentals to within 26 bikes on average ([results](docs/results.md)).

## Why residual blocks

Three networks, trained the same way on 100,000 Covertype rows for 6 epochs:

| Network | Parameters | Validation loss | Validation accuracy | Clipped steps, last epoch |
|---|---|---|---|---|
| Shallow tanh MLP | 6,711 | 0.536 | 76.98% | 0% |
| Deep ReLU MLP, 4 layers | 19,191 | 0.414 | 82.71% | 64.7% |
| Residual net, 4 blocks | 36,471 | 0.376 | 84.29% | 4.9% |

In the plain deep network, activations spread 3.4 times wider from layer 1 to layer 4, and 9.4% of the last layer's units died. The residual network had no dead units. [docs/results.md](docs/results.md) covers what the weights and biases did during training.

## Install

Python 3.12 or newer. From a clone of this repository:

```bash
pip install -e .
```

## Use it on your own table

Tell `build_dataset` how to read one row. It shuffles, splits, scales the numbers and indexes the categories, using training rows only.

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
train(net, data.train, data.val, epochs=5)
print(evaluate(net, data.test)["accuracy"])
```

On Windows, put training code under `if __name__ == "__main__":` when you train with `workers=2` or more.

The settings you are most likely to change are named arguments. The rest, such as `patience`, `class_weights` or `activation`, are optional keywords; `TrainOptions` in [trainer.py](puregrad/training/trainer.py) and `NetOptions` in [deep.py](puregrad/models/deep.py) list them all with their defaults.

### Predicting a number

Leave out `class_names`, and `target` can be any number. Predictions and errors come back in its own units, such as a price.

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

## What's inside

| File | Contents |
|---|---|
| `autograd/tensor.py` | `Tensor` and the backward pass, one graph node per batch operation |
| `autograd/ops.py` | Linear, LayerNorm, embeddings, dropout, activations and losses, each with its gradient |
| `autograd/matrix.py`, `autograd/sparse.py` | Row-list math built on `math.sumprod`; kernels that skip zeros |
| `models/deep.py`, `models/mlp.py` | `DeepTabularNet` (classes or numbers) and `TensorMLP` (two classes) |
| `training/optim.py`, `training/loop.py` | Adam and AdamW, warmup + cosine schedule, clipping, early stopping |
| `training/trainer.py`, `training/parallel.py` | Training loop; each batch split across processes |
| `training/monitor.py` | Per-epoch statistics for weights, gradients and activations |
| `data.py`, `metrics.py`, `autograd/gradcheck.py` | Table encoding, metrics, finite-difference checks |

## Examples

Run these from the repository root. Dataset-specific code lives in `examples/`, not in the library.

```bash
python -m examples.download_data                  # all three datasets, about 17 MB
python -m examples.train_deep --dataset adult --workers 2 --test
python -m examples.train_deep --dataset bike-sharing --width 32 --batch-size 128 --epochs 20 --test
python -m examples.tune_adult                     # grid search of TensorMLP
python -m benchmarks.benchmark_mlp                # speed on synthetic data
bash examples/compare.sh                          # the table above

# The 91.08% model: 44 minutes on 2 cores
python -m examples.train_deep --dataset covertype --depth 4 --expansion 1 --dropout 0.05 \
    --epochs 7 --workers 2 --test --save runs/model.json --monitor runs/monitor.json
```

The trained model is in `results/`; load it with `DeepTabularNet.load("results/final_resnet_model.json")`.

## Tests

```bash
python -m unittest
```

The tests compare every operation's gradient with finite differences, `TensorMLP` with the project's first engine, sparse kernels with dense ones, and 1 worker with 2 and 3.

## License

MIT. The datasets are not included; see [docs/results.md](docs/results.md#data) for their credits.
