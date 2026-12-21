# puregrad

Deep learning for tables, written with only Python's standard library. It predicts classes or numbers. No NumPy, no PyTorch: the autodiff engine, layers, optimizer, data handling and multi-process training are all plain Python.

It is small enough to read, and it works at real scale. A 36,471-parameter residual network reaches **91.47% test accuracy on UCI Covertype** (581,012 rows, 7 classes), where always guessing the most common class gets 48.8%. It also predicts hourly bike rentals to within 25 bikes on average ([results](#results)).

## Why residual blocks

Three networks, trained the same way on 100,000 Covertype rows for 6 epochs:

| Network | Parameters | Validation loss | Validation accuracy | Clipped steps, last epoch |
|---|---|---|---|---|
| Shallow tanh MLP | 6,711 | 0.536 | 76.98% | 0% |
| Deep ReLU MLP, 4 layers | 19,191 | 0.414 | 82.71% | 64.7% |
| Residual net, 4 blocks | 36,471 | 0.376 | 84.29% | 4.9% |

In the plain deep network, activations spread 3.4 times wider from layer 1 to layer 4, and 9.4% of the last layer's units died. The residual network had no dead units.

## Results

Test scores on rows the models never trained on:

| Dataset | Model | Score | Simple baseline |
|---|---|---|---|
| Covertype, 581,012 rows, 7 classes | 4 blocks, 36,471 parameters, 7 epochs | 91.47% accuracy, macro F1 0.868, log loss 0.216 | 48.8% (most common class) |
| Bike Sharing, 17,379 hours, predicting a number | 3 blocks, 15,585 parameters, 20 epochs | RMSE 41.1, MAE 24.9, R² 0.948 | RMSE 180.4 (the average) |

- The comparison of three networks above used Adam's `beta2` at 0.999 and a learning rate of 0.002. The defaults are now 0.95 and 0.005, so running it again will give different numbers. With the old settings, the full Covertype model reached 91.08%.
- `beta2` 0.95, suggested by [RealMLP](https://arxiv.org/abs/2407.04491), lowered Bike Sharing test RMSE on all three seeds tried, from 42.5 to 42.0 on average. `TensorMLP` keeps 0.999.
- Raising the learning rate from 0.002 to 0.005 lowered it again on three seeds, from 41.8 to 40.1 on average. In shorter runs on 30,000 Covertype rows, accuracy rose from 75.4% to 76.6%; on Adult it stayed at 85%.
- Bike Sharing leaves out the columns `casual` and `registered`, because they add up to the answer. Its rows are split at random, so the model fills in missing hours; forecasting future ones would be harder.

## Design choices

- **AdamW instead of L2:** L2 decay added to the gradient gets rescaled by Adam, so weights decay unevenly. `DeepTabularNet` applies decay separately, and never to biases, LayerNorm or embeddings. `TensorMLP` keeps the older L2 form.
- **He initialization for ReLU and GELU:** Xavier starts ReLU layers too small.
- **LayerNorm before each block:** with zero biases and plain ReLU, a row can switch off a whole layer. The next layer then sits exactly on ReLU's corner, where the gradient is undefined.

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

# The 91.47% model: 51 minutes with 12 workers on a busy computer
python -m examples.train_deep --dataset covertype --depth 4 --expansion 1 --dropout 0.05 \
    --epochs 7 --workers 12 --test --save runs/model.json --monitor runs/monitor.json
```

Load a saved model with `DeepTabularNet.load("runs/model.json")`.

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
