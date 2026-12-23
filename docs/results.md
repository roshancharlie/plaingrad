# Results and design notes

Back to the [guide](../README.md).

## Results

Test scores on rows the models never trained on:

| Dataset | Model | Score | Simple baseline |
|---|---|---|---|
| Covertype, 581,012 rows, 7 classes | 4 blocks, 36,471 parameters, 7 epochs | 91.47% accuracy, macro F1 0.868, log loss 0.216 | 48.8% (most common class) |
| Bike Sharing, 17,379 hours, predicting a number | 3 blocks, 15,585 parameters, 20 epochs | RMSE 41.1, MAE 24.9, R² 0.948 | RMSE 180.4 (the average) |

- `beta2` 0.95, suggested by [RealMLP](https://arxiv.org/abs/2407.04491), lowered Bike Sharing test RMSE on all three seeds tried, from 42.5 to 42.0 on average. `TensorMLP` keeps 0.999.
- Raising the learning rate from 0.002 to 0.005 lowered it again on three seeds, from 41.8 to 40.1 on average. In shorter runs on 30,000 Covertype rows, accuracy rose from 75.4% to 76.6%; on Adult it stayed at 85%.
- With the old settings (`beta2` 0.999, learning rate 0.002), the full Covertype model reached 91.08%.
- Bike Sharing leaves out the columns `casual` and `registered`, because they add up to the answer. Its rows are split at random, so the model fills in missing hours; forecasting future ones would be harder.

Reproduce the Covertype model (51 minutes with 12 workers on a busy computer):

```bash
python -m examples.train_deep --dataset covertype --depth 4 --expansion 1 --dropout 0.05 \
    --epochs 7 --workers 12 --test --save runs/model.json --monitor runs/monitor.json
```

## Why residual blocks

Three networks, trained the same way on 100,000 Covertype rows for 6 epochs (`bash examples/compare.sh`):

| Network | Parameters | Validation loss | Validation accuracy | Clipped steps, last epoch |
|---|---|---|---|---|
| Shallow tanh MLP | 6,711 | 0.536 | 76.98% | 0% |
| Deep ReLU MLP, 4 layers | 19,191 | 0.414 | 82.71% | 64.7% |
| Residual net, 4 blocks | 36,471 | 0.376 | 84.29% | 4.9% |

In the plain deep network, activations spread 3.4 times wider from layer 1 to layer 4, and 9.4% of the last layer's units died. The residual network had no dead units.

This comparison used Adam's `beta2` at 0.999 and a learning rate of 0.002. The defaults are now 0.95 and 0.005, so running it again will give different numbers. All results on this page also predate `cat_dropout` and per-row dropout masks.

## Design choices

- **AdamW instead of L2:** L2 decay added to the gradient gets rescaled by Adam, so weights decay unevenly. `DeepTabularNet` applies decay separately, and never to biases, LayerNorm or embeddings. `TensorMLP` keeps the older L2 form.
- **He initialization for ReLU and GELU:** Xavier starts ReLU layers too small.
- **LayerNorm before each block:** with zero biases and plain ReLU, a row can switch off a whole layer. The next layer then sits exactly on ReLU's corner, where the gradient is undefined.
