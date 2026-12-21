# Results

All numbers come from the logs in [`results/`](../results). The classification runs were recorded before the code was reorganized into this package, on 2 CPU cores. Scoring the saved Covertype model with the current code gives the same 91.08%.

## Covertype

581,012 rows, split with a fixed seed into 406,709 training, 58,101 validation and 116,202 test rows.

**Final model:** a residual network with 4 blocks and 36,471 parameters, trained for 7 epochs in 44 minutes (about 1,070 rows/s).

| Test metric | Value |
|---|---|
| Accuracy | 91.08% |
| Most common class | 48.8% |
| Macro F1 | 0.861 |
| Log loss | 0.223 |

| Cover type | F1 |
|---|---|
| Lodgepole Pine | 0.925 |
| Krummholz | 0.918 |
| Spruce/Fir | 0.907 |
| Ponderosa Pine | 0.906 |
| Douglas-fir | 0.818 |
| Cottonwood/Willow | 0.805 |
| Aspen | 0.747 |

Validation loss was still falling at epoch 7, so longer training would probably help.

## Bike Sharing (predicting a number)

17,379 hours of bike rentals, split into 12,167 training, 1,737 validation and 3,475 test rows. The task is to predict how many bikes were rented in an hour from the weather, season, hour and day.

**Model:** a residual network with 3 blocks and 15,585 parameters, trained for 20 epochs in under 4 minutes with 2 worker processes. The weights from epoch 18, the best on validation, were kept.

| Test metric | Model | Always predicting the average |
|---|---|---|
| RMSE | 43.0 bikes | 180.4 bikes |
| MAE | 26.0 bikes | |
| R² | 0.943 | about 0 |

- The columns `casual` and `registered` are left out, because they add up to the answer.
- Rows are split at random, so the model sees other hours of the same days. This measures filling in missing hours, not forecasting future ones, which would be harder.

## What the weights and biases did

`WeightMonitor` recorded every tensor once per epoch.

**Depth without normalization is unstable.** In the 4-layer plain MLP, activation spread (standard deviation) grew from 0.71 in layer 1 to 2.39 in layer 4, and 9.4% of layer 4's units were dead. Between 65% and 72% of steps hit the gradient clip. In the residual network, trained on the same rows, spread stayed below 1, no unit died, and 4–9% of steps were clipped.

**Biases act as ReLU thresholds.** In the final model, the mean bias of block 1's first layer moved from −0.098 after epoch 1 to −0.207 after epoch 7. The share of its outputs that were zero rose from 61.1% to 72.6%, so the block learned to respond to fewer rows.

**Clipping rose while the model improved.** Clipped steps fell to 2.8% in epoch 3, then climbed to 22.8% in epoch 7, while validation loss kept dropping. Over the same epochs the output LayerNorm gain grew to 1.50 from its initial 1.0. A larger gain sharpens the predictions, which likely makes the remaining mistakes produce larger gradients.

**Updates shrank with the learning rate.** The average update to a weight tensor went from 0.32% of its size per step in epoch 1 to 0.016% in epoch 7.

## Design choices these led to

- **AdamW instead of L2:** L2 decay added to the gradient gets rescaled by Adam, so weights decay unevenly. `DeepTabularNet` applies decay separately, and never to biases, LayerNorm or embeddings. `TensorMLP` keeps the older L2 form.
- **He initialization for ReLU and GELU:** Xavier starts ReLU layers too small.
- **LayerNorm before each block:** with zero biases and plain ReLU, a row can switch off a whole layer. The next layer then sits exactly on ReLU's corner, where the gradient is undefined.

## Data

All three datasets are from the UCI Machine Learning Repository, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `examples/download_data.py` fetches them.

- Blackard, J. (1998). *Covertype*. <https://doi.org/10.24432/C50K5N>
- Becker, B. and Kohavi, R. (1996). *Adult*. <https://doi.org/10.24432/C5XW20>
- Fanaee-T, H. (2013). *Bike Sharing*. <https://doi.org/10.24432/C5W894>
