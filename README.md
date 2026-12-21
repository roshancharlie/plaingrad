# Pure-Python deep tabular networks (v3)

Standard-library Python only: no NumPy, PyTorch or TensorFlow anywhere in the model, training or data loading.

## What's new in v3

| File | Purpose |
|---|---|
| `pure_python_deep_nn.py` | New layers + training on top of the v2 Tensor engine |
| `tabular_data.py` | Adult and Covertype loaders (categoricals → embedding indices) |
| `run_deep.py` | Command-line training / evaluation |
| `compare.sh` | The 3-architecture comparison |
| `export_dashboard_data.py` | Turns weight-monitor logs into dashboard data |
| `test_deep_nn.py` | Finite-difference checks of every new op, dropout, class weights, save/load, 1-vs-2-core equivalence |

v2 files (`pure_python_tensor_autodiff_nn.py`, benchmarks, `test_autodiff.py`) are unchanged.

### New building blocks
- **Softmax cross-entropy** for multiclass, optional class weights.
- **Residual blocks** (pre-norm): `x + W2 · dropout(act(W1 · LayerNorm(x)))`.
- **LayerNorm** with learnable gain γ and shift β.
- **Embeddings** for categorical columns (replaces one-hot), sparse scatter-add gradients.
- **Dropout** (inverted, training only).
- **GELU** activation (tanh approximation), alongside ReLU and tanh.
- **AdamW**: weight decay decoupled from the adaptive step and never applied to biases or LayerNorm.
- **Warmup + cosine** learning-rate schedule, global-norm gradient clipping.
- **Activation-aware init**: He for ReLU/GELU, Xavier for tanh; residual output layers scaled by 1/√(2·depth).
- **Multi-core data-parallel training** with `multiprocessing` (fork): each batch is split across processes and gradients are combined exactly (1 vs 2 cores: identical weights to 1e-16).
- **WeightMonitor**: per tensor and per epoch — mean, std, L2 norm, max |value|, share near zero, histogram, average gradient norm, update-to-weight ratio, per-unit weight norms; per layer — activation spread, dead ReLU units, zero outputs, tanh saturation.
- `save()` / `load()` to JSON.

### What was missing in how weights and biases were handled (and is fixed)
1. **Coupled L2 decay**: v2 added decay into the gradient before Adam, so Adam's scaling weakened it unevenly. Now AdamW.
2. **Xavier init for ReLU**: too small for ReLU nets; now He for ReLU/GELU.
3. **Zero biases + plain ReLU**: the gradient check found rows where every unit of a layer is off, so the next layer receives exactly its bias (0) and sits on ReLU's corner. LayerNorm + residual connections avoid it.
4. **No normalization**: in a 4-layer plain MLP the activation spread grew 4× from layer 1 to layer 4 and gradients were clipped on ~65% of steps. LayerNorm fixes this.
5. **No visibility**: the WeightMonitor and dashboard now show what every weight and bias tensor does over training.

## Speed
Pure Python's ceiling is ~7 ns per multiply-add (`math.sumprod`). The 36k-parameter residual net trains at ~1,000 rows/s on 2 cores; one full Covertype epoch (406,709 rows) takes ~6.5 minutes.

## Reproduce
```bash
python test_deep_nn.py
# Covertype: download covtype.data from https://huggingface.co/datasets/mstz/covertype (original UCI file)
python run_deep.py --dataset covertype --path data/covtype.data --arch resnet --depth 4 --width 64 \
    --expansion 1 --dropout 0.05 --epochs 7 --workers 2 --monitor runs/final_resnet.json \
    --save runs/final_resnet_model.json --test
bash compare.sh data/covtype.data          # 3-architecture comparison on a 100k subset
python run_deep.py --dataset adult --path data/adult.data --epochs 10 --workers 2
```

## Results on UCI Covertype (581,012 rows, 7 classes)

Split (fixed seed): 406,709 train / 58,101 validation / 116,202 test.

**Architecture comparison** (100k-row training subset, 6 epochs, same optimizer and schedule, validation set):

| Network | Params | Val loss | Val accuracy | Steps clipped (last epoch) |
|---|---|---|---|---|
| Shallow tanh MLP, 1 hidden layer (v2 style) | 6,711 | 0.536 | 76.98% | 0% |
| Deep ReLU MLP, 4 layers, no skips | 19,191 | 0.414 | 82.71% | 64.7% |
| Residual net, 4 blocks + LayerNorm + embeddings | 36,471 | 0.376 | 84.29% | 4.9% |

**Final model** (residual net, full training set, 7 epochs, 44 min on 2 CPU cores):

- Test accuracy **91.08%** (always predicting the most common class: 48.8%)
- Test macro F1 0.861, test log loss 0.223
- Test F1 by class: Lodgepole Pine 0.925, Krummholz 0.918, Spruce/Fir 0.907, Ponderosa Pine 0.906, Douglas-fir 0.818, Cottonwood/Willow 0.805, Aspen 0.747
- Validation loss was still falling at epoch 7, so more epochs would likely help. For reference, tuned tree ensembles reach ~95–97% on this dataset.

**What the weight monitor showed**
- Plain deep MLP: activation spread grew from 0.71 (layer 1) to 2.39 (layer 4); 9.4% of layer-4 units were dead. Residual net: spread stays between 0.5 and 1.05, 0 dead units.
- Biases act as ReLU thresholds: block 1's first-layer bias drifted from −0.098 (epoch 1) to −0.207 (epoch 7), and the share of its outputs switched off rose from 61.1% to 72.6%.
- The output LayerNorm gain grew from 1.0 to 1.50, sharpening predictions. Gradient clipping rose from 2.8% of steps (epoch 3) to 22.8% (epoch 7) while validation loss kept falling.
- Update-to-weight ratio: ~2.4e-3 per step in epoch 1, ~1.5e-4 by epoch 7 as the learning rate decayed (healthy range ≈ 1e-3).

`runs/` holds the trained model (`final_resnet_model.json`, load with `DeepTabularNet.load`), every monitor log and the training logs. `dashboard/` holds the dashboard page and its data files.
