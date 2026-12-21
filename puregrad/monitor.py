"""Record how weights, gradients and activations change during training."""
import json
import math
from collections import defaultdict
from contextlib import contextmanager
from statistics import fmean

from .matrix import dot, flatten, l2_norm, mean_and_std


def histogram(values, bins=30):
    low, high = min(values), max(values)
    if high == low:
        high = low + 1e-9
    width = (high - low) / bins
    counts = [0] * bins
    for v in values:
        counts[min(bins - 1, int((v - low) / width))] += 1
    return {"lo": low, "hi": high, "counts": counts}


def activation_stats(rows, activation, is_hidden=True):
    """Spread of a layer's outputs, plus dead ReLU units or saturated tanh values."""
    values = flatten(rows)
    mean, std = mean_and_std(values)
    stats = {"mean": mean, "std": std, "hist": histogram(values)}
    if activation == "relu" and is_hidden:
        stats["dead_unit_frac"] = fmean(max(unit) <= 0.0 for unit in zip(*rows))
        stats["zero_frac"] = fmean(v <= 0.0 for v in values)
    if activation == "tanh":
        stats["saturated_frac"] = fmean(abs(v) > 0.95 for v in values)
    return stats


class WeightMonitor:
    def __init__(self, model, sample=None):
        """sample: (numeric, categorical) rows used to measure activations."""
        self.model = model
        self.sample = sample
        self.epochs = []
        self._reset()

    def _reset(self):
        self._grad_norms = defaultdict(list)
        self._update_ratios = defaultdict(list)

    @contextmanager
    def watch_step(self):
        """Wrap one optimizer step to record gradient norms and update sizes."""
        before = [param.tensor.data[:] for param in self.model.params]
        yield
        for param, old in zip(self.model.params, before):
            self._grad_norms[param.name].append(l2_norm(param.tensor.grad))
            old_norm = l2_norm(old)
            # Biases start at 0, where the ratio means nothing.
            if old_norm > 1e-6 * math.sqrt(param.size):
                change = ([a - b for a, b in zip(*rows)] for rows in zip(param.tensor.data, old))
                self._update_ratios[param.name].append(l2_norm(change) / old_norm)

    def on_epoch(self, epoch, metrics):
        self.epochs.append({"epoch": epoch,
                            "params": {p.name: self._param_stats(p) for p in self.model.params},
                            "activations": self._activation_stats(),
                            "metrics": metrics})
        self._reset()

    def _param_stats(self, param):
        rows = param.tensor.data
        values = flatten(rows)
        mean, std = mean_and_std(values)
        grad_norms, ratios = self._grad_norms[param.name], self._update_ratios[param.name]
        stats = {"kind": param.kind, "shape": list(param.tensor.shape),
                 "mean": mean, "std": std, "l2": l2_norm(rows),
                 "min": min(values), "max": max(values),
                 "near_zero_frac": fmean(abs(v) < 1e-3 for v in values),
                 "hist": histogram(values),
                 "grad_norm": fmean(grad_norms) if grad_norms else None,
                 "update_ratio": fmean(ratios) if ratios else None}
        if param.kind == "weight" and min(param.tensor.shape) > 1:
            unit_norms = [math.sqrt(dot(unit, unit)) for unit in zip(*rows)]
            stats["unit_norm_min"], stats["unit_norm_max"] = min(unit_norms), max(unit_norms)
        return stats

    def _activation_stats(self):
        if self.sample is None:
            return {}
        record = {}
        self.model.forward(*self.sample, record=record)
        return {name: activation_stats(rows, self.model.activation, is_hidden=name != "stem")
                for name, rows in record.items()}

    def save(self, path):
        with open(path, "w") as file:
            json.dump({"config": self.model.config, "epochs": self.epochs}, file)
