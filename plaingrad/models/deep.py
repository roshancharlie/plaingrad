"""Deep tabular classifier with embeddings and residual blocks."""
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from typing import NamedTuple

from ..autograd.matrix import argmax
from ..autograd.ops import (
    activate,
    add,
    concat,
    dropout,
    embedding,
    layer_norm,
    linear,
    mean_squared_error,
    softmax,
    softmax_cross_entropy,
)
from ..autograd.tensor import Param, Tensor
from .init import init_linear


@dataclass(frozen=True)
class NetOptions:
    """The rarely changed options of DeepTabularNet."""

    arch: str = "resnet"      # "resnet" (residual blocks), "mlp" (plain layers) or "linear"
    activation: str = "relu"  # "relu", "tanh" or "gelu"
    emb_dim: int = 8          # size of each category embedding
    block_expansion: int = 2  # hidden width of a residual block / width
    cat_dropout: float = 0.05  # share of categories hidden in training, to train "unknown"
    seed: int = 42

    def __post_init__(self):
        if self.arch not in ("resnet", "mlp", "linear"):
            raise ValueError("arch must be resnet, mlp or linear")
        if self.activation not in ("relu", "tanh", "gelu"):
            raise ValueError("activation must be relu, tanh or gelu")
        if not 0.0 <= self.cat_dropout < 1.0:
            raise ValueError("cat_dropout must be at least 0 and below 1")


class ResidualBlock(NamedTuple):
    norm: tuple     # LayerNorm (gain, shift)
    expand: tuple   # (weight, bias) into the hidden width
    project: tuple  # (weight, bias) back to the model width


class DeepTabularNet:
    """Predicts classes, or one number if n_classes is None. See NetOptions for `options`."""

    def __init__(self, n_numeric, cat_cardinalities, n_classes, width=64, depth=3, dropout=0.1,
                 target_scale=(0.0, 1.0), **options):
        options = NetOptions(**options)
        self.config = {
            "n_numeric": n_numeric, "cat_cardinalities": list(cat_cardinalities),
            "n_classes": n_classes, "width": width, "depth": depth, "dropout": dropout,
            "target_scale": target_scale, **asdict(options),
        }
        self.arch = options.arch
        self.activation = options.activation
        self.dropout = dropout
        self.cat_dropout = options.cat_dropout
        self.is_regression = n_classes is None
        self.target_scale = target_scale
        self.init_rng = random.Random(options.seed)
        self.dropout_rng = random.Random(options.seed + 1)
        self.params = []

        self.embeddings = [self._embedding(f"emb{j}", size, options.emb_dim)
                           for j, size in enumerate(cat_cardinalities)]
        n_inputs = n_numeric + options.emb_dim * len(cat_cardinalities)
        if self.arch == "linear":  # logistic regression; embeddings into one layer stay linear
            self.head = self._linear("head", n_inputs, n_classes or 1)
            return
        self.stem = self._linear("stem", n_inputs, width)
        if self.arch == "resnet":
            hidden = width * options.block_expansion
            self.blocks = [self._residual_block(f"block{i}", width, hidden, depth)
                           for i in range(depth)]
            self.head_norm = self._layer_norm("head.ln", width)
        else:
            self.blocks = [self._linear(f"layer{i}", width, width) for i in range(depth)]
        self.head = self._linear("head", width, n_classes or 1, scale=0.5)

    def _param(self, name, kind, data):
        tensor = Tensor(data)
        self.params.append(Param(name, kind, tensor))
        return tensor

    def _embedding(self, name, n_categories, dim):
        std = 1.0 / math.sqrt(dim)
        return self._param(name, "embedding", [[self.init_rng.gauss(0.0, std) for _ in range(dim)]
                                               for _ in range(n_categories)])

    def _layer_norm(self, name, width):
        return (self._param(f"{name}.gamma", "ln_gain", [[1.0] * width]),
                self._param(f"{name}.beta", "ln_bias", [[0.0] * width]))

    def _linear(self, name, fan_in, fan_out, scale=1.0):
        fan = fan_in + fan_out if self.activation == "tanh" else fan_in  # Xavier or He
        limit = scale * math.sqrt(6.0 / fan)
        weight, bias = init_linear(name, self.init_rng, fan_in, fan_out, limit)
        self.params += [weight, bias]
        return weight.tensor, bias.tensor

    def _residual_block(self, name, width, hidden, depth):
        # Small fc2: blocks start near identity.
        return ResidualBlock(self._layer_norm(f"{name}.ln", width),
                             self._linear(f"{name}.fc1", width, hidden),
                             self._linear(f"{name}.fc2", hidden, width, 1.0 / math.sqrt(2 * depth)))

    def n_parameters(self):
        return sum(param.size for param in self.params)

    def forward(self, numeric, categorical, train=False, record=None):
        """Return raw outputs for numeric rows and categorical columns.

        `record` collects activations.
        """
        record = {} if record is None else record
        p, hidden_share = (self.dropout, self.cat_dropout) if train else (0.0, 0.0)
        rngs = self._row_rngs(len(numeric or categorical[0])) if p or hidden_share else None
        if hidden_share:  # index 0 is "unknown"
            categorical = [[0 if rng.random() < hidden_share else i for i, rng in zip(column, rngs)]
                           for column in categorical]
        x = self._input_features(numeric, categorical)
        if self.arch == "linear":
            return linear(x, *self.head)
        x = linear(x, *self.stem)
        if self.arch == "mlp":
            x = activate(x, self.activation)
        record["stem"] = x.data
        for i, block in enumerate(self.blocks):
            if self.arch == "resnet":
                hidden = linear(layer_norm(x, *block.norm), *block.expand)
                hidden = activate(hidden, self.activation)
                record[f"block{i}.hidden"] = hidden.data
                x = add(x, linear(dropout(hidden, p, rngs), *block.project))
            else:
                x = activate(linear(x, *block), self.activation)
                record[f"layer{i}"] = x.data
                x = dropout(x, p, rngs)
        if self.arch == "resnet":
            x = activate(layer_norm(x, *self.head_norm), self.activation)
        return linear(x, *self.head)

    def _row_rngs(self, n_rows):
        # One generator per row: a row's masks do not depend on how a batch is split.
        return [random.Random(self.dropout_rng.getrandbits(64)) for _ in range(n_rows)]

    def _input_features(self, numeric, categorical):
        parts = [embedding(column, table) for column, table in zip(categorical, self.embeddings)]
        if numeric and numeric[0]:
            parts.insert(0, Tensor.constant(numeric))
        return parts[0] if len(parts) == 1 else concat(parts)

    def loss(self, data, class_weights=None, train=False):
        numeric, categorical, targets = data
        outputs = self.forward(numeric, categorical, train)
        if not self.is_regression:
            return softmax_cross_entropy(outputs, targets, class_weights)
        if class_weights:
            raise ValueError("class_weights only apply to classification")
        mean, std = self.target_scale
        return mean_squared_error(outputs, [(t - mean) / std for t in targets])

    def predict(self, numeric, categorical):
        """One class id per row, or one number in the target's own units."""
        outputs = self._predict_outputs(numeric, categorical)
        if self.is_regression:
            mean, std = self.target_scale
            return [mean + std * value for (value,) in outputs]
        return list(map(argmax, outputs))

    def predict_proba(self, numeric, categorical):
        """One list of class probabilities per row."""
        if self.is_regression:
            raise ValueError("a regression model has no class probabilities; use predict()")
        return [softmax(row)[0] for row in self._predict_outputs(numeric, categorical)]

    def _predict_outputs(self, numeric, categorical, chunk=2048):
        for start in range(0, len(numeric or categorical[0]), chunk):
            rows = slice(start, start + chunk)
            yield from self.forward(numeric and numeric[rows],
                                    [column[rows] for column in categorical]).data

    def state_dict(self):
        return {"config": self.config, "params": {p.name: p.tensor.data for p in self.params}}

    def save(self, path):
        # Write beside the target, then swap: a crash mid-write leaves the old file whole.
        temp = f"{path}.tmp"
        with open(temp, "w") as file:
            json.dump(self.state_dict(), file)
        os.replace(temp, path)

    @classmethod
    def load(cls, path):
        with open(path) as file:
            state = json.load(file)
        model = cls(**state["config"])
        for param in model.params:
            param.tensor.data = state["params"][param.name]
        return model
