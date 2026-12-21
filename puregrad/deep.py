"""Deep tabular classifier with embeddings and residual blocks."""
import json
import math
import random
from typing import NamedTuple

from .ops import activate, add, concat, dropout, embedding, layer_norm, linear, softmax
from .tensor import Param, Tensor


class ResidualBlock(NamedTuple):
    norm: tuple     # LayerNorm (gain, shift)
    expand: tuple   # (weight, bias) into the hidden width
    project: tuple  # (weight, bias) back to the model width


class DeepTabularNet:
    """Embeddings + numeric columns -> stem -> blocks -> class logits.

    arch="resnet": blocks are x + W2 . dropout(act(W1 . LayerNorm(x)))
    arch="mlp":    blocks are act(W . x), with no skips or normalization
    """

    def __init__(self, n_numeric, cat_cardinalities, n_classes, width=64, depth=3, emb_dim=8,
                 activation="relu", dropout=0.1, arch="resnet", block_expansion=2, seed=42):
        if arch not in ("resnet", "mlp"):
            raise ValueError("arch must be resnet or mlp")
        if activation not in ("relu", "tanh", "gelu"):
            raise ValueError("activation must be relu, tanh or gelu")
        self.config = {
            "n_numeric": n_numeric, "cat_cardinalities": list(cat_cardinalities),
            "n_classes": n_classes, "width": width, "depth": depth, "emb_dim": emb_dim,
            "activation": activation, "dropout": dropout, "arch": arch,
            "block_expansion": block_expansion, "seed": seed,
        }
        self.activation = activation
        self.dropout = dropout
        self.arch = arch
        self.init_rng = random.Random(seed)
        self.dropout_rng = random.Random(seed + 1)
        self.params = []

        self.embeddings = [self._embedding(f"emb{j}", size, emb_dim)
                           for j, size in enumerate(cat_cardinalities)]
        self.stem = self._linear("stem", n_numeric + emb_dim * len(cat_cardinalities), width)
        if arch == "resnet":
            self.blocks = [self._residual_block(f"block{i}", width, width * block_expansion, depth)
                           for i in range(depth)]
            self.head_norm = self._layer_norm("head.ln", width)
        else:
            self.blocks = [self._linear(f"layer{i}", width, width) for i in range(depth)]
        self.head = self._linear("head", width, n_classes, scale=0.5)

    # -- parameters ------------------------------------------------------------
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
        weight = [[self.init_rng.uniform(-limit, limit) for _ in range(fan_out)]
                  for _ in range(fan_in)]
        return (self._param(f"{name}.weight", "weight", weight),
                self._param(f"{name}.bias", "bias", [[0.0] * fan_out]))

    def _residual_block(self, name, width, hidden, depth):
        # A small output layer makes each block start close to the identity.
        return ResidualBlock(self._layer_norm(f"{name}.ln", width),
                             self._linear(f"{name}.fc1", width, hidden),
                             self._linear(f"{name}.fc2", hidden, width, 1.0 / math.sqrt(2 * depth)))

    def n_parameters(self):
        return sum(param.size for param in self.params)

    # -- forward ---------------------------------------------------------------
    def forward(self, numeric, categorical, train=False, record=None):
        """Logits as a Tensor.

        numeric is a list of rows (or None), categorical a list of index columns.
        `record`, if given, collects each layer's outputs.
        """
        record = {} if record is None else record
        p = self.dropout if train else 0.0
        x = linear(self._input_features(numeric, categorical), *self.stem)
        if self.arch == "mlp":
            x = activate(x, self.activation)
        record["stem"] = x.data
        for i, block in enumerate(self.blocks):
            if self.arch == "resnet":
                hidden = linear(layer_norm(x, *block.norm), *block.expand)
                hidden = activate(hidden, self.activation)
                record[f"block{i}.hidden"] = hidden.data
                x = add(x, linear(dropout(hidden, p, self.dropout_rng), *block.project))
            else:
                x = activate(linear(x, *block), self.activation)
                record[f"layer{i}"] = x.data
                x = dropout(x, p, self.dropout_rng)
        if self.arch == "resnet":
            x = activate(layer_norm(x, *self.head_norm), self.activation)
        return linear(x, *self.head)

    def _input_features(self, numeric, categorical):
        parts = [embedding(column, table) for column, table in zip(categorical, self.embeddings)]
        if numeric and numeric[0]:
            parts.insert(0, Tensor.constant(numeric))
        return parts[0] if len(parts) == 1 else concat(parts)

    def predict_proba(self, numeric, categorical, chunk=2048):
        """One list of class probabilities per row."""
        probs = []
        for start in range(0, len(numeric or categorical[0]), chunk):
            rows = slice(start, start + chunk)
            logits = self.forward(numeric and numeric[rows], [col[rows] for col in categorical])
            probs.extend(softmax(row)[0] for row in logits.data)
        return probs

    # -- saving ----------------------------------------------------------------
    def state_dict(self):
        return {"config": self.config, "params": {p.name: p.tensor.data for p in self.params}}

    def save(self, path):
        with open(path, "w") as file:
            json.dump(self.state_dict(), file)

    @classmethod
    def load(cls, path):
        with open(path) as file:
            state = json.load(file)
        model = cls(**state["config"])
        for param in model.params:
            param.tensor.data = state["params"][param.name]
        return model
