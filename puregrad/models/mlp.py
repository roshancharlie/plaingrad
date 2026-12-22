"""Fully connected binary classifier."""
import math
import random
from dataclasses import dataclass
from itertools import batched, pairwise

from ..autograd.ops import activate, binary_cross_entropy, linear, sigmoid
from ..autograd.sparse import density, is_sparse, to_sparse
from ..autograd.tensor import Tensor
from ..training.loop import EarlyStopping, shuffled_batches
from ..training.optim import Adam, clip_scale
from .init import init_linear


@dataclass(frozen=True)
class FitOptions:
    """The rarely changed options of TensorMLP.fit."""

    weight_decay: float = 1e-5
    clip: float | None = 1.0     # largest global gradient norm
    patience: int | None = None  # epochs without improvement before stopping
    min_delta: float = 1e-6      # smallest drop in loss that counts as improvement
    verbose: bool = False


class TensorMLP:
    def __init__(self, layer_sizes, seed=42, activation="tanh", sparse_inputs="auto"):
        """sparse_inputs="auto" uses sparse kernels when under 40% of inputs are non-zero."""
        if len(layer_sizes) < 2 or min(layer_sizes) <= 0:
            raise ValueError("layer_sizes must have at least two positive sizes")
        if layer_sizes[-1] != 1:
            raise ValueError("Binary classification needs one output")
        if activation not in ("tanh", "relu", "leaky_relu"):
            raise ValueError("activation must be tanh, relu or leaky_relu")
        if sparse_inputs not in (True, False, "auto"):
            raise ValueError('sparse_inputs must be True, False or "auto"')
        self.layer_sizes = list(layer_sizes)
        self.activation = activation
        self.sparse_inputs = sparse_inputs
        self.layers = self._init_layers(random.Random(seed))
        self.params = [param for layer in self.layers for param in layer]
        self.optimizer = Adam(self.params, decoupled=False, betas=(0.9, 0.999))

    def _init_layers(self, rng):
        layers = []
        for i, (fan_in, fan_out) in enumerate(pairwise(self.layer_sizes)):
            limit = math.sqrt(6.0 / (fan_in + fan_out))  # Xavier
            layers.append(init_linear(f"layer{i}", rng, fan_in, fan_out, limit))
        return layers

    def prepare(self, X):
        if is_sparse(X):
            return X
        use_sparse = density(X) < 0.4 if self.sparse_inputs == "auto" else self.sparse_inputs
        return to_sparse(X) if use_sparse else X

    def forward(self, X, record=None):
        """Return logits; `record` collects activations."""
        record = {} if record is None else record
        x = Tensor.constant(X)
        *hidden, output = self.layers
        for i, (weight, bias) in enumerate(hidden):
            x = activate(linear(x, weight.tensor, bias.tensor), self.activation)
            record[f"layer{i}"] = x.data
        weight, bias = output
        return linear(x, weight.tensor, bias.tensor)

    def logits(self, X, chunk=4096):
        return [z for rows in batched(self.prepare(X), chunk) for (z,) in self.forward(rows).data]

    def predict_proba(self, X):
        """Probability of class 1 for each row."""
        return list(map(sigmoid, self.logits(X)))

    def predict(self, X, threshold=0.5):
        return [int(p >= threshold) for p in self.predict_proba(X)]

    def loss(self, X, y):
        return binary_cross_entropy(self.forward(X), y)

    def mean_loss(self, X, y):
        logits = Tensor.constant([[z] for z in self.logits(X)])
        return binary_cross_entropy(logits, y).data[0][0]

    def fit(self, X, y, validation_data=None, epochs=20, batch_size=128, lr=0.01, **options):
        """Keep the best validation weights; return one record per epoch.

        See FitOptions for `options`.
        """
        options = FitOptions(**options)
        self._check_training_data(X, y)
        X = self.prepare(X)
        self.optimizer.weight_decay = options.weight_decay
        stopper = EarlyStopping(self.optimizer, options.patience, options.min_delta)
        rng = random.Random(self.layer_sizes[0] * 1009 + len(X) + self.optimizer.steps)
        history = []
        for epoch in range(1, epochs + 1):
            batches = shuffled_batches(len(X), batch_size, rng)
            online_loss, clipped = self._run_epoch(X, y, batches, lr, options.clip)
            # a full pass over X only when it decides early stopping; otherwise the epoch's own loss
            train_loss = online_loss if validation_data else self.mean_loss(X, y)
            val_loss = self.mean_loss(*validation_data) if validation_data else train_loss
            history.append({"epoch": epoch, "loss": train_loss, "online_loss": online_loss,
                            "val_loss": val_loss, "grad_clip_fraction": clipped})
            if options.verbose:
                print(f"epoch {epoch:3d} train {train_loss:.6f} val {val_loss:.6f}")
            stopper.update(val_loss)
            if stopper.should_stop:
                break
        if validation_data:
            stopper.restore_best()
        return history

    def _run_epoch(self, X, y, batches, lr, clip):
        """Return (mean loss, share of clipped steps)."""
        loss_sum, scales = 0.0, []
        for ids in batches:
            loss = self.loss([X[i] for i in ids], [y[i] for i in ids])
            loss.backward()
            loss_sum += loss.data[0][0] * len(ids)
            scales.append(clip_scale(self.params, clip))
            self.optimizer.step(lr, scales[-1])
        return loss_sum / len(X), sum(scale < 1.0 for scale in scales) / len(scales)

    def _check_training_data(self, X, y):
        if not X or len(X) != len(y):
            raise ValueError("X and y must have the same non-zero length")
        if any(len(row) != self.layer_sizes[0] for row in X):
            raise ValueError("Feature count does not match the input layer")
        if not set(y) <= {0, 1}:
            raise ValueError("Targets must be 0 or 1")
