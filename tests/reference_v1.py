"""Pure-Python, batch/tensor-level reverse-mode autodiff MLP.

Only Python's standard library is required. Data is represented by nested lists.
The engine records one graph node per tensor operation (not per scalar), which
reduces Python object/closure and graph-traversal overhead versus scalar AD.
"""
from __future__ import annotations
import math
import random
import time
from typing import Sequence


def _zeros(rows: int, cols: int) -> list[list[float]]:
    return [[0.0] * cols for _ in range(rows)]


class Tensor:
    __slots__ = ("data", "grad", "_prev", "_backward", "shape", "_op")

    def __init__(self, data, _children=(), _op=""):
        if not data or not isinstance(data[0], (list, tuple)):
            raise ValueError("Tensor data must be a non-empty 2D sequence")
        cols = len(data[0])
        if cols == 0 or any(len(row) != cols for row in data):
            raise ValueError("Tensor must be rectangular and non-empty")
        self.data = [[float(v) for v in row] for row in data]
        self.shape = (len(self.data), cols)
        self.grad = _zeros(*self.shape)
        self._prev = tuple(_children)
        self._backward = lambda upstream: None
        self._op = _op

    def matmul(self, other: "Tensor") -> "Tensor":
        if self.shape[1] != other.shape[0]:
            raise ValueError(f"matmul mismatch: {self.shape} @ {other.shape}")
        a, b = self.data, other.data
        m, k, n = self.shape[0], self.shape[1], other.shape[1]
        out_data = _zeros(m, n)
        for i in range(m):
            ai = a[i]
            oi = out_data[i]
            for t in range(k):
                av = ai[t]
                if av:
                    bt = b[t]
                    for j in range(n):
                        oi[j] += av * bt[j]
        out = Tensor(out_data, (self, other), "matmul")

        def backward(upstream):
            ga, gb = self.grad, other.grad
            for i in range(m):
                for t in range(k):
                    s = 0.0
                    for j in range(n):
                        g = upstream[i][j]
                        s += g * b[t][j]
                        gb[t][j] += a[i][t] * g
                    ga[i][t] += s
        out._backward = backward
        return out

    def add_bias(self, bias: "Tensor") -> "Tensor":
        if bias.shape != (1, self.shape[1]):
            raise ValueError("Bias must have shape (1, output_features)")
        rows, cols = self.shape
        out = Tensor([[self.data[i][j] + bias.data[0][j]
                       for j in range(cols)] for i in range(rows)],
                     (self, bias), "add_bias")

        def backward(upstream):
            gb = bias.grad[0]
            for i in range(rows):
                gi = self.grad[i]
                ui = upstream[i]
                for j in range(cols):
                    gi[j] += ui[j]
                    gb[j] += ui[j]
        out._backward = backward
        return out

    def tanh(self) -> "Tensor":
        values = [[math.tanh(v) for v in row] for row in self.data]
        out = Tensor(values, (self,), "tanh")
        rows, cols = self.shape

        def backward(upstream):
            # Capture the raw activation values, not the output Tensor itself;
            # this avoids a closure -> output -> closure reference cycle.
            for i in range(rows):
                gi, ui, vi = self.grad[i], upstream[i], values[i]
                for j in range(cols):
                    gi[j] += (1.0 - vi[j] * vi[j]) * ui[j]
        out._backward = backward
        return out

    def relu(self, negative_slope: float = 0.0) -> "Tensor":
        values = [[v if v > 0.0 else negative_slope * v for v in row]
                  for row in self.data]
        out = Tensor(values, (self,), "leaky_relu" if negative_slope else "relu")
        rows, cols = self.shape

        def backward(upstream):
            for i in range(rows):
                gi, ui, xi = self.grad[i], upstream[i], self.data[i]
                for j in range(cols):
                    gi[j] += (1.0 if xi[j] > 0.0 else negative_slope) * ui[j]
        out._backward = backward
        return out

    def bce_logits(self, targets: Sequence[float]) -> "Tensor":
        if self.shape[1] != 1 or len(targets) != self.shape[0]:
            raise ValueError("BCE expects logits shape (batch, 1) and matching targets")
        n = len(targets)
        loss = 0.0
        for i, target in enumerate(targets):
            z = self.data[i][0]
            softplus = z + math.log1p(math.exp(-z)) if z > 0 else math.log1p(math.exp(z))
            loss += softplus - target * z
        out = Tensor([[loss / n]], (self,), "bce_logits")

        def backward(upstream):
            scale = upstream[0][0] / n
            for i, target in enumerate(targets):
                z = self.data[i][0]
                if z >= 0:
                    ez = math.exp(-min(z, 700.0))
                    p = 1.0 / (1.0 + ez)
                else:
                    ez = math.exp(max(z, -700.0))
                    p = ez / (1.0 + ez)
                self.grad[i][0] += (p - target) * scale
        out._backward = backward
        return out

    def backward(self) -> None:
        topo = []
        visited = set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            ident = id(node)
            if expanded:
                topo.append(node)
                continue
            if ident in visited:
                continue
            visited.add(ident)
            stack.append((node, True))
            for parent in reversed(node._prev):
                if id(parent) not in visited:
                    stack.append((parent, False))
        for node in topo:
            node.grad = _zeros(*node.shape)
        self.grad[0][0] = 1.0
        for node in reversed(topo):
            node._backward(node.grad)


class TensorMLP:
    """Fully connected binary classifier using batch-level pure-Python autodiff."""
    def __init__(self, layer_sizes: Sequence[int], seed: int = 42, activation: str = "tanh"):
        if len(layer_sizes) < 2 or any(int(n) <= 0 for n in layer_sizes):
            raise ValueError("layer_sizes must have at least two positive dimensions")
        if layer_sizes[-1] != 1:
            raise ValueError("Binary classification requires one output logit")
        if activation not in ("tanh", "relu", "leaky_relu"):
            raise ValueError("activation must be tanh, relu, or leaky_relu")
        self.layer_sizes = list(layer_sizes)
        self.activation = activation
        rng = random.Random(seed)
        self.weights, self.biases = [], []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            limit = math.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(Tensor([[rng.uniform(-limit, limit)
                                         for _ in range(fan_out)]
                                        for _ in range(fan_in)]))
            self.biases.append(Tensor([[0.0] * fan_out]))
        self.params = [p for pair in zip(self.weights, self.biases) for p in pair]
        self._adam_m = [_zeros(*p.shape) for p in self.params]
        self._adam_v = [_zeros(*p.shape) for p in self.params]
        self._adam_t = 0

    def _forward_tensor(self, X: Sequence[Sequence[float]]) -> Tensor:
        a = Tensor(X)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            a = a.matmul(w).add_bias(b)
            if i < len(self.weights) - 1:
                a = self._activate_tensor(a)
        return a

    def _activate_tensor(self, tensor: Tensor) -> Tensor:
        if self.activation == "tanh":
            return tensor.tanh()
        if self.activation == "relu":
            return tensor.relu()
        return tensor.relu(negative_slope=0.01)

    def _activate_scalar(self, z: float) -> float:
        if self.activation == "tanh":
            return math.tanh(z)
        if self.activation == "relu":
            return max(0.0, z)
        return z if z > 0.0 else 0.01 * z

    def _forward_row(self, row: Sequence[float]) -> float:
        a = list(map(float, row))
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            out = []
            for j in range(len(b.data[0])):
                z = b.data[0][j]
                for k, x in enumerate(a):
                    z += x * w.data[k][j]
                out.append(self._activate_scalar(z) if i < len(self.weights) - 1 else z)
            a = out
        return a[0]

    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 0:
            e = math.exp(-min(z, 700.0))
            return 1.0 / (1.0 + e)
        e = math.exp(max(z, -700.0))
        return e / (1.0 + e)

    def predict_proba(self, row: Sequence[float]) -> float:
        return self._sigmoid(self._forward_row(row))

    def predict(self, row: Sequence[float], threshold: float = 0.5) -> int:
        return int(self.predict_proba(row) >= threshold)

    def loss_value(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        total = 0.0
        for row, target in zip(X, y):
            z = self._forward_row(row)
            sp = z + math.log1p(math.exp(-z)) if z > 0 else math.log1p(math.exp(z))
            total += sp - target * z
        return total / len(y)

    def fit(self, X, y, epochs=20, learning_rate=0.01, batch_size=128,
            weight_decay=1e-5, gradient_clip=1.0, patience=None, min_delta=1e-6,
            validation_data=None, verbose=False):
        if len(X) != len(y) or not X:
            raise ValueError("X and y must have equal non-zero lengths")
        if any(len(row) != self.layer_sizes[0] for row in X):
            raise ValueError("Feature count does not match input layer")
        if any(t not in (0, 0.0, 1, 1.0) for t in y):
            raise ValueError("Targets must be binary 0/1")
        if batch_size <= 0 or learning_rate <= 0:
            raise ValueError("batch_size and learning_rate must be positive")
        rng = random.Random(self.layer_sizes[0] * 1009 + len(X) + self._adam_t)
        n = len(X)
        history = []
        best_val = float("inf")
        stale = 0
        start_time = time.perf_counter()
        for epoch in range(1, epochs + 1):
            order = list(range(n))
            rng.shuffle(order)
            clip_count = 0
            online_loss = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                ids = order[start:start + batch_size]
                xb = [X[i] for i in ids]
                yb = [float(y[i]) for i in ids]
                loss = self._forward_tensor(xb).bce_logits(yb)
                online_loss += loss.data[0][0] * len(ids)
                batches += 1
                loss.backward()
                norm_sq = 0.0
                for p in self.params:
                    for row in p.grad:
                        for g in row:
                            norm_sq += g * g
                norm = math.sqrt(norm_sq)
                scale = 1.0
                if gradient_clip is not None and norm > gradient_clip:
                    scale = gradient_clip / (norm + 1e-12)
                    clip_count += 1
                self._adam_t += 1
                t = self._adam_t
                for pi, p in enumerate(self.params):
                    is_weight = pi % 2 == 0
                    for r in range(p.shape[0]):
                        for c in range(p.shape[1]):
                            g = p.grad[r][c] * scale
                            if is_weight:
                                g += weight_decay * p.data[r][c]
                            m = self._adam_m[pi][r][c] = 0.9 * self._adam_m[pi][r][c] + 0.1 * g
                            v = self._adam_v[pi][r][c] = 0.999 * self._adam_v[pi][r][c] + 0.001 * g * g
                            mh = m / (1.0 - 0.9 ** t)
                            vh = v / (1.0 - 0.999 ** t)
                            p.data[r][c] -= learning_rate * mh / (math.sqrt(vh) + 1e-8)
            train_loss = self.loss_value(X, y)
            val_loss = self.loss_value(*validation_data) if validation_data else train_loss
            record = {"epoch": epoch, "loss": train_loss, "online_loss": online_loss / n,
                      "val_loss": val_loss, "grad_clip_fraction": clip_count / max(1, batches)}
            history.append(record)
            if verbose:
                print(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f} clips={clip_count}")
            if val_loss < best_val - min_delta:
                best_val, stale = val_loss, 0
                best_params = [[row[:] for row in p.data] for p in self.params]
                best_m = [[row[:] for row in matrix] for matrix in self._adam_m]
                best_v = [[row[:] for row in matrix] for matrix in self._adam_v]
                best_t = self._adam_t
            else:
                stale += 1
            if patience is not None and stale >= patience:
                break
        # Restore best validation parameters, rather than the last epoch.
        if validation_data and 'best_params' in locals():
            for p, values in zip(self.params, best_params):
                p.data = [row[:] for row in values]
            self._adam_m = [[row[:] for row in matrix] for matrix in best_m]
            self._adam_v = [[row[:] for row in matrix] for matrix in best_v]
            self._adam_t = best_t
        self.training_seconds = time.perf_counter() - start_time
        return history

    def activation_diagnostics(self, X: Sequence[Sequence[float]], max_rows=2000):
        sample = X[:max_rows]
        reports = []
        for layer_idx, (w, b) in enumerate(zip(self.weights[:-1], self.biases[:-1])):
            vals = []
            for row in sample:
                a = list(map(float, row))
                for li in range(layer_idx + 1):
                    ww, bb = self.weights[li], self.biases[li]
                    z_values = [bb.data[0][j] + sum(a[k] * ww.data[k][j]
                                 for k in range(len(a))) for j in range(len(bb.data[0]))]
                    a = [self._activate_scalar(z) for z in z_values]
            # collect this layer's values separately for clear layer-level stats
                vals.extend(a)
            problem_fraction = (sum(abs(v) > 0.95 for v in vals) / max(1, len(vals))
                                if self.activation == "tanh" else
                                sum(v <= 0.0 for v in vals) / max(1, len(vals)))
            reports.append({"layer": layer_idx + 1, "activation": self.activation,
                "mean_abs": sum(abs(v) for v in vals) / max(1, len(vals)),
                "saturated_fraction" if self.activation == "tanh" else "inactive_fraction": problem_fraction,
                "min": min(vals), "max": max(vals)})
        return reports


def finite_difference_gradient_check(model: TensorMLP, X, y, samples=20, eps=1e-6, seed=7):
    logits = model._forward_tensor(X)
    loss = logits.bce_logits(y)
    loss.backward()
    params = model.params
    entries = [(pi, r, c) for pi, p in enumerate(params)
               for r in range(p.shape[0]) for c in range(p.shape[1])]
    rng = random.Random(seed)
    rng.shuffle(entries)
    errors = []
    for pi, r, c in entries[:min(samples, len(entries))]:
        p = params[pi]
        original = p.data[r][c]
        p.data[r][c] = original + eps
        plus = model.loss_value(X, y)
        p.data[r][c] = original - eps
        minus = model.loss_value(X, y)
        p.data[r][c] = original
        numeric = (plus - minus) / (2 * eps)
        analytic = p.grad[r][c]
        errors.append(abs(analytic - numeric))
    return {"checked": len(errors), "max_abs_error": max(errors, default=0.0)}
