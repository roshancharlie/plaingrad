"""Pure-Python, batch/tensor-level reverse-mode autodiff MLP (v2, optimized).

Only Python's standard library is used. Data is represented by nested lists.

What changed versus v1 (same public API):
  * Dot products run through ``math.sumprod`` (C loop, Python 3.12+) with a
    ``sum(map(mul, ...))`` fallback, instead of triple-nested Python loops.
  * ``linear`` fuses matmul + bias into one graph node; backward computes
    dW = A^T U and db = column sums of U with transposes made by ``zip(*...)``.
  * ``requires_grad``: input batches never get a gradient, so the
    (batch x features) input-gradient product is skipped entirely.
  * Gradients are allocated lazily (no per-step zero matrices) and nodes do not
    re-validate / re-copy their data.
  * BCE caches sigmoid probabilities in the forward pass.
  * Loss evaluation, prediction and diagnostics use a graph-free batched
    forward pass instead of a per-row Python forward.
  * Adam updates are done row-wise with list comprehensions and precomputed
    bias corrections.
"""
from __future__ import annotations

import math
import random
import time
from operator import mul
from typing import Sequence

try:  # Python 3.12+: C-level dot product with extended precision.
    _dot = math.sumprod
except AttributeError:  # pragma: no cover - older interpreters
    def _dot(a, b):
        return sum(map(mul, a, b))

_tanh = math.tanh
_exp = math.exp
_log1p = math.log1p


def _zeros(rows: int, cols: int) -> list[list[float]]:
    return [[0.0] * cols for _ in range(rows)]


def _add_into(dst: list[list[float]], src: list[list[float]]) -> None:
    for i, (d, s) in enumerate(zip(dst, src)):
        dst[i] = [a + b for a, b in zip(d, s)]


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + _exp(-min(z, 700.0)))
    e = _exp(max(z, -700.0))
    return e / (1.0 + e)


def _softplus(z: float) -> float:
    return z + _log1p(_exp(-z)) if z > 0 else _log1p(_exp(z))


# ----------------------------------------------------------------------------
# Raw kernels (operate on nested lists, no graph)
# ----------------------------------------------------------------------------
def _linear_forward(a, w, bias_row):
    """a: (m,k) rows, w: (k,n) rows, bias_row: n floats -> (m,n)."""
    wt = list(zip(*w))  # (n,k) columns of w
    return [[_dot(ai, col) + b for col, b in zip(wt, bias_row)] for ai in a]


def to_csr(X):
    """Compressed sparse rows: one (indices, values) pair of tuples per row."""
    out = []
    for row in X:
        idx = tuple(t for t, v in enumerate(row) if v)
        out.append((idx, tuple(row[t] for t in idx)))
    return out


def density(X, sample=2000):
    rows = X[:sample]
    total = sum(len(r) for r in rows)
    return sum(1 for r in rows for v in r if v) / max(1, total)


def _sparse_linear_forward(csr, w, bias_row):
    """Same as _linear_forward but skips zero inputs (exact, not approximate)."""
    out = []
    for idx, vals in csr:
        if idx:
            out.append([_dot(vals, col) + b for col, b in zip(zip(*[w[t] for t in idx]), bias_row)])
        else:
            out.append(list(bias_row))
    return out


def _sparse_weight_grad(csr, u, k):
    """dW = A^T U for sparse A, gathering only rows where column t is nonzero."""
    rows_of = [[] for _ in range(k)]
    vals_of = [[] for _ in range(k)]
    for i, (idx, vals) in enumerate(csr):
        for t, v in zip(idx, vals):
            rows_of[t].append(i)
            vals_of[t].append(v)
    n = len(u[0])
    grad = []
    for ri, vs in zip(rows_of, vals_of):
        if ri:
            grad.append([_dot(vs, col) for col in zip(*[u[i] for i in ri])])
        else:
            grad.append([0.0] * n)
    return grad


def _activate_rows(z, activation):
    if activation == "tanh":
        return [list(map(_tanh, row)) for row in z]
    if activation == "relu":
        return [[v if v > 0.0 else 0.0 for v in row] for row in z]
    return [[v if v > 0.0 else 0.01 * v for v in row] for row in z]


class Tensor:
    __slots__ = ("data", "grad", "_prev", "_backward", "shape", "_op", "requires_grad", "_csr")

    def __init__(self, data, _children=(), _op="", requires_grad=True):
        if not data or not isinstance(data[0], (list, tuple)):
            raise ValueError("Tensor data must be a non-empty 2D sequence")
        cols = len(data[0])
        if cols == 0 or any(len(row) != cols for row in data):
            raise ValueError("Tensor must be rectangular and non-empty")
        self.data = [[float(v) for v in row] for row in data]
        self.shape = (len(self.data), cols)
        self.grad = _zeros(*self.shape) if requires_grad else None
        self._prev = tuple(_children)
        self._backward = None
        self._op = _op
        self.requires_grad = requires_grad
        self._csr = None

    @classmethod
    def _wrap(cls, data, children, op, requires_grad=True):
        """Internal fast constructor: trusts shape, no copy/validation."""
        t = cls.__new__(cls)
        t.data = data
        t.shape = (len(data), len(data[0]))
        t.grad = None
        t._prev = children
        t._backward = None
        t._op = op
        t.requires_grad = requires_grad
        t._csr = None
        return t

    @classmethod
    def constant(cls, data, csr=None):
        """Input batch: no gradient is ever computed for it.

        If ``csr`` (from ``to_csr``) is given, ops may use sparse kernels;
        ``data`` may then be None.
        """
        if data is None:
            if csr is None:
                raise ValueError("constant() needs data or csr")
            t = cls.__new__(cls)
            t.data, t.grad, t._prev, t._backward = None, None, (), None
            t.shape, t._op, t.requires_grad = (len(csr), -1), "input", False
            t._csr = csr
            return t
        rows = data if isinstance(data[0], list) else [list(r) for r in data]
        t = cls._wrap(rows, (), "input", requires_grad=False)
        t._csr = csr
        return t

    def _accumulate(self, g):
        if self.grad is None:
            self.grad = g
        else:
            _add_into(self.grad, g)

    # -- ops --------------------------------------------------------------
    def linear(self, weight: "Tensor", bias: "Tensor") -> "Tensor":
        """Fused (self @ weight + bias)."""
        if self.shape[1] not in (-1, weight.shape[0]):
            raise ValueError(f"matmul mismatch: {self.shape} @ {weight.shape}")
        if bias.shape != (1, weight.shape[1]):
            raise ValueError("Bias must have shape (1, output_features)")
        a, w = self.data, weight.data
        csr = self._csr
        if csr is not None and not self.requires_grad:
            out = Tensor._wrap(_sparse_linear_forward(csr, w, bias.data[0]),
                               (self, weight, bias), "linear")

            def sparse_backward(u):
                if weight.requires_grad:
                    weight._accumulate(_sparse_weight_grad(csr, u, len(w)))
                if bias.requires_grad:
                    bias._accumulate([[math.fsum(ucol) for ucol in zip(*u)]])
            out._backward = sparse_backward
            return out
        out = Tensor._wrap(_linear_forward(a, w, bias.data[0]), (self, weight, bias), "linear")

        def backward(u):
            ut = list(zip(*u))  # (n, m)
            if weight.requires_grad:
                at = zip(*a)    # (k, m)
                weight._accumulate([[_dot(acol, ucol) for ucol in ut] for acol in at])
            if bias.requires_grad:
                bias._accumulate([[math.fsum(ucol) for ucol in ut]])
            if self.requires_grad:
                if len(w[0]) == 1:  # single output unit: outer product, no dots
                    wcol = [row[0] for row in w]
                    self._accumulate([[ui[0] * c for c in wcol] for ui in u])
                else:
                    self._accumulate([[_dot(ui, wrow) for wrow in w] for ui in u])
        out._backward = backward
        return out

    def matmul(self, other: "Tensor") -> "Tensor":
        if self.shape[1] != other.shape[0]:
            raise ValueError(f"matmul mismatch: {self.shape} @ {other.shape}")
        a, b = self.data, other.data
        bt = list(zip(*b))
        out = Tensor._wrap([[_dot(ai, col) for col in bt] for ai in a], (self, other), "matmul")

        def backward(u):
            if other.requires_grad:
                ut = list(zip(*u))
                other._accumulate([[_dot(acol, ucol) for ucol in ut] for acol in zip(*a)])
            if self.requires_grad:
                self._accumulate([[_dot(ui, brow) for brow in b] for ui in u])
        out._backward = backward
        return out

    def add_bias(self, bias: "Tensor") -> "Tensor":
        if bias.shape != (1, self.shape[1]):
            raise ValueError("Bias must have shape (1, output_features)")
        b0 = bias.data[0]
        out = Tensor._wrap([[x + c for x, c in zip(row, b0)] for row in self.data],
                           (self, bias), "add_bias")

        def backward(u):
            if bias.requires_grad:
                bias._accumulate([[math.fsum(col) for col in zip(*u)]])
            if self.requires_grad:
                self._accumulate([row[:] for row in u])
        out._backward = backward
        return out

    def tanh(self) -> "Tensor":
        values = [list(map(_tanh, row)) for row in self.data]
        out = Tensor._wrap(values, (self,), "tanh")

        def backward(u):
            if self.requires_grad:
                self._accumulate([[(1.0 - v * v) * g for v, g in zip(vi, ui)]
                                  for vi, ui in zip(values, u)])
        out._backward = backward
        return out

    def relu(self, negative_slope: float = 0.0) -> "Tensor":
        s = negative_slope
        x = self.data
        out = Tensor._wrap([[v if v > 0.0 else s * v for v in row] for row in x],
                           (self,), "leaky_relu" if s else "relu")

        def backward(u):
            if self.requires_grad:
                self._accumulate([[g if v > 0.0 else s * g for v, g in zip(xi, ui)]
                                  for xi, ui in zip(x, u)])
        out._backward = backward
        return out

    def bce_logits(self, targets: Sequence[float]) -> "Tensor":
        if self.shape[1] != 1 or len(targets) != self.shape[0]:
            raise ValueError("BCE expects logits shape (batch, 1) and matching targets")
        n = len(targets)
        z = [row[0] for row in self.data]
        loss = math.fsum(_softplus(zi) - t * zi for zi, t in zip(z, targets)) / n
        probs = list(map(_sigmoid, z))
        out = Tensor._wrap([[loss]], (self,), "bce_logits")

        def backward(u):
            if self.requires_grad:
                scale = u[0][0] / n
                self._accumulate([[(p - t) * scale] for p, t in zip(probs, targets)])
        out._backward = backward
        return out

    def backward(self) -> None:
        topo, visited = [], set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for parent in reversed(node._prev):
                if id(parent) not in visited:
                    stack.append((parent, False))
        for node in topo:
            node.grad = None
        self.grad = [[1.0]]
        for node in reversed(topo):
            if node._backward is not None and node.grad is not None:
                node._backward(node.grad)
        # Leaf parameters that received no gradient still expose zeros.
        for node in topo:
            if node.grad is None and node.requires_grad:
                node.grad = _zeros(*node.shape)


class TensorMLP:
    """Fully connected binary classifier using batch-level pure-Python autodiff."""

    def __init__(self, layer_sizes: Sequence[int], seed: int = 42, activation: str = "tanh",
                 sparse_inputs="auto"):
        """sparse_inputs: True, False, or "auto" (use sparse kernels when under
        40% of input values are non-zero, e.g. one-hot encoded tables)."""
        if len(layer_sizes) < 2 or any(int(n) <= 0 for n in layer_sizes):
            raise ValueError("layer_sizes must have at least two positive dimensions")
        if layer_sizes[-1] != 1:
            raise ValueError("Binary classification requires one output logit")
        if activation not in ("tanh", "relu", "leaky_relu"):
            raise ValueError("activation must be tanh, relu, or leaky_relu")
        self.layer_sizes = list(layer_sizes)
        self.activation = activation
        if sparse_inputs not in (True, False, "auto"):
            raise ValueError('sparse_inputs must be True, False, or "auto"')
        self.sparse_inputs = sparse_inputs
        rng = random.Random(seed)
        self.weights, self.biases = [], []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            limit = math.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(Tensor([[rng.uniform(-limit, limit) for _ in range(fan_out)]
                                        for _ in range(fan_in)]))
            self.biases.append(Tensor([[0.0] * fan_out]))
        self.params = [p for pair in zip(self.weights, self.biases) for p in pair]
        self._adam_m = [_zeros(*p.shape) for p in self.params]
        self._adam_v = [_zeros(*p.shape) for p in self.params]
        self._adam_t = 0

    # -- graph forward (training) ------------------------------------------
    def _use_sparse(self, X) -> bool:
        if self.sparse_inputs == "auto":
            return density(X) < 0.4
        return bool(self.sparse_inputs)

    def _forward_tensor(self, X: Sequence[Sequence[float]], csr=None) -> Tensor:
        a = Tensor.constant(X, csr)
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            a = a.linear(w, b)
            if i < last:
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

    # -- graph-free batched inference ---------------------------------------
    def _forward_raw(self, X, return_hidden=False, csr=None):
        a = X if csr is not None or isinstance(X[0], list) else [list(r) for r in X]
        hidden = []
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            if i == 0 and csr is not None:
                a = _sparse_linear_forward(csr, w.data, b.data[0])
            else:
                a = _linear_forward(a, w.data, b.data[0])
            if i < last:
                a = _activate_rows(a, self.activation)
                if return_hidden:
                    hidden.append(a)
        return (a, hidden) if return_hidden else a

    def logits(self, X, chunk=4096, csr=None) -> list[float]:
        if csr is None and len(X) > 64 and self._use_sparse(X):
            csr = to_csr(X)
        out = []
        n = len(csr) if csr is not None else len(X)
        for s in range(0, n, chunk):
            if csr is not None:
                rows = self._forward_raw(None, csr=csr[s:s + chunk])
            else:
                rows = self._forward_raw(X[s:s + chunk])
            out.extend(row[0] for row in rows)
        return out

    def _forward_row(self, row: Sequence[float]) -> float:
        return self._forward_raw([list(map(float, row))])[0][0]

    _sigmoid = staticmethod(_sigmoid)

    def predict_proba(self, row: Sequence[float]) -> float:
        return _sigmoid(self._forward_row(row))

    def predict_proba_batch(self, X) -> list[float]:
        return list(map(_sigmoid, self.logits(X)))

    def predict(self, row: Sequence[float], threshold: float = 0.5) -> int:
        return int(self.predict_proba(row) >= threshold)

    def predict_batch(self, X, threshold: float = 0.5) -> list[int]:
        return [int(p >= threshold) for p in self.predict_proba_batch(X)]

    def loss_value(self, X: Sequence[Sequence[float]], y: Sequence[float], csr=None) -> float:
        z = self.logits(X, csr=csr)
        return math.fsum(_softplus(zi) - t * zi for zi, t in zip(z, y)) / len(y)

    # -- training -------------------------------------------------------------
    def _adam_step(self, scale, learning_rate, weight_decay):
        self._adam_t += 1
        t = self._adam_t
        lr_hat = learning_rate / (1.0 - 0.9 ** t)
        inv_bc2 = 1.0 / (1.0 - 0.999 ** t)
        sqrt = math.sqrt
        for pi, p in enumerate(self.params):
            is_weight = pi % 2 == 0
            M, V, P, G = self._adam_m[pi], self._adam_v[pi], p.data, p.grad
            for r in range(len(P)):
                prow = P[r]
                if is_weight and weight_decay:
                    g = [gi * scale + weight_decay * wi for gi, wi in zip(G[r], prow)]
                elif scale != 1.0:
                    g = [gi * scale for gi in G[r]]
                else:
                    g = G[r]
                m = M[r] = [0.9 * mi + 0.1 * gi for mi, gi in zip(M[r], g)]
                v = V[r] = [0.999 * vi + 0.001 * gi * gi for vi, gi in zip(V[r], g)]
                P[r] = [w - lr_hat * mi / (sqrt(vi * inv_bc2) + 1e-8)
                        for w, mi, vi in zip(prow, m, v)]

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
        X = [r if isinstance(r, list) else list(r) for r in X]
        y = [float(t) for t in y]
        csr = to_csr(X) if self._use_sparse(X) else None
        val_csr = None
        if validation_data and csr is not None:
            val_csr = to_csr(validation_data[0])
        rng = random.Random(self.layer_sizes[0] * 1009 + len(X) + self._adam_t)
        n = len(X)
        history = []
        best_val = float("inf")
        best = None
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
                yb = [y[i] for i in ids]
                if csr is not None:
                    loss = self._forward_tensor(None, [csr[i] for i in ids]).bce_logits(yb)
                else:
                    loss = self._forward_tensor([X[i] for i in ids]).bce_logits(yb)
                online_loss += loss.data[0][0] * len(ids)
                batches += 1
                loss.backward()
                norm = math.sqrt(math.fsum(_dot(row, row) for p in self.params for row in p.grad))
                scale = 1.0
                if gradient_clip is not None and norm > gradient_clip:
                    scale = gradient_clip / (norm + 1e-12)
                    clip_count += 1
                self._adam_step(scale, learning_rate, weight_decay)
            train_loss = self.loss_value(X, y, csr=csr)
            val_loss = (self.loss_value(*validation_data, csr=val_csr)
                        if validation_data else train_loss)
            record = {"epoch": epoch, "loss": train_loss, "online_loss": online_loss / n,
                      "val_loss": val_loss, "grad_clip_fraction": clip_count / max(1, batches)}
            history.append(record)
            if verbose:
                print(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f} clips={clip_count}")
            if val_loss < best_val - min_delta:
                best_val, stale = val_loss, 0
                best = ([[row[:] for row in p.data] for p in self.params],
                        [[row[:] for row in m] for m in self._adam_m],
                        [[row[:] for row in v] for v in self._adam_v],
                        self._adam_t)
            else:
                stale += 1
            if patience is not None and stale >= patience:
                break
        # Restore best validation parameters, rather than the last epoch.
        if validation_data and best is not None:
            params, self._adam_m, self._adam_v, self._adam_t = best
            for p, values in zip(self.params, params):
                p.data = values
        self.training_seconds = time.perf_counter() - start_time
        return history

    def activation_diagnostics(self, X: Sequence[Sequence[float]], max_rows=2000):
        _, hidden = self._forward_raw(X[:max_rows], return_hidden=True)
        reports = []
        for layer_idx, layer in enumerate(hidden):
            vals = [v for row in layer for v in row]
            count = max(1, len(vals))
            if self.activation == "tanh":
                key, frac = "saturated_fraction", sum(abs(v) > 0.95 for v in vals) / count
            else:
                key, frac = "inactive_fraction", sum(v <= 0.0 for v in vals) / count
            reports.append({"layer": layer_idx + 1, "activation": self.activation,
                            "mean_abs": sum(map(abs, vals)) / count, key: frac,
                            "min": min(vals), "max": max(vals)})
        return reports


def finite_difference_gradient_check(model: TensorMLP, X, y, samples=20, eps=1e-6, seed=7):
    loss = model._forward_tensor(X).bce_logits([float(t) for t in y])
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
        errors.append(abs(p.grad[r][c] - numeric))
    return {"checked": len(errors), "max_abs_error": max(errors, default=0.0)}
