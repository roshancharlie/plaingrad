"""Deep tabular networks in pure Python (v3), built on the v2 Tensor engine.

Standard library only. Adds, on top of pure_python_tensor_autodiff_nn:
  * softmax cross-entropy (multiclass) with optional class weights
  * LayerNorm with learnable gain (gamma) and bias (beta)
  * residual (skip-connection) blocks:  x + W2 . dropout(act(W1 . LN(x)))
  * learned embeddings for categorical columns (instead of one-hot)
  * inverted dropout (active only while training)
  * AdamW (decoupled weight decay, never applied to biases / LayerNorm),
    warmup + cosine learning-rate schedule, global-norm gradient clipping
  * activation-aware init (He for ReLU, Xavier for tanh)
  * WeightMonitor: per-layer weight / bias / gradient / update statistics,
    histograms and dead/saturated unit fractions recorded every epoch.
"""
from __future__ import annotations

import json
import math
import random
import time
from operator import add
from typing import Sequence

from pure_python_tensor_autodiff_nn import Tensor, _dot, _zeros

_exp, _log, _sqrt = math.exp, math.log, math.sqrt


# ----------------------------------------------------------------------------
# New graph ops (each records one node; backward accumulates into parents)
# ----------------------------------------------------------------------------
def add_tensors(a: Tensor, b: Tensor) -> Tensor:
    """Elementwise a + b (residual connection)."""
    if a.shape != b.shape:
        raise ValueError(f"add shape mismatch {a.shape} vs {b.shape}")
    out = Tensor._wrap([list(map(add, ra, rb)) for ra, rb in zip(a.data, b.data)], (a, b), "add")

    def backward(u):
        if a.requires_grad:
            a._accumulate(list(u))
        if b.requires_grad:
            b._accumulate(list(u))  # separate outer list: grads must not alias
    out._backward = backward
    return out


def layer_norm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float = 1e-5) -> Tensor:
    """Per-row normalisation, then learnable scale (gamma) and shift (beta)."""
    g, bt = gamma.data[0], beta.data[0]
    n = len(g)
    xh, inv, out = [], [], []
    for row in x.data:
        mu = math.fsum(row) / n
        d = [v - mu for v in row]
        r = 1.0 / _sqrt(_dot(d, d) / n + eps)
        h = [v * r for v in d]
        xh.append(h)
        inv.append(r)
        out.append([hv * gv + bv for hv, gv, bv in zip(h, g, bt)])
    res = Tensor._wrap(out, (x, gamma, beta), "layer_norm")

    def backward(u):
        if gamma.requires_grad:
            gamma._accumulate([[_dot(hc, uc) for hc, uc in zip(zip(*xh), zip(*u))]])
        if beta.requires_grad:
            beta._accumulate([[math.fsum(c) for c in zip(*u)]])
        if x.requires_grad:
            gx = []
            for h, r, ur in zip(xh, inv, u):
                dh = [a * b for a, b in zip(ur, g)]
                m1 = math.fsum(dh) / n
                m2 = _dot(dh, h) / n
                gx.append([r * (d - m1 - hv * m2) for d, hv in zip(dh, h)])
            x._accumulate(gx)
    res._backward = backward
    return res


def dropout(x: Tensor, p: float, rng: random.Random) -> Tensor:
    """Inverted dropout: zero each value with probability p, scale the rest."""
    if p <= 0.0:
        return x
    keep = 1.0 / (1.0 - p)
    rnd = rng.random
    mask = [[keep if rnd() >= p else 0.0 for _ in row] for row in x.data]
    out = Tensor._wrap([[v * m for v, m in zip(r, mr)] for r, mr in zip(x.data, mask)], (x,), "dropout")

    def backward(u):
        if x.requires_grad:
            x._accumulate([[g * m for g, m in zip(ur, mr)] for ur, mr in zip(u, mask)])
    out._backward = backward
    return out


def embedding(indices: Sequence[int], table: Tensor) -> Tensor:
    """Look up one learned vector per row; gradient scatter-adds into the table."""
    rows = table.data
    out = Tensor._wrap([rows[i] for i in indices], (table,), "embedding")

    def backward(u):
        if table.requires_grad:
            g = _zeros(*table.shape)
            for i, ur in zip(indices, u):
                g[i] = list(map(add, g[i], ur))
            table._accumulate(g)
    out._backward = backward
    return out


def concat(tensors: Sequence[Tensor]) -> Tensor:
    """Concatenate along columns."""
    widths = [t.shape[1] for t in tensors]
    data = [sum(parts, []) for parts in zip(*(t.data for t in tensors))]
    out = Tensor._wrap(data, tuple(tensors), "concat")

    def backward(u):
        start = 0
        for t, w in zip(tensors, widths):
            if t.requires_grad:
                t._accumulate([ur[start:start + w] for ur in u])
            start += w
    out._backward = backward
    return out


def gelu(x: Tensor) -> Tensor:
    """GELU, tanh approximation."""
    c = math.sqrt(2.0 / math.pi)
    th = [[math.tanh(c * (v + 0.044715 * v * v * v)) for v in row] for row in x.data]
    out = Tensor._wrap([[0.5 * v * (1.0 + t) for v, t in zip(r, tr)] for r, tr in zip(x.data, th)],
                       (x,), "gelu")

    def backward(u):
        if x.requires_grad:
            gx = []
            for r, tr, ur in zip(x.data, th, u):
                gx.append([g * (0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * c * (1.0 + 3 * 0.044715 * v * v))
                           for v, t, g in zip(r, tr, ur)])
            x._accumulate(gx)
    out._backward = backward
    return out


def softmax_cross_entropy(logits: Tensor, targets: Sequence[int], class_weights=None) -> Tensor:
    """Mean (optionally class-weighted) cross-entropy over a batch of class ids."""
    probs, total, wsum = [], 0.0, 0.0
    for row, t in zip(logits.data, targets):
        mx = max(row)
        e = [_exp(v - mx) for v in row]
        s = math.fsum(e)
        w = class_weights[t] if class_weights else 1.0
        total += w * (_log(s) - (row[t] - mx))
        wsum += w
        probs.append([v / s for v in e])
    out = Tensor._wrap([[total / wsum]], (logits,), "softmax_ce")

    def backward(u):
        if logits.requires_grad:
            scale = u[0][0] / wsum
            g = []
            for p, t in zip(probs, targets):
                w = (class_weights[t] if class_weights else 1.0) * scale
                row = [pv * w for pv in p]
                row[t] -= w
                g.append(row)
            logits._accumulate(g)
    out._backward = backward
    return out


def _activate(x: Tensor, kind: str) -> Tensor:
    if kind == "relu":
        return x.relu()
    if kind == "tanh":
        return x.tanh()
    if kind == "gelu":
        return gelu(x)
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class DeepTabularNet:
    """Tabular classifier: embeddings + numeric -> stem -> residual blocks -> head.

    arch="resnet": pre-norm residual blocks  x + W2 . drop(act(W1 . LN(x)))
    arch="mlp":    plain deep MLP            act(W . x), no skips / no norm
    """

    def __init__(self, n_numeric: int, cat_cardinalities: Sequence[int], n_classes: int,
                 width=64, depth=3, emb_dim=8, activation="relu", dropout=0.1,
                 arch="resnet", block_expansion=2, seed=42):
        if arch not in ("resnet", "mlp"):
            raise ValueError("arch must be resnet or mlp")
        if activation not in ("relu", "tanh", "gelu"):
            raise ValueError("activation must be relu, tanh or gelu")
        self.config = dict(n_numeric=n_numeric, cat_cardinalities=list(cat_cardinalities),
                           n_classes=n_classes, width=width, depth=depth, emb_dim=emb_dim,
                           activation=activation, dropout=dropout, arch=arch,
                           block_expansion=block_expansion, seed=seed)
        self.activation, self.p_drop, self.arch = activation, dropout, arch
        self.rng = random.Random(seed)
        self.drop_rng = random.Random(seed + 1)
        self.params: list[tuple[str, str, Tensor]] = []  # (name, kind, tensor)

        self.emb = [self._new(f"emb{j}", "embedding",
                              [[self.rng.gauss(0.0, 1.0 / math.sqrt(emb_dim)) for _ in range(emb_dim)]
                               for _ in range(card)])
                    for j, card in enumerate(cat_cardinalities)]
        in_dim = n_numeric + emb_dim * len(cat_cardinalities)
        self.stem = self._linear("stem", in_dim, width)
        self.blocks = []
        for i in range(depth):
            if arch == "resnet":
                hid = width * block_expansion
                ln = (self._new(f"block{i}.ln.gamma", "ln_gain", [[1.0] * width]),
                      self._new(f"block{i}.ln.beta", "ln_bias", [[0.0] * width]))
                fc1 = self._linear(f"block{i}.fc1", width, hid)
                # Down-scale the branch output so each block starts near identity.
                fc2 = self._linear(f"block{i}.fc2", hid, width, scale=1.0 / math.sqrt(2 * depth))
                self.blocks.append((ln, fc1, fc2))
            else:
                self.blocks.append(self._linear(f"layer{i}", width, width))
        self.head_ln = (self._new("head.ln.gamma", "ln_gain", [[1.0] * width]),
                        self._new("head.ln.beta", "ln_bias", [[0.0] * width])) if arch == "resnet" else None
        self.head = self._linear("head", width, n_classes, scale=0.5)

    def _new(self, name, kind, data):
        t = Tensor(data)
        self.params.append((name, kind, t))
        return t

    def _linear(self, name, fan_in, fan_out, scale=1.0):
        if self.activation == "tanh":
            limit = math.sqrt(6.0 / (fan_in + fan_out))   # Xavier/Glorot
        else:
            limit = math.sqrt(6.0 / fan_in)               # He/Kaiming (ReLU, GELU)
        limit *= scale
        w = self._new(f"{name}.weight", "weight",
                      [[self.rng.uniform(-limit, limit) for _ in range(fan_out)] for _ in range(fan_in)])
        b = self._new(f"{name}.bias", "bias", [[0.0] * fan_out])
        return w, b

    # -- forward ---------------------------------------------------------------
    def forward(self, num_rows, cat_cols, train=False, record=None):
        parts = []
        if num_rows is not None and num_rows and num_rows[0]:
            parts.append(Tensor.constant(num_rows))
        for j, table in enumerate(self.emb):
            parts.append(embedding(cat_cols[j], table))
        x = parts[0] if len(parts) == 1 else concat(parts)
        w, b = self.stem
        x = x.linear(w, b)
        if self.arch == "mlp":
            x = _activate(x, self.activation)
        if record is not None:
            record["stem"] = x.data
        p = self.p_drop if train else 0.0
        for i, blk in enumerate(self.blocks):
            if self.arch == "resnet":
                (g, be), (w1, b1), (w2, b2) = blk
                h = _activate(layer_norm(x, g, be).linear(w1, b1), self.activation)
                if record is not None:
                    record[f"block{i}.hidden"] = h.data
                h = dropout(h, p, self.drop_rng)
                x = add_tensors(x, h.linear(w2, b2))
            else:
                w, b = blk
                x = _activate(x.linear(w, b), self.activation)
                if record is not None:
                    record[f"layer{i}"] = x.data
                x = dropout(x, p, self.drop_rng)
        if self.head_ln is not None:
            x = _activate(layer_norm(x, *self.head_ln), self.activation)
        w, b = self.head
        return x.linear(w, b)

    def predict_proba(self, num_rows, cat_cols, chunk=2048):
        out = []
        n = len(num_rows) if num_rows else len(cat_cols[0])
        for s in range(0, n, chunk):
            logits = self.forward(num_rows[s:s + chunk] if num_rows else None,
                                  [c[s:s + chunk] for c in cat_cols], train=False)
            for row in logits.data:
                mx = max(row)
                e = [_exp(v - mx) for v in row]
                z = math.fsum(e)
                out.append([v / z for v in e])
        return out

    def n_parameters(self):
        return sum(t.shape[0] * t.shape[1] for _, _, t in self.params)

    def state_dict(self):
        return {"config": self.config, "params": {n: t.data for n, _, t in self.params}}

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.state_dict(), fh)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            state = json.load(fh)
        m = cls(**state["config"])
        for name, _, t in m.params:
            t.data = state["params"][name]
        return m


# ----------------------------------------------------------------------------
# Optimizer: AdamW + warmup/cosine + global-norm clipping
# ----------------------------------------------------------------------------
class AdamW:
    def __init__(self, params, lr=2e-3, weight_decay=1e-4, betas=(0.9, 0.999), eps=1e-8,
                 decay_kinds=("weight",)):
        self.params = params
        self.lr, self.wd, self.b1, self.b2, self.eps = lr, weight_decay, betas[0], betas[1], eps
        self.decay = [kind in decay_kinds for _, kind, _ in params]
        self.m = [_zeros(*t.shape) for _, _, t in params]
        self.v = [_zeros(*t.shape) for _, _, t in params]
        self.t = 0

    def step(self, lr, grad_scale=1.0, stats=None):
        """stats (optional dict) receives per-parameter update/weight norm ratios."""
        self.t += 1
        b1, b2 = self.b1, self.b2
        lr_hat = lr / (1.0 - b1 ** self.t)
        inv_bc2 = 1.0 / (1.0 - b2 ** self.t)
        c1, c2 = 1.0 - b1, 1.0 - b2
        eps, sqrt = self.eps, _sqrt
        for pi, (name, kind, p) in enumerate(self.params):
            decay = lr * self.wd if self.decay[pi] else 0.0
            M, V, P, G = self.m[pi], self.v[pi], p.data, p.grad
            upd_sq = w_sq = 0.0
            for r in range(len(P)):
                g = G[r] if grad_scale == 1.0 else [x * grad_scale for x in G[r]]
                m = M[r] = [b1 * a + c1 * x for a, x in zip(M[r], g)]
                v = V[r] = [b2 * a + c2 * x * x for a, x in zip(V[r], g)]
                old = P[r]
                new = [w - lr_hat * mi / (sqrt(vi * inv_bc2) + eps) - decay * w
                       for w, mi, vi in zip(old, m, v)]
                if stats is not None:
                    d = [a - b for a, b in zip(new, old)]
                    upd_sq += _dot(d, d)
                    w_sq += _dot(old, old)
                P[r] = new
            if stats is not None and w_sq > 1e-12 * len(P) * len(P[0]):
                # Skipped while a tensor is still ~0 (biases start at exactly 0),
                # where the ratio is meaningless and would swamp the average.
                stats.setdefault(name, []).append(sqrt(upd_sq) / sqrt(w_sq))


def lr_at(step, total, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


# ----------------------------------------------------------------------------
# Weight-space monitor
# ----------------------------------------------------------------------------
def _stats(values):
    n = len(values)
    mean = math.fsum(values) / n
    var = math.fsum((v - mean) ** 2 for v in values) / n
    return {"mean": mean, "std": math.sqrt(var), "l2": math.sqrt(_dot(values, values)),
            "min": min(values), "max": max(values),
            "near_zero_frac": sum(abs(v) < 1e-3 for v in values) / n}


def _histogram(values, bins=30):
    lo, hi = min(values), max(values)
    if hi == lo:
        hi = lo + 1e-9
    width = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        counts[min(bins - 1, int((v - lo) / width))] += 1
    return {"lo": lo, "hi": hi, "counts": counts}


class WeightMonitor:
    """Records how weights, biases, gradients and activations evolve."""

    def __init__(self, model: DeepTabularNet, sample=None):
        self.model = model
        self.sample = sample  # (num_rows, cat_cols) used for activation stats
        self.epochs = []
        self._grad = {}
        self._ratio = {}

    def on_step(self):
        for name, _, t in self.model.params:
            self._grad.setdefault(name, []).append(math.sqrt(math.fsum(_dot(r, r) for r in t.grad)))

    def on_epoch(self, epoch, extra=None):
        rec = {"epoch": epoch, "params": {}, "activations": {}}
        for name, kind, t in self.model.params:
            flat = [v for row in t.data for v in row]
            entry = {"kind": kind, "shape": list(t.shape), **_stats(flat), "hist": _histogram(flat)}
            g = self._grad.get(name, [])
            entry["grad_norm"] = sum(g) / len(g) if g else None
            r = self._ratio.get(name, [])
            entry["update_ratio"] = sum(r) / len(r) if r else None
            if kind == "weight" and t.shape[0] > 1 and t.shape[1] > 1:
                # Per-output-unit incoming weight norms: dying / exploding units.
                cols = [math.sqrt(_dot(c, c)) for c in zip(*t.data)]
                entry["unit_norm_min"], entry["unit_norm_max"] = min(cols), max(cols)
            rec["params"][name] = entry
        if self.sample is not None:
            record = {}
            self.model.forward(*self.sample, train=False, record=record)
            act = self.model.activation
            for key, rows in record.items():
                flat = [v for r in rows for v in r]
                units = list(zip(*rows))
                info = {"mean": math.fsum(flat) / len(flat), "std": _stats(flat)["std"],
                        "hist": _histogram(flat)}
                if act == "relu" and ("hidden" in key or key.startswith("layer")):
                    info["dead_unit_frac"] = sum(all(v <= 0.0 for v in u) for u in units) / len(units)
                    info["zero_frac"] = sum(v <= 0.0 for v in flat) / len(flat)
                if act == "tanh":
                    info["saturated_frac"] = sum(abs(v) > 0.95 for v in flat) / len(flat)
                rec["activations"][key] = info
        if extra:
            rec.update(extra)
        self.epochs.append(rec)
        self._grad, self._ratio = {}, {}
        return rec

    def save(self, path):
        with open(path, "w") as fh:
            json.dump({"config": self.model.config, "epochs": self.epochs}, fh)


# ----------------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------------
def _gather(num_rows, cat_cols, ids):
    return ([num_rows[i] for i in ids] if num_rows else None,
            [[c[i] for i in ids] for c in cat_cols])


def evaluate(model, num_rows, cat_cols, y, n_classes):
    probs = model.predict_proba(num_rows, cat_cols)
    loss = -math.fsum(_log(max(p[t], 1e-15)) for p, t in zip(probs, y)) / len(y)
    pred = [max(range(n_classes), key=p.__getitem__) for p in probs]
    acc = sum(a == b for a, b in zip(pred, y)) / len(y)
    f1s = []
    for c in range(n_classes):
        tp = sum(a == c and b == c for a, b in zip(pred, y))
        fp = sum(a == c and b != c for a, b in zip(pred, y))
        fn = sum(a != c and b == c for a, b in zip(pred, y))
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        f1s.append(2 * prec * rec / max(1e-15, prec + rec))
    return {"logloss": loss, "accuracy": acc, "macro_f1": sum(f1s) / n_classes,
            "per_class_f1": f1s}


def _chunk_grads(model, num, cats, y, ids, class_weights):
    """Loss and gradients for one slice of a batch. Returns (loss*wsum, wsum)."""
    nb, cb = _gather(num, cats, ids)
    yb = [y[i] for i in ids]
    loss = softmax_cross_entropy(model.forward(nb, cb, train=True), yb, class_weights)
    loss.backward()
    wsum = sum(class_weights[t] for t in yb) if class_weights else float(len(yb))
    return loss.data[0][0] * wsum, wsum


_WORKER = {}


def _worker_loop(conn, model, train_data, class_weights, seed):
    num, cats, y = train_data
    model.drop_rng = random.Random(seed)
    params = [t for _, _, t in model.params]
    while True:
        msg = conn.recv()
        if msg is None:
            break
        ids, weights = msg
        for t, w in zip(params, weights):
            t.data = w
        lw, ws = _chunk_grads(model, num, cats, y, ids, class_weights)
        conn.send((lw, ws, [t.grad for t in params]))
    conn.close()


class _ParallelGrad:
    """Data-parallel gradients over forked worker processes (stdlib only).

    The main process computes one slice of every batch itself; each worker
    computes another slice with an identical model copy. Gradients are combined
    exactly as a single large batch would (weighted by each slice's size)."""

    def __init__(self, model, train_data, class_weights, workers, seed):
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        self.model, self.class_weights = model, class_weights
        self.train_data = train_data
        self.conns, self.procs = [], []
        for w in range(workers - 1):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker_loop,
                               args=(child, model, train_data, class_weights, seed + 1000 * (w + 1)),
                               daemon=True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)

    def __call__(self, ids):
        k = len(self.conns) + 1
        size = math.ceil(len(ids) / k)
        slices = [ids[i * size:(i + 1) * size] for i in range(k)]
        weights = [t.data for _, _, t in self.model.params]
        for conn, sl in zip(self.conns, slices[1:]):
            conn.send((sl, weights))
        lw, ws = _chunk_grads(self.model, *self.train_data, slices[0], self.class_weights)
        grads = [[[g * ws for g in row] for row in t.grad] for _, _, t in self.model.params]
        total_lw, total_ws = lw, ws
        for conn in self.conns:
            lw_i, ws_i, g_i = conn.recv()
            total_lw += lw_i
            total_ws += ws_i
            for acc, gp in zip(grads, g_i):
                for r, grow in enumerate(gp):
                    acc[r] = [a + g * ws_i for a, g in zip(acc[r], grow)]
        inv = 1.0 / total_ws
        for (_, _, t), acc in zip(self.model.params, grads):
            t.grad = [[g * inv for g in row] for row in acc]
        return total_lw * inv

    def close(self):
        for conn in self.conns:
            conn.send(None)
            conn.close()
        for proc in self.procs:
            proc.join(timeout=5)


def train(model: DeepTabularNet, train_data, val_data, epochs=10, batch_size=256, lr=2e-3,
          weight_decay=1e-4, warmup_frac=0.05, clip=1.0, patience=None, class_weights=None,
          monitor: WeightMonitor | None = None, verbose=True, seed=0, max_seconds=None,
          workers=1):
    """train_data / val_data: (num_rows, cat_cols, y). Restores best-validation weights.

    workers > 1 splits every batch across that many processes (data parallel)."""
    num, cats, y = train_data
    parallel = _ParallelGrad(model, train_data, class_weights, workers, seed) if workers > 1 else None
    n = len(y)
    steps_per_epoch = math.ceil(n / batch_size)
    total = steps_per_epoch * epochs
    warmup = max(1, int(total * warmup_frac))
    opt = AdamW(model.params, lr=lr, weight_decay=weight_decay)
    rng = random.Random(seed)
    history, best, best_loss, stale, step = [], None, float("inf"), 0, 0
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        order = list(range(n))
        rng.shuffle(order)
        run_loss = 0.0
        clipped = 0
        e0 = time.perf_counter()
        for s in range(0, n, batch_size):
            ids = order[s:s + batch_size]
            if parallel is not None:
                run_loss += parallel(ids) * len(ids)
            else:
                lw, ws = _chunk_grads(model, num, cats, y, ids, class_weights)
                run_loss += lw / ws * len(ids)
            norm = math.sqrt(math.fsum(_dot(r, r) for _, _, t in model.params for r in t.grad))
            scale = 1.0
            if clip and norm > clip:
                scale, clipped = clip / (norm + 1e-12), clipped + 1
            if monitor is not None:
                monitor.on_step()
            opt.step(lr_at(step, total, lr, warmup), scale,
                     stats=monitor._ratio if monitor is not None else None)
            step += 1
        val = evaluate(model, *val_data, model.config["n_classes"])
        rec = {"epoch": epoch, "train_loss": run_loss / n, "val_loss": val["logloss"],
               "val_acc": val["accuracy"], "val_macro_f1": val["macro_f1"],
               "clip_frac": clipped / steps_per_epoch, "epoch_seconds": time.perf_counter() - e0,
               "lr_end": lr_at(step - 1, total, lr, warmup)}
        history.append(rec)
        if monitor is not None:
            monitor.on_epoch(epoch, {"metrics": rec})
        if verbose:
            print(f"epoch {epoch:2d} train {rec['train_loss']:.4f} val {val['logloss']:.4f} "
                  f"acc {val['accuracy']:.4f} f1 {val['macro_f1']:.4f} clip {rec['clip_frac']:.2f} "
                  f"{rec['epoch_seconds']:.1f}s", flush=True)
        if val["logloss"] < best_loss - 1e-5:
            best_loss, stale = val["logloss"], 0
            best = [[row[:] for row in t.data] for _, _, t in model.params]
        else:
            stale += 1
        if patience is not None and stale >= patience:
            break
        if max_seconds is not None and time.perf_counter() - t0 > max_seconds:
            break
    if parallel is not None:
        parallel.close()
    if best is not None:
        for (_, _, t), data in zip(model.params, best):
            t.data = data
    model.training_seconds = time.perf_counter() - t0
    return history


def gradient_check(model: DeepTabularNet, num_rows, cat_cols, y, samples=40, eps=1e-6, seed=3):
    """Finite-difference check of every op in the network (dropout disabled)."""
    p_drop, model.p_drop = model.p_drop, 0.0

    def loss_val():
        return softmax_cross_entropy(model.forward(num_rows, cat_cols, train=True), y).data[0][0]
    loss = softmax_cross_entropy(model.forward(num_rows, cat_cols, train=True), y)
    loss.backward()
    entries = [(pi, r, c) for pi, (_, _, t) in enumerate(model.params)
               for r in range(t.shape[0]) for c in range(t.shape[1])]
    rng = random.Random(seed)
    rng.shuffle(entries)
    worst, worst_rel, by_kind = 0.0, 0.0, {}
    for pi, r, c in entries[:samples]:
        name, kind, t = model.params[pi]
        orig = t.data[r][c]
        t.data[r][c] = orig + eps
        plus = loss_val()
        t.data[r][c] = orig - eps
        minus = loss_val()
        t.data[r][c] = orig
        num = (plus - minus) / (2 * eps)
        err = abs(num - t.grad[r][c])
        worst = max(worst, err)
        worst_rel = max(worst_rel, err / max(1e-8, abs(num) + abs(t.grad[r][c])))
        by_kind[kind] = max(by_kind.get(kind, 0.0), err)
    model.p_drop = p_drop
    return {"checked": min(samples, len(entries)), "max_abs_error": worst,
            "max_rel_error": worst_rel, "by_kind": by_kind}
