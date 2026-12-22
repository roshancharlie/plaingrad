"""Muon and Schedule-Free AdamW as drop-in subclasses of puregrad's Adam, for trials only."""
import math
from puregrad.autograd.matrix import dot_products, l2_norm, zeros
from puregrad.training import trainer
from puregrad.training.optim import Adam


def orthogonalize(rows, steps=5):
    """Newton-Schulz: push the singular values of a matrix towards 1 (Muon's usual constants)."""
    if len(rows) > len(rows[0]):
        return list(map(list, zip(*orthogonalize(list(zip(*rows)), steps))))
    norm = l2_norm(rows) + 1e-7
    x = [[v / norm for v in row] for row in rows]
    for _ in range(steps):
        a = dot_products(x, x)                       # x times its transpose, symmetric
        aa = dot_products(a, a)
        mix = [[-4.7750 * p + 2.0315 * q for p, q in zip(ra, rb)] for ra, rb in zip(a, aa)]
        change = dot_products(mix, list(zip(*x)))
        x = [[3.4445 * v + c for v, c in zip(rx, rc)] for rx, rc in zip(x, change)]
    return x


class Muon(Adam):
    """Orthogonalized momentum for the weights inside residual blocks, AdamW for the rest."""
    ratio, momentum = 10.0, 0.95                     # ratio: Muon's rate / AdamW's rate

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hidden = [p.kind == "weight" and p.name.startswith("block") for p in self.params]
        assert any(hidden)
        self.hidden = [i for i, h in enumerate(hidden) if h]

    def step(self, lr, grad_scale=1.0):
        kept = {i: (self.params[i].tensor.data, self.means[i][:]) for i in self.hidden}
        everything = self.params, self.means, self.variances
        rest = [i for i in range(len(self.params)) if i not in kept]
        # Adam updates only the other parameters (their row lists are shared, so this is in place)
        self.params, self.means, self.variances = ([g[i] for i in rest] for g in everything)
        super().step(lr, grad_scale)
        self.params, self.means, self.variances = everything
        for i, (weights, buffer) in kept.items():
            grads = [[g * grad_scale for g in row] for row in self.params[i].tensor.grad]
            buffer = [[self.momentum * b + g for b, g in zip(*rs)] for rs in zip(buffer, grads)]
            update = orthogonalize([[g + self.momentum * b for g, b in zip(*rs)] for rs in zip(grads, buffer)])
            fan_in, fan_out = len(weights), len(weights[0])
            rate = lr * self.ratio * math.sqrt(max(1.0, fan_out / fan_in))
            keep = 1.0 - lr * self.ratio * self.weight_decay
            self.params[i].tensor.data = [[keep * w - rate * u for w, u in zip(*rs)] for rs in zip(weights, update)]
            self.means[i] = buffer


class ScheduleFree(Adam):
    """Gradients are taken at y = beta1 x + (1 - beta1) z; x, the average of z, is the model."""
    beta2 = 0.999  # the paper's value; use_schedule_free(beta2=0.95) matches puregrad's Adam
    def __init__(self, params, weight_decay=0.0):
        super().__init__(params, weight_decay, betas=(0.9, ScheduleFree.beta2))
        self.fast = [p.tensor.data[:] for p in params]       # z
        self.average = [p.tensor.data[:] for p in params]    # x
        self.weight_sum = 0.0
        ScheduleFree.current = self

    def step(self, lr, grad_scale=1.0):
        self.steps += 1
        beta1, beta2 = self.betas
        self.weight_sum += lr * lr
        share, correction = lr * lr / self.weight_sum, 1.0 / (1.0 - beta2 ** self.steps)
        for i, p in enumerate(self.params):
            decay = self.weight_decay if p.kind == "weight" else 0.0
            grads = [[g * grad_scale for g in row] for row in p.tensor.grad]
            self.variances[i] = [[beta2 * v + (1 - beta2) * g * g for v, g in zip(*rs)] for rs in zip(self.variances[i], grads)]
            self.fast[i] = [[z - lr * (g / (math.sqrt(v * correction) + self.eps) + decay * y) for z, g, v, y in zip(*rs)]
                            for rs in zip(self.fast[i], grads, self.variances[i], p.tensor.data)]
            self.average[i] = [[x + share * (z - x) for x, z in zip(*rs)] for rs in zip(self.average[i], self.fast[i])]
            p.tensor.data = [[beta1 * x + (1 - beta1) * z for x, z in zip(*rs)] for rs in zip(self.average[i], self.fast[i])]

    def snapshot(self):
        return self.steps, [rows[:] for rows in self.average], self.means, self.variances


def use_muon(rate, base_rate):
    Muon.ratio = rate / base_rate
    trainer.Adam = Muon


def use_schedule_free(beta2=0.999):
    ScheduleFree.beta2 = beta2
    trainer.Adam = ScheduleFree
    trainer.warmup_cosine = lambda step, total_steps, base_lr, warmup_steps: base_lr * min(1.0, (step + 1) / warmup_steps)
    real = trainer.evaluate

    def evaluate_average(model, data):
        raw = [p.tensor.data for p in model.params]
        for p, rows in zip(model.params, ScheduleFree.current.average):
            p.tensor.data = rows
        scores = real(model, data)
        for p, rows in zip(model.params, raw):
            p.tensor.data = rows
        return scores
    trainer.evaluate = evaluate_average
