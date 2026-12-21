"""Adam optimizer, learning-rate schedule and gradient clipping."""
import math

from .matrix import l2_norm, zeros


class Adam:
    """Adam with weight decay on weights only, never on biases, gains or embeddings.

    decoupled=True is AdamW; decoupled=False adds the decay to the gradient (L2).
    """

    def __init__(self, params, weight_decay=0.0, decoupled=True, betas=(0.9, 0.999), eps=1e-8):
        self.params = params
        self.weight_decay = weight_decay
        self.decoupled = decoupled
        self.betas = betas
        self.eps = eps
        self.steps = 0
        self.means = [zeros(*p.tensor.shape) for p in params]
        self.variances = [zeros(*p.tensor.shape) for p in params]

    def step(self, lr, grad_scale=1.0):
        self.steps += 1
        for param, means, variances in zip(self.params, self.means, self.variances):
            decay = self.weight_decay if param.kind == "weight" else 0.0
            weights = param.tensor.data
            for r, grads in enumerate(param.tensor.grad):
                weights[r], means[r], variances[r] = self._update_row(
                    weights[r], grads, means[r], variances[r], lr, grad_scale, decay)

    def _update_row(self, weights, grads, means, variances, lr, grad_scale, decay):
        beta1, beta2 = self.betas
        l2, shrink = (0.0, lr * decay) if self.decoupled else (decay, 0.0)
        grads = [g * grad_scale + l2 * w for g, w in zip(grads, weights)]
        means = [beta1 * m + (1.0 - beta1) * g for m, g in zip(means, grads)]
        variances = [beta2 * v + (1.0 - beta2) * g * g for v, g in zip(variances, grads)]

        step_size = lr / (1.0 - beta1 ** self.steps)
        correction = 1.0 / (1.0 - beta2 ** self.steps)
        sqrt, eps = math.sqrt, self.eps
        weights = [w - step_size * m / (sqrt(v * correction) + eps) - shrink * w
                   for w, m, v in zip(weights, means, variances)]
        return weights, means, variances

    def snapshot(self):
        """Copy the weights and optimizer state."""
        weights = [p.tensor.data for p in self.params]
        # Training replaces rows instead of editing them, so copying the outer lists is enough.
        return self.steps, *([rows[:] for rows in group]
                             for group in (weights, self.means, self.variances))

    def restore(self, snapshot):
        self.steps, weights, self.means, self.variances = snapshot
        for param, rows in zip(self.params, weights):
            param.tensor.data = rows


def clip_scale(params, max_norm):
    """Factor that brings the global gradient norm down to max_norm (1.0 if already below)."""
    norm = l2_norm(row for p in params for row in p.tensor.grad)
    return max_norm / norm if max_norm and norm > max_norm else 1.0


def warmup_cosine(step, total_steps, base_lr, warmup_steps):
    """Linear warmup, then cosine decay to 5% of base_lr."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
