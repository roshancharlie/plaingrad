"""Pieces shared by every training loop."""
from itertools import batched


def shuffled_batches(n, batch_size, rng):
    order = list(range(n))
    rng.shuffle(order)
    return batched(order, batch_size)


class EarlyStopping:
    """Remembers the best validation weights and says when to stop."""

    def __init__(self, optimizer, patience=None, min_delta=1e-5):
        self.optimizer = optimizer
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best = None
        self.epochs_without_gain = 0

    def update(self, loss):
        """Return True if this loss is the new best."""
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.best = self.optimizer.snapshot()
            self.epochs_without_gain = 0
            return True
        self.epochs_without_gain += 1
        return False

    @property
    def should_stop(self):
        return self.patience is not None and self.epochs_without_gain >= self.patience

    def restore_best(self):
        if self.best is not None:
            self.optimizer.restore(self.best)
