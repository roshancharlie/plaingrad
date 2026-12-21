"""Batch gradients, optionally split across processes."""
import math
import multiprocessing
import random
from contextlib import suppress
from itertools import batched

from .matrix import dot
from .ops import softmax_cross_entropy


def _slice_gradients(model, data, ids, class_weights):
    """Fill the model's gradients for these rows; return (mean loss, total weight)."""
    batch = data.take(ids)
    logits = model.forward(batch.numeric, batch.categorical, train=True)
    loss = softmax_cross_entropy(logits, batch.targets, class_weights)
    loss.backward()
    weight = sum(class_weights[t] for t in batch.targets) if class_weights else float(len(ids))
    return loss.data[0][0], weight


def _worker(connection, model, data, class_weights, seed):
    model.dropout_rng = random.Random(seed)
    while (message := connection.recv()) is not None:
        ids, weights = message
        for param, rows in zip(model.params, weights):
            param.tensor.data = rows
        loss, weight = _slice_gradients(model, data, ids, class_weights)
        connection.send((loss, weight, [param.tensor.grad for param in model.params]))


class BatchGradients:
    """Context manager that computes batch gradients with `workers` processes.

    This process takes the first slice of each batch and combines all slices
    exactly as if the batch had been computed in one go.
    """

    def __init__(self, model, data, class_weights=None, workers=1, seed=0):
        self.model = model
        self.data = data
        self.class_weights = class_weights
        self.workers = workers
        self.seed = seed
        self.connections, self.processes = [], []

    def __enter__(self):
        methods = multiprocessing.get_all_start_methods()
        # Windows only has spawn; fork avoids copying the dataset to each worker.
        context = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
        for i in range(1, self.workers):
            connection, child = context.Pipe()
            process = context.Process(
                target=_worker, daemon=True,
                args=(child, self.model, self.data, self.class_weights, self.seed + 1000 * i))
            process.start()
            child.close()
            self.connections.append(connection)
            self.processes.append(process)
        return self

    def __exit__(self, *_):
        for connection in self.connections:
            with suppress(OSError):  # the worker may already have died
                connection.send(None)
            connection.close()
        for process in self.processes:
            process.join(timeout=5)

    def compute(self, ids):
        """Fill the model's gradients for one batch and return its mean loss."""
        # batched() never yields an empty slice, so a short last batch uses fewer workers.
        own_ids, *worker_ids = batched(ids, math.ceil(len(ids) / self.workers))
        busy = self.connections[:len(worker_ids)]
        weights = [param.tensor.data for param in self.model.params]
        for connection, slice_ids in zip(busy, worker_ids):
            connection.send((slice_ids, weights))
        loss, weight = _slice_gradients(self.model, self.data, own_ids, self.class_weights)
        if not busy:
            return loss

        own_grads = [param.tensor.grad for param in self.model.params]
        results = [(loss, weight, own_grads), *(connection.recv() for connection in busy)]
        losses, slice_weights, grads = zip(*results)
        shares = [w / sum(slice_weights) for w in slice_weights]
        for param, slice_grads in zip(self.model.params, zip(*grads)):
            param.tensor.grad = [[dot(shares, values) for values in zip(*rows)]
                                 for rows in zip(*slice_grads)]
        return dot(shares, losses)
