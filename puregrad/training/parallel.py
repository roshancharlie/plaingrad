"""Batch gradients, optionally split across processes."""
import math
import multiprocessing
import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from itertools import batched
from operator import methodcaller

from ..autograd.matrix import dot
from .cpu import use_fast_cores


def _slice_gradients(model, data, ids, class_weights):
    """Fill the model's gradients; return (mean loss, total weight)."""
    batch = data.take(ids)
    loss = model.loss(batch, class_weights, train=True)
    loss.backward()
    weight = sum(class_weights[t] for t in batch.targets) if class_weights else float(len(ids))
    return loss.data[0][0], weight


def _worker(connection, model, data, class_weights, seed, fast_cores):
    if fast_cores:
        use_fast_cores()
    model.dropout_rng = random.Random(seed)
    while (message := connection.recv()) is not None:
        ids, weights = message
        for param, rows in zip(model.params, weights):
            param.tensor.data = rows
        loss, weight = _slice_gradients(model, data, ids, class_weights)
        connection.send((loss, weight, [param.tensor.grad for param in model.params]))


class BatchGradients:
    """Computes batch gradients across processes, with the same result as one process."""

    def __init__(self, model, data, class_weights=None, workers=1, seed=0, fast_cores=False,
                 parallel_start=False):
        self.model = model
        self.data = data
        self.class_weights = class_weights
        self.workers = workers
        self.seed = seed
        self.fast_cores = fast_cores
        self.parallel_start = parallel_start
        self.connections, self.processes = [], []

    def __enter__(self):
        methods = multiprocessing.get_all_start_methods()
        # fork shares the dataset; Windows only has spawn.
        context = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
        pipes = [context.Pipe() for _ in range(1, self.workers)]
        self.connections = [connection for connection, _ in pipes]
        self.processes = [
            context.Process(target=_worker, daemon=True,
                            args=(child, self.model, self.data, self.class_weights,
                                  self.seed + 1000 * i, self.fast_cores))
            for i, (_, child) in enumerate(pipes, 1)]
        # spawn's start() waits until its child has booted and read the model and data.
        # Forking while other threads run is unsafe, so fork always starts in order.
        if self.parallel_start and context.get_start_method() != "fork":
            with ThreadPoolExecutor(max(len(self.processes), 1)) as pool:
                list(pool.map(methodcaller("start"), self.processes))
        else:
            for process in self.processes:
                process.start()
        for _, child in pipes:
            child.close()
        return self

    def __exit__(self, *_):
        for connection in self.connections:
            with suppress(OSError):  # worker may have died
                connection.send(None)
            connection.close()
        for process in self.processes:
            process.join(timeout=5)

    def compute(self, ids):
        """Fill the model's gradients; return the batch's mean loss."""
        # A short last batch uses fewer workers.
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
