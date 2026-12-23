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


def _slice_gradients(model, data, ids, class_weights, start, batch_seed):
    """Fill the model's gradients; return (mean loss, total weight).

    start is the slice's position in its batch.
    """
    model.dropout_rng = random.Random(batch_seed)
    model.dropout_rng.getrandbits(64 * start)  # skip the 64-bit seeds of the rows before
    batch = data.take(ids)
    loss = model.loss(batch, class_weights, train=True)
    loss.backward()
    weight = sum(class_weights[t] for t in batch.targets) if class_weights else float(len(ids))
    return loss.data[0][0], weight


def _worker(connection, inherited, model, data, class_weights, fast_cores):
    for other in inherited:  # an open copy would hide another worker's death
        other.close()
    if fast_cores:
        use_fast_cores()
    while (message := connection.recv()) is not None:
        ids, start, batch_seed, weights = message
        for param, rows in zip(model.params, weights):
            param.tensor.data = rows
        loss, weight = _slice_gradients(model, data, ids, class_weights, start, batch_seed)
        connection.send((loss, weight, [param.tensor.grad for param in model.params]))


class BatchGradients:
    """Computes batch gradients across processes, with the same result as one process.

    Dropout masks belong to rows, not to processes.
    """

    def __init__(self, model, data, class_weights=None, workers=1, fast_cores=False,
                 parallel_start=False):
        self.model = model
        self.data = data
        self.class_weights = class_weights
        self.workers = workers
        self.fast_cores = fast_cores
        self.parallel_start = parallel_start
        self.dropout_rng = model.dropout_rng
        self.connections, self.processes = [], []

    def __enter__(self):
        methods = multiprocessing.get_all_start_methods()
        # fork shares the dataset; Windows only has spawn.
        context = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
        pipes = [context.Pipe() for _ in range(1, self.workers)]
        self.connections = [connection for connection, _ in pipes]
        forked = context.get_start_method() == "fork"  # only forked workers inherit the pipes
        ends = [end for pipe in pipes for end in pipe] if forked else []
        self.processes = [
            context.Process(target=_worker, daemon=True,
                            args=(child, [end for end in ends if end is not child], self.model,
                                  self.data, self.class_weights, self.fast_cores))
            for _, child in pipes]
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
        self.model.dropout_rng = self.dropout_rng
        for connection in self.connections:
            with suppress(OSError):  # worker may have died
                connection.send(None)
            connection.close()
        for process in self.processes:
            process.join(timeout=5)

    def compute(self, ids):
        """Fill the model's gradients; return the batch's mean loss."""
        # A short last batch uses fewer workers.
        size = math.ceil(len(ids) / self.workers)
        own_ids, *worker_ids = batched(ids, size)
        batch_seed = self.dropout_rng.getrandbits(64)
        busy = self.connections[:len(worker_ids)]
        weights = [param.tensor.data for param in self.model.params]
        for i, (connection, slice_ids) in enumerate(zip(busy, worker_ids), 1):
            connection.send((slice_ids, i * size, batch_seed, weights))
        loss, weight = _slice_gradients(self.model, self.data, own_ids, self.class_weights,
                                        0, batch_seed)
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
