"""Training loop for DeepTabularNet."""
import math
import random
import time
from contextlib import nullcontext
from functools import partial

from .data import Split
from .loop import EarlyStopping, shuffled_batches
from .metrics import classification_metrics
from .optim import Adam, clip_scale, warmup_cosine
from .parallel import BatchGradients


def evaluate(model, data):
    numeric, categorical, targets = data
    return classification_metrics(model.predict_proba(numeric, categorical), targets)


def train(model, train_data, val_data, epochs=10, batch_size=256, lr=2e-3, weight_decay=1e-4,
          warmup_frac=0.05, clip=1.0, patience=None, class_weights=None, monitor=None,
          verbose=True, seed=0, max_seconds=None, workers=1):
    """Train and return one record per epoch. Keeps the best validation weights.

    Data is (numeric rows, categorical columns, class ids). workers > 1 splits
    every batch across that many processes.
    """
    train_data = Split(*train_data)
    n_rows = len(train_data.targets)
    total_steps = math.ceil(n_rows / batch_size) * epochs
    schedule = partial(warmup_cosine, total_steps=total_steps, base_lr=lr,
                       warmup_steps=max(1, int(total_steps * warmup_frac)))
    optimizer = Adam(model.params, weight_decay)
    stopper = EarlyStopping(optimizer, patience)
    rng = random.Random(seed)
    history, start = [], time.perf_counter()

    with BatchGradients(model, train_data, class_weights, workers, seed) as gradients:
        for epoch in range(1, epochs + 1):
            epoch_start = time.perf_counter()
            batches = shuffled_batches(n_rows, batch_size, rng)
            loss, clipped = _run_epoch(gradients, optimizer, batches, schedule, clip, monitor)
            val = evaluate(model, val_data)
            history.append({"epoch": epoch, "train_loss": loss, "val_loss": val["logloss"],
                            "val_acc": val["accuracy"], "val_macro_f1": val["macro_f1"],
                            "clip_frac": clipped,
                            "epoch_seconds": time.perf_counter() - epoch_start,
                            "lr_end": schedule(optimizer.steps - 1)})
            if monitor:
                monitor.on_epoch(epoch, history[-1])
            if verbose:
                _print_epoch(history[-1])
            stopper.update(val["logloss"])
            out_of_time = max_seconds is not None and time.perf_counter() - start > max_seconds
            if stopper.should_stop or out_of_time:
                break
    stopper.restore_best()
    return history


def _run_epoch(gradients, optimizer, batches, schedule, clip, monitor):
    """Return the mean training loss and the share of clipped steps."""
    loss_sum = n_rows = 0
    scales = []
    for ids in batches:
        loss_sum += gradients.compute(ids) * len(ids)
        n_rows += len(ids)
        scales.append(clip_scale(optimizer.params, clip))
        with monitor.watch_step() if monitor else nullcontext():
            optimizer.step(schedule(optimizer.steps), scales[-1])
    return loss_sum / n_rows, sum(scale < 1.0 for scale in scales) / len(scales)


def _print_epoch(record):
    print("epoch {epoch:2d} train {train_loss:.4f} val {val_loss:.4f} acc {val_acc:.4f} "
          "f1 {val_macro_f1:.4f} clip {clip_frac:.2f} {epoch_seconds:.1f}s".format(**record),
          flush=True)
