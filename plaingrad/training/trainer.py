"""Training loop for DeepTabularNet."""
import math
import os
import random
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial

from ..data import Split
from ..metrics import classification_metrics, regression_metrics
from .cpu import fast_cores
from .loop import EarlyStopping, shuffled_batches
from .monitor import WeightMonitor
from .optim import Adam, clip_scale, warmup_cosine
from .parallel import BatchGradients


@dataclass(frozen=True)
class TrainOptions:
    """The rarely changed options of train()."""

    weight_decay: float = 1e-4
    warmup_frac: float = 0.05      # share of all steps
    clip: float | None = 1.0       # largest global gradient norm
    patience: int | None = None    # epochs without improvement before stopping
    max_seconds: float = math.inf  # stop after the epoch that passes this
    class_weights: list | None = None
    checkpoint: str | os.PathLike | None = None  # model saved here whenever validation improves
    monitor: WeightMonitor | None = None
    fast_cores: bool = False       # Windows: never slow training down to save power
    parallel_start: bool = False   # Windows: start the worker processes at the same time
    verbose: bool = True
    seed: int = 0


def evaluate(model, data):
    numeric, categorical, targets = data
    if model.is_regression:
        _, std = model.target_scale
        return regression_metrics(model.predict(numeric, categorical), targets, std)
    return classification_metrics(model.predict_proba(numeric, categorical), targets)


def evaluate_groups(model, data, groups):
    """Scores per group, plus its number of "rows"; groups has one label per row of data."""
    data, ids = Split(*data), defaultdict(list)
    if len(groups) != len(data.targets):
        raise ValueError(f"{len(groups)} group labels for {len(data.targets)} rows")
    for i, group in enumerate(groups):
        ids[group].append(i)
    return {group: {"rows": len(members), **evaluate(model, data.take(members))}
            for group, members in ids.items()}


def train(model, train_data, val_data, epochs=10, batch_size=256, lr=5e-3, workers=1, **options):
    """Keep the best validation weights; return one record per epoch.

    workers is the number of processes sharing each batch. See TrainOptions for `options`.
    """
    options = TrainOptions(**options)
    train_data = Split(*train_data)
    n_rows = len(train_data.targets)
    total_steps = math.ceil(n_rows / batch_size) * epochs
    schedule = partial(warmup_cosine, total_steps=total_steps, base_lr=lr,
                       warmup_steps=max(1, int(total_steps * options.warmup_frac)))
    optimizer = Adam(model.params, options.weight_decay)
    stopper = EarlyStopping(optimizer, options.patience)
    rng = random.Random(options.seed)
    history, start = [], time.perf_counter()

    with (fast_cores() if options.fast_cores else nullcontext(),
          BatchGradients(model, train_data, options.class_weights, workers,
                         options.fast_cores, options.parallel_start) as gradients):
        for epoch in range(1, epochs + 1):
            epoch_start = time.perf_counter()
            batches = shuffled_batches(n_rows, batch_size, rng)
            loss, clipped = _run_epoch(gradients, optimizer, batches, schedule, options)
            scores = {f"val_{name}": score for name, score in evaluate(model, val_data).items()
                      if isinstance(score, float)}
            history.append({"epoch": epoch, "train_loss": loss, **scores, "clip_frac": clipped,
                            "epoch_seconds": time.perf_counter() - epoch_start,
                            "lr_end": schedule(optimizer.steps - 1)})
            if options.monitor:
                options.monitor.on_epoch(epoch, history[-1])
            if options.verbose:
                _print_epoch(history[-1])
            if stopper.update(scores["val_loss"]) and options.checkpoint:
                model.save(options.checkpoint)
            seconds = time.perf_counter() - start
            if stopper.should_stop or seconds > options.max_seconds:
                break
    stopper.restore_best()
    return history


def _run_epoch(gradients, optimizer, batches, schedule, options):
    """Return (mean loss, share of clipped steps)."""
    monitor = options.monitor
    loss_sum = n_rows = 0
    scales = []
    for ids in batches:
        loss_sum += gradients.compute(ids) * len(ids)
        n_rows += len(ids)
        scales.append(clip_scale(optimizer.params, options.clip))
        with monitor.watch_step() if monitor else nullcontext():
            optimizer.step(schedule(optimizer.steps), scales[-1])
    return loss_sum / n_rows, sum(scale < 1.0 for scale in scales) / len(scales)


def _print_epoch(record):
    scores = (f"{name} {value:.4f}" for name, value in record.items()
              if name.startswith(("train_", "val_", "clip_")))
    print(f"epoch {record['epoch']:2d}", *scores, f"{record['epoch_seconds']:.1f}s", flush=True)
