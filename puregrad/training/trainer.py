"""Training loop for DeepTabularNet."""
import math
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial

from ..data import Split
from ..metrics import classification_metrics
from .loop import EarlyStopping, shuffled_batches
from .optim import Adam, clip_scale, warmup_cosine
from .parallel import BatchGradients


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 10
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup_frac: float = 0.05           # share of all steps
    clip: float | None = 1.0            # largest global gradient norm
    patience: int | None = None         # epochs without improvement before stopping
    max_seconds: float = math.inf       # stop after the epoch that passes this
    class_weights: list | None = None
    workers: int = 1                    # processes sharing each batch
    seed: int = 0


def evaluate(model, data):
    numeric, categorical, targets = data
    return classification_metrics(model.predict_proba(numeric, categorical), targets)


def train(model, train_data, val_data, config=TrainingConfig(), monitor=None, verbose=True):
    """Keep the best validation weights; return one record per epoch. Data is a Split."""
    train_data = Split(*train_data)
    n_rows = len(train_data.targets)
    total_steps = math.ceil(n_rows / config.batch_size) * config.epochs
    schedule = partial(warmup_cosine, total_steps=total_steps, base_lr=config.lr,
                       warmup_steps=max(1, int(total_steps * config.warmup_frac)))
    optimizer = Adam(model.params, config.weight_decay)
    stopper = EarlyStopping(optimizer, config.patience)
    rng = random.Random(config.seed)
    history, start = [], time.perf_counter()

    with BatchGradients(model, train_data, config.class_weights, config.workers,
                        config.seed) as gradients:
        for epoch in range(1, config.epochs + 1):
            epoch_start = time.perf_counter()
            batches = shuffled_batches(n_rows, config.batch_size, rng)
            loss, clipped = _run_epoch(gradients, optimizer, batches, schedule, config.clip,
                                       monitor)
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
            seconds = time.perf_counter() - start
            if stopper.should_stop or seconds > config.max_seconds:
                break
    stopper.restore_best()
    return history


def _run_epoch(gradients, optimizer, batches, schedule, clip, monitor):
    """Return (mean loss, share of clipped steps)."""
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
