"""Cautious AdamW (arXiv 2411.16085) against puregrad's AdamW; the library is patched here, never on disk.

Run from the repository root: PYTHONPATH=. python -B runs/research/cautious_adam.py
Same sizes as trial.py (width 32, depth 2, batch 128, 8 epochs; Adult 12k rows, Covertype 30k, Bike all).
Finished runs are kept in cautious_adam.jsonl and never repeated.
"""
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

from puregrad.training.optim import Adam

OUT = Path(__file__).parent / "cautious_adam.jsonl"
JOBS = [(data, variant, seed, rate) for data in ("covertype", "adult", "bike") for seed in (1, 2, 3)
        for rate in (0.005, 0.01) for variant in ("adam", "cautious")]


class Cautious(Adam):
    """Skip each coordinate whose update disagrees in sign with its gradient; rescale per tensor by n / (kept + 1)."""

    def step(self, lr, grad_scale=1.0):
        assert self.decoupled
        self.steps += 1
        beta1, beta2 = self.betas
        step_size, correction = lr / (1.0 - beta1 ** self.steps), 1.0 / (1.0 - beta2 ** self.steps)
        for param, means, variances in zip(self.params, self.means, self.variances):
            shrink = lr * self.weight_decay if param.kind == "weight" else 0.0
            updates, keeps = [], []
            for r, grads in enumerate(param.tensor.grad):
                grads = [g * grad_scale for g in grads]
                means[r] = [beta1 * m + (1.0 - beta1) * g for m, g in zip(means[r], grads)]
                variances[r] = [beta2 * v + (1.0 - beta2) * g * g for v, g in zip(variances[r], grads)]
                updates.append([m / (math.sqrt(v * correction) + self.eps) for m, v in zip(means[r], variances[r])])
                keeps.append([u * g > 0 for u, g in zip(updates[-1], grads)])
            n, kept = sum(map(len, keeps)), sum(map(sum, keeps))
            rate = step_size * n / (kept + 1)
            param.tensor.data = [[w - rate * u * k - shrink * w for w, u, k in zip(*rows)]
                                 for rows in zip(param.tensor.data, updates, keeps)]


def check():
    """A coordinate whose momentum opposes its gradient must not move (no decay on biases)."""
    from puregrad.autograd.tensor import Param, Tensor
    p = Param("b", "bias", Tensor([[1.0, 1.0]]))
    opt = Cautious([p])
    opt.means[0] = [[-5.0, 5.0]]                     # old momentum: -5 opposes grad +1, +5 agrees
    p.tensor.grad = [[1.0, 1.0]]
    opt.step(0.1)
    assert p.tensor.data[0][0] == 1.0 and p.tensor.data[0][1] < 1.0, p.tensor.data


def run(data, variant, seed, rate):
    from examples.datasets import load_adult, load_bike_sharing, load_covertype
    from puregrad import DeepTabularNet, evaluate, train
    from puregrad.training import trainer
    trainer.Adam = Cautious if variant == "cautious" else Adam  # pool workers are reused: always set it
    d = {"adult": partial(load_adult, max_rows=12000), "bike": load_bike_sharing,
         "covertype": partial(load_covertype, max_rows=30000)}[data]()
    classes = len(d.class_names) if d.class_names else None
    net = DeepTabularNet(len(d.train.numeric[0]), d.cardinalities, classes, width=32, depth=2,
                         target_scale=d.target_scale, seed=seed)
    start = time.perf_counter()
    history = train(net, d.train, d.val, epochs=8, batch_size=128, lr=rate, seed=seed, verbose=False)
    secs = time.perf_counter() - start
    s = evaluate(net, d.test)
    return {"data": data, "variant": variant, "seed": seed, "rate": rate,
            "val_by_epoch": [round(h["val_loss"], 5) for h in history],
            "val": min(h["val_loss"] for h in history), "test": s["loss"],
            "main": s.get("rmse", s.get("accuracy")), "secs_per_epoch": secs / len(history)}


if __name__ == "__main__":
    check()
    if "--check" in sys.argv:
        sys.exit("check passed")
    done = set()
    if OUT.exists():
        done = {(r["data"], r["variant"], r["seed"], r["rate"]) for r in map(json.loads, open(OUT))}
    todo = [job for job in JOBS if job not in done]
    # 3 at once on 24 logical cores: both arms of a pair see the same load, so seconds per epoch compare
    with ProcessPoolExecutor(3) as pool:
        for future in as_completed([pool.submit(run, *job) for job in todo]):
            with open(OUT, "a") as file:
                file.write(json.dumps(future.result()) + "\n")
