"""L-BFGS on the full batch against Adam on mini-batches, at the same number of passes over the
training rows (sklearn: "for small datasets, 'lbfgs' can converge faster and perform better").

Both arms: width 32, depth 2, no dropout (L-BFGS needs the same loss on every call), L2 1e-4 on
weights, 40 passes. Each keeps the weights with the best validation loss; test scores of those.
Run from the repository root: python runs/research/lbfgs.py > runs/research/lbfgs.jsonl
"""
import json
import math
import sys
from collections import deque
from functools import partial
from multiprocessing import Pool

sys.path.insert(0, ".")
from examples.datasets import load_adult, load_bike_sharing, load_covertype
from puregrad import DeepTabularNet, evaluate, train
from puregrad.autograd.matrix import dot

LOAD = {"adult": partial(load_adult, max_rows=3000), "bike": partial(load_bike_sharing, max_rows=3000),
        "covertype": partial(load_covertype, max_rows=3000),
        "adult12k": partial(load_adult, max_rows=12000)}
PASSES, L2 = 40, 1e-4


def get_flat(model, field="data"):
    return [v for p in model.params for row in getattr(p.tensor, field) for v in row]


def set_flat(model, x):
    i = 0
    for p in model.params:
        for r, row in enumerate(p.tensor.data):
            p.tensor.data[r] = x[i:i + len(row)]
            i += len(row)


def make_objective(model, data):
    """Full-batch loss + L2 on weights, and its gradient, at flat weights x."""
    penalized = [p.kind == "weight" for p in model.params for row in p.tensor.data for _ in row]

    def objective(x):
        set_flat(model, x)
        loss = model.loss(data)
        loss.backward()
        g = get_flat(model, "grad")
        squares = math.fsum(v * v for v, on in zip(x, penalized) if on)
        return (loss.data[0][0] + 0.5 * L2 * squares,
                [gi + L2 * v if on else gi for gi, v, on in zip(g, x, penalized)])
    return objective


def lbfgs(objective, x, max_evals, after_step, memory=10):
    """L-BFGS with a backtracking (Armijo) line search; each objective call is one pass."""
    f, g = objective(x)
    evals, history = 1, deque(maxlen=memory)
    while evals < max_evals:
        q, alphas = g[:], []
        for s, y, rho in reversed(history):
            a = rho * dot(s, q)
            q = [qi - a * yi for qi, yi in zip(q, y)]
            alphas.append(a)
        if history:
            s, y, _ = history[-1]
            gamma = dot(s, y) / dot(y, y)
        else:
            gamma = 1.0 / max(math.sqrt(dot(g, g)), 1e-12)
        r = [gamma * qi for qi in q]
        for (s, y, rho), a in zip(history, reversed(alphas)):
            b = rho * dot(y, r)
            r = [ri + (a - b) * si for ri, si in zip(r, s)]
        d = [-ri for ri in r]
        slope = dot(g, d)
        if slope >= 0:  # not a descent direction: restart from the gradient
            history.clear()
            d, slope = [-gi for gi in g], -dot(g, g)
        t = 1.0
        while True:
            x_new = [xi + t * di for xi, di in zip(x, d)]
            f_new, g_new = objective(x_new)
            evals += 1
            if f_new <= f + 1e-4 * t * slope or evals >= max_evals:
                break
            t *= 0.5
        if f_new > f:
            break
        s = [a - b for a, b in zip(x_new, x)]
        y = [a - b for a, b in zip(g_new, g)]
        if (sy := dot(s, y)) > 1e-10:
            history.append((s, y, 1.0 / sy))
        x, f, g = x_new, f_new, g_new
        after_step(x, evals)
    return x


def job(task):
    name, seed = task
    data = LOAD[name]()
    key = "accuracy" if data.class_names else "rmse"
    config = dict(n_numeric=len(data.train.numeric[0]), cat_cardinalities=data.cardinalities,
                  n_classes=len(data.class_names) if data.class_names else None, width=32,
                  depth=2, dropout=0.0, target_scale=data.target_scale, seed=seed)

    adam = DeepTabularNet(**config)
    history = train(adam, data.train, data.val, epochs=PASSES, batch_size=128,
                    weight_decay=L2, seed=seed, verbose=False)
    adam_curve = [round(r["val_loss"], 4) for r in history]

    net = DeepTabularNet(**config)
    best = {"loss": math.inf}
    curve = []

    def after_step(x, evals):
        val_loss = evaluate(net, data.val)["loss"]
        curve.append((evals, round(val_loss, 4)))
        if val_loss < best["loss"]:
            best.update(loss=val_loss, x=x[:])

    lbfgs(make_objective(net, data.train), get_flat(net), PASSES, after_step)
    set_flat(net, best["x"])

    adam_best = min(adam_curve)
    reach = next((evals for evals, loss in curve if loss <= adam_best), None)
    return {"data": name, "seed": seed, "rows": len(data.train.targets),
            "adam_val_loss": adam_best, "adam_best_pass": adam_curve.index(adam_best) + 1,
            "adam_test": round(evaluate(adam, data.test)[key], 4),
            "lbfgs_val_loss": round(best["loss"], 4),
            "lbfgs_test": round(evaluate(net, data.test)[key], 4),
            "lbfgs_passes_to_adam_best": reach, "lbfgs_curve": curve}


if __name__ == "__main__":
    names = sys.argv[1:] or list(LOAD)
    tasks = [(name, seed) for seed in (1, 2, 3) for name in names]
    with Pool(3) as pool:
        for result in pool.imap_unordered(job, tasks):
            print(json.dumps(result), flush=True)
