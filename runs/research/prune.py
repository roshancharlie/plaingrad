"""Does pruning hidden units beat training a network that small from the start?

prune.py full DATA SEED          train the full network and save it
prune.py cut DATA SEED KEEP      keep that share of its hidden units, fine-tune, and compare with two
                                 small networks: one given the same epochs, one the same training time
prune.py all                     every dataset, seed and share, 16 runs at a time
"""
import json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median
from bench_data import load
from bench_fetch import TABLES
from puregrad import DeepTabularNet, evaluate, train

HERE = Path(__file__).resolve().parent
OUT, lock = HERE / "prune.jsonl", threading.Lock()
MODELS = HERE / "prune_models"
EPOCHS, TUNE_EPOCHS = int(os.environ.get("EPOCHS", 12)), int(os.environ.get("TUNE_EPOCHS", 3))


class Expansion(float):
    """A block_expansion that may be a fraction: width * Expansion(0.5) is a whole number."""
    def __rmul__(self, width):
        return round(width * float(self))


def build(data, seed, expansion=2):
    classes = len(data.class_names) if data.class_names else None
    return DeepTabularNet(len(data.train.numeric[0]), data.cardinalities, classes, width=32, depth=2,
                          target_scale=data.target_scale, seed=seed, block_expansion=expansion)


def fit(net, data, seed, epochs, **options):
    train(net, data.train, data.val, epochs=epochs, batch_size=128, seed=seed, verbose=False, **options)
    return scores(net, data)


def scores(net, data):
    s = evaluate(net, data.test)
    return {"loss": s["loss"], "main": s.get("rmse", s.get("accuracy"))}


def prune(net, data, keep, batches=16):
    """Remove the hidden units whose removal should change the loss least (weight x gradient)."""
    tensors = {p.name: p.tensor for p in net.params}
    blocks = [[tensors[f"block{i}.{part}"] for part in ("fc1.weight", "fc1.bias", "fc2.weight")] for i in range(len(net.blocks))]
    totals = [[0.0] * bias.shape[1] for _, bias, _ in blocks]
    for b in range(min(batches, len(data.train.targets) // 128)):
        net.loss(data.train.take(range(b * 128, (b + 1) * 128))).backward()
        for total, (weight, bias, _) in zip(totals, blocks):
            for j, (w, g) in enumerate(zip(zip(*weight.data, *bias.data), zip(*weight.grad, *bias.grad))):
                total[j] += sum(a * b for a, b in zip(w, g)) ** 2
    for total, (weight, bias, project) in zip(totals, blocks):
        ranked = sorted(range(len(total)), key=total.__getitem__, reverse=True)
        kept = sorted(ranked[:round(keep * len(total))])
        for tensor in (weight, bias):
            tensor._setup([[row[j] for j in kept] for row in tensor.data])
        project._setup([project.data[j][:] for j in kept])


def times(nets, data, repeats=15):
    """Seconds per training step and per prediction of the test set, interleaved so load hits all alike."""
    batch = data.train.take(range(128)); x = data.test.numeric[:2000], [c[:2000] for c in data.test.categorical]
    steps, predictions = [[] for _ in nets], [[] for _ in nets]
    for _ in range(repeats):
        for net, s, p in zip(nets, steps, predictions):
            t = time.perf_counter(); net.loss(batch).backward(); s.append(time.perf_counter() - t)
            t = time.perf_counter(); net.predict(*x); p.append(time.perf_counter() - t)
    return [median(s) for s in steps], [median(p) for p in predictions]


def cut(name, seed, keep):
    data = load(name)
    path = MODELS / f"{name}_{seed}.json"
    full, pruned = DeepTabularNet.load(path), DeepTabularNet.load(path)
    out = {"data": name, "seed": seed, "keep": keep, "full": scores(full, data)}
    prune(pruned, data, keep)
    out["cut"] = scores(pruned, data)
    small = build(data, seed, Expansion(2 * keep))
    assert small.n_parameters() == pruned.n_parameters()
    out["params"] = full.n_parameters(), small.n_parameters()
    (full_step, small_step), (full_predict, small_predict) = times([full, small], data)
    out["step_speedup"], out["predict_speedup"] = full_step / small_step, full_predict / small_predict
    out["tuned"] = fit(pruned, data, seed, TUNE_EPOCHS, lr=0.002)
    out["small_same_epochs"] = fit(small, data, seed, EPOCHS)
    out["matched_epochs"] = round(EPOCHS * full_step / small_step) + TUNE_EPOCHS
    out["small_same_time"] = fit(build(data, seed, Expansion(2 * keep)), data, seed, out["matched_epochs"])
    print(json.dumps(out), flush=True)


def run_all():
    def job(args):
        r = subprocess.run([sys.executable, "-B", __file__, *map(str, args)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{args}: {r.stderr[-1500:]}")
        with lock, open(OUT, "a") as file:
            file.write(r.stdout)
    MODELS.mkdir(exist_ok=True)
    done = {(r["data"], r["seed"], r["keep"]) for r in map(json.loads, open(OUT))} if OUT.exists() else set()
    with ThreadPoolExecutor(16) as pool:
        for seed in (1, 2, 3):  # a whole seed at a time, so partial results already cover every table
            list(pool.map(job, [("full", n, seed) for n in TABLES if not (MODELS / f"{n}_{seed}.json").exists()]))
            list(pool.map(job, [("cut", n, seed, k) for n in TABLES for k in (0.75, 0.5, 0.25) if (n, seed, k) not in done]))


if __name__ == "__main__":
    mode, *rest = sys.argv[1:]
    if mode == "all":
        run_all()
    elif mode == "full":
        name, seed = rest[0], int(rest[1])
        data = load(name); net = build(data, seed); fit(net, data, seed, EPOCHS)
        net.save(MODELS / f"{name}_{seed}.json")
    else:
        cut(rest[0], int(rest[1]), float(rest[2]))
