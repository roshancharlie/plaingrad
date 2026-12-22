"""trial.py DATASET VARIANT SEED [RATE] [EPOCHS] : one training run; the library is patched here, never on disk."""
import json, sys, time
from bisect import bisect_right
from functools import partial
from puregrad import DeepTabularNet, evaluate, train
from puregrad.data import Split
from puregrad.training import trainer
from puregrad.training.optim import Adam
from examples.datasets import load_adult, load_bike_sharing, load_covertype
from optimizers import use_muon, use_schedule_free

def quantile_edges(col, bins):
    s = sorted(col); return sorted({s[round(i * (len(s) - 1) / bins)] for i in range(bins + 1)})

def ple(data, bins=8):
    """Piecewise linear encoding (Gorishniy 2022), appended to the scaled value."""
    edges = [quantile_edges(c, bins) for c in zip(*data.train.numeric)]
    def enc(row):
        out = list(row)
        for v, e in zip(row, edges):
            if len(e) > 2:
                out += [(1.0 if v >= b else 0.0 if v <= a else (v - a) / (b - a)) for a, b in zip(e, e[1:])]
        return out
    return data._replace(**{k: Split([enc(r) for r in getattr(data, k).numeric], *getattr(data, k)[1:]) for k in ("train", "val", "test")})

class EmaAdam(Adam):
    """Trains normally; snapshots (what early stopping keeps) hold averaged weights."""
    decay = 0.99
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.avg = [p.tensor.data[:] for p in self.params]
    def step(self, *a):
        super().step(*a); d = min(self.decay, (1 + self.steps) / (10 + self.steps)); e = 1 - d
        self.avg = [[[d * x + e * w for x, w in zip(ar, wr)] for ar, wr in zip(A, p.tensor.data)] for A, p in zip(self.avg, self.params)]

def main():
    name, variant, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    data = {"adult": partial(load_adult, max_rows=12000), "adult-full": load_adult, "bike": load_bike_sharing, "covertype": partial(load_covertype, max_rows=30000)}[name]()
    if "ple" in variant: data = ple(data)
    rate = float(sys.argv[4]) if len(sys.argv) > 4 else 2e-3; lr = 2e-3 if variant == "muon" else rate
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    # the first trials ran when the library default was 0.999
    Adam.__init__.__defaults__ = tuple((0.9, 0.95 if variant in ("beta", "muon") else 0.999) if d == (0.9, 0.95) else d for d in Adam.__init__.__defaults__)
    if variant == "muon": use_muon(rate, lr)
    if variant == "sfree": use_schedule_free()
    if "ema" in variant:
        trainer.Adam = EmaAdam; real = trainer.evaluate
        def ema_eval(model, d):                     # validate the averaged weights, then keep training the raw ones
            raw = [p.tensor.data for p in model.params]
            for p, a in zip(model.params, HOLD[0].avg): p.tensor.data = a
            out = real(model, d)
            if out["loss"] < BEST[0]: BEST[:] = out["loss"], HOLD[0].avg
            for p, r in zip(model.params, raw): p.tensor.data = r
            return out
        HOLD, BEST = [], [float("inf"), None]; init = EmaAdam.__init__
        def patched(self, *a, **k): init(self, *a, **k); HOLD.append(self)
        EmaAdam.__init__ = patched; trainer.evaluate = ema_eval
    classes = len(data.class_names) if data.class_names else None
    net = DeepTabularNet(len(data.train.numeric[0]), data.cardinalities, classes, width=32, depth=2, target_scale=data.target_scale, seed=seed)
    t = time.perf_counter()
    hist = train(net, data.train, data.val, epochs=epochs, batch_size=128, lr=lr, seed=seed, verbose=False)
    secs = time.perf_counter() - t
    if "ema" in variant:
        for p, a in zip(net.params, BEST[1]): p.tensor.data = a
    s = evaluate(net, data.test)
    print(json.dumps({"data": name, "variant": variant, "seed": seed, "rate": rate, "val_by_epoch": [round(h["val_loss"], 4) for h in hist], "val": min(h["val_loss"] for h in hist), "test": s["loss"], "main": s.get("rmse", s.get("accuracy")), "secs": secs, "params": net.n_parameters()}), flush=True)
main()
