"""Average 4 networks that differ only by seed; compare with the mean single network."""
import json, sys
from functools import partial
from multiprocessing import Pool
from puregrad import DeepTabularNet, train
from puregrad.metrics import classification_metrics, regression_metrics
from examples.datasets import load_adult, load_bike_sharing, load_covertype
LOAD = {"adult": partial(load_adult, max_rows=12000), "bike": load_bike_sharing, "covertype": partial(load_covertype, max_rows=30000)}

def member(job):
    name, seed = job; d = LOAD[name]()
    classes = len(d.class_names) if d.class_names else None
    net = DeepTabularNet(len(d.train.numeric[0]), d.cardinalities, classes, width=32, depth=2, target_scale=d.target_scale, seed=seed)
    train(net, d.train, d.val, epochs=8, batch_size=128, seed=seed, verbose=False)
    x = d.test.numeric, d.test.categorical
    return net.predict_proba(*x) if classes else net.predict(*x)

if __name__ == "__main__":
    with Pool(4) as pool:
        for name in sys.argv[1:]:
            preds = pool.map(member, [(name, s) for s in (1, 2, 3, 4)], chunksize=1); d = LOAD[name](); t = d.test.targets
            if d.class_names:
                score = lambda p: classification_metrics(p, t); avg = [[sum(c) / 4 for c in zip(*rows)] for rows in zip(*preds)]; key = "accuracy"
            else:
                score = lambda p: regression_metrics(p, t, d.target_scale[1]); avg = [sum(v) / 4 for v in zip(*preds)]; key = "rmse"
            singles = [score(p) for p in preds]; e = score(avg)
            print(json.dumps({"data": name, "single_" + key: [round(s[key], 4) for s in singles], "ens_" + key: round(e[key], 4), "single_loss": round(sum(s["loss"] for s in singles) / 4, 4), "ens_loss": round(e["loss"], 4)}), flush=True)
