"""bike20.py RATE SEED [sfree]: the published 20-epoch Bike Sharing setup at another learning rate."""
import json, sys
from examples.datasets import load_bike_sharing
from optimizers import use_schedule_free
from puregrad import DeepTabularNet, evaluate, train
rate, seed = float(sys.argv[1]), int(sys.argv[2])
variant = "sfree" if "sfree" in sys.argv else "beta"
if variant == "sfree":
    use_schedule_free()
data = load_bike_sharing()
net = DeepTabularNet(len(data.train.numeric[0]), data.cardinalities, None, width=32, depth=3,
                     target_scale=data.target_scale, seed=seed)
history = train(net, data.train, data.val, epochs=20, batch_size=128, lr=rate, seed=seed, verbose=False)
scores = evaluate(net, data.test)
print(json.dumps({"variant": variant, "rate": rate, "seed": seed, "val": min(h["val_loss"] for h in history), "test": scores["loss"],
                  "rmse": scores["rmse"], "mae": scores["mae"], "clip_last": history[-1]["clip_frac"]}), flush=True)
