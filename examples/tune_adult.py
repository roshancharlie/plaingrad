"""Grid search of TensorMLP settings on Adult, scored on the validation split."""
import time
from itertools import product

from examples.datasets import load_adult
from puregrad import TensorMLP

HIDDEN_LAYERS = ([16], [32], [64], [32, 16])
ACTIVATIONS = ("tanh", "relu")
LEARNING_RATES = (0.003, 0.01)


def main():
    data = load_adult()
    X, X_val = (split.one_hot(data.cardinalities) for split in (data.train, data.val))
    y, y_val = data.train.targets, data.val.targets

    results = []
    for hidden, activation, lr in product(HIDDEN_LAYERS, ACTIVATIONS, LEARNING_RATES):
        start = time.perf_counter()
        model = TensorMLP([len(X[0]), *hidden, 1], activation=activation)
        history = model.fit(X, y, epochs=25, learning_rate=lr, patience=4, min_delta=1e-5,
                            validation_data=(X_val, y_val))
        val_loss = min(record["val_loss"] for record in history)
        accuracy = sum(p == t for p, t in zip(model.predict(X_val), y_val)) / len(y_val)
        settings = f"{str(hidden):8s} {activation:4s} lr={lr:<5}"
        print(f"{settings} epochs={len(history):2d} val_loss={val_loss:.4f} "
              f"val_acc={accuracy:.4f} {time.perf_counter() - start:.1f}s", flush=True)
        results.append((val_loss, settings))
    print("best:", min(results)[1])


if __name__ == "__main__":
    main()
