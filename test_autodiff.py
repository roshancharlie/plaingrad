#!/usr/bin/env python3
"""Correctness tests: v2 vs v1 engine, sparse vs dense kernels, finite differences.
Run: python test_autodiff.py
"""
import random
import pure_python_tensor_autodiff_nn as new
import pure_python_tensor_autodiff_nn_v1 as old


def maxdiff(ps, qs, attr):
    return max(abs(a - b) for p, q in zip(ps, qs)
               for ra, rb in zip(getattr(p, attr), getattr(q, attr)) for a, b in zip(ra, rb))


def main():
    rng = random.Random(0)
    worst = 0.0
    for act in ("tanh", "relu", "leaky_relu"):
        for sizes in ([7, 5, 1], [12, 8, 6, 1]):
            X = [[rng.gauss(0, 1) for _ in range(sizes[0])] for _ in range(33)]
            y = [float(rng.random() < .5) for _ in X]
            a = old.TensorMLP(sizes, seed=3, activation=act)
            b = new.TensorMLP(sizes, seed=3, activation=act)
            la = a._forward_tensor(X).bce_logits(y); la.backward()
            lb = b._forward_tensor(X).bce_logits(y); lb.backward()
            g = maxdiff(a.params, b.params, "grad")
            a.fit(X, y, epochs=3, batch_size=8, validation_data=(X, y))
            b.fit(X, y, epochs=3, batch_size=8, validation_data=(X, y))
            w = maxdiff(a.params, b.params, "data")
            fd = new.finite_difference_gradient_check(b, X, y, samples=30)["max_abs_error"]
            print(f"v1 vs v2  {act:10s} {sizes}: grad {g:.1e} weights-after-fit {w:.1e} FD {fd:.1e}")
            worst = max(worst, g, w, fd)
            # sparse vs dense
            Xs = [[(rng.gauss(0, 1) if rng.random() < .15 else 0.0) for _ in range(sizes[0])]
                  for _ in range(200)]
            Xs[3] = [0.0] * sizes[0]
            ys = [float(rng.random() < .4) for _ in Xs]
            d = new.TensorMLP(sizes, seed=5, activation=act, sparse_inputs=False)
            s = new.TensorMLP(sizes, seed=5, activation=act, sparse_inputs=True)
            d.fit(Xs, ys, epochs=3, batch_size=32, validation_data=(Xs[:40], ys[:40]))
            s.fit(Xs, ys, epochs=3, batch_size=32, validation_data=(Xs[:40], ys[:40]))
            sw = maxdiff(d.params, s.params, "data")
            print(f"sparse vs dense {act:10s} {sizes}: weights-after-fit {sw:.1e}")
            worst = max(worst, sw)
    assert worst < 1e-9, worst
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
