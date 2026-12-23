"""Time the sparse kernels against the dense ones, by output width and share of non-zero inputs.

Below 1.00 skipping zeros is faster. sparse_below() in plaingrad/autograd/ops.py comes from this
table. Run it with nothing else running: python -m benchmarks.benchmark_sparse
"""
import random
import time

from plaingrad.autograd.matrix import dot_products
from plaingrad.autograd.sparse import sparse_linear, sparse_weight_grad, to_sparse

N_ROWS, N_IN = 128, 64
WIDTHS = (1, 2, 4, 8, 16, 32, 64, 128)
SHARES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def table(rng, n_rows, n_cols, share=1.0):
    return [[rng.gauss(0, 1) if rng.random() < share else 0.0 for _ in range(n_cols)]
            for _ in range(n_rows)]


def fastest(action, repeats=7):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        action()
        times.append(time.perf_counter() - start)
    return min(times)


def main():
    rng = random.Random(0)
    print("sparse time / dense time, forward and weight gradient")
    print("outputs", *(f"   {share:4.0%}   " for share in SHARES))
    for width in WIDTHS:
        weight, upstream = table(rng, N_IN, width), table(rng, N_ROWS, width)
        cells = []
        for share in SHARES:
            x = table(rng, N_ROWS, N_IN, share)
            forward = (fastest(lambda: sparse_linear(to_sparse(x), weight))
                       / fastest(lambda: dot_products(x, list(zip(*weight)))))
            backward = (fastest(lambda: sparse_weight_grad(to_sparse(x), upstream, N_IN))
                        / fastest(lambda: dot_products(zip(*x), list(zip(*upstream)))))
            cells.append(f"{forward:4.2f} {backward:4.2f}")
        print(f"{width:7d}", *(f" {cell} " for cell in cells), flush=True)


if __name__ == "__main__":
    main()
