"""Run any module with the compiled kernels: python -m native examples.train_deep --help"""
import runpy
import sys

from . import patch  # noqa: F401  (importing it swaps the kernels in)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    del sys.argv[0]
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
