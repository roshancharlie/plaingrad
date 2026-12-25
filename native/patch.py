"""Swap plaingrad's slowest functions for Codon-compiled ones; importing this is enough."""
import os
import sys

import plaingrad  # noqa: F401  (loads every module patched below)
from plaingrad.autograd import ops
from plaingrad.autograd.matrix import column_sums
from plaingrad.autograd.sparse import is_sparse
from plaingrad.autograd.tensor import Tensor
from plaingrad.training import parallel
from plaingrad.training.optim import Adam

from .build import CODON

if sys.platform == "win32":
    os.add_dll_directory(CODON / "bin")
from . import _kernels  # noqa: E402

_plain_linear, _plain_worker = ops.linear, parallel._worker


def linear(x, weight, bias):
    """x @ weight + bias"""
    rows, w, b = x.data, weight.data, bias.data[0]
    if (is_sparse(rows) or bias.shape != (1, len(w[0]))
            or any(len(row) != len(w) for row in rows)):
        return _plain_linear(x, weight, bias)  # sparse inputs, and the error for bad shapes
    rows = list(map(list, rows))  # Codon only takes lists
    return Tensor.from_op(_kernels.linear(rows, w, b), (x, weight, bias),
                          (lambda u: _kernels.matmul_transposed(u, w),
                           lambda u: _kernels.transposed_matmul(rows, u),
                           lambda u: [column_sums(u)]))


def adam_step(self, lr, grad_scale=1.0):
    self.steps += 1
    beta1, beta2 = self.betas
    step_size = lr / (1.0 - beta1 ** self.steps)
    correction = 1.0 / (1.0 - beta2 ** self.steps)
    for i, param in enumerate(self.params):
        decay = self.weight_decay if param.kind == "weight" else 0.0
        l2, shrink = (0.0, lr * decay) if self.decoupled else (decay, 0.0)
        param.tensor.data, self.means[i], self.variances[i] = _kernels.adam_update(
            param.tensor.data, param.tensor.grad, self.means[i], self.variances[i],
            beta1, beta2, self.eps, step_size, correction, grad_scale, l2, shrink)


def worker(*args):
    """Unpickling this in a spawned process imports this module, which patches plaingrad there."""
    _plain_worker(*args)


def _replace_everywhere(old, new):
    # "from .ops import linear" copies the name, so every module holding it is patched.
    for name, module in list(sys.modules.items()):
        if name.startswith("plaingrad"):
            for attribute, value in list(vars(module).items()):
                if value is old:
                    setattr(module, attribute, new)


_replace_everywhere(_plain_linear, linear)
_replace_everywhere(_plain_worker, worker)
Adam.step = adam_step
