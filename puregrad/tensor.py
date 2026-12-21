"""Reverse-mode autodiff over whole batches: one graph node per operation."""
from typing import NamedTuple

from .matrix import add_rows
from .sparse import is_sparse


class Tensor:
    """A matrix (list of rows) that can receive a gradient."""

    __slots__ = ("data", "shape", "grad", "requires_grad", "_parents", "_grad_fns")

    def __init__(self, data):
        if not data or not data[0] or any(len(row) != len(data[0]) for row in data):
            raise ValueError("Tensor must be a rectangular, non-empty list of rows")
        self._setup([list(map(float, row)) for row in data])

    def _setup(self, data, parents=(), grad_fns=(), requires_grad=True):
        self.data = data
        self.shape = (len(data), None if is_sparse(data) else len(data[0]))
        self.grad = None
        self.requires_grad = requires_grad
        self._parents = parents
        self._grad_fns = grad_fns

    @classmethod
    def from_op(cls, data, parents, grad_fns):
        """Result of an operation; grad_fns[i] maps its gradient to that of parents[i]."""
        node = cls.__new__(cls)
        node._setup(data, parents, grad_fns)
        return node

    @classmethod
    def constant(cls, rows):
        """Input batch, dense or sparse, that never needs a gradient."""
        node = cls.__new__(cls)
        node._setup(rows, requires_grad=False)
        return node

    def backward(self):
        """Fill .grad on every tensor this one was computed from."""
        order = self._topological_order()
        for node in order:
            node.grad = None
        self.grad = [[1.0]]
        for node in reversed(order):
            for parent, grad_fn in zip(node._parents, node._grad_fns):
                if parent.requires_grad:
                    grad = grad_fn(node.grad)
                    parent.grad = grad if parent.grad is None else add_rows(parent.grad, grad)

    def _topological_order(self):
        # Iterative, so very deep networks don't hit the recursion limit.
        order, visited, stack = [], set(), [(self, False)]
        while stack:
            node, parents_done = stack.pop()
            if parents_done:
                order.append(node)
            elif id(node) not in visited:
                visited.add(id(node))
                stack.append((node, True))
                stack.extend((parent, False) for parent in node._parents)
        return order


class Param(NamedTuple):
    """A named trainable tensor; kind is weight, bias, embedding, ln_gain or ln_bias."""

    name: str
    kind: str
    tensor: Tensor

    @property
    def size(self):
        rows, cols = self.tensor.shape
        return rows * cols
