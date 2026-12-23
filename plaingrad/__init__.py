"""Deep learning for tables, written with only Python's standard library."""
from .autograd.gradcheck import gradient_check
from .autograd.tensor import Tensor
from .data import Dataset, Split, build_dataset
from .models.deep import DeepTabularNet
from .models.mlp import TensorMLP
from .training.monitor import WeightMonitor
from .training.trainer import evaluate, evaluate_groups, train

__all__ = ["Dataset", "DeepTabularNet", "Split", "Tensor", "TensorMLP", "WeightMonitor",
           "build_dataset", "evaluate", "evaluate_groups", "gradient_check", "train"]
