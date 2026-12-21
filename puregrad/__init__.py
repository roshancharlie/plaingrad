"""Deep learning for tables, written with only Python's standard library."""
from .autograd.gradcheck import gradient_check
from .autograd.tensor import Tensor
from .data import Dataset, Split, build_dataset
from .models.deep import DeepTabularNet
from .models.mlp import TensorMLP
from .training.monitor import WeightMonitor
from .training.trainer import TrainingConfig, evaluate, train

__all__ = ["Dataset", "DeepTabularNet", "Split", "Tensor", "TensorMLP", "TrainingConfig",
           "WeightMonitor", "build_dataset", "evaluate", "gradient_check", "train"]
