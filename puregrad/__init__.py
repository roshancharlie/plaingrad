"""Deep learning for tables, written with only Python's standard library."""
from .data import Dataset, Split, build_dataset
from .deep import DeepTabularNet
from .gradcheck import gradient_check
from .mlp import TensorMLP
from .monitor import WeightMonitor
from .tensor import Tensor
from .training import TrainingConfig, evaluate, train

__all__ = ["Dataset", "DeepTabularNet", "Split", "Tensor", "TensorMLP", "TrainingConfig",
           "WeightMonitor", "build_dataset", "evaluate", "gradient_check", "train"]
