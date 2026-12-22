"""Weight initialization shared by the models."""
from ..autograd.tensor import Param, Tensor


def init_linear(name, rng, fan_in, fan_out, limit):
    """Weights drawn uniformly from [-limit, limit], and zero biases."""
    weight = [[rng.uniform(-limit, limit) for _ in range(fan_out)] for _ in range(fan_in)]
    return (Param(f"{name}.weight", "weight", Tensor(weight)),
            Param(f"{name}.bias", "bias", Tensor([[0.0] * fan_out])))
