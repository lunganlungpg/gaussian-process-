"""A from-scratch, NumPy-only Gaussian process library for learning and teaching."""
from .bayes_opt import (
    bayesian_optimization,
    expected_improvement,
    probability_of_improvement,
    upper_confidence_bound,
)
from .kernels import (
    RBF,
    Kernel,
    Linear,
    Matern,
    Periodic,
    RationalQuadratic,
    WhiteNoise,
)
from .regression import GaussianProcessRegressor

__all__ = [
    "Kernel", "RBF", "Matern", "Periodic", "RationalQuadratic", "Linear", "WhiteNoise",
    "GaussianProcessRegressor", "bayesian_optimization", "expected_improvement",
    "upper_confidence_bound", "probability_of_improvement",
]
__version__ = "0.1.0"
