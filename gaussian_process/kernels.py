"""Covariance (kernel) functions for Gaussian processes.

Every kernel stores its hyperparameters in log space (``theta``) so that an
unconstrained optimiser can tune them while keeping them positive.
Kernels can be combined with ``+`` and ``*``.
"""
from __future__ import annotations

import numpy as np


def _as_2d(X):
    X = np.asarray(X, dtype=float)
    return X[:, None] if X.ndim == 1 else X


def _sqdist(X1, X2, length_scale):
    """Squared distances between the rows, in units of the length scale.

    Both inputs are first moved by the mean of X1. No distance changes, but
    values far from zero (years in seconds, map coordinates) keep their digits.
    """
    X1, X2 = _as_2d(X1), _as_2d(X2)
    centre = X1.mean(axis=0) if len(X1) else 0.0
    X1 = (X1 - centre) / length_scale
    X2 = (X2 - centre) / length_scale
    d = (
        np.sum(X1**2, axis=1)[:, None]
        + np.sum(X2**2, axis=1)[None, :]
        - 2.0 * X1 @ X2.T
    )
    return np.maximum(d, 0.0)


class Kernel:
    """Base class. Subclasses define ``param_names`` and ``__call__``."""

    param_names: tuple[str, ...] = ()

    def __init__(self, **params):
        for name in self.param_names:
            setattr(self, name, float(params[name]))

    # --- hyperparameters in log space -------------------------------------
    @property
    def theta(self) -> np.ndarray:
        return np.log([getattr(self, n) for n in self.param_names])

    @theta.setter
    def theta(self, value):
        for n, v in zip(self.param_names, np.asarray(value)):
            setattr(self, n, float(np.exp(v)))

    @property
    def n_params(self) -> int:
        return len(self.param_names)

    def get_params(self) -> dict:
        return {n: getattr(self, n) for n in self.param_names}

    def diag(self, X):
        X = _as_2d(X)
        return np.array([self(X[i : i + 1], X[i : i + 1])[0, 0] for i in range(len(X))])

    def __call__(self, X1, X2=None):  # pragma: no cover - abstract
        raise NotImplementedError

    def __add__(self, other):
        return SumKernel(self, other)

    def __mul__(self, other):
        return ProductKernel(self, other)

    def __repr__(self):
        args = ", ".join(f"{k}={v:.3g}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({args})"


class RBF(Kernel):
    """Squared exponential: k = s^2 exp(-r^2 / 2l^2). Infinitely smooth."""

    param_names = ("length_scale", "variance")

    def __init__(self, length_scale=1.0, variance=1.0):
        super().__init__(length_scale=length_scale, variance=variance)

    def __call__(self, X1, X2=None):
        X2 = X1 if X2 is None else X2
        return self.variance * np.exp(-0.5 * _sqdist(X1, X2, self.length_scale))

    def diag(self, X):
        return np.full(len(_as_2d(X)), self.variance)


class Matern(Kernel):
    """Matern kernel with nu in {0.5, 1.5, 2.5} (rougher than RBF)."""

    param_names = ("length_scale", "variance")

    def __init__(self, length_scale=1.0, variance=1.0, nu=1.5):
        if nu not in (0.5, 1.5, 2.5):
            raise ValueError("nu must be 0.5, 1.5 or 2.5")
        self.nu = nu
        super().__init__(length_scale=length_scale, variance=variance)

    def __call__(self, X1, X2=None):
        X2 = X1 if X2 is None else X2
        r = np.sqrt(_sqdist(X1, X2, self.length_scale))
        if self.nu == 0.5:
            k = np.exp(-r)
        elif self.nu == 1.5:
            a = np.sqrt(3.0) * r
            k = (1.0 + a) * np.exp(-a)
        else:
            a = np.sqrt(5.0) * r
            k = (1.0 + a + a**2 / 3.0) * np.exp(-a)
        return self.variance * k

    def diag(self, X):
        return np.full(len(_as_2d(X)), self.variance)

    def __repr__(self):
        return super().__repr__()[:-1] + f", nu={self.nu})"


class Periodic(Kernel):
    """Exp-sine-squared: repeating patterns with a given period."""

    param_names = ("length_scale", "period", "variance")

    def __init__(self, length_scale=1.0, period=1.0, variance=1.0):
        super().__init__(length_scale=length_scale, period=period, variance=variance)

    def __call__(self, X1, X2=None):
        X2 = X1 if X2 is None else X2
        r = np.sqrt(_sqdist(X1, X2, 1.0))
        s = np.sin(np.pi * r / self.period)
        return self.variance * np.exp(-2.0 * s**2 / self.length_scale**2)

    def diag(self, X):
        return np.full(len(_as_2d(X)), self.variance)


class RationalQuadratic(Kernel):
    """Scale mixture of RBFs with different length scales."""

    param_names = ("length_scale", "alpha", "variance")

    def __init__(self, length_scale=1.0, alpha=1.0, variance=1.0):
        super().__init__(length_scale=length_scale, alpha=alpha, variance=variance)

    def __call__(self, X1, X2=None):
        X2 = X1 if X2 is None else X2
        d = _sqdist(X1, X2, self.length_scale)
        return self.variance * (1.0 + d / (2.0 * self.alpha)) ** (-self.alpha)

    def diag(self, X):
        return np.full(len(_as_2d(X)), self.variance)


class Linear(Kernel):
    """Dot-product kernel: Bayesian linear regression."""

    param_names = ("variance", "offset")

    def __init__(self, variance=1.0, offset=1e-2):
        super().__init__(variance=variance, offset=offset)

    def __call__(self, X1, X2=None):
        X2 = X1 if X2 is None else X2
        return self.variance * (_as_2d(X1) @ _as_2d(X2).T) + self.offset

    def diag(self, X):
        X = _as_2d(X)
        return self.variance * np.sum(X**2, axis=1) + self.offset


class WhiteNoise(Kernel):
    """Independent noise; non-zero only when X1 is X2."""

    param_names = ("variance",)

    def __init__(self, variance=1e-2):
        super().__init__(variance=variance)

    def __call__(self, X1, X2=None):
        if X2 is None or X2 is X1:
            return self.variance * np.eye(len(_as_2d(X1)))
        return np.zeros((len(_as_2d(X1)), len(_as_2d(X2))))

    def diag(self, X):
        return np.full(len(_as_2d(X)), self.variance)


class _Combined(Kernel):
    def __init__(self, k1: Kernel, k2: Kernel):
        self.k1, self.k2 = k1, k2

    @property
    def param_names(self):
        return tuple(f"k1__{n}" for n in self.k1.param_names) + tuple(
            f"k2__{n}" for n in self.k2.param_names
        )

    @property
    def theta(self):
        return np.concatenate([self.k1.theta, self.k2.theta])

    @theta.setter
    def theta(self, value):
        value = np.asarray(value)
        self.k1.theta = value[: self.k1.n_params]
        self.k2.theta = value[self.k1.n_params :]

    def get_params(self):
        p = {f"k1__{k}": v for k, v in self.k1.get_params().items()}
        p.update({f"k2__{k}": v for k, v in self.k2.get_params().items()})
        return p


class SumKernel(_Combined):
    def __call__(self, X1, X2=None):
        return self.k1(X1, X2) + self.k2(X1, X2)

    def diag(self, X):
        return self.k1.diag(X) + self.k2.diag(X)

    def __repr__(self):
        return f"{self.k1!r} + {self.k2!r}"


class ProductKernel(_Combined):
    def __call__(self, X1, X2=None):
        return self.k1(X1, X2) * self.k2(X1, X2)

    def diag(self, X):
        return self.k1.diag(X) * self.k2.diag(X)

    def __repr__(self):
        return f"({self.k1!r}) * ({self.k2!r})"
