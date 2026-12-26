"""Exact Gaussian process regression (Rasmussen & Williams, Algorithm 2.1)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

from .kernels import RBF, Kernel, _as_2d

JITTER = 1e-10


def _add_to_diagonal(K, noise):
    """Noise, and a tiny share of the size of K that keeps the factorization stable."""
    K[np.diag_indices_from(K)] += noise + JITTER * max(1.0, np.mean(np.diag(K)))
    return K


class GaussianProcessRegressor:
    """GP regression with Gaussian likelihood.

    Parameters
    ----------
    kernel : Kernel
        Prior covariance function. Defaults to ``RBF()``.
    noise : float
        Observation noise variance (sigma_n^2).
    optimize : bool
        Tune kernel hyperparameters and noise by maximising the log
        marginal likelihood when ``fit`` is called.
    n_restarts : int
        Extra random restarts for the optimiser (it is non-convex).
    normalize_y : bool
        Subtract the mean and divide by the std of y before fitting.
    """

    def __init__(
        self,
        kernel: Kernel | None = None,
        noise: float = 1e-2,
        optimize: bool = False,
        n_restarts: int = 3,
        normalize_y: bool = False,
        random_state: int | None = 0,
    ):
        self.kernel = kernel if kernel is not None else RBF()
        self.noise = float(noise)
        self.optimize = optimize
        self.n_restarts = n_restarts
        self.normalize_y = normalize_y
        self.rng = np.random.default_rng(random_state)
        self.X_train = None

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        self.X_train = _as_2d(X).copy()  # later changes of X must not reach the model
        y = np.asarray(y, dtype=float).ravel()
        if self.normalize_y:
            self._y_mean, self._y_std = y.mean(), y.std() or 1.0
        else:
            self._y_mean, self._y_std = 0.0, 1.0
        self.y_train = (y - self._y_mean) / self._y_std

        if self.optimize:
            self._optimize_hyperparameters()
        self._factorize()
        return self

    def _factorize(self):
        K = _add_to_diagonal(self.kernel(self.X_train), self.noise)
        self.L_ = cholesky(K, lower=True)
        self.alpha_ = cho_solve((self.L_, True), self.y_train)

    # ------------------------------------------------------------- predict
    def predict(self, X, return_std=False, return_cov=False):
        """Posterior predictive mean (and std or covariance) of f(X)."""
        X = _as_2d(X)
        if self.X_train is None:  # prior
            mean = np.zeros(len(X))
            if return_cov:
                return mean, self.kernel(X)
            if return_std:
                return mean, np.sqrt(self.kernel.diag(X))
            return mean

        # WhiteNoise tells "the same observations" by the same array. A new prediction
        # is not the old observation, so the two must be different arrays here.
        K_s = self.kernel(self.X_train, X.copy() if X is self.X_train else X)
        mean = K_s.T @ self.alpha_
        v = solve_triangular(self.L_, K_s, lower=True)
        mean = mean * self._y_std + self._y_mean
        if return_cov:
            cov = self.kernel(X) - v.T @ v
            return mean, cov * self._y_std**2
        if return_std:
            var = self.kernel.diag(X) - np.sum(v**2, axis=0)
            return mean, np.sqrt(np.maximum(var, 0.0)) * self._y_std
        return mean

    def sample_y(self, X, n_samples=1, random_state=None):
        """Draw functions from the prior (before fit) or posterior (after fit)."""
        rng = np.random.default_rng(random_state) if random_state is not None else self.rng
        mean, cov = self.predict(X, return_cov=True)
        # rounding errors have the size of the prior variance, also where cov is small
        prior = np.mean(self.kernel.diag(_as_2d(X)))
        if self.X_train is not None:
            prior *= self._y_std**2
        L = np.linalg.cholesky(cov + 1e-8 * max(1.0, prior) * np.eye(len(cov)))
        return mean[:, None] + L @ rng.standard_normal((len(mean), n_samples))

    # ---------------------------------------------- marginal likelihood
    def log_marginal_likelihood(self, theta=None):
        """log p(y | X, theta). ``theta`` = [kernel log-params..., log noise]."""
        if theta is not None:
            old = self.kernel.theta.copy(), self.noise
            self.kernel.theta = theta[:-1]
            self.noise = float(np.exp(theta[-1]))
        try:
            K = _add_to_diagonal(self.kernel(self.X_train), self.noise)
            L = cholesky(K, lower=True)
            alpha = cho_solve((L, True), self.y_train)
            n = len(self.y_train)
            lml = (
                -0.5 * self.y_train @ alpha
                - np.sum(np.log(np.diag(L)))
                - 0.5 * n * np.log(2 * np.pi)
            )
        except np.linalg.LinAlgError:
            lml = -np.inf
        finally:
            if theta is not None:
                self.kernel.theta, self.noise = old[0], old[1]
        return float(lml)

    def _optimize_hyperparameters(self):
        def objective(theta):
            val = -self.log_marginal_likelihood(theta)
            return val if np.isfinite(val) else 1e25

        bounds = [(-6.0, 6.0)] * (self.kernel.n_params + 1)
        starts = [np.append(self.kernel.theta, np.log(self.noise))]
        for _ in range(self.n_restarts):
            starts.append(self.rng.uniform(-3, 3, size=len(bounds)))

        best = None
        for x0 in starts:
            res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res
        self.kernel.theta = best.x[:-1]
        self.noise = float(np.exp(best.x[-1]))
        self.log_marginal_likelihood_value_ = -best.fun
        return best
