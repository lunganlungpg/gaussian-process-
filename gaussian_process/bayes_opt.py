"""Bayesian optimisation with a GP surrogate."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .kernels import Matern
from .regression import GaussianProcessRegressor


def expected_improvement(mu, sigma, best, xi=0.01):
    """EI for maximisation."""
    sigma = np.maximum(sigma, 1e-12)
    z = (mu - best - xi) / sigma
    return (mu - best - xi) * norm.cdf(z) + sigma * norm.pdf(z)


def upper_confidence_bound(mu, sigma, kappa=2.0):
    return mu + kappa * sigma


def probability_of_improvement(mu, sigma, best, xi=0.01):
    return norm.cdf((mu - best - xi) / np.maximum(sigma, 1e-12))


ACQUISITIONS = {
    "ei": lambda mu, s, best: expected_improvement(mu, s, best),
    "ucb": lambda mu, s, best: upper_confidence_bound(mu, s),
    "pi": lambda mu, s, best: probability_of_improvement(mu, s, best),
}


def bayesian_optimization(
    f, bounds, n_init=3, n_iter=10, acquisition="ei", grid_size=500, noise=1e-6,
    random_state=0, callback=None,
):
    """Maximise a 1-D black-box function ``f`` on ``bounds=(lo, hi)``.

    Returns (X_observed, y_observed, history) where history holds, for each
    iteration, the GP mean/std and acquisition values on a grid.
    """
    rng = np.random.default_rng(random_state)
    lo, hi = bounds
    grid = np.linspace(lo, hi, grid_size)
    X = list(rng.uniform(lo, hi, n_init))
    y = [f(x) for x in X]
    acq_fn = ACQUISITIONS[acquisition]
    history = []

    for it in range(n_iter):
        gp = GaussianProcessRegressor(
            Matern(length_scale=(hi - lo) / 5, nu=2.5), noise=noise,
            # tuning hyperparameters on very few points overfits wildly
            optimize=len(X) >= 5, n_restarts=2, normalize_y=True,
        ).fit(np.array(X), np.array(y))
        mu, sd = gp.predict(grid, return_std=True)
        acq = acq_fn(mu, sd, max(y))
        x_next = grid[np.argmax(acq)]
        history.append(dict(iteration=it, X=np.array(X), y=np.array(y), mu=mu,
                            std=sd, acq=acq, x_next=x_next, grid=grid))
        if callback:
            callback(history[-1])
        X.append(x_next)
        y.append(f(x_next))

    return np.array(X), np.array(y), history
