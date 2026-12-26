import numpy as np
import pytest

from gaussian_process import (
    RBF, GaussianProcessRegressor, Linear, Matern, Periodic, RationalQuadratic,
    WhiteNoise, bayesian_optimization, expected_improvement,
)

KERNELS = [RBF(0.7), Matern(0.5, nu=0.5), Matern(0.5, nu=1.5), Matern(0.5, nu=2.5),
           Periodic(1.0, 2.0), RationalQuadratic(0.8, 2.0), Linear(), RBF() + WhiteNoise(),
           RBF() * Periodic()]


@pytest.mark.parametrize("k", KERNELS, ids=repr)
def test_kernel_is_symmetric_psd(k):
    X = np.linspace(-3, 3, 25)
    K = k(X)
    assert np.allclose(K, K.T)
    assert np.linalg.eigvalsh(K).min() > -1e-8
    assert np.allclose(np.diag(K), k.diag(X))


@pytest.mark.parametrize("k", KERNELS, ids=repr)
def test_theta_roundtrip(k):
    theta = k.theta.copy()
    k.theta = theta + 0.1
    assert np.allclose(k.theta, theta + 0.1)
    k.theta = theta


def test_interpolates_noise_free_data():
    X = np.array([-2.0, -0.5, 1.0, 2.5])
    y = np.sin(X)
    gp = GaussianProcessRegressor(RBF(1.0), noise=1e-8).fit(X, y)
    mu, sd = gp.predict(X, return_std=True)
    assert np.allclose(mu, y, atol=1e-4)
    assert np.all(sd < 1e-3)


def test_uncertainty_grows_away_from_data():
    gp = GaussianProcessRegressor(RBF(0.5), noise=1e-4).fit([0.0], [1.0])
    _, sd = gp.predict([0.0, 1.0, 5.0], return_std=True)
    assert sd[0] < sd[1] < sd[2]
    assert np.isclose(sd[2], 1.0, atol=1e-3)  # reverts to prior variance


def test_matches_sklearn_if_available():
    sk = pytest.importorskip("sklearn.gaussian_process")
    rng = np.random.default_rng(1)
    X = rng.uniform(-3, 3, 15)
    y = np.sin(X) + 0.1 * rng.standard_normal(15)
    ours = GaussianProcessRegressor(RBF(1.2, 1.5), noise=0.01).fit(X, y)
    kern = sk.kernels.ConstantKernel(1.5, "fixed") * sk.kernels.RBF(1.2, "fixed")
    ref = sk.GaussianProcessRegressor(kern, alpha=0.01, optimizer=None).fit(X[:, None], y)
    Xs = np.linspace(-4, 4, 30)
    assert np.allclose(ours.predict(Xs), ref.predict(Xs[:, None]), atol=1e-6)
    assert np.isclose(ours.log_marginal_likelihood(), ref.log_marginal_likelihood_value_, atol=1e-5)


def test_optimization_improves_lml_and_recovers_noise():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, 60)
    y = np.sin(X) + 0.2 * rng.standard_normal(60)
    gp = GaussianProcessRegressor(RBF(0.05, 0.1), noise=1.0)
    gp.fit(X, y)
    before = gp.log_marginal_likelihood()
    gp.optimize = True
    gp.fit(X, y)
    assert gp.log_marginal_likelihood() > before
    assert 0.01 < gp.noise < 0.1  # true noise variance 0.04
    assert 0.5 < gp.kernel.length_scale < 3


def test_samples_shape_and_prior_variance():
    gp = GaussianProcessRegressor(RBF(1.0, 2.0))
    s = gp.sample_y(np.linspace(0, 1, 5), n_samples=4000, random_state=0)
    assert s.shape == (5, 4000)
    assert np.allclose(s.var(axis=1), 2.0, rtol=0.1)


def test_expected_improvement_nonnegative():
    mu = np.linspace(-1, 1, 11)
    ei = expected_improvement(mu, np.full(11, 0.3), best=0.0)
    assert np.all(ei >= 0) and np.all(np.diff(ei) > 0)


def test_bayes_opt_finds_maximum():
    f = lambda x: -(x - 0.3) ** 2
    X, y, hist = bayesian_optimization(f, (-2, 2), n_init=3, n_iter=8)
    assert abs(X[np.argmax(y)] - 0.3) < 0.05
    assert len(hist) == 8


@pytest.mark.parametrize("k", [RBF(0.7), Matern(0.5, nu=0.5), Matern(0.5, nu=2.5),
                               Periodic(1.0, 2.0), RationalQuadratic(0.8, 2.0)], ids=repr)
@pytest.mark.parametrize("offset", [2.8e6, 1e8, 1.7e9])
def test_inputs_far_from_zero(k, offset):
    X = np.arange(20) / 8
    assert np.allclose(k(X + offset), k(X), atol=1e-7)
    assert np.allclose(k(X[:5] + offset, X + offset), k(X[:5], X), atol=1e-7)


def test_white_noise_kernel_smooths_at_the_training_points():
    """predict(X) with the very array used in fit must equal predict(a copy of it)."""
    rng = np.random.default_rng(0)
    X = np.linspace(0, 10, 30)[:, None]
    y = np.sin(X[:, 0]) + 0.3 * rng.standard_normal(30)
    gp = GaussianProcessRegressor(RBF() + WhiteNoise(0.09), noise=1e-6).fit(X, y)
    same = GaussianProcessRegressor(RBF(), noise=0.09 + 1e-6).fit(X, y)
    for new in (X, X.copy(), gp.X_train):
        assert np.allclose(gp.predict(new), same.predict(X), atol=1e-6)
        sd = gp.predict(new, return_std=True)[1]
        assert np.allclose(sd**2, same.predict(X, return_std=True)[1] ** 2 + 0.09, atol=1e-6)


def test_model_keeps_its_own_copy_of_the_data():
    X, y = np.linspace(0, 3, 8)[:, None], np.arange(8.0)
    gp = GaussianProcessRegressor(RBF(), noise=0.01).fit(X, y)
    before = gp.predict([1.3])
    X += 100
    assert np.allclose(gp.predict([1.3]), before)


def test_large_variance_without_noise():
    """Yields in kg/ha: the covariance is about a million."""
    X = np.linspace(0, 10, 60)
    gp = GaussianProcessRegressor(RBF(3.0, 1e8), noise=0.0).fit(X, 4000 + 500 * np.sin(X))
    assert np.allclose(gp.predict([4.44]), 4000 + 500 * np.sin(4.44), atol=5)
    assert np.isfinite(gp.sample_y(np.linspace(0, 10, 300), 2)).all()
