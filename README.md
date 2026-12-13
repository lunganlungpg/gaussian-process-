# Gaussian Processes: from scratch, with interactive visuals

[![tests](https://github.com/lunganlungpg/gaussian-process-/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/gaussian-process-/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A small, readable Gaussian process (GP) library written in NumPy/SciPy, plus three ways to explore it:

| | What | How to open |
|---|---|---|
| 🖱️ **Interactive playground** | Click to add data, drag sliders, watch the posterior, covariance and Bayesian optimisation update live. No install needed. | Open [`docs/index.html`](docs/index.html) in a browser, or the [GitHub Pages site](https://lunganlungpg.github.io/gaussian-process-/) once Pages is enabled |
| 📓 **Tutorial notebook** | Six sections with `ipywidgets` sliders, from kernels to kriging | [`notebooks/gaussian_process_tutorial.ipynb`](notebooks/gaussian_process_tutorial.ipynb) |
| 🖼️ **Static figures** | Publication-style visuals of every algorithm | [`figures/`](figures/), regenerated with `python scripts/make_figures.py` |

![posterior animation](figures/posterior_animation.gif)

---

## Quick start

```bash
git clone https://github.com/lunganlungpg/gaussian-process-.git
cd gaussian-process-
pip install -r requirements.txt

pytest -q                         # 25 tests, including a cross-check against scikit-learn
python scripts/make_figures.py    # regenerate figures/
jupyter lab notebooks/            # interactive tutorial
```

```python
import numpy as np
from gaussian_process import GaussianProcessRegressor, RBF, Matern, Periodic

X = np.random.uniform(-4, 4, 15)
y = np.sin(X) + 0.1 * np.random.randn(15)

gp = GaussianProcessRegressor(RBF(), noise=0.1, optimize=True).fit(X, y)
mean, std = gp.predict(np.linspace(-5, 5, 200), return_std=True)
samples   = gp.sample_y(np.linspace(-5, 5, 200), n_samples=5)

print(gp.kernel, gp.noise, gp.log_marginal_likelihood())

# kernels compose
locally_periodic = RBF(3.0) * Periodic(length_scale=1.0, period=2.0)
```

## The algorithm

![algorithm](figures/00_algorithm.png)

A GP places a prior directly over functions, $f \sim \mathcal{GP}(0, k(x,x'))$. Conditioning on noisy observations
$y = f(X) + \varepsilon$ gives a closed-form Gaussian posterior:

$$
\mu_* = k_*^\top (K + \sigma_n^2 I)^{-1} y, \qquad
\sigma_*^2 = k(x_*,x_*) - k_*^\top (K + \sigma_n^2 I)^{-1} k_*
$$

[`regression.py`](gaussian_process/regression.py) implements Rasmussen & Williams' Algorithm 2.1 with a Cholesky
factorisation, which is stable and costs $O(n^3)$ once. Hyperparameters are learned by maximising the **log marginal likelihood**
with L-BFGS-B and random restarts:

$$
\log p(y\mid X,\theta) = -\tfrac12 y^\top K_y^{-1} y - \tfrac12 \log|K_y| - \tfrac n2 \log 2\pi
$$

## Visual guide

### 1. Kernels decide what functions look like
![kernel priors](figures/01_kernel_priors.png)

### 2. Covariance matrices
![covariance](figures/02_covariance_matrices.png)

### 3. Prior → posterior: Bayesian updating
![posterior updates](figures/03_posterior_updates.png)

### 4. Hyperparameters: length scale and noise
![hyperparameters](figures/04_hyperparameters.png)

### 5. Learning hyperparameters from the marginal likelihood
![marginal likelihood](figures/05_marginal_likelihood.png)

### 6. Bayesian optimisation (GP surrogate + expected improvement)
![bayesian optimisation](figures/06_bayesian_optimization.png)

### 7. 2-D spatial interpolation (kriging) of a crop-yield field
![kriging](figures/07_spatial_kriging.png)

## Repository layout

```
gaussian_process/
  kernels.py        RBF, Matérn (½, 3⁄2, 5⁄2), Periodic, Rational quadratic, Linear, White noise; + and ×
  regression.py     GaussianProcessRegressor: fit / predict / sample_y / log_marginal_likelihood
  bayes_opt.py      Expected improvement, UCB, PI and a Bayesian optimisation loop
docs/index.html     Self-contained interactive playground (vanilla JS, no dependencies)
notebooks/          Interactive ipywidgets tutorial
scripts/
  make_figures.py   Builds every image in figures/
  build_notebook.py Regenerates the tutorial notebook
tests/              pytest suite (kernel PSD checks, interpolation, sklearn parity, BO)
```

## Interactive playground features

* **Regression tab**: click to add points, drag to move, right-click or shift-click to delete. Live mean, 95% band,
  posterior function samples, posterior covariance heatmap and log marginal likelihood.
  **Fit hyperparameters** maximises the evidence with Nelder–Mead.
* **Prior explorer**: see samples and the covariance matrix of eight kernels before any data arrives.
* **Bayesian optimisation**: step through EI / UCB / PI on hidden objectives, including a crop yield vs nitrogen
  response curve, and reveal the true function to judge the result.

To publish it, go to **Settings → Pages → Deploy from branch → `main` / `docs`**.

## References

* Rasmussen, C. E. & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.
* Görtler, J., Kehlbeck, R. & Deussen, O. (2019). *A Visual Exploration of Gaussian Processes*. Distill.
* Snoek, J., Larochelle, H. & Adams, R. P. (2012). *Practical Bayesian Optimization of Machine Learning Algorithms*. NeurIPS.

## License

Released under the [MIT License](LICENSE).
