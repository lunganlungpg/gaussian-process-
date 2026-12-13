"""Builds notebooks/gaussian_process_tutorial.ipynb (run from the repo root)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Gaussian processes: an interactive tutorial\n\n"
       "This notebook walks through Gaussian process (GP) regression with the from-scratch library in "
       "`gaussian_process/`. Every section has **ipywidgets sliders**: run the cells in Jupyter "
       "(`pip install -r requirements.txt`, then `jupyter lab`) and move them.\n\n"
       "1. Kernels and the GP prior\n2. Conditioning on data: the posterior\n3. Hyperparameters\n"
       "4. Learning hyperparameters by maximising the marginal likelihood\n5. Bayesian optimisation\n"
       "6. 2-D spatial interpolation (kriging) of a crop-yield field"),
    code("import sys, pathlib\nsys.path.insert(0, str(pathlib.Path.cwd().parent))  # repo root\n\n"
         "import numpy as np\nimport matplotlib.pyplot as plt\nfrom ipywidgets import interact, FloatLogSlider, IntSlider, Dropdown\n\n"
         "from gaussian_process import (RBF, Matern, Periodic, RationalQuadratic, Linear,\n"
         "                              GaussianProcessRegressor, bayesian_optimization)\n\n"
         "plt.rcParams.update({'figure.figsize': (9, 4), 'axes.grid': True, 'grid.alpha': .3})\n"
         "xs = np.linspace(-5, 5, 300)\ntruth = lambda x: np.sin(x) + 0.3 * np.cos(3 * x)\n\n"
         "def show(gp, X=None, y=None, n_samples=3, ax=None, title=''):\n"
         "    ax = ax or plt.gca()\n"
         "    mu, sd = gp.predict(xs, return_std=True)\n"
         "    ax.fill_between(xs, mu - 2*sd, mu + 2*sd, color='#93c5fd', alpha=.45, label='95% band')\n"
         "    if n_samples:\n"
         "        ax.plot(xs, gp.sample_y(xs, n_samples, random_state=0), lw=1, alpha=.7)\n"
         "    ax.plot(xs, mu, color='#2563eb', lw=2, label='mean')\n"
         "    if X is not None:\n"
         "        ax.scatter(X, y, color='#dc2626', zorder=5, label='data')\n"
         "    ax.set_ylim(-3, 3); ax.set_title(title); ax.legend(loc='lower left', fontsize=8)"),

    md("## 1. Kernels define the prior\n\n"
       "A GP is a distribution over functions, $f \\sim \\mathcal{GP}(0, k(x, x'))$. Any finite set of "
       "function values is jointly Gaussian with covariance $K_{ij} = k(x_i, x_j)$. The kernel encodes "
       "smoothness, periodicity and trends. Pick a kernel and drag the length scale."),
    code("KERNELS = {\n"
         "    'RBF': lambda l: RBF(l),\n    'Matérn 1/2': lambda l: Matern(l, nu=0.5),\n"
         "    'Matérn 3/2': lambda l: Matern(l, nu=1.5),\n    'Matérn 5/2': lambda l: Matern(l, nu=2.5),\n"
         "    'Periodic (p=3)': lambda l: Periodic(l, 3.0),\n    'Rational quadratic': lambda l: RationalQuadratic(l, 0.5),\n"
         "    'Linear': lambda l: Linear(0.1 * l, 0.1),\n}\n\n"
         "@interact(kernel=Dropdown(options=list(KERNELS)), length_scale=FloatLogSlider(value=1, base=10, min=-1, max=1),\n"
         "          n_samples=IntSlider(value=5, min=1, max=10))\n"
         "def prior(kernel='RBF', length_scale=1.0, n_samples=5):\n"
         "    k = KERNELS[kernel](length_scale)\n"
         "    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={'width_ratios': [2, 1]})\n"
         "    show(GaussianProcessRegressor(k), n_samples=n_samples, ax=a1, title=f'Prior samples: {k!r}')\n"
         "    a2.imshow(k(np.linspace(-5, 5, 80)), cmap='viridis', extent=[-5, 5, 5, -5]); a2.set_title('K(x, x′)'); a2.grid(False)\n"
         "    plt.show()"),

    md("## 2. Conditioning on data\n\n"
       "Given noisy observations $y = f(X) + \\varepsilon$ with $\\varepsilon \\sim \\mathcal N(0, \\sigma_n^2)$, "
       "the posterior at test points $x_*$ is Gaussian with\n\n"
       "$$\\mu_* = k_*^\\top (K + \\sigma_n^2 I)^{-1} y, \\qquad "
       "\\sigma_*^2 = k(x_*, x_*) - k_*^\\top (K + \\sigma_n^2 I)^{-1} k_*.$$\n\n"
       "`GaussianProcessRegressor` computes these with a Cholesky factorisation (Rasmussen & Williams, Alg. 2.1). "
       "Slide `n_points` to watch the posterior collapse onto the truth."),
    code("rng = np.random.default_rng(4)\nX_all = rng.uniform(-4.5, 4.5, 20)\ny_all = truth(X_all) + 0.1 * rng.standard_normal(20)\n\n"
         "@interact(n_points=IntSlider(value=3, min=0, max=20))\n"
         "def posterior(n_points=3):\n"
         "    gp = GaussianProcessRegressor(RBF(1.0), noise=0.01)\n"
         "    if n_points:\n        gp.fit(X_all[:n_points], y_all[:n_points])\n"
         "    plt.plot(xs, truth(xs), 'k--', lw=1, label='truth')\n"
         "    show(gp, X_all[:n_points], y_all[:n_points], title=f'{n_points} observations')\n    plt.show()"),

    md("## 3. Hyperparameters\n\n"
       "* **length scale ℓ**: how far apart inputs must be before they stop being correlated\n"
       "* **signal variance s²**: the vertical scale of the functions\n"
       "* **noise variance σ²ₙ**: how much the model trusts each observation"),
    code("X, y = X_all[:12], y_all[:12]\n\n"
         "@interact(length_scale=FloatLogSlider(value=1, base=10, min=-1.3, max=1),\n"
         "          signal_var=FloatLogSlider(value=1, base=10, min=-1, max=1),\n"
         "          noise=FloatLogSlider(value=0.01, base=10, min=-5, max=0.3))\n"
         "def hyper(length_scale=1.0, signal_var=1.0, noise=0.01):\n"
         "    gp = GaussianProcessRegressor(RBF(length_scale, signal_var), noise=noise).fit(X, y)\n"
         "    show(gp, X, y, title=f'log marginal likelihood = {gp.log_marginal_likelihood():.2f}')\n    plt.show()"),

    md("## 4. Learning hyperparameters\n\n"
       "Rather than tuning by eye, maximise the **log marginal likelihood**\n\n"
       "$$\\log p(y\\mid X,\\theta) = -\\tfrac12 y^\\top K_y^{-1} y - \\tfrac12\\log|K_y| - \\tfrac n2\\log 2\\pi.$$\n\n"
       "The first term rewards data fit and the second penalises complexity: Occam's razor comes built in. "
       "`optimize=True` runs L-BFGS-B with random restarts over the log-hyperparameters."),
    code("gp = GaussianProcessRegressor(RBF(), noise=0.1, optimize=True).fit(X, y)\n"
         "print('learned kernel:', gp.kernel, '| noise:', round(gp.noise, 4))\n\n"
         "ls, ns = np.logspace(-1.3, 1.3, 60), np.logspace(-4, 0.5, 60)\n"
         "Z = np.array([[gp.log_marginal_likelihood(np.log([l, gp.kernel.variance, n])) for l in ls] for n in ns])\n"
         "fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.5))\n"
         "cs = a1.contourf(ls, ns, np.clip(Z, np.percentile(Z, 20), None), 30, cmap='viridis'); fig.colorbar(cs, ax=a1)\n"
         "a1.plot(gp.kernel.length_scale, gp.noise, 'r*', ms=16); a1.set(xscale='log', yscale='log', xlabel='length scale', ylabel='noise variance', title='log marginal likelihood')\n"
         "show(gp, X, y, ax=a2, title='fit at the optimum'); plt.show()"),

    md("## 5. Bayesian optimisation\n\n"
       "A GP makes a good **surrogate** for an expensive black-box function, for example a field trial. "
       "At each step an acquisition function picks the next point to evaluate. Expected improvement (EI) is\n\n"
       "$$\\mathrm{EI}(x) = (\\mu - f^+)\\,\\Phi(z) + \\sigma\\,\\phi(z), \\quad z = (\\mu - f^+)/\\sigma.$$"),
    code("objective = lambda x: np.sin(3*x) * np.exp(-0.1*x**2) + 0.4*np.cos(x)\n"
         "_, _, hist = bayesian_optimization(objective, (-4, 4), n_init=3, n_iter=12, acquisition='ei', random_state=2)\n\n"
         "@interact(iteration=IntSlider(value=0, min=0, max=len(hist)-1))\n"
         "def bo(iteration=0):\n"
         "    h = hist[iteration]; g = h['grid']\n"
         "    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, gridspec_kw={'height_ratios': [2, 1]})\n"
         "    a1.plot(g, objective(g), 'k--', lw=1, label='objective')\n"
         "    a1.fill_between(g, h['mu']-2*h['std'], h['mu']+2*h['std'], color='#93c5fd', alpha=.45)\n"
         "    a1.plot(g, h['mu'], color='#2563eb', lw=2, label='GP mean'); a1.scatter(h['X'], h['y'], c='#dc2626', zorder=5)\n"
         "    a1.axvline(h['x_next'], color='green', ls=':'); a1.legend(loc='lower left')\n"
         "    a1.set_title(f\"iteration {iteration+1}: best so far {h['y'].max():.3f} (true max {objective(g).max():.3f})\")\n"
         "    a2.fill_between(g, 0, h['acq'], color='#6ee7b7'); a2.axvline(h['x_next'], color='green', ls=':'); a2.set_ylabel('EI')\n"
         "    plt.show()"),

    md("## 6. 2-D spatial interpolation (kriging)\n\n"
       "GPs work in any number of input dimensions. Here 40 soil cores are interpolated into a yield map. "
       "The predictive standard deviation shows where the next sample would be most informative."),
    code("rng = np.random.default_rng(11)\n"
         "def yield_surface(P):\n    x, y = P[:, 0], P[:, 1]\n"
         "    return 5 + 1.2*np.sin(x/18)*np.cos(y/22) + 0.8*np.exp(-((x-70)**2+(y-30)**2)/500) - 0.7*np.exp(-((x-25)**2+(y-75)**2)/300)\n\n"
         "@interact(n_cores=IntSlider(value=40, min=5, max=120, step=5))\n"
         "def kriging(n_cores=40):\n"
         "    P = rng.uniform(0, 100, (n_cores, 2)); z = yield_surface(P) + 0.1*rng.standard_normal(n_cores)\n"
         "    gp = GaussianProcessRegressor(Matern(20, 1, nu=2.5), noise=0.01, optimize=True, normalize_y=True).fit(P, z)\n"
         "    g = np.linspace(0, 100, 70); GX, GY = np.meshgrid(g, g); G = np.column_stack([GX.ravel(), GY.ravel()])\n"
         "    mu, sd = gp.predict(G, return_std=True)\n"
         "    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))\n"
         "    for ax, v, t, c in zip(axes, [mu, sd], ['predicted yield (t/ha)', 'predictive std'], ['YlGn', 'magma']):\n"
         "        im = ax.pcolormesh(GX, GY, v.reshape(GX.shape), cmap=c, shading='auto'); fig.colorbar(im, ax=ax)\n"
         "        ax.scatter(P[:, 0], P[:, 1], c='w', edgecolor='k', s=18); ax.set_title(t); ax.set_aspect('equal'); ax.grid(False)\n"
         "    plt.show()"),

    md("## Further reading\n\n"
       "* C. E. Rasmussen & C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press 2006 (free online).\n"
       "* J. Görtler, R. Kehlbeck & O. Deussen, *A Visual Exploration of Gaussian Processes*, Distill 2019.\n"
       "* For the in-browser version of this notebook, open `docs/index.html`."),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "gaussian_process_tutorial.ipynb"
nbf.write(nb, out)
print("wrote", out)
