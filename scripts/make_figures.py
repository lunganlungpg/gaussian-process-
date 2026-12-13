"""Generate every figure in ``figures/``.

Run from the repository root:  python scripts/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gaussian_process import (  # noqa: E402
    RBF, GaussianProcessRegressor, Linear, Matern, Periodic, RationalQuadratic,
    bayesian_optimization,
)

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = "#1f2430", "#6b7280", "#e5e7eb"
MEAN, BAND, DATA, TRUE = "#2563eb", "#93c5fd", "#dc2626", "#9ca3af"
SAMPLE_COLORS = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#db2777"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10,
    "axes.titleweight": "bold", "axes.titlesize": 11,
})

X_GRID = np.linspace(-5, 5, 300)


def truth(x):
    return np.sin(x) + 0.3 * np.cos(3 * x)


def plot_posterior(ax, gp, X=None, y=None, n_samples=0, title=None, show_truth=True):
    mu, sd = gp.predict(X_GRID, return_std=True)
    for k, a in ((2, 0.25), (1, 0.35)):
        ax.fill_between(X_GRID, mu - k * sd, mu + k * sd, color=BAND, alpha=a, lw=0)
    if n_samples:
        S = gp.sample_y(X_GRID, n_samples, random_state=3)
        for i in range(n_samples):
            ax.plot(X_GRID, S[:, i], lw=0.9, alpha=0.7, color=SAMPLE_COLORS[i % 5])
    if show_truth:
        ax.plot(X_GRID, truth(X_GRID), "--", color=TRUE, lw=1.2, label="true f(x)")
    ax.plot(X_GRID, mu, color=MEAN, lw=2, label="posterior mean")
    if X is not None and len(X):
        ax.scatter(X, y, color=DATA, zorder=5, s=28, edgecolor="white", lw=0.8, label="data")
    ax.set_ylim(-3, 3)
    ax.set_xlim(-5, 5)
    if title:
        ax.set_title(title)


# 1 ------------------------------------------------------------------ priors
def fig_kernel_priors():
    kernels = [
        ("RBF (l=1)", RBF(1.0)),
        ("Matérn ν=1/2", Matern(1.0, nu=0.5)),
        ("Matérn ν=3/2", Matern(1.0, nu=1.5)),
        ("Periodic (p=3)", Periodic(1.0, 3.0)),
        ("Rational quadratic (α=0.5)", RationalQuadratic(1.0, 0.5)),
        ("Linear", Linear(0.1, 0.1)),
        ("RBF × Periodic", RBF(3.0) * Periodic(1.0, 2.0)),
        ("RBF + Linear", RBF(0.7, 0.5) + Linear(0.05, 0.01)),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True)
    for ax, (name, k) in zip(axes.flat, kernels):
        gp = GaussianProcessRegressor(k)
        S = gp.sample_y(X_GRID, 5, random_state=1)
        sd = np.sqrt(k.diag(X_GRID))
        ax.fill_between(X_GRID, -2 * sd, 2 * sd, color=BAND, alpha=0.3, lw=0)
        for i in range(5):
            ax.plot(X_GRID, S[:, i], lw=1.3, color=SAMPLE_COLORS[i])
        ax.set_title(name)
        ax.set_ylim(-3.5, 3.5)
    fig.suptitle("Samples from the GP prior f ~ GP(0, k): the kernel decides what functions look like",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "01_kernel_priors.png")
    plt.close(fig)


# 2 ------------------------------------------------------ covariance matrices
def fig_covariance_matrices():
    Xc = np.linspace(-5, 5, 80)
    kernels = [("RBF", RBF(1.0)), ("Matérn ν=1/2", Matern(1.0, nu=0.5)),
               ("Periodic", Periodic(1.0, 3.0)), ("Linear", Linear(0.1, 0.1))]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    for ax, (name, k) in zip(axes, kernels):
        im = ax.imshow(k(Xc), cmap="viridis", extent=[-5, 5, 5, -5])
        ax.set_title(f"{name}: K(x, x′)")
        ax.set_xlabel("x′")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
    axes[0].set_ylabel("x")
    fig.tight_layout()
    fig.savefig(OUT / "02_covariance_matrices.png")
    plt.close(fig)


# 3 ------------------------------------------------- prior -> posterior steps
def training_data(n=12, seed=4):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-4.5, 4.5, n)
    return X, truth(X) + 0.1 * rng.standard_normal(n)


def fig_posterior_updates():
    X, y = training_data()
    counts = [0, 1, 2, 4, 8, 12]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True, sharey=True)
    for ax, n in zip(axes.flat, counts):
        gp = GaussianProcessRegressor(RBF(1.0), noise=0.01)
        if n:
            gp.fit(X[:n], y[:n])
        plot_posterior(ax, gp, X[:n], y[:n], n_samples=3,
                       title="Prior (no data)" if n == 0 else f"Posterior after {n} point{'s' * (n > 1)}")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Bayesian updating: each observation pins down the function and shrinks the 95% band",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "03_posterior_updates.png")
    plt.close(fig)


def gif_posterior_updates():
    X, y = training_data(n=15)
    fig, ax = plt.subplots(figsize=(8, 4.2))

    def draw(i):
        ax.clear()
        gp = GaussianProcessRegressor(RBF(1.0), noise=0.01)
        if i:
            gp.fit(X[:i], y[:i])
        plot_posterior(ax, gp, X[:i], y[:i], n_samples=3, title=f"GP regression — {i} observations")
        ax.legend(loc="lower left", fontsize=8)

    anim = FuncAnimation(fig, draw, frames=len(X) + 1)
    anim.save(OUT / "posterior_animation.gif", writer=PillowWriter(fps=1.5))
    plt.close(fig)


# 4 --------------------------------------------------- hyperparameter effect
def fig_hyperparameters():
    X, y = training_data()
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, sharey=True)
    for ax, l in zip(axes[0], [0.3, 1.0, 3.0]):
        gp = GaussianProcessRegressor(RBF(l), noise=0.01).fit(X, y)
        plot_posterior(ax, gp, X, y, title=f"length scale ℓ = {l}"
                       + ("  (overfits)" if l < 0.5 else "  (underfits)" if l > 2 else "  (about right)"))
    for ax, s2 in zip(axes[1], [1e-4, 0.05, 1.0]):
        gp = GaussianProcessRegressor(RBF(1.0), noise=s2).fit(X, y)
        plot_posterior(ax, gp, X, y, title=f"noise σ²ₙ = {s2:g}")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Hyperparameters: length scale sets wiggliness, noise sets how much the data is trusted",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "04_hyperparameters.png")
    plt.close(fig)


# 5 -------------------------------------- log marginal likelihood landscape
def fig_marginal_likelihood():
    X, y = training_data(n=25, seed=7)
    gp = GaussianProcessRegressor(RBF(1.0), noise=0.01).fit(X, y)
    ls = np.logspace(-1.3, 1.3, 70)
    ns = np.logspace(-4, 0.5, 70)
    Z = np.array([[gp.log_marginal_likelihood(np.log([l, 1.0, n])) for l in ls] for n in ns])
    best = GaussianProcessRegressor(RBF(1.0, 1.0), noise=0.1, optimize=True).fit(X, y)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
    levels = np.linspace(np.percentile(Z, 20), Z.max(), 30)
    cs = ax.contourf(ls, ns, np.clip(Z, levels[0], None), levels=levels, cmap="viridis")
    ax.contour(ls, ns, Z, levels=levels[::3], colors="white", linewidths=0.4, alpha=0.6)
    fig.colorbar(cs, ax=ax, label="log p(y | X, θ)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.scatter([best.kernel.length_scale], [best.noise], marker="*", s=260, color="#f59e0b",
               edgecolor="black", zorder=5, label="L-BFGS-B optimum")
    ax.set_xlabel("length scale ℓ")
    ax.set_ylabel("noise variance σ²ₙ")
    ax.set_title("Log marginal likelihood landscape (signal variance = 1)")
    ax.legend(loc="lower left")
    ax.grid(False)
    plot_posterior(ax2, best, X, y, title=f"Fit at optimum: ℓ={best.kernel.length_scale:.2f}, "
                   f"s²={best.kernel.variance:.2f}, σ²ₙ={best.noise:.3f}")
    ax2.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "05_marginal_likelihood.png")
    plt.close(fig)


# 6 -------------------------------------------------- bayesian optimisation
def objective(x):
    return np.sin(3 * x) * np.exp(-0.1 * x**2) + 0.4 * np.cos(x)


def fig_bayes_opt():
    _, _, hist = bayesian_optimization(objective, (-4, 4), n_init=3, n_iter=8, random_state=2)
    shown = [0, 2, 5, 7]
    fig, axes = plt.subplots(2, len(shown), figsize=(16, 6.5), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for col, i in enumerate(shown):
        h = hist[i]
        ax, axa = axes[0, col], axes[1, col]
        g = h["grid"]
        ax.fill_between(g, h["mu"] - 2 * h["std"], h["mu"] + 2 * h["std"], color=BAND, alpha=0.4, lw=0)
        ax.plot(g, objective(g), "--", color=TRUE, lw=1.2, label="objective")
        ax.plot(g, h["mu"], color=MEAN, lw=2, label="GP mean")
        ax.scatter(h["X"], h["y"], color=DATA, s=30, zorder=5, edgecolor="white", label="evaluated")
        ax.axvline(h["x_next"], color="#059669", lw=1.2, ls=":")
        ax.set_title(f"Iteration {i + 1}  ({len(h['X'])} evaluations)")
        axa.fill_between(g, 0, h["acq"], color="#6ee7b7", alpha=0.6, lw=0)
        axa.plot(g, h["acq"], color="#059669", lw=1.4)
        axa.axvline(h["x_next"], color="#059669", lw=1.2, ls=":")
        axa.set_ylabel("EI" if col == 0 else "")
        axa.set_yticks([])
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Bayesian optimisation: the GP's uncertainty drives expected improvement (green) to pick the next point",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "06_bayesian_optimization.png")
    plt.close(fig)


# 7 -------------------------------------------- 2-D spatial field (kriging)
def fig_spatial_field():
    """Interpolating crop yield across a field from sparse soil cores."""
    rng = np.random.default_rng(11)

    def yield_surface(P):
        x, y = P[:, 0], P[:, 1]
        return (5.0 + 1.2 * np.sin(x / 18) * np.cos(y / 22) + 0.8 * np.exp(-((x - 70) ** 2 + (y - 30) ** 2) / 500)
                - 0.7 * np.exp(-((x - 25) ** 2 + (y - 75) ** 2) / 300))

    P = rng.uniform(0, 100, (40, 2))
    z = yield_surface(P) + 0.1 * rng.standard_normal(40)
    gp = GaussianProcessRegressor(Matern(20.0, 1.0, nu=2.5), noise=0.01, optimize=True,
                                  normalize_y=True).fit(P, z)
    g = np.linspace(0, 100, 90)
    GX, GY = np.meshgrid(g, g)
    G = np.column_stack([GX.ravel(), GY.ravel()])
    mu, sd = gp.predict(G, return_std=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    panels = [(yield_surface(G), "True yield (t/ha)", "YlGn"), (mu, "GP predicted yield (t/ha)", "YlGn"),
              (sd, "Predictive std — where to sample next", "magma")]
    vmin, vmax = yield_surface(G).min(), yield_surface(G).max()
    for ax, (vals, title, cmap) in zip(axes, panels):
        kw = dict(vmin=vmin, vmax=vmax) if cmap == "YlGn" else {}
        im = ax.pcolormesh(GX, GY, vals.reshape(GX.shape), cmap=cmap, shading="auto", **kw)
        ax.scatter(P[:, 0], P[:, 1], c="white", edgecolor="black", s=22, lw=0.7)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("field x (m)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
    axes[0].set_ylabel("field y (m)")
    fig.suptitle(f"2-D GP regression (kriging) from 40 soil cores — fitted {gp.kernel!r}",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "07_spatial_kriging.png")
    plt.close(fig)


# 8 ------------------------------------------------------- algorithm diagram
def fig_algorithm():
    fig, ax = plt.subplots(figsize=(16, 3.6))
    ax.axis("off")
    steps = [
        ("1  Kernel matrix", "K = k(X, X) + σ²ₙ I"),
        ("2  Cholesky", "L = chol(K)\nO(n³) — the only\nexpensive step"),
        ("3  Weights", "α = Lᵀ \\ (L \\ y)"),
        ("4  Predictive mean", "μ* = k(X, x*)ᵀ α"),
        ("5  Predictive variance", "v = L \\ k(X, x*)\nσ²* = k(x*, x*) − vᵀv"),
        ("6  Evidence", "log p(y|X) = −½ yᵀα\n− Σᵢ log Lᵢᵢ\n− (n/2) log 2π"),
    ]
    w, gap = 2.45, 0.3
    for i, (head, body) in enumerate(steps):
        x0 = i * (w + gap)
        ax.add_patch(plt.Rectangle((x0, 0.1), w, 2.1, fc="#eff6ff", ec=MEAN, lw=1.5, joinstyle="round"))
        ax.text(x0 + w / 2, 1.8, head, ha="center", va="center", fontweight="bold", fontsize=10.5)
        ax.text(x0 + w / 2, 0.95, body, ha="center", va="center", fontsize=10, family="DejaVu Sans")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x0 + w + gap, 1.1), xytext=(x0 + w, 1.1),
                        arrowprops=dict(arrowstyle="->", color=INK, lw=1.4))
    ax.set_xlim(-0.1, len(steps) * (w + gap))
    ax.set_ylim(-0.2, 2.6)
    ax.set_title("GP regression algorithm (Rasmussen & Williams, Alg. 2.1) — as implemented in regression.py",
                 fontsize=12)
    fig.savefig(OUT / "00_algorithm.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in [fig_algorithm, fig_kernel_priors, fig_covariance_matrices, fig_posterior_updates,
               gif_posterior_updates, fig_hyperparameters, fig_marginal_likelihood, fig_bayes_opt,
               fig_spatial_field]:
        print("•", fn.__name__)
        fn()
    print("Figures written to", OUT)
