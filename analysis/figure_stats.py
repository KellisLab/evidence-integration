"""Statistics and plotting helpers shared by the analysis figures.

Wilson intervals, a one-variable logistic fit, binned rates, and matplotlib
panels for dose-response, density overlays, count bins and item-level 2D
structure. The panels use matplotlib defaults and draw onto a given axis.
"""
from __future__ import annotations

import numpy as np


def wilson(k: int, n: int, z: float = 1.96):
    """Wilson score interval: (p, lo, hi), NaNs when n is 0."""
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def logistic_fit(x: np.ndarray, y: np.ndarray):
    """Unpenalized 1-D logistic MLE; returns (predict_fn, beta1, se1)."""
    X = np.stack([np.ones_like(x), x], 1)
    beta = np.zeros(2)
    for _ in range(80):
        p = 1 / (1 + np.exp(-X @ beta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-9 * np.eye(2)
        beta = beta + np.linalg.solve(H, X.T @ (y - p))
    p = 1 / (1 + np.exp(-X @ beta))
    W = p * (1 - p)
    se = np.sqrt(np.linalg.inv(X.T @ (X * W[:, None]) + 1e-9 * np.eye(2))[1, 1])
    return (lambda g: 1 / (1 + np.exp(-(beta[0] + beta[1] * np.asarray(g)))),
            float(beta[1]), float(se))


def binned_rates(x: np.ndarray, y: np.ndarray, edges: np.ndarray):
    """Per-bin (center, rate, lo, hi, n) with Wilson CIs; empty bins skipped.

    Bins are half-open [a, b), so a value equal to the last edge is dropped.
    """
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b)
        n = int(m.sum())
        if n:
            p, lo, hi = wilson(int(y[m].sum()), n)
            out.append(((a + b) / 2, p, lo, hi, n))
    return out


def plot_dose(ax, x_ctrl, y_ctrl, x_attr, y_attr, edges, label_extra=""):
    """Controls-only logistic curve with binned controls (o) and attractors
    (^). Attractor points above the control curve show acceptance beyond
    what A(v) predicts."""
    f, b1, se1 = logistic_fit(x_ctrl, y_ctrl)
    g = np.linspace(edges[0], edges[-1], 200)
    ax.plot(g, f(g), "-", color="0.35", lw=1.5,
            label=f"ctrl fit b={b1:+.2f}±{se1:.2f}{label_extra}")
    for pts, mk, col, lab in ((binned_rates(x_ctrl, y_ctrl, edges), "o",
                               "tab:blue", "controls"),
                              (binned_rates(x_attr, y_attr, edges), "^",
                               "tab:red", "attractor")):
        if pts:
            c, p, lo, hi, n = map(np.array, zip(*pts))
            import numpy as _np
            ax.errorbar(c, p, yerr=[_np.maximum(0, p - lo), _np.maximum(0, hi - p)], fmt=mk, color=col,
                        ms=4, lw=1, capsize=2, label=lab)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(edges[0], edges[-1])


def plot_density(ax, groups: dict, xlim, bins=40):
    """Overlaid step-histograms (density) for named sample groups."""
    edges = np.linspace(*xlim, bins + 1)
    for (name, (vals, col)) in groups.items():
        v = np.asarray([v for v in vals if v is not None and np.isfinite(v)])
        v = np.clip(v, *xlim)
        if len(v):
            ax.hist(v, bins=edges, density=True, histtype="step",
                    color=col, label=f"{name} (n={len(v)})")
    ax.set_xlim(*xlim)


def plot_count_dose(ax, counts, accepts, bins):
    """Acceptance vs calibration-count bins (count 0 = matched controls).

    `bins` is a list of (low, high, label) with inclusive bounds.
    """
    xs, ps, los, his, ns = [], [], [], [], []
    for i, (a, b, lab) in enumerate(bins):
        m = (counts >= a) & (counts <= b)
        n = int(m.sum())
        if n:
            p, lo, hi = wilson(int(accepts[m].sum()), n)
            xs.append(i)
            ps.append(p)
            los.append(max(0.0, p - lo))   # Wilson bounds can cross the
            his.append(max(0.0, hi - p))   # point estimate at p=0 or 1
            ns.append(n)
    ax.errorbar(xs, ps, yerr=[los, his], fmt="s-", color="tab:purple",
                ms=4, lw=1, capsize=2)
    for x, p, n in zip(xs, ps, ns):
        ax.annotate(f"{n}", (x, p), textcoords="offset points",
                    xytext=(0, 6), fontsize=5, ha="center", color="0.4")
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([b[2] for b in bins], fontsize=6)
    ax.set_ylim(-0.03, 1.08)


def plot_item2d(ax, xg, yg, xlim, gridsize=25):
    """Item-level structure: hexbin of y in [-1, 1] over x, with a running
    mean of y."""
    ax.hexbin(xg, yg, gridsize=gridsize, cmap="Greys", mincnt=1,
              extent=(*xlim, -1.05, 1.05), linewidths=0.2)
    order = np.argsort(xg)
    xs, ys = np.asarray(xg)[order], np.asarray(yg)[order]
    w = max(25, len(xs) // 20)
    if len(xs) > w:
        rm = np.convolve(ys, np.ones(w) / w, mode="valid")
        ax.plot(xs[w - 1:], rm, color="tab:red", lw=1.5)
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlim(*xlim)
    ax.set_ylim(-1.05, 1.05)
