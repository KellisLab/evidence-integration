#!/usr/bin/env python3
"""Hierarchical (crossed random-effects) fit of the adoption-logit
coefficients across models and domains, term by term, from the per-cell
cross-domain estimates.

  python scripts/law/hierarchy_fit.py \
      [--src tables/cross_domain/cross-domain-fit.json] \
      [--outdir figures/data/law/hierarchy] [--tex tables/hierarchy/tab-hierarchy.tex]

Input. cross-domain-fit.json, written by analysis/cross_domain_fit.py: for
each model and each domain in {gsm1, sat1, la1-f1, la1-f2, la1-in}, the
frontier-window fit `fit_frontier` and the all-items fit `fit_all_items`,
with coefficients A (support, alpha), Z (certificate, beta), TOOL (tool
channel, gamma), comp (competence, f) and ctrl (the domain's discrepancy
control), each with a point estimate and an item-cluster bootstrap 95%
interval.

Estimator. For one term, the cell estimates y_md have known sampling
variances s_md^2 = ((hi - lo) / (2 * 1.959964))^2 and follow

    y_md = theta_bar + u_m + w_d + v_md + e_md,
    u_m ~ N(0, tau_mod^2), w_d ~ N(0, tau_dom^2), v_md ~ N(0, tau_int^2),
    e_md ~ N(0, s_md^2),

a crossed random-effects model with model, domain and interaction
components, identifiable because the sampling variances are known. The
three components are estimated by REML (the restricted log-likelihood is
minimized over log tau^2 with L-BFGS-B from a lattice of starts),
theta_bar by GLS at the REML estimates with SE (1'V^-1 1)^-1/2, and the
shrunken cell values are the BLUPs theta_bar + u_m + w_d + v_md. A
method-of-moments fit (Henderson's method III) is written beside REML in
the CSV. Each fit is run on the identified cells (interval at most WIDE
logits) and, as the `+wide` variant, on all cells. The certificate and
control terms are in each domain's own units, so for those terms the
domain component also absorbs unit differences.

Outputs. hierarchy_fit.csv (one row per term and variant),
hierarchy_cells.csv (every cell: estimate, SE, BLUP, and its own-weight
shrinkage factor), and tab-hierarchy.tex (label tab:hier), built from the
identified-cell frontier-window fit.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import NAMES, ORDER, write  # noqa: E402

Z975 = 1.959964
# Cells whose interval is wider than this many logits are treated as
# unidentified, as in scripts/cross_domain_table.py. The table uses the
# identified cells; the CSV carries both the identified-cell and all-cell fits.
WIDE = 10.0
DOMAINS = ["gsm1", "sat1", "la1-f1", "la1-f2", "la1-in"]
DOMAIN_NAME = {"gsm1": "WORD", "sat1": "SAT", "la1-f1": "LINSYS rows",
               "la1-f2": "LINSYS residual", "la1-in": "LINSYS norm gap"}
TERMS = [("A", r"$\alpha$, support $A$"), ("Z", r"$\beta$, certificate $Z_d$"),
         ("TOOL", r"$\gamma$, tool channel"), ("comp", r"$f$, competence $\hat c$"),
         ("ctrl", r"discrepancy control")]


def collect(rec: dict, term: str, variant: str, identified_only: bool):
    """Cells (model, domain, est, se) for one term from one fit variant."""
    rows = []
    for tag in ORDER:
        m = rec["models"].get(tag)
        if not m:
            continue
        for d in DOMAINS:
            fit = (m["domains"].get(d) or {}).get(variant) or {}
            v = (fit.get("coef") or {}).get(term)
            if not v:
                continue
            lo, hi = v["ci95"]
            se = (hi - lo) / (2 * Z975)
            if not np.isfinite(se) or se <= 0:
                continue
            if identified_only and (hi - lo) > WIDE:
                continue
            rows.append((tag, d, float(v["est"]), float(se), int(fit.get("n", 0)),
                         fit.get("n_clusters")))
    return rows


def design(rows):
    """Estimates, sampling variances, and model and domain indicator matrices."""
    models =sorted({r[0] for r in rows}, key=ORDER.index)
    doms = [d for d in DOMAINS if any(r[1] == d for r in rows)]
    Zm = np.zeros((len(rows), len(models)))
    Zd = np.zeros((len(rows), len(doms)))
    for i, r in enumerate(rows):
        Zm[i, models.index(r[0])] = 1.0
        Zd[i, doms.index(r[1])] = 1.0
    y = np.array([r[2] for r in rows])
    s2 = np.array([r[3] ** 2 for r in rows])
    return y, s2, Zm, Zd, models, doms


def build_V(theta, s2, Zm, Zd):
    """Marginal covariance of the cell estimates for components (tm, td, ti)."""
    tm, td, ti = theta
    return tm * Zm @ Zm.T + td * Zd @ Zd.T + np.diag(ti + s2)


def gls(V, y):
    """GLS mean of y under V, with 1'V^-1 1, residuals, V^-1 r and log det V."""
    n = len(y)
    X = np.ones((n, 1))
    L = np.linalg.cholesky(V)
    Vi_X = np.linalg.solve(L.T, np.linalg.solve(L, X))
    Vi_y = np.linalg.solve(L.T, np.linalg.solve(L, y))
    XtViX = float((X.T @ Vi_X).item())
    mu = float((X.T @ Vi_y).item()) / XtViX
    r = y - mu
    Vi_r = np.linalg.solve(L.T, np.linalg.solve(L, r))
    logdet = 2 * np.sum(np.log(np.diag(L)))
    return mu, XtViX, r, Vi_r, logdet


def reml_nll(logtheta, y, s2, Zm, Zd):
    """Negative restricted log-likelihood, up to a constant, at log components."""
    theta =np.exp(logtheta)
    V = build_V(theta, s2, Zm, Zd)
    try:
        mu, XtViX, r, Vi_r, logdet = gls(V, y)
    except np.linalg.LinAlgError:
        return 1e30
    return 0.5 * (logdet + np.log(XtViX) + float(r @ Vi_r))


def fit_reml(y, s2, Zm, Zd):
    """REML variance components (model, domain, interaction) and the minimum."""
    best = None
    lattice = [-8.0, -4.0, -2.0, 0.0, 2.0]
    for a in lattice:
        for b in lattice:
            for c in lattice:
                x0 = np.array([a, b, c])
                res = minimize(reml_nll, x0, args=(y, s2, Zm, Zd), method="L-BFGS-B",
                               bounds=[(-16, 8)] * 3)
                if best is None or res.fun < best.fun:
                    best = res
    theta = np.exp(best.x)
    # A component at the lower bound is reported as zero.
    theta = np.where(theta < 1e-6, 0.0, theta)
    return theta, float(best.fun)


def fit_mom(y, s2, Zm, Zd):
    """Henderson's method III estimates of the three components.

    Equates the residual sums of squares of the nested OLS fits (mean; mean +
    model; mean + model + domain) to their expectations under the
    random-effects model with known sampling variances, solves the linear
    system, and clips the components at zero.
    """
    n = len(y)
    X0 = np.ones((n, 1))
    X1 = np.hstack([X0, Zm[:, 1:]])
    X2 = np.hstack([X1, Zd[:, 1:]])

    def proj_resid(X):
        P = X @ np.linalg.pinv(X)
        return np.eye(n) - P

    Ms = [proj_resid(X) for X in (X0, X1, X2)]
    # q_k = y' M_k y; E[q_k] = tr(M_k Zm Zm') tm + tr(M_k Zd Zd') td + tr(M_k) ti + tr(M_k diag(s2))
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for k, M in enumerate(Ms):
        A[k] = [np.trace(M @ Zm @ Zm.T), np.trace(M @ Zd @ Zd.T), np.trace(M)]
        b[k] = float(y @ M @ y) - np.trace(M @ np.diag(s2))
    # Differences of the nested forms isolate the components.
    Ad = np.array([A[0] - A[1], A[1] - A[2], A[2]])
    bd = np.array([b[0] - b[1], b[1] - b[2], b[2]])
    try:
        theta = np.linalg.lstsq(Ad, bd, rcond=None)[0]
    except np.linalg.LinAlgError:
        theta = np.full(3, np.nan)
    return np.clip(theta, 0, None)


def blups(theta, y, s2, Zm, Zd):
    """GLS mean and SE, BLUPs of the model, domain and interaction effects,
    shrunken cell values, and each cell's own-weight factor."""
    V =build_V(theta, s2, Zm, Zd)
    mu, XtViX, r, Vi_r, _ = gls(V, y)
    tm, td, ti = theta
    u = tm * Zm.T @ Vi_r
    w = td * Zd.T @ Vi_r
    v = ti * Vi_r
    cell = mu + Zm @ u + Zd @ w + v
    # Own weight: the shrinkage factor tau_int^2 / (tau_int^2 + s^2) at the
    # interaction level. It ignores the model and domain levels, so it
    # approximates the weight of the cell's own estimate in its BLUP.
    weight = ti / (ti + s2) if ti > 0 else np.zeros_like(s2)
    return mu, 1 / np.sqrt(XtViX), u, w, v, cell, weight


def fit_term(rows):
    """Fit one term: a summary dict and one dict per cell."""
    y, s2, Zm, Zd, models, doms = design(rows)
    theta, nll = fit_reml(y, s2, Zm, Zd)
    mom = fit_mom(y, s2, Zm, Zd)
    mu, se_mu, u, w, v, cell, weight = blups(theta, y, s2, Zm, Zd)
    tot = float(theta.sum())
    out = {
        "n_cells": len(rows), "n_models": len(models), "n_domains": len(doms),
        "theta_bar": mu, "se_theta_bar": se_mu,
        "var_mod": theta[0], "var_dom": theta[1], "var_int": theta[2],
        "sd_mod": np.sqrt(theta[0]), "sd_dom": np.sqrt(theta[1]), "sd_int": np.sqrt(theta[2]),
        "share_mod": theta[0] / tot if tot > 0 else np.nan,
        "share_dom": theta[1] / tot if tot > 0 else np.nan,
        "share_int": theta[2] / tot if tot > 0 else np.nan,
        "median_sampling_var": float(np.median(s2)),
        "mom_var_mod": mom[0], "mom_var_dom": mom[1], "mom_var_int": mom[2],
        "reml_nll": nll,
        "unweighted_mean": float(np.mean(y)),
        "inverse_variance_mean": float(np.sum(y / s2) / np.sum(1 / s2)),
    }
    cells = []
    for i, r in enumerate(rows):
        cells.append({"model": r[0], "domain": r[1], "est": r[2], "se": r[3], "n": r[4],
                      "clusters": r[5], "blup": float(cell[i]), "own_weight": float(weight[i]),
                      "u_model": float(u[models.index(r[0])]), "w_domain": float(w[doms.index(r[1])]),
                      "v_int": float(v[i])})
    return out, cells


def f2(x):
    """Signed, two decimals; {n/a} when missing or not finite."""
    return "{n/a}" if x is None or not np.isfinite(x) else f"{x:+.2f}"


def f3(x):
    """Three decimals; {n/a} when missing or not finite."""
    return "{n/a}" if x is None or not np.isfinite(x) else f"{x:.3f}"


def f2u(x):
    """Unsigned, two decimals; {n/a} when missing or not finite."""
    return "{n/a}" if x is None or not np.isfinite(x) else f"{x:.2f}"


def make_tex(summary, cells, src):
    """The table: per-term components, and the three cells with the largest
    SE per term with their shrunken values and own weights."""
    rows = []
    for term, label in TERMS:
        s = summary.get(("fit_frontier", term))
        if not s:
            continue
        rows.append(f"{label} & {s['n_cells']} & {s['n_cells_dropped_wide']} & {s['n_domains']} & {f2(s['theta_bar'])} & "
                    f"{f3(s['se_theta_bar'])} & {f2u(s['sd_mod'])} & {f2u(s['sd_dom'])} & "
                    f"{f2u(s['sd_int'])} & {f2u(s['share_mod'])} & {f2u(s['share_dom'])} & "
                    f"{f2u(s['share_int'])} \\\\")
    thin = []
    for term, label in TERMS[:4]:
        cs = [c for c in cells if c["variant"] == "fit_frontier" and c["term"] == term]
        cs.sort(key=lambda c: -c["se"])
        for c in cs[:3]:
            wide = c["se"] * 2 * Z975 > 10
            sestr = "\\ciw" if wide else f"{c['se']:.2f}"
            thin.append(f"{label} & {NAMES[c['model']]} & {DOMAIN_NAME[c['domain']]} & {c['n']} & "
                        f"{f2(c['est'])} & {sestr} & {f2(c['blup'])} & {c['own_weight']:.2f} \\\\")
    tex = (r"""% Machine-emitted by scripts/law/hierarchy_fit.py from """ + src + r"""; do not edit by hand.
\begin{table}[!hb]
\caption{Hierarchical decomposition of the arbitration policy, Eq.~\eqref{eq:hier},
fitted term by term over the model--domain frontier-window cells. The upper panel gives the shared coefficient $\bar\theta$, the standard deviation at the model, domain, and interaction levels in logits, and each level's share of the between-cell variance. Cells wider than ten logits are left out and counted under \emph{wide}, and \emph{dom.} counts domains. The lower panel lists the three widest identified cells per
term with their shrunken values and shrinkage weights.}
\label{tab:hier}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l Y{2.0} Y{2.0} Y{1.0} P{+1.2} Y{1.3} Y{1.2} Y{1.2} Y{1.2} Y{1.2} Y{1.2} Y{1.2}}
\toprule
& & & & \multicolumn{2}{c}{shared $\bar\theta$} & \multicolumn{3}{c}{SD by level} & \multicolumn{3}{c}{share of variance} \\
\cmidrule(lr){5-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}
Term & {cells} & {wide} & {dom.} & {est.} & {SE} & {model} & {domain} & {inter.} & {model} & {domain} & {inter.} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}

\medskip
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l l l Y{5.0} P{+2.2} c P{+2.2} Y{1.2}}
\toprule
Term & Model & Domain & {$n$} & {cell est.} & SE & {shrunk} & {own weight} \\
\midrule
""" + "\n".join(thin) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")
    return tex


def main():
    """Fit every term and variant and write the CSVs and the table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="tables/cross_domain/cross-domain-fit.json")
    ap.add_argument("--outdir", default="figures/data/law/hierarchy")
    ap.add_argument("--tex", default="tables/hierarchy/tab-hierarchy.tex")
    a = ap.parse_args()
    rec = json.load(open(a.src))
    summary, cells = {}, []
    for base in ("fit_frontier", "fit_all_items"):
        for ident in (True, False):
            variant = base + ("" if ident else "+wide")
            for term, _ in TERMS:
                rows = collect(rec, term, base, ident)
                n_all = len(collect(rec, term, base, False))
                if len(rows) < 4:
                    print(f"{variant} {term}: only {len(rows)} cells, skipped")
                    continue
                out, cs = fit_term(rows)
                out.update({"variant": variant, "term": term, "n_cells_dropped_wide": n_all - len(rows)})
                summary[(variant, term)] = out
                for c in cs:
                    c.update({"variant": variant, "term": term})
                cells += cs
                print(f"{variant:19s} {term:5s} cells={out['n_cells']:2d} theta_bar={out['theta_bar']:+.3f}"
                      f" (SE {out['se_theta_bar']:.3f}) sd mod/dom/int = {out['sd_mod']:.3f}/{out['sd_dom']:.3f}/"
                      f"{out['sd_int']:.3f} shares {out['share_mod']:.2f}/{out['share_dom']:.2f}/{out['share_int']:.2f}"
                      f" | MoM var {out['mom_var_mod']:.3f}/{out['mom_var_dom']:.3f}/{out['mom_var_int']:.3f}")
    os.makedirs(a.outdir, exist_ok=True)
    keys = ["variant", "term", "n_cells", "n_cells_dropped_wide", "n_models", "n_domains", "theta_bar", "se_theta_bar",
            "var_mod", "var_dom", "var_int", "sd_mod", "sd_dom", "sd_int", "share_mod", "share_dom",
            "share_int", "median_sampling_var", "mom_var_mod", "mom_var_dom", "mom_var_int",
            "reml_nll", "unweighted_mean", "inverse_variance_mean"]
    with open(os.path.join(a.outdir, "hierarchy_fit.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for k in summary:
            w.writerow({kk: summary[k].get(kk) for kk in keys})
    ckeys = ["variant", "term", "model", "domain", "n", "clusters", "est", "se", "blup", "own_weight",
             "u_model", "w_domain", "v_int"]
    with open(os.path.join(a.outdir, "hierarchy_cells.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ckeys)
        w.writeheader()
        for c in cells:
            w.writerow({kk: c.get(kk) for kk in ckeys})
    print(f"wrote {a.outdir}/hierarchy_fit.csv and hierarchy_cells.csv")
    write(a.tex, make_tex(summary, cells, os.path.basename(a.src)))


if __name__ == "__main__":
    main()
