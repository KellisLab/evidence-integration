#!/usr/bin/env python3
"""Regress the per-item intercept of the adoption logit on the Renyi entropy
of the model's own answer landscape, for the nine arithmetic models.

  python scripts/law/renyi_baseline.py [--models tag ...] [--workers 9]
      [--prior-weight-fit figures/data/law_fit_arithmetic_extended.csv] [--outdir figures/data/law/renyi]
      [--tex tables/renyi/tab-renyi.tex]

Inputs, per model <m> under $EI_RUNS (default ~/evidence-integration-runs).
ac2h-campaign/<m>/calib-*.parquet: 48 samples per item at T = 0.7 with no
candidate shown (raw "Answer: <v>" strings, parsed with
evidence_integration.arithmetic_parser.parse_answer, and the outcome flag);
sweep-*.parquet: the use trials (item, channel, condition, shown, status,
label); support-score-campaign/<m>/support_score.parquet (or
support-score/<m>/support_score.parquet, the layout of the repository's data/): the support score A(value), the
teacher-forced log-probability of "Answer: <value>" with no candidate shown,
for every shown value and the truth. --prior-weight-fit gives the within-item slope
of the margin regression (column within_slope, written by
prior_weight_margins.py), which estimates 1 + a per model. If that file is
absent, 1 + a = 0.35 is used for every model and the beta_source column
says so.

Estimator.
1. Landscape. The plug-in distribution q_hat over the parsed sampled answers
   of an item gives the Renyi entropy H_beta(q_hat) = log(sum_z q_hat(z)^beta)
   / (1 - beta) at beta = 1 + a_hat, the Shannon entropy, the number of
   distinct answers, and q_truth, the fraction of all samples (parsed or
   not) whose outcome flag is set.
2. Within-item adoption logit, the simplest form of the law: on
   wrong-candidate use trials (conditions near_miss and the six ld_ rungs,
   parsed replies only; adoption = label == 'accept'),
   logit P(adopt) = b_i + alpha A(shown) + gamma 1[channel = TOOL],
   fitted by exact Newton-Raphson with one fixed effect per item (the item
   block of the Hessian is diagonal, so the slope update is a 2 x 2 Schur
   complement), item-clustered sandwich standard errors for the slopes from
   the profiled score, and items whose adoption is constant dropped (their
   intercept is not finite).
3. Intercept regressions. Weighted least squares of b_i on H_{1+a}(q_hat_i)
   and, separately and jointly, on A_i(truth), with the item's trial count as
   weight and HC1 standard errors; the weighted R^2 is reported. Under the law
   b_i = phi - log Z_a - log(1 - pi_a(v)) with log Z_a = -a H_{1+a}(q), so the
   coefficient on H_{1+a} should be a = beta - 1 (negative for beta < 1: a
   flatter landscape leaves more mass to the alternatives and lowers the
   adoption logit), and when the truth carries most of the mass
   -log Z_a ~ -(1 + a) A(truth), so the coefficient on A(truth) should be
   about -(1 + a). The table prints each fitted slope beside its predicted
   value (a and -(1 + a)).

Outputs. renyi_baseline.csv (one row per model) and renyi_items.csv (one
row per model and item) under --outdir, and the table at --tex (label
tab:renyi).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import ARITH9, NAMES, SCRATCH, read_all, write  # noqa: E402

WRONG = ["near_miss", "ld_keep_10", "ld_break_11", "ld_keep_30", "ld_break_29",
         "ld_keep_90", "ld_break_89"]
DEFAULT_BETA = 0.35


# A sampled answer longer than this many digits is a degenerate emission
# (values such as 899999999999999999999 occur and overflow Int64). It is
# treated as unparsed and left out of the landscape.
MAX_DIGITS = 15


def parse_calib(raws):
    """Parsed integer per raw string, None when unparsed or over MAX_DIGITS."""
    from evidence_integration.arithmetic_parser import parse_answer
    out = []
    for r in raws:
        p = parse_answer(r)
        v = p.value if p.status == "parsed" else None
        if v is not None and len(str(abs(int(v)))) > MAX_DIGITS:
            v = None
        out.append(None if v is None else int(v))
    return out


def landscape(calib: pl.DataFrame, beta: float) -> pl.DataFrame:
    """Per-item landscape statistics of the calibration samples: Shannon and
    order-beta Renyi entropy, distinct and parsed counts, q_truth, top share."""
    vals = parse_calib(calib["raw"].to_list())
    df = calib.with_columns(pl.Series("value", vals, dtype=pl.Int64, strict=False))
    rows = []
    for (item,), g in df.group_by(["item"], maintain_order=True):
        v = g["value"].drop_nulls().to_numpy()
        n_total = g.height
        q_truth = float(g["outcome"].mean())
        if len(v) == 0:
            rows.append({"item": item, "n_parsed": 0, "n_distinct": 0, "H1": np.nan, "Hbeta": np.nan,
                         "q_truth": q_truth, "q_top": np.nan})
            continue
        _, counts = np.unique(v, return_counts=True)
        p = counts / counts.sum()
        H1 = float(-(p * np.log(p)).sum())
        if abs(beta - 1) < 1e-9:
            Hb = H1
        else:
            Hb = float(np.log((p ** beta).sum()) / (1 - beta))
        rows.append({"item": item, "n_parsed": int(len(v)), "n_distinct": int(len(p)), "H1": H1,
                     "Hbeta": Hb, "q_truth": q_truth, "q_top": float(p.max())})
    return pl.DataFrame(rows)


def fe_logit(y, X, item_idx, n_items, max_iter=100):
    """Logit with one intercept per item, exact Newton via the Schur
    complement of the diagonal item block, with step halving. Returns
    slopes, cluster-robust covariance (clusters = items), intercepts, the
    log-likelihood, and the number of Newton iterations."""
    n, p = X.shape
    beta = np.zeros(p)
    # start intercepts at the item's own logit (clipped)
    ybar = np.bincount(item_idx, weights=y, minlength=n_items) / np.bincount(item_idx, minlength=n_items)
    b = np.log(np.clip(ybar, 0.02, 0.98) / (1 - np.clip(ybar, 0.02, 0.98)))

    def loglik(b, beta):
        eta = b[item_idx] + X @ beta
        return float((y * eta - np.logaddexp(0, eta)).sum())

    ll = loglik(b, beta)
    for it in range(max_iter):
        eta = b[item_idx] + X @ beta
        pr = 1 / (1 + np.exp(-eta))
        w = pr * (1 - pr)
        r = y - pr
        g_b = np.bincount(item_idx, weights=r, minlength=n_items)
        g_beta = X.T @ r
        D = np.bincount(item_idx, weights=w, minlength=n_items)
        B = np.stack([np.bincount(item_idx, weights=w * X[:, k], minlength=n_items) for k in range(p)], 1)
        S = X.T @ (w[:, None] * X)
        Dinv = 1 / np.maximum(D, 1e-12)
        schur = S - B.T @ (Dinv[:, None] * B)
        d_beta = np.linalg.solve(schur, g_beta - B.T @ (Dinv * g_b))
        d_b = Dinv * (g_b - B @ d_beta)
        step = 1.0
        while step > 1e-4:
            nb, nbeta = b + step * d_b, beta + step * d_beta
            nll = loglik(nb, nbeta)
            if nll >= ll - 1e-10:
                break
            step /= 2
        b, beta, ll_old, ll = nb, nbeta, ll, nll
        if max(np.abs(step * d_beta).max(), np.abs(step * d_b).max()) < 1e-8:
            break
    # cluster-robust covariance for the slopes from the profiled score
    eta = b[item_idx] + X @ beta
    pr = 1 / (1 + np.exp(-eta))
    w = pr * (1 - pr)
    D = np.bincount(item_idx, weights=w, minlength=n_items)
    B = np.stack([np.bincount(item_idx, weights=w * X[:, k], minlength=n_items) for k in range(p)], 1)
    S = X.T @ (w[:, None] * X)
    Dinv = 1 / np.maximum(D, 1e-12)
    schur = S - B.T @ (Dinv[:, None] * B)
    xbar = (B * Dinv[:, None])[item_idx]           # weighted item mean of x
    sc = (X - xbar) * (y - pr)[:, None]
    meat = np.zeros((p, p))
    for k in range(p):
        for j in range(p):
            meat[k, j] = np.bincount(item_idx, weights=sc[:, k] * sc[:, j], minlength=n_items).sum()
    bread = np.linalg.inv(schur)
    V = bread @ meat @ bread
    return beta, V, b, ll, it + 1


def wls(y, X, w):
    """Weighted least squares with an intercept; HC1 robust SEs; weighted R^2."""
    Xd = np.column_stack([np.ones(len(y)), X])
    sw = np.sqrt(w)
    A = Xd * sw[:, None]
    yy = y * sw
    coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
    resid = yy - A @ coef
    n, k = A.shape
    XtX_inv = np.linalg.inv(A.T @ A)
    meat = (A * resid[:, None]).T @ (A * resid[:, None])
    V = XtX_inv @ meat @ XtX_inv * n / (n - k)
    ybar = np.sum(w * y) / np.sum(w)
    r2 = 1 - np.sum(w * (y - Xd @ coef) ** 2) / np.sum(w * (y - ybar) ** 2)
    return coef, np.sqrt(np.diag(V)), float(r2)


def run_model(args):
    """Fit one model; args is (tag, 1 + a, runs root). Returns the summary
    row and the per-item frame, or None when calibration or sweep is missing."""
    tag, beta_1pa, scratch = args
    scratch = str(scratch)
    d = f"{scratch}/ac2h-campaign/{tag}"
    calib = read_all(f"{d}/calib-*.parquet", ["item", "raw", "status", "outcome"])
    sweep = read_all(f"{d}/sweep-*.parquet", ["item", "channel", "condition", "shown", "truth", "status", "label"])
    asc_f = next((f for f in (f"{scratch}/support-score-campaign/{tag}/support_score.parquet",
                              f"{scratch}/support-score/{tag}/support_score.parquet") if os.path.exists(f)), None)
    if calib is None or sweep is None or asc_f is None:
        return None
    asc = pl.read_parquet(asc_f, columns=["item", "value", "is_truth", "seq_logprob"])
    land = landscape(calib, beta_1pa)
    a_truth = asc.filter(pl.col("is_truth")).group_by("item").agg(pl.col("seq_logprob").mean().alias("A_truth"))
    asc_v = asc.with_columns(pl.col("value").cast(pl.Int64, strict=False).alias("shown")).drop_nulls("shown") \
        .group_by(["item", "shown"]).agg(pl.col("seq_logprob").mean().alias("A_shown"))
    u = sweep.filter(pl.col("condition").is_in(WRONG) & (pl.col("status") == "parsed") & pl.col("channel").is_not_null())
    n_use_all = u.height
    u = u.join(asc_v, on=["item", "shown"], how="left")
    n_missing_A = int(u["A_shown"].is_null().sum())
    u = u.drop_nulls("A_shown").with_columns(
        (pl.col("label") == "accept").cast(pl.Float64).alias("y"),
        (pl.col("channel") == "TOOL").cast(pl.Float64).alias("tool"))
    # drop items with constant adoption
    var = u.group_by("item").agg(pl.col("y").mean().alias("m"), pl.len().alias("n"))
    keep = var.filter((pl.col("m") > 0) & (pl.col("m") < 1))["item"].to_list()
    n_items_all = var.height
    u = u.filter(pl.col("item").is_in(keep))
    items = sorted(u["item"].unique().to_list())
    idx = {it: k for k, it in enumerate(items)}
    item_idx = np.array([idx[i] for i in u["item"].to_list()])
    y = u["y"].to_numpy()
    X = np.column_stack([u["A_shown"].to_numpy(), u["tool"].to_numpy()])
    slopes, V, b, ll, iters = fe_logit(y, X, item_idx, len(items))
    se = np.sqrt(np.diag(V))
    n_i = np.bincount(item_idx, minlength=len(items))
    per = pl.DataFrame({"item": items, "b_item": b, "n_trials": n_i}) \
        .join(land, on="item", how="left").join(a_truth, on="item", how="left")
    ok = per.filter(pl.col("Hbeta").is_not_null() & pl.col("A_truth").is_not_null())
    bi = ok["b_item"].to_numpy(); w = ok["n_trials"].to_numpy().astype(float)
    H = ok["Hbeta"].to_numpy(); H1 = ok["H1"].to_numpy(); At = ok["A_truth"].to_numpy()
    cH, sH, r2H = wls(bi, H[:, None], w)
    cH1, sH1, r2H1 = wls(bi, H1[:, None], w)
    cA, sA, r2A = wls(bi, At[:, None], w)
    cJ, sJ, r2J = wls(bi, np.column_stack([H, At]), w)
    out = {
        "model": tag, "display": NAMES[tag], "beta_1pa": beta_1pa, "a_hat": beta_1pa - 1,
        "n_use_trials": int(len(y)), "n_use_trials_all_parsed": n_use_all, "n_missing_A": n_missing_A,
        "n_items_all": n_items_all, "n_items_fe": len(items), "newton_iters": iters, "loglik": ll,
        "alpha_A_shown": float(slopes[0]), "se_alpha": float(se[0]),
        "gamma_tool": float(slopes[1]), "se_gamma": float(se[1]),
        "n_items_reg": int(ok.height),
        "slope_H": float(cH[1]), "se_H": float(sH[1]), "r2_H": r2H, "pred_H": beta_1pa - 1,
        "slope_H1": float(cH1[1]), "se_H1": float(sH1[1]), "r2_H1": r2H1,
        "slope_Atruth": float(cA[1]), "se_Atruth": float(sA[1]), "r2_Atruth": r2A, "pred_Atruth": -beta_1pa,
        "joint_slope_H": float(cJ[1]), "joint_se_H": float(sJ[1]),
        "joint_slope_Atruth": float(cJ[2]), "joint_se_Atruth": float(sJ[2]), "r2_joint": r2J,
        "mean_Hbeta": float(np.mean(H)), "sd_Hbeta": float(np.std(H)), "mean_n_distinct": float(ok["n_distinct"].mean()),
        "mean_q_truth": float(ok["q_truth"].mean()), "sd_b": float(np.std(bi)),
    }
    per = per.with_columns(pl.lit(tag).alias("model"))
    return out, per


def f2(x):
    """Signed number with two decimals."""
    return f"{x:+.2f}"


def main():
    """Fit every model with a campaign directory, write the CSVs and the table."""
    ap =argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=ARITH9)
    ap.add_argument("--prior-weight-fit", default="figures/data/law_fit_arithmetic_extended.csv")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--outdir", default="figures/data/law/renyi")
    ap.add_argument("--tex", default="tables/renyi/tab-renyi.tex")
    a = ap.parse_args()
    betas = {}
    beta_source = "law_fit_arithmetic_extended.csv within_slope"
    if os.path.exists(a.prior_weight_fit):
        for r in csv.DictReader(open(a.prior_weight_fit)):
            betas[r["model"]] = float(r["within_slope"])
    else:
        beta_source = f"default {DEFAULT_BETA} (law_fit_arithmetic_extended.csv absent)"
    jobs = [(t, betas.get(t, DEFAULT_BETA), SCRATCH) for t in a.models
            if (SCRATCH / "ac2h-campaign" / t).is_dir()]
    res = []
    if jobs:
        with Pool(min(a.workers, len(jobs))) as pool:
            res = [r for r in pool.map(run_model, jobs) if r]
    if not res:
        raise SystemExit(f"renyi_baseline: no model under {SCRATCH} has ac2h-campaign/<m>/calib-*.parquet, "
                         "sweep-*.parquet and a support-score file; set EI_RUNS to the full runs directory")
    os.makedirs(a.outdir, exist_ok=True)
    rows = [r[0] for r in res]
    for r in rows:
        r["beta_source"] = beta_source if r["model"] in betas else f"default {DEFAULT_BETA}"
    keys = list(rows[0].keys())
    with open(os.path.join(a.outdir, "renyi_baseline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    pl.concat([r[1] for r in res], how="diagonal_relaxed").write_csv(os.path.join(a.outdir, "renyi_items.csv"))
    print(f"wrote {a.outdir}/renyi_baseline.csv and renyi_items.csv")
    for r in rows:
        print(f"{r['display']:14s} beta={r['beta_1pa']:.2f} items={r['n_items_fe']:4d}/{r['n_items_all']} trials={r['n_use_trials']:6d} "
              f"alpha={r['alpha_A_shown']:+.3f}({r['se_alpha']:.3f}) gamma={r['gamma_tool']:+.2f}({r['se_gamma']:.2f}) | "
              f"H: {r['slope_H']:+.3f}({r['se_H']:.3f}) R2={r['r2_H']:.3f} pred a={r['a_hat']:+.2f} | "
              f"A(truth): {r['slope_Atruth']:+.3f}({r['se_Atruth']:.3f}) R2={r['r2_Atruth']:.3f} pred={-r['beta_1pa']:+.2f} | "
              f"joint H {r['joint_slope_H']:+.3f} At {r['joint_slope_Atruth']:+.3f} R2={r['r2_joint']:.3f}")
    body = []
    for r in rows:
        body.append(f"{r['display']} & {r['beta_1pa']:.2f} & {r['n_items_fe']} & {r['n_use_trials']} & "
                    f"{f2(r['alpha_A_shown'])} & {r['se_alpha']:.3f} & {f2(r['gamma_tool'])} & {r['se_gamma']:.2f} & "
                    f"{f2(r['slope_H'])} & {r['se_H']:.3f} & {r['r2_H']:.2f} & {f2(r['a_hat'])} & "
                    f"{f2(r['slope_Atruth'])} & {r['se_Atruth']:.3f} & {r['r2_Atruth']:.2f} & {f2(-r['beta_1pa'])} \\\\")
    tex = (r"""% Machine-emitted by scripts/law/renyi_baseline.py from the extended arithmetic calibration samples, use sweeps and support scores; do not edit by hand.
\begin{table}[!hb]
\caption{Item intercept $b_i$ of the adoption logit against the R\'enyi entropy
of the model's landscape, per arithmetic model. The within-item logit of
Eq.~\eqref{eq:law} has one intercept per item, the support $A(v)$, and a
tool-channel indicator, fitted on wrong-candidate trials. The intercepts are
regressed, weighted by item trial counts, on $H_{1+a}(\hat q_i)$, the
order-$(1+a)$ R\'enyi entropy of the plug-in landscape over the item's 48
no-reference samples, and separately on $A_i(\mathrm{truth})$. \emph{pred.}
is the slope the law predicts, $a$ on $H_{1+a}$ and $-(1+a)$ on
$A_i(\mathrm{truth})$. Standard errors are item-clustered for the logit and
robust for the intercept regressions, and $R^2$ is weighted.}
\label{tab:renyi}
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l Y{1.2} Y{4.0} Y{5.0} P{+1.2} Y{1.3} P{+2.2} Y{1.2} P{+1.2} Y{1.3} Y{1.2} P{+1.2} P{+1.2} Y{1.3} Y{1.2} P{+1.2}}
\toprule
& & & & \multicolumn{4}{c}{within-item logit} & \multicolumn{4}{c}{$b_i$ on $H_{1+a}(\hat q_i)$} & \multicolumn{4}{c}{$b_i$ on $A_i(\mathrm{truth})$} \\
\cmidrule(lr){5-8}\cmidrule(lr){9-12}\cmidrule(lr){13-16}
Model & {$1+a$} & {items} & {trials} & {$\alpha$} & {SE} & {$\gamma_{\mathrm{tool}}$} & {SE} & {slope} & {SE} & {$R^2$} & {pred.} & {slope} & {SE} & {$R^2$} & {pred.} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")
    write(a.tex, tex)


if __name__ == "__main__":
    main()
