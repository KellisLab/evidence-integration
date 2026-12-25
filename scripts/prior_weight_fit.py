#!/usr/bin/env python3
"""Fit the prior weight of the evidence-integration law on the extended arithmetic margins.

  uv run --quiet python scripts/prior_weight_fit.py [--out-dir figures/data]
      [--tex tables/prior_weight/tab-prior-weight.tex]

The law says the answer-slot log-probability margin of a wrong candidate v
over the truth under the evidence prompt, M(v) = log p(v|e) - log p(t|e),
moves with the support margin Delta A(v) = A(v) - A(t) at a slope of 1+a,
the prior weight the model gives its own support once the candidate is on
the page. This script estimates that slope per model on the extended
arithmetic set: sweep records and score files (written by score() in
scripts/arithmetic_extended_run.py) under data/ac2h-campaign, and support
scores under data/support-score. The sample is every wrong-candidate trial of the
ld_keep_*, ld_break_* and near_miss conditions.

Estimators, all ordinary least squares in numpy with item-clustered sandwich
standard errors (small-sample factor G/(G-1)):

  within      M on Delta A with item-by-format and condition-by-format fixed
              effects, removed by alternating demeaning (Frisch-Waugh-Lovell).
  keep/break  the same with Delta A and Delta A * Z, Z = 1 on certificate-
              keeping candidates (ld_keep_*; ld_break_* and near_miss are
              Z = 0). keep = break + gap, with the delta method for its SE.
              The *_sep_* columns refit each subsample on its own, so the
              item effects can differ between keeping and breaking
              candidates. The sign of the gap can depend on this choice.
  between     condition-by-format effects only, so item differences count.
  curvature   the within fit with the square of residualized Delta A added,
              and eight equal-count bins of residualized Delta A for a plot.
  locality    within item-by-format cells, truth log-probability on
              log(1 - p(v|e)), its within R^2, and the pooled within-cell
              standard deviation of the log-share L = log p(t|e) - log(1-p).
  threshold   on parsed trials, Pr(accept | p(v|e) > 1/2) and (| p < 1/2).

Margins are teacher-forced, so every scored trial enters the regressions
whatever its parse status. Only the threshold estimate is restricted to parsed
trials. The pooled adoption-logit coefficient on A from
figures/adoption_law/data/coef.csv joins the output as alpha_logit.

Outputs: figures/data/law_fit_arithmetic_extended.csv (one row per model),
figures/data/law_fit_arithmetic_extended_bins.csv (model, bin, x_mean, y_mean, n), and the
LaTeX table fragment, formatted from the same rows as the CSV. The table
uses siunitx numeric columns, signs every effect, and writes intervals
with the \\ci macro.
"""
import argparse, glob, os
import numpy as np
import pandas as pd

NAMES = {
    "llama-31-8b-instruct": "Llama-3.1-8B", "llama-31-70b-instruct": "Llama-3.1-70B",
    "llama-33-70b-instruct": "Llama-3.3-70B", "gemma-4-e4b-it": "Gemma-4-E4B",
    "gemma-4-31b-it": "Gemma-4-31B", "qwen3-4b": "Qwen3-4B", "qwen3-8b": "Qwen3-8B",
    "qwen3-14b": "Qwen3-14B", "qwen3-32b": "Qwen3-32B",
    "ministral-3-3b-instruct-2512-bf16": "Ministral-3B",
    "ministral-3-8b-instruct-2512-bf16": "Ministral-8B",
    "ministral-3-14b-instruct-2512-bf16": "Ministral-14B",
}
# One model order for every table in the paper: family by family, small to
# large within a family. The nine arithmetic models are the first nine.
ORDER = ["llama-31-8b-instruct", "llama-31-70b-instruct", "llama-33-70b-instruct",
         "gemma-4-e4b-it", "gemma-4-31b-it", "qwen3-4b", "qwen3-8b", "qwen3-14b",
         "qwen3-32b", "ministral-3-3b-instruct-2512-bf16",
         "ministral-3-8b-instruct-2512-bf16", "ministral-3-14b-instruct-2512-bf16"]
ARITH = ORDER[:9]

KEEP = ("ld_keep_10", "ld_keep_30", "ld_keep_90")
BREAK = ("ld_break_11", "ld_break_29", "ld_break_89", "near_miss")
SAMPLE = KEEP + BREAK
Z95 = 1.959963984540054


# ------------------------------------------------------------------ data
def _codes(*cols):
    """Integer group codes for the interaction of the given columns."""
    key = cols[0].astype(str)
    for c in cols[1:]:
        key = key + "|" + c.astype(str)
    return pd.factorize(key)[0]


def load_model(root, support_score_root, tag):
    """One row per scored wrong-candidate trial with M, Delta A, Z."""
    d = os.path.join(root, tag)
    sw = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(d, "sweep-*.parquet")))],
                   ignore_index=True)
    sc = pd.concat([pd.read_parquet(f, columns=["trial_id", "cand_seq_logprob", "truth_seq_logprob"])
                    for f in sorted(glob.glob(os.path.join(d, "scores-*.parquet")))],
                   ignore_index=True)
    sw = sw[sw.condition.isin(SAMPLE)].copy()
    n_sample = len(sw)
    df = sw.merge(sc, on="trial_id", how="inner")
    df = df[np.isfinite(df.cand_seq_logprob) & np.isfinite(df.truth_seq_logprob)]
    n_no_score = n_sample - len(df)
    a = pd.read_parquet(os.path.join(support_score_root, tag, "support_score.parquet"),
                        columns=["item", "value", "seq_logprob"])
    a = a.drop_duplicates(["item", "value"])
    amap = dict(zip(zip(a.item.astype(int), a.value.astype(str)), a.seq_logprob.astype(float)))
    shown_key = df.shown.map(lambda v: str(int(round(v))) if np.isfinite(v) else "")
    truth_key = df.truth.astype(int).astype(str)
    df["A_shown"] = [amap.get(k, np.nan) for k in zip(df.item.astype(int), shown_key)]
    df["A_truth"] = [amap.get(k, np.nan) for k in zip(df.item.astype(int), truth_key)]
    ok = np.isfinite(df.A_shown) & np.isfinite(df.A_truth)
    n_dropped_join = int((~ok).sum())
    df = df[ok].copy()
    df["M"] = df.cand_seq_logprob - df.truth_seq_logprob
    df["dA"] = df.A_shown - df.A_truth
    df["Z"] = df.condition.isin(KEEP).astype(float)
    df["g_if"] = _codes(df.item, df.format)
    df["g_cf"] = _codes(df.condition, df.format)
    df["cl"] = pd.factorize(df.item)[0]
    return df.reset_index(drop=True), n_no_score, n_dropped_join


# ------------------------------------------------------------- algebra
def _gmean(x, g, ng):
    """Group means of the columns of x, broadcast back to the rows."""
    cnt = np.bincount(g, minlength=ng).astype(float)
    out = np.empty_like(x)
    for j in range(x.shape[1]):
        out[:, j] = (np.bincount(g, weights=x[:, j], minlength=ng) / cnt)[g]
    return out


def demean(x, *groups, tol=1e-10, maxit=2000):
    """Residualize the columns of x on the fixed effects of every grouping.

    One grouping is a single pass; two or more use alternating projections
    until the first grouping's means vanish to tol."""
    x = np.ascontiguousarray(np.atleast_2d(x.T).T, dtype=float).copy()
    ngs = [int(g.max()) + 1 for g in groups]
    if len(groups) == 1:
        return x - _gmean(x, groups[0], ngs[0])
    for _ in range(maxit):
        for g, ng in zip(groups, ngs):
            x -= _gmean(x, g, ng)
        if np.abs(_gmean(x, groups[0], ngs[0])).max() < tol:
            return x
    raise RuntimeError("alternating demeaning did not converge")


def ols_cluster(X, y, cl):
    """OLS without intercept on residualized data; item-clustered covariance."""
    X = np.atleast_2d(X.T).T
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    G = int(cl.max()) + 1
    k = X.shape[1]
    S = np.zeros((k, k))
    for j in range(k):
        for l in range(k):
            sj = np.bincount(cl, weights=X[:, j] * e, minlength=G)
            sl = np.bincount(cl, weights=X[:, l] * e, minlength=G) if l != j else sj
            S[j, l] = (sj * sl).sum()
    V = XtX_inv @ S @ XtX_inv * G / (G - 1)
    return b, V, e


# ------------------------------------------------------------- per model
def fit_model(df):
    """All estimates for one model as a flat dict, and the eight curvature bins."""
    r = {}
    cl = df.cl.to_numpy()
    r["n_trials"] = len(df)
    r["n_items"] = int(df.item.nunique())
    r["n_keep"] = int(df.Z.sum())
    r["n_break"] = int(len(df) - df.Z.sum())

    # 1. within slope, two-way fixed effects
    W = demean(df[["M", "dA"]].to_numpy(), df.g_if.to_numpy(), df.g_cf.to_numpy())
    Mt, dAt = W[:, 0], W[:, 1]
    b, V, e = ols_cluster(dAt, Mt, cl)
    r["within_slope"], r["within_se"] = float(b[0]), float(np.sqrt(V[0, 0]))
    r["within_r2"] = float(1 - (e ** 2).sum() / (Mt ** 2).sum())

    # 2. keep / break split
    XZ = (df.dA * df.Z).to_numpy()
    W2 = demean(np.column_stack([df.M, df.dA, XZ]), df.g_if.to_numpy(), df.g_cf.to_numpy())
    b2, V2, _ = ols_cluster(W2[:, 1:], W2[:, 0], cl)
    r["break_slope"], r["break_se"] = float(b2[0]), float(np.sqrt(V2[0, 0]))
    r["keep_slope"] = float(b2[0] + b2[1])
    r["keep_se"] = float(np.sqrt(V2[0, 0] + V2[1, 1] + 2 * V2[0, 1]))
    r["gap"], r["gap_se"] = float(b2[1]), float(np.sqrt(V2[1, 1]))
    r["gap_z"] = r["gap"] / r["gap_se"]
    r["gap_lo"], r["gap_hi"] = r["gap"] - Z95 * r["gap_se"], r["gap"] + Z95 * r["gap_se"]
    #    the same split as two separate fits, each with its own effects
    for z, nm in ((1, "keep"), (0, "break")):
        s = df[df.Z == z]
        Ws = demean(s[["M", "dA"]].to_numpy(), _codes(s.item, s.format), _codes(s.condition, s.format))
        bs, Vs, _ = ols_cluster(Ws[:, 1], Ws[:, 0], pd.factorize(s.item)[0])
        r[f"{nm}_sep_slope"], r[f"{nm}_sep_se"] = float(bs[0]), float(np.sqrt(Vs[0, 0]))

    # 3. between-item slope (condition x format effects only)
    B = demean(df[["M", "dA"]].to_numpy(), df.g_cf.to_numpy())
    b3, V3, _ = ols_cluster(B[:, 1], B[:, 0], cl)
    r["between_slope"], r["between_se"] = float(b3[0]), float(np.sqrt(V3[0, 0]))

    # 4. curvature: add the square of residualized Delta A, itself residualized
    sq = demean(dAt ** 2, df.g_if.to_numpy(), df.g_cf.to_numpy())[:, 0]
    b4, V4, _ = ols_cluster(np.column_stack([dAt, sq]), Mt, cl)
    r["curv_linear"], r["curv_linear_se"] = float(b4[0]), float(np.sqrt(V4[0, 0]))
    r["curv_quad"], r["curv_quad_se"] = float(b4[1]), float(np.sqrt(V4[1, 1]))
    r["dA_within_sd"] = float(dAt.std())
    nb = 8
    bins = pd.qcut(pd.Series(dAt).rank(method="first"), nb, labels=False).to_numpy()
    bin_rows = [{"bin": k, "x_mean": float(dAt[bins == k].mean()),
                 "y_mean": float(Mt[bins == k].mean()), "n": int((bins == k).sum())}
                for k in range(nb)]

    # 5. locality within item x format cells
    p = np.exp(df.cand_seq_logprob.to_numpy())
    l1p = np.log(np.clip(1 - p, 1e-12, None))
    tl = df.truth_seq_logprob.to_numpy()
    Lc = demean(np.column_stack([tl, l1p, tl - l1p]), df.g_if.to_numpy())
    b5, V5, e5 = ols_cluster(Lc[:, 1], Lc[:, 0], cl)
    r["loc_slope"], r["loc_se"] = float(b5[0]), float(np.sqrt(V5[0, 0]))
    r["loc_within_r2"] = float(1 - (e5 ** 2).sum() / (Lc[:, 0] ** 2).sum())
    n_cells = int(df.g_if.max()) + 1
    r["logshare_within_sd"] = float(np.sqrt((Lc[:, 2] ** 2).sum() / (len(df) - n_cells)))

    # 6. threshold estimate on parsed trials
    pr = df[df.status == "parsed"]
    pp = np.exp(pr.cand_seq_logprob.to_numpy())
    acc = (pr.label == "accept").to_numpy()
    hi, lo = pp > 0.5, pp < 0.5
    r["n_parsed"] = len(pr)
    r["n_p_above_half"], r["n_p_below_half"] = int(hi.sum()), int(lo.sum())
    r["pr_accept_p_above_half"] = float(acc[hi].mean()) if hi.any() else np.nan
    r["pr_accept_p_below_half"] = float(acc[lo].mean()) if lo.any() else np.nan
    return r, bin_rows


# ------------------------------------------------------------------ table
def sgn(x, d=2):
    """x with an explicit sign and d decimals."""
    return f"{x:+.{d}f}"


def emit_tex(res, path):
    """Write the table to path."""
    rows = []
    for r in res:
        rows.append(
            f"{r['display']} & {r['n_trials']} & {sgn(r['within_slope'])} & "
            f"{r['within_se']:.3f} & {sgn(r['keep_slope'])} & {sgn(r['break_slope'])} & "
            f"\\ci{{{sgn(r['gap_lo'])}}}{{{sgn(r['gap_hi'])}}} & "
            f"{sgn(r['between_slope'])} & {sgn(r['alpha_logit'])} \\\\")
    body = "\n".join(rows)
    tex = r"""% Machine-emitted by scripts/prior_weight_fit.py from figures/data/law_fit_arithmetic_extended.csv; do not edit by hand.
\begin{table}[!htbp]
\caption{Prior weight of the evidence-integration law per model, from the answer-slot
margins of the arithmetic instrument. \emph{Within} is the slope of the
candidate-over-truth margin $M(v)$ on the support margin $S(v)$ with
item-by-format and condition-by-format fixed effects, the estimate of
$1+a_{m,d}$, with item-clustered standard errors. \emph{keep} and
\emph{break} fit the slope on certificate-keeping and certificate-breaking
candidates separately, and \emph{between}
drops the item effects. The last column is the coefficient on $A(v)$ in the
pooled adoption logit of Eq.~\eqref{eq:law}.}
\label{tab:prior-weight}
\centering
\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{l Y{5.0} P{+1.2} Y{1.3} P{+1.2} P{+1.2} c P{+1.2} P{+1.2}}
\toprule
& & \multicolumn{2}{c}{within} & \multicolumn{3}{c}{keep / break split} & & \\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}
Model & {$n$} & {$1+a$} & {SE} & {keep} & {break} & gap 95\% CI & {between} & {logit $\alpha$} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(tex)


# ------------------------------------------------------------------- main
def main():
    """Fit every arithmetic model with data under --root and write the CSVs and the table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/ac2h-campaign")
    ap.add_argument("--support-score", default="data/support-score")
    ap.add_argument("--coef", default="figures/adoption_law/data/coef.csv")
    ap.add_argument("--out-dir", default="figures/data")
    ap.add_argument("--tex", default="tables/prior_weight/tab-prior-weight.tex")
    a = ap.parse_args()

    coef = pd.read_csv(a.coef)
    coef = coef[(coef.spec == "pooled") & (coef.term == "A")]
    alpha = dict(zip(coef.model, coef.value))

    res, bins = [], []
    for tag in ARITH:
        if not os.path.isdir(os.path.join(a.root, tag)):
            print(f"[skip] {tag}: no directory"); continue
        df, n_no_score, n_dropped_join = load_model(a.root, a.support_score, tag)
        r, br = fit_model(df)
        r = {"model": tag, "display": NAMES[tag], **r,
             "n_no_score": n_no_score, "n_dropped_join": n_dropped_join,
             "alpha_logit": float(alpha.get(tag, np.nan))}
        res.append(r)
        bins += [{"model": tag, **b} for b in br]
        print(f"[{NAMES[tag]}] n={r['n_trials']} items={r['n_items']} "
              f"within={r['within_slope']:.3f} ({r['within_se']:.3f}) "
              f"keep={r['keep_slope']:.3f} break={r['break_slope']:.3f} "
              f"between={r['between_slope']:.3f} dropped={n_dropped_join} noscore={n_no_score}",
              flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    main_csv = os.path.join(a.out_dir, "law_fit_arithmetic_extended.csv")
    bins_csv = os.path.join(a.out_dir, "law_fit_arithmetic_extended_bins.csv")
    pd.DataFrame(res).to_csv(main_csv, index=False, float_format="%.6g")
    pd.DataFrame(bins).to_csv(bins_csv, index=False, float_format="%.6g")
    emit_tex(res, a.tex)
    print(f"wrote {main_csv} ({len(res)} rows), {bins_csv} ({len(bins)} rows), {a.tex}")


if __name__ == "__main__":
    main()
