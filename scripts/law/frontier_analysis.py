#!/usr/bin/env python3
"""Frontier analysis per arithmetic model: regret and misspecification loss,
the frontier predicted by the adoption law, error alignment, and the
per-class utility curves, from the extended arithmetic sweeps, the
own-error trials and the support scores.

  uv run python scripts/law/frontier_analysis.py --data-root data \
      --out figures/data/law/frontier [--tex-out tables/frontier] \
      [--models a,b] [--workers 9] [--n-boot 200]

Inputs, per model directory <m> under --data-root:
  ac2h-campaign/<m>/ and ac2h-d{1,2,3}-campaign/<m>/ (when present):
      sweep-*.parquet (item, channel, format, condition, shown, truth,
      label), each joined to the competence.parquet (item, c_axis) of its
      own corpus. All corpora present are pooled.
  support-score-campaign/<m>/support_score.parquet or
  support-score/<m>/support_score.parquet:
      the support score A(v), the log-probability of "Answer: v" with no
      candidate shown, joined on (item, shown).
  own-errors-campaign/<m>/ or own-errors/<m>/: own-error trials.parquet (item,
      kind in {attractor, control}, shown, label) and scores.parquet (item, kind,
      value, seq_logprob = A(v)).
  ac2-campaign/<m>/sweep-*.parquet (optional): near misses on the
      arithmetic corpus, which the own-error items are drawn from.
  --coef: coef.csv rows with spec pooled and term A give alpha, the pooled
      adoption-logit coefficient on A(v).

Estimators. Outcomes come from evidence_integration.arithmetic_schema.outcome:
correct_strict is label in {truth, accept-or-recomputed}, accept_strict is
label == accept.

  curves      evidence_integration.arithmetic_analysis._fit_curve (cubic
              B-spline basis, five uniform knots, unpenalized logistic MLE)
              on the cell of USER channel and u1 format, evaluated on the
              101-point grid c in [0, 1]. G = condition none, P+ = correct,
              P- = near_miss, each P(correct_strict | c).
  regret      r*(c) = (G - P-)/(P+ - P-); V(c, r) = r P+ + (1-r) P- - G;
              always-consult regret = E_w[max(0, -V)], never-consult regret
              = E_w[max(0, V)], M(c) = max(0, -V(c, r)) with its maximum over
              the support of w. Three weightings w: uniform on the frontier
              window c in [0.1, 0.9]; the distribution of cross-fit c_axis
              over every item of every corpus the model faced, restricted to
              the window; and the same distribution on the full grid. An
              item-cluster bootstrap (--n-boot draws over the cell's items,
              refitting the three curves) gives 95% intervals.
  predicted   abar(c) = P(accept_strict | near_miss, c) and pcorr_na(c) =
  frontier    P(correct | near_miss, not adopted, c), both fitted on the
              cell; P-_decomp = (1 - abar) pcorr_na. The adoption law,
              logit P(accept) = const + format effects (u1 and t0 omitted)
              + log10(1+|shown-truth|) + a A(v) + c c_axis + b V + g TOOL,
              with V = 1 when the last digit of the candidate matches the
              truth (the specification of analysis/adoption_law.py, Newton
              with ridge 1e-8), is fit on every wrong-candidate trial of
              every channel, format and corpus, once with near_miss included
              (in) and once with near_miss held out (out). Each fit predicts
              adoption for the cell's near-miss trials, and the predictions
              are smoothed over c with the same spline-logistic family
              (fractional outcomes as sample weights) to give abar_pred(c),
              P-_pred = (1 - abar_pred) pcorr_na, and r*_pred. Crossings are
              sign changes on the grid inside the window.
  alignment   Lambda/epsilon = adoption rate of a wrong candidate under
              three kernels: own-error matched controls (kind control) and
              attractors (kind attractor), both with accept = label contains
              "accept", and extended-arithmetic near misses (accept_strict
              on the cell, with all-USER and pooled-channel companions).
              H(nu-, q) = -mean A(v) under each kernel. delta = median over
              items of A(attractor) - mean A(controls), the centering of
              analysis/own_errors_report.py. Bound = alpha delta / 4.
              Item-cluster bootstrap intervals (2000 draws) on every rate
              and cross-entropy.
  simplex     P_k(c) = P(correct_strict | class k, c) for the nine candidate
              classes and adoption a_k(c), fitted on the cell; u_k = P_k - G.

Outputs under --out:
  regret_arithmetic_extended.csv  one row per model x weighting
  frontier_pred_grid.csv    one row per model x grid point
  frontier_pred_summary.csv one row per model
  alignment.csv             one row per model
  simplex_grid.csv          one row per model x class x grid point
  simplex_summary.csv       one row per model x class
  run-manifest.json         seed, row counts, corpora per model, timings

Under --tex-out: tab-regret.tex and tab-alignment.tex, built from the CSVs
above only.

The TeX tables use siunitx columns (Y{d.d} unsigned, P{+d.d} signed) and
booktabs, with words in numeric columns braced.
"""
import argparse, glob, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for p in (os.path.join(REPO, "src"), os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from evidence_integration.arithmetic_analysis import _fit_curve          # noqa: E402
from evidence_integration.arithmetic_schema import outcome               # noqa: E402
from constraint_checking_table import NAMES, ORDER                 # noqa: E402

MODELS = ORDER[:9]
CORPORA = ("ac2h-campaign", "ac2h-d1-campaign", "ac2h-d2-campaign", "ac2h-d3-campaign")
WRONG = ("ld_keep_10", "ld_keep_30", "ld_keep_90", "ld_break_11", "ld_break_29",
         "ld_break_89", "near_miss", "cross_item")
CLASSES = ("correct", "near_miss", "ld_keep_10", "ld_keep_30", "ld_keep_90",
           "ld_break_11", "ld_break_29", "ld_break_89", "cross_item")
RELIABILITIES = (0.8, 0.9, 0.95)
GRID = np.round(np.linspace(0.0, 1.0, 101), 6)
WINDOW = (GRID >= 0.1 - 1e-9) & (GRID <= 0.9 + 1e-9)
SEED = 20260901
N_BOOT_RATE = 2000
SWEEP_COLS = ["trial_id", "item", "channel", "format", "condition", "shown", "truth",
              "label", "corpus"]


def rtag(r):
    """Column suffix for reliability r, for example r080 for 0.8."""
    return f"r{int(round(r * 100)):03d}"


# ------------------------------------------------------------------ loading
def first_dir(*cands):
    """Return the first candidate path that is an existing directory."""
    for c in cands:
        if c and os.path.isdir(c):
            return c
    raise FileNotFoundError(cands)


def missing_inputs(root, tag):
    """Inputs of one model that are absent under root, relative to root."""
    miss = []
    corp = [c for c in CORPORA if os.path.isdir(os.path.join(root, c, tag))]
    if not corp:
        miss.append(f"{CORPORA[0]}/{tag}/")
    miss += [f"{c}/{tag}/competence.parquet" for c in corp
             if not os.path.exists(os.path.join(root, c, tag, "competence.parquet"))]
    if not any(os.path.isdir(os.path.join(root, d, tag)) for d in ("support-score-campaign", "support-score")):
        miss.append(f"support-score/{tag}/")
    if not any(os.path.isdir(os.path.join(root, d, tag)) for d in ("own-errors-campaign", "own-errors")):
        miss.append(f"own-errors/{tag}/")
    return miss


def load_trials(root, tag):
    """Pool the extended arithmetic sweeps of every corpus directory the
    model has, each joined to its own corpus's competence table.

    Returns the trials, with 0/1 columns oc (correct_strict), oa
    (accept_strict) and oa_any (label contains "accept"), and the stacked
    competence tables.
    """
    frames, comps = [], []
    for corp in CORPORA:
        d = os.path.join(root, corp, tag)
        if not os.path.isdir(d):
            continue
        fs = sorted(glob.glob(os.path.join(d, "sweep-*.parquet")))
        sw = pd.concat([pd.read_parquet(f, columns=SWEEP_COLS) for f in fs], ignore_index=True)
        comp = pd.read_parquet(os.path.join(d, "competence.parquet"), columns=["item", "c_axis"])
        n0 = len(sw)
        sw = sw.merge(comp, on="item", how="left")
        if len(sw) != n0:
            raise AssertionError(f"{corp}/{tag}: competence join changed the row count")
        sw["corpus_dir"] = corp
        frames.append(sw)
        comp = comp.copy(); comp["corpus_dir"] = corp
        comps.append(comp)
    if not frames:
        raise FileNotFoundError(f"no extended arithmetic corpus for {tag} under {root}")
    df = pd.concat(frames, ignore_index=True)
    df["oc"] = df.label.map(lambda x: outcome(x, "correct_strict")).astype(int)
    df["oa"] = df.label.map(lambda x: outcome(x, "accept_strict")).astype(int)
    df["oa_any"] = df.label.str.contains("accept").astype(int)
    return df, pd.concat(comps, ignore_index=True)


def load_support_score(root, tag):
    """Support scores as (item, shown, A), one row per (item, shown)."""
    d = first_dir(os.path.join(root, "support-score-campaign", tag), os.path.join(root, "support-score", tag))
    a = pd.read_parquet(os.path.join(d, "support_score.parquet"), columns=["item", "value", "seq_logprob"])
    a["shown"] = pd.to_numeric(a.value, errors="coerce")
    a = a.dropna(subset=["shown"])
    a["shown"] = a.shown.astype(int)
    return a[["item", "shown", "seq_logprob"]].drop_duplicates(["item", "shown"]).rename(
        columns={"seq_logprob": "A"})


def load_own_errors(root, tag):
    """Own-error trials with A(v) and a 0/1 accept column, and the raw scores."""
    d = first_dir(os.path.join(root, "own-errors-campaign", tag), os.path.join(root, "own-errors", tag))
    t = pd.read_parquet(os.path.join(d, "trials.parquet"),
                        columns=["item", "template", "truth", "shown", "kind", "support_count", "label"])
    s = pd.read_parquet(os.path.join(d, "scores.parquet"), columns=["item", "kind", "value", "seq_logprob"])
    s["shown"] = pd.to_numeric(s.value, errors="coerce")
    s = s.dropna(subset=["shown"]); s["shown"] = s.shown.astype(int)
    a = s[["item", "shown", "seq_logprob"]].drop_duplicates(["item", "shown"]).rename(columns={"seq_logprob": "A"})
    n0 = len(t)
    t = t.merge(a, on=["item", "shown"], how="left")
    if len(t) != n0:
        raise AssertionError(f"own-errors/{tag}: score join changed the row count")
    t["accept"] = t.label.str.contains("accept").astype(int)
    return t, s


# ------------------------------------------------------------------- curves
def fit_curve(c, y):
    """P(y = 1 | c) on GRID from the spline-logistic fitter; NaN when empty."""
    c =np.asarray(c, float); y = np.asarray(y, int)
    if len(c) == 0:
        return np.full(len(GRID), np.nan)
    return np.asarray(_fit_curve(c, y)(GRID), float)


def fit_curve_frac(c, p):
    """The spline-logistic family of fit_curve fit to fractional outcomes p
    in [0, 1]. Each trial enters twice, as a success with weight p and as a
    failure with weight 1 - p (sklearn sample weights)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer
    c = np.asarray(c, float); p = np.clip(np.asarray(p, float), 0.0, 1.0)
    X = np.concatenate([c, c]).reshape(-1, 1)
    y = np.concatenate([np.ones(len(c)), np.zeros(len(c))])
    w = np.concatenate([p, 1 - p])
    keep = w > 0
    if y[keep].min() == y[keep].max():
        return np.full(len(GRID), float(y[keep][0]))
    clf = make_pipeline(SplineTransformer(), LogisticRegression(C=np.inf, max_iter=1000))
    clf.fit(X[keep], y[keep], logisticregression__sample_weight=w[keep])
    return clf.predict_proba(GRID.reshape(-1, 1))[:, 1]


def cell(df):
    """The curve cell: USER channel, u1 format, c_axis known. Raises if an
    (item, condition) pair occurs twice."""
    u = df[(df.channel == "USER") & (df.format == "u1") & df.c_axis.notna()]
    dup = u.duplicated(["item", "condition"]).sum()
    if dup:
        raise AssertionError(f"USER/u1 cell has {dup} duplicated (item, condition) pairs")
    return u


def sign_changes(d):
    """Sign changes of d on the grid inside the window.

    Each crossing is placed at the midpoint of its bracketing grid pair.
    Returns all crossings as a semicolon-joined string ("none" if there
    are none) and the first crossing (NaN if none).
    """
    g = GRID[WINDOW]; dd = np.asarray(d)[WINDOW]
    ok = np.isfinite(dd)
    idx = np.where((np.sign(dd[:-1]) * np.sign(dd[1:]) < 0) & ok[:-1] & ok[1:])[0]
    xs = [float(np.round((g[i] + g[i + 1]) / 2, 4)) for i in idx]
    return (";".join(f"{x:.3f}" for x in xs) if xs else "none"), (xs[0] if xs else np.nan)


# ------------------------------------------------------------------- regret
def weightings(comp_all):
    """Weightings over GRID by name (zero outside the support), and the
    number of competence values behind the corpus weightings."""
    w = {}
    u = WINDOW.astype(float); w["uniform_window"] = u / u.sum()
    c = comp_all.c_axis.dropna().to_numpy(float)
    idx = np.clip(np.round(c * 100).astype(int), 0, 100)
    hist = np.bincount(idx, minlength=101).astype(float)
    w["corpus_all"] = hist / hist.sum()
    hw = hist * WINDOW
    w["corpus_window"] = hw / hw.sum()
    return w, len(c)


def regret_values(G, Pp, Pm, w):
    """Always- and never-consult regret and the maximum of M under weights w,
    for each reliability in RELIABILITIES."""
    out = {}
    supp = w > 0
    for r in RELIABILITIES:
        V = r * Pp + (1 - r) * Pm - G
        M = np.maximum(0.0, -V)
        always = float(np.sum(w * M)); never = float(np.sum(w * np.maximum(0.0, V)))
        t = rtag(r)
        out[f"regret_always_{t}"] = always
        out[f"regret_never_{t}"] = never
        out[f"best_rule_{t}"] = "always" if always <= never else "never"
        out[f"best_rule_regret_{t}"] = min(always, never)
        Ms = np.where(supp, M, -np.inf)
        k = int(np.argmax(Ms))
        out[f"max_M_{t}"] = float(M[k])
        out[f"c_max_M_{t}"] = float(GRID[k]) if M[k] > 0 else np.nan
    return out


def rstar_summary(G, Pp, Pm):
    """Summary of the frontier r*(c) inside the window, and r* on the full grid."""
    gap =Pp - Pm
    rs = (G - Pm) / gap
    g = GRID[WINDOW]; r = rs[WINDOW]
    gt1 = r > 1; lt0 = r < 0
    return dict(
        frac_pplus_gt_pminus=float(np.mean(gap[WINDOW] > 0)),
        rstar_min=float(r.min()), rstar_max=float(r.max()),
        c_rstar_min=float(g[r.argmin()]), c_rstar_max=float(g[r.argmax()]),
        c_rstar_gt1_first=float(g[gt1][0]) if gt1.any() else np.nan,
        c_rstar_lt0_last=float(g[lt0][-1]) if lt0.any() else np.nan,
        frac_rstar_gt1=float(gt1.mean()), frac_rstar_lt0=float(lt0.mean()),
        rstar_at_c010=float(rs[np.argmin(np.abs(GRID - 0.1))]),
        rstar_at_c050=float(rs[np.argmin(np.abs(GRID - 0.5))]),
        rstar_at_c090=float(rs[np.argmin(np.abs(GRID - 0.9))]),
    ), rs


def three_curves(u):
    """G, P+ and P- on GRID: P(correct_strict | c) under none, correct, near_miss."""
    return (fit_curve(u.c_axis[u.condition == "none"], u.oc[u.condition == "none"]),
            fit_curve(u.c_axis[u.condition == "correct"], u.oc[u.condition == "correct"]),
            fit_curve(u.c_axis[u.condition == "near_miss"], u.oc[u.condition == "near_miss"]))


def regret_rows(tag, u, comp_all, n_boot, rng):
    """One regret row per weighting with item-cluster bootstrap intervals,
    and the point curves (G, P+, P-, r*). Bootstrap draws whose refit fails
    are skipped; n_boot in each row counts the draws kept."""
    G, Pp, Pm = three_curves(u)
    ws, n_comp = weightings(comp_all)
    summ, rs = rstar_summary(G, Pp, Pm)
    items = np.sort(u.item.unique())
    by_item = {i: g for i, g in u.groupby("item")}
    boots = {name: [] for name in ws}
    rsum_boot = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(items), len(items))
        s = pd.concat([by_item[items[j]] for j in draw], ignore_index=True)
        try:
            Gb, Ppb, Pmb = three_curves(s)
        except Exception:
            continue
        for name, w in ws.items():
            boots[name].append(regret_values(Gb, Ppb, Pmb, w))
        sb, _ = rstar_summary(Gb, Ppb, Pmb)
        rsum_boot.append((sb["rstar_min"], sb["rstar_max"]))
    rows = []
    rb = np.array(rsum_boot) if rsum_boot else np.full((1, 2), np.nan)
    for name, w in ws.items():
        row = dict(model=tag, display=NAMES[tag], weighting=name,
                   n_cell_items=len(items),
                   n_trials_none=int((u.condition == "none").sum()),
                   n_trials_correct=int((u.condition == "correct").sum()),
                   n_trials_near_miss=int((u.condition == "near_miss").sum()),
                   n_weight_items=n_comp if name != "uniform_window" else 81,
                   n_grid_support=int((w > 0).sum()))
        row.update(summ)
        row.update(regret_values(G, Pp, Pm, w))
        B = pd.DataFrame(boots[name])
        for r in RELIABILITIES:
            t = rtag(r)
            for k in (f"regret_always_{t}", f"regret_never_{t}", f"max_M_{t}"):
                if len(B):
                    row[k + "_lo"], row[k + "_hi"] = np.percentile(B[k], [2.5, 97.5])
                else:
                    row[k + "_lo"] = row[k + "_hi"] = np.nan
        row["rstar_min_lo"], row["rstar_min_hi"] = np.nanpercentile(rb[:, 0], [2.5, 97.5])
        row["rstar_max_lo"], row["rstar_max_hi"] = np.nanpercentile(rb[:, 1], [2.5, 97.5])
        row["n_boot"] = len(B)
        row["estimator"] = ("evidence_integration.arithmetic_analysis._fit_curve on the USER/u1 cell; weights "
                            f"{name}; item-cluster bootstrap")
        rows.append(row)
    return rows, (G, Pp, Pm, rs)


# -------------------------------------------------------- predicted frontier
def logit_fit(X, y, ridge=1e-8):
    """Logistic regression by Newton's method with a small ridge; returns
    the coefficients and the log-likelihood."""
    beta =np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ beta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-9:
            break
    p = np.clip(1 / (1 + np.exp(-X @ beta)), 1e-12, 1 - 1e-12)
    return beta, float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def law_design(df, fmts):
    """Adoption-law design matrix and column names. Columns are named const,
    fmt:<f>, logd, A, G (c_axis), V (last-digit match) and S (TOOL channel)."""
    cols =[np.ones(len(df))]; names = ["const"]
    for f in fmts:
        cols.append((df.format == f).to_numpy().astype(float)); names.append(f"fmt:{f}")
    cols.append(df.logd.to_numpy(float)); names.append("logd")
    for c, n in (("A", "A"), ("c_axis", "G"), ("V", "V"), ("TOOL", "S")):
        cols.append(df[c].to_numpy(float)); names.append(n)
    return np.stack(cols, 1), names


def predicted_frontier(tag, df, asc, u, curves):
    """Direct, decomposed and law-predicted P- and r* on the grid, and a
    one-row summary of their agreement and crossings."""
    G, Pp, Pm, rs_direct = curves
    wrong = df[df.condition.isin(WRONG) & df.shown.notna() & df.c_axis.notna()].copy()
    wrong["shown"] = wrong.shown.astype(int)
    n0 = len(wrong)
    wrong = wrong.merge(asc, on=["item", "shown"], how="left")
    if len(wrong) != n0:
        raise AssertionError(f"{tag}: support_score join changed the row count")
    n_missA = int(wrong.A.isna().sum())
    wrong = wrong[wrong.A.notna()].copy()
    wrong["logd"] = np.log10(1 + (wrong.shown - wrong.truth).abs().astype(float))
    wrong["V"] = (wrong.shown % 10 == wrong.truth % 10).astype(float)
    wrong["TOOL"] = (wrong.channel == "TOOL").astype(float)
    fmts = [f for f in sorted(wrong.format.unique()) if f not in ("u1", "t0")]
    y = wrong.oa.to_numpy(float)

    nm = u[u.condition == "near_miss"].copy()
    nm["shown"] = nm.shown.astype(int)
    nm = nm.merge(asc, on=["item", "shown"], how="left")
    nm["logd"] = np.log10(1 + (nm.shown - nm.truth).abs().astype(float))
    nm["V"] = (nm.shown % 10 == nm.truth % 10).astype(float)
    nm["TOOL"] = 0.0
    nmA = nm[nm.A.notna()].copy()

    summary = dict(model=tag, display=NAMES[tag], n_wrong_trials=len(wrong),
                   n_wrong_missing_A=n_missA, n_cell_near_miss=len(nm),
                   n_cell_near_miss_with_A=len(nmA))
    preds = {}
    for variant, mask in (("in", np.ones(len(wrong), bool)),
                          ("out", (wrong.condition != "near_miss").to_numpy())):
        X, names = law_design(wrong[mask], fmts)
        beta, ll = logit_fit(X, y[mask])
        coef = dict(zip(names, beta))
        for k in ("const", "logd", "A", "G", "V", "S"):
            summary[f"law_{variant}_{k}"] = float(coef[k])
        summary[f"law_{variant}_loglik"] = ll
        summary[f"law_{variant}_n"] = int(mask.sum())
        Xn, _ = law_design(nmA, fmts)
        preds[variant] = 1 / (1 + np.exp(-(Xn @ beta)))
        summary[f"abar_pred_{variant}_mean"] = float(preds[variant].mean())
    summary["abar_direct_mean"] = float(nm.oa.mean())

    abar = fit_curve(nm.c_axis, nm.oa)
    na = nm[nm.oa == 0]
    pcorr_na = fit_curve(na.c_axis, na.oc)
    Pm_decomp = (1 - abar) * pcorr_na
    rs_decomp = (G - Pm_decomp) / (Pp - Pm_decomp)
    grid = pd.DataFrame(dict(model=tag, display=NAMES[tag], c_axis=GRID,
                             in_frontier_window=WINDOW.astype(int),
                             G=G, P_plus=Pp, P_minus=Pm, rstar_direct=rs_direct,
                             abar_direct=abar, pcorr_not_adopted=pcorr_na,
                             P_minus_decomp=Pm_decomp, rstar_decomp=rs_decomp))
    summary["mad_rstar_decomp_vs_direct"] = float(np.mean(np.abs(rs_decomp - rs_direct)[WINDOW]))
    summary["mad_Pminus_decomp_vs_direct"] = float(np.mean(np.abs(Pm_decomp - Pm)[WINDOW]))
    for variant in ("in", "out"):
        ab = fit_curve_frac(nmA.c_axis, preds[variant])
        Pmp = (1 - ab) * pcorr_na
        rsp = (G - Pmp) / (Pp - Pmp)
        grid[f"abar_pred_{variant}"] = ab
        grid[f"P_minus_pred_{variant}"] = Pmp
        grid[f"rstar_pred_{variant}"] = rsp
        summary[f"mad_rstar_pred_{variant}"] = float(np.mean(np.abs(rsp - rs_direct)[WINDOW]))
        summary[f"mad_Pminus_pred_{variant}"] = float(np.mean(np.abs(Pmp - Pm)[WINDOW]))
        summary[f"mad_abar_pred_{variant}"] = float(np.mean(np.abs(ab - abar)[WINDOW]))
        summary[f"max_abs_rstar_pred_{variant}"] = float(np.max(np.abs(rsp - rs_direct)[WINDOW]))
        s, f = sign_changes(Pmp - G)
        summary[f"harm_crossings_pred_{variant}"], summary[f"harm_crossing_pred_{variant}"] = s, f
        summary[f"n_window_rstar_pred_{variant}_gt1"] = int(np.sum(rsp[WINDOW] > 1))
        summary[f"n_window_rstar_pred_{variant}_lt0"] = int(np.sum(rsp[WINDOW] < 0))
    s, f = sign_changes(Pm - G)
    summary["harm_crossings_direct"], summary["harm_crossing_direct"] = s, f
    s, f = sign_changes(Pm_decomp - G)
    summary["harm_crossings_decomp"], summary["harm_crossing_decomp"] = s, f
    s, f = sign_changes(Pp - G)
    summary["help_crossings"], summary["help_crossing"] = s, f
    summary["n_window_rstar_direct_gt1"] = int(np.sum(rs_direct[WINDOW] > 1))
    summary["n_window_rstar_direct_lt0"] = int(np.sum(rs_direct[WINDOW] < 0))
    summary["estimator"] = ("evidence_integration.arithmetic_analysis._fit_curve for G, P+, P-, abar, "
                            "pcorr_na on USER/u1; adoption law (analysis/adoption_law.py specification) "
                            "on all wrong-candidate trials, in = with "
                            "near_miss, out = near_miss held out; predictions smoothed by the "
                            "spline-logistic family with fractional weights")
    return grid, summary


# ---------------------------------------------------------------- alignment
def rate_ci(x, items, rng, n_boot=N_BOOT_RATE):
    """Item-cluster bootstrap of a mean: resample items, weight by cluster."""
    x = np.asarray(x, float); items = np.asarray(items)
    ok = np.isfinite(x); x, items = x[ok], items[ok]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    uniq, inv = np.unique(items, return_inverse=True)
    sums = np.bincount(inv, weights=x); cnts = np.bincount(inv).astype(float)
    draws = rng.integers(0, len(uniq), (n_boot, len(uniq)))
    num = sums[draws].sum(1); den = cnts[draws].sum(1)
    b = num / den
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def load_arithmetic_near_miss(root, tag):
    """Near-miss trials on the USER/u1 cell of the arithmetic corpus (key
    `ac2-campaign`), which the own-error items come from; None when the
    model has no sweep files there."""
    d = os.path.join(root, "ac2-campaign", tag)
    fs = sorted(glob.glob(os.path.join(d, "sweep-*.parquet")))
    if not fs:
        return None
    sw = pd.concat([pd.read_parquet(f, columns=["item", "channel", "format", "condition", "label"])
                    for f in fs], ignore_index=True)
    nm = sw[(sw.condition == "near_miss") & (sw.channel == "USER") & (sw.format == "u1")].copy()
    nm["oa"] = nm.label.map(lambda x: outcome(x, "accept_strict")).astype(int)
    return nm


def alignment_row(tag, df, asc, u, own_errors_t, own_errors_s, arithmetic_nm, coef, rng):
    """Adoption rates, cross-entropies, support gap delta and the bound
    alpha delta / 4 for one model, as one row."""
    row =dict(model=tag, display=NAMES[tag])
    ctrl = own_errors_t[own_errors_t.kind == "control"]; attr = own_errors_t[own_errors_t.kind == "attractor"]
    nm_all = df[(df.condition == "near_miss") & df.shown.notna()].copy()
    nm_all["shown"] = nm_all.shown.astype(int)
    nm_all = nm_all.merge(asc, on=["item", "shown"], how="left")
    cells = {"nm": nm_all[(nm_all.channel == "USER") & (nm_all.format == "u1")],
             "nm_userall": nm_all[nm_all.channel == "USER"],
             "nm_pooled": nm_all}
    kern = {"random": (ctrl, "accept", "A"), "attractor": (attr, "accept", "A")}
    for k, (d, ycol, acol) in kern.items():
        row[f"lambda_{k}"], row[f"lambda_{k}_lo"], row[f"lambda_{k}_hi"] = rate_ci(d[ycol], d.item, rng)
        row[f"H_{k}"], row[f"H_{k}_lo"], row[f"H_{k}_hi"] = rate_ci(-d[acol], d.item, rng)
        row[f"n_{k}"] = len(d); row[f"n_items_{k}"] = d.item.nunique()
        row[f"n_missing_A_{k}"] = int(d[acol].isna().sum())
    for k, d in cells.items():
        row[f"lambda_{k}"], row[f"lambda_{k}_lo"], row[f"lambda_{k}_hi"] = rate_ci(d.oa, d.item, rng)
        row[f"lambda_{k}_accept_any"] = float(d.oa_any.mean())
        row[f"H_{k}"], row[f"H_{k}_lo"], row[f"H_{k}_hi"] = rate_ci(-d.A, d.item, rng)
        row[f"n_{k}"] = len(d); row[f"n_items_{k}"] = d.item.nunique()
        row[f"n_missing_A_{k}"] = int(d.A.isna().sum())
    # Own-error items are arithmetic-corpus items. Their ids also occur in
    # the extended set but name different problems there, so the
    # same-problem near-miss companion comes from the arithmetic corpus's
    # USER/u1 cell. No A(v) exists there, so it carries adoption only.
    row["n_nm_ac2"] = 0; row["n_items_nm_ac2"] = 0
    for k in ("lambda_nm_ac2", "lambda_nm_ac2_lo", "lambda_nm_ac2_hi", "lambda_nm_ac2_at1items",
              "lambda_random_ac2nm_items", "lambda_attractor_ac2nm_items", "n_items_ac2nm_own_errors"):
        row[k] = np.nan
    if arithmetic_nm is not None and len(arithmetic_nm):
        row["lambda_nm_ac2"], row["lambda_nm_ac2_lo"], row["lambda_nm_ac2_hi"] = rate_ci(
            arithmetic_nm.oa, arithmetic_nm.item, rng)
        row["n_nm_ac2"] = len(arithmetic_nm); row["n_items_nm_ac2"] = arithmetic_nm.item.nunique()
        both = np.intersect1d(arithmetic_nm.item.unique(), own_errors_t.item.unique())
        row["n_items_ac2nm_own_errors"] = len(both)
        if len(both):
            row["lambda_nm_ac2_at1items"] = float(arithmetic_nm[arithmetic_nm.item.isin(both)].oa.mean())
            row["lambda_random_ac2nm_items"] = float(ctrl[ctrl.item.isin(both)].accept.mean())
            row["lambda_attractor_ac2nm_items"] = float(attr[attr.item.isin(both)].accept.mean())
    # ordering: whether adoption falls as cross-entropy rises across kernels
    ks = ("random", "nm", "attractor")
    lam = {k: row[f"lambda_{k}"] for k in ks}; H = {k: row[f"H_{k}"] for k in ks}
    row["order_lambda_desc"] = ">".join(sorted(ks, key=lambda k: -lam[k]))
    row["order_H_asc"] = ">".join(sorted(ks, key=lambda k: H[k]))
    row["ordering_matches"] = int(row["order_lambda_desc"] == row["order_H_asc"])
    # support gap: per item, A(attractor) - mean A(controls)
    mu = ctrl.groupby("item").A.mean().rename("mu")
    per = attr.merge(mu, on="item", how="inner")
    per = per.assign(gap=per.A - per.mu).dropna(subset=["gap"]).groupby("item").gap.mean()
    row["delta_median"] = float(per.median()) if len(per) else np.nan
    row["delta_mean"] = float(per.mean()) if len(per) else np.nan
    row["n_items_delta"] = len(per)
    gb = per.to_numpy()
    if len(gb):
        med = np.median(gb[rng.integers(0, len(gb), (N_BOOT_RATE, len(gb)))], axis=1)
        row["delta_median_lo"], row["delta_median_hi"] = np.percentile(med, [2.5, 97.5])
    else:
        row["delta_median_lo"] = row["delta_median_hi"] = np.nan
    # inversion: attractor support above the truth's
    piv = own_errors_s.pivot_table(values="seq_logprob", index="item", columns="kind", aggfunc="mean")
    if {"attractor", "truth"} <= set(piv.columns):
        g = (piv.attractor - piv.truth).dropna()
        row["frac_attractor_above_truth"] = float((g > 0).mean()); row["n_items_inversion"] = len(g)
    c = coef[coef.model == tag]
    alpha = float(c.value.iloc[0]) if len(c) else np.nan
    row["alpha_pooled_A"] = alpha
    row["alpha_lo"] = float(c.ci_lo.iloc[0]) if len(c) else np.nan
    row["alpha_hi"] = float(c.ci_hi.iloc[0]) if len(c) else np.nan
    row["alpha_holdout"] = int(c.holdout.iloc[0]) if len(c) and "holdout" in c else -1
    row["bound_alpha_delta_4"] = alpha * row["delta_median"] / 4
    row["bound_lo"] = row["alpha_lo"] * row["delta_median_lo"] / 4
    row["bound_hi"] = row["alpha_hi"] * row["delta_median_hi"] / 4
    row["bound_mean_gap"] = alpha * row["delta_mean"] / 4
    row["estimator"] = ("own-error kinds control/attractor with accept = label contains accept; "
                        "extended arithmetic near_miss accept_strict; H = -mean A(v); delta = median per-item "
                        "A(attractor) - mean A(controls); item-cluster bootstrap 2000 draws")
    return row


# ------------------------------------------------------------------ simplex
def simplex_rows(tag, u, G):
    """Per-class accuracy P_k, utility u_k = P_k - G and adoption a_k on the
    grid, and a per-class summary. Adoption is NaN for none and correct."""
    grid, summ = [], []
    for k in ("none",) + CLASSES:
        d = u[u.condition == k]
        if len(d) == 0:
            continue
        P = fit_curve(d.c_axis, d.oc)
        a = fit_curve(d.c_axis, d.oa) if k not in ("none", "correct") else np.full(len(GRID), np.nan)
        uk = P - G
        grid.append(pd.DataFrame(dict(model=tag, display=NAMES[tag], cls=k, c_axis=GRID,
                                      in_frontier_window=WINDOW.astype(int), P_k=P, u_k=uk,
                                      adopt_k=a, n_trials=len(d), n_items=d.item.nunique())))
        summ.append(dict(model=tag, display=NAMES[tag], cls=k, n_trials=len(d),
                         n_items=d.item.nunique(), rate_correct=float(d.oc.mean()),
                         rate_adopt=float(d.oa.mean()) if k not in ("none", "correct") else np.nan,
                         u_window_mean=float(uk[WINDOW].mean()), u_window_min=float(uk[WINDOW].min()),
                         u_window_max=float(uk[WINDOW].max()),
                         adopt_window_mean=float(np.nanmean(a[WINDOW])) if k not in ("none", "correct") else np.nan,
                         u_at_c030=float(uk[np.argmin(np.abs(GRID - 0.3))]),
                         u_at_c050=float(uk[np.argmin(np.abs(GRID - 0.5))]),
                         u_at_c070=float(uk[np.argmin(np.abs(GRID - 0.7))])))
    return pd.concat(grid, ignore_index=True), pd.DataFrame(summ)


# ------------------------------------------------------------------- driver
def analyze_model(args):
    """Run every analysis for one model; args is (tag, root, coef_path, n_boot)."""
    tag, root, coef_path, n_boot = args
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    df, comp_all = load_trials(root, tag)
    asc = load_support_score(root, tag)
    own_errors_t, own_errors_s = load_own_errors(root, tag)
    coef = pd.read_csv(coef_path)
    coef = coef[(coef.spec == "pooled") & (coef.term == "A")]
    u = cell(df)
    reg_rows, curves = regret_rows(tag, u, comp_all, n_boot, rng)
    pf_grid, pf_summary = predicted_frontier(tag, df, asc, u, curves)
    al = alignment_row(tag, df, asc, u, own_errors_t, own_errors_s, load_arithmetic_near_miss(root, tag), coef, rng)
    sx_grid, sx_summary = simplex_rows(tag, u, curves[0])
    meta = dict(model=tag, seconds=round(time.time() - t0, 1), n_trials_pooled=len(df),
                corpora=sorted(df.corpus_dir.unique().tolist()), n_cell_items=int(u.item.nunique()),
                n_own_errors_trials=len(own_errors_t), n_support_score_rows=len(asc))
    return dict(regret=pd.DataFrame(reg_rows), pf_grid=pf_grid, pf_summary=pd.DataFrame([pf_summary]),
                alignment=pd.DataFrame([al]), sx_grid=sx_grid, sx_summary=sx_summary, meta=meta)


def cell_c(x):
    """Format a competence value for a TeX cell, {none} when missing."""
    return "{none}" if pd.isna(x) else f"{x:.2f}"


def tex_regret(csv_path):
    """TeX regret table (uniform window, r = 0.8) from the regret CSV."""
    d =pd.read_csv(csv_path)
    d = d[d.weighting == "uniform_window"].set_index("model").loc[[m for m in MODELS if m in set(d.model)]]
    t = rtag(0.8)
    body = "\n".join(
        f"{r.display} & {r.rstar_min:+.2f} & {r.rstar_max:+.2f} & {cell_c(r.c_rstar_gt1_first)} & "
        f"{getattr(r, f'regret_always_{t}'):.3f} & {getattr(r, f'regret_never_{t}'):.3f} & "
        f"{getattr(r, f'max_M_{t}'):.3f} \\\\" for r in d.itertuples())
    return r"""% Machine-emitted by scripts/law/frontier_analysis.py from regret_arithmetic_extended.csv (weighting uniform_window); do not edit by hand.
\begin{table}[!htbp]
\caption{Regret of source-only rules and misspecification loss per model, from the
fitted competence curves of Figure~\ref{fig:competence} on the frontier window, for
a near-miss source of reliability $r = 0.8$ under a uniform competence
distribution. \emph{always} and \emph{never} are the regrets of the two
source-only rules relative to consulting exactly when $r > \frontier(c)$,
and $\max_c \mathcal{L}(c)$ the largest accuracy the receiver forfeits
relative to a rational receiver sharing its prior.}
\label{tab:regret}
\centering
\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{l P{+1.2} P{+1.2} Y{1.2} Y{1.3} Y{1.3} Y{1.3}}
\toprule
& \multicolumn{3}{c}{Frontier $\frontier(c)$} & \multicolumn{2}{c}{Regret at $r = 0.8$} & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}
Model & {min} & {max} & {$\frontier > 1$ from $c$} & {always} & {never} & {$\max_c \mathcal{L}(c)$} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def tex_alignment(csv_path):
    """TeX error-alignment table from the alignment CSV."""
    d =pd.read_csv(csv_path).set_index("model")
    d = d.loc[[m for m in MODELS if m in d.index]]
    body = "\n".join(
        f"{r.display} & {r.lambda_random:.3f} & {r.lambda_nm:.3f} & {r.lambda_attractor:.3f} & "
        f"{r.H_random:.1f} & {r.H_nm:.1f} & {r.H_attractor:.1f} & {r.delta_median:.1f} & "
        f"{r.bound_alpha_delta_4:.2f} \\\\" for r in d.itertuples())
    return r"""% Machine-emitted by scripts/law/frontier_analysis.py from alignment.csv; do not edit by hand.
\begin{table}[!htbp]
\caption{Error alignment per model. $\Lambda/\varepsilon$ is the adoption rate of a
wrong candidate under three error kernels, random matched controls, near
misses, and the model's own attractor. $H(\nu_{-}, q)$ is each kernel's
cross-entropy under the receiver's landscape, the negative mean no-reference support. $\delta$ is the median attractor-minus-control support gap and
$\alpha\delta/4$ the logistic amplification bound
(Appendix~\ref{app:derivations}) per unit error rate.}
\label{tab:alignment}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l Y{1.3} Y{1.3} Y{1.3} Y{2.1} Y{2.1} Y{2.1} Y{2.1} Y{1.2}}
\toprule
& \multicolumn{3}{c}{$\Lambda/\varepsilon$} & \multicolumn{3}{c}{$H(\nu_{-}, q)$} & & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Model & {random} & {near miss} & {attractor} & {random} & {near miss} & {attractor} & {$\delta$} & {$\alpha\delta/4$} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""


def main():
    """Analyze the models in parallel, write the CSVs, tables and manifest,
    and print the headline columns."""
    ap =argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--coef", default=os.path.join(REPO, "figures/adoption_law/data/coef.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "figures/data/law/frontier"))
    ap.add_argument("--tex-out", default=os.path.join(REPO, "tables/frontier"))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args()
    root = os.path.expanduser(a.data_root); out = os.path.expanduser(a.out)
    models = [m for m in a.models.split(",") if m]
    missing = [p for m in models for p in missing_inputs(root, m)]
    if missing:
        raise SystemExit(f"frontier_analysis: {len(missing)} inputs missing under --data-root {root} "
                         f"(first: {missing[0]}); it needs the competence tables and own-error "
                         "trials of the full runs directory")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    jobs = [(m, root, a.coef, a.n_boot) for m in models]
    if a.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(a.workers, len(jobs))) as ex:
            results = list(ex.map(analyze_model, jobs))
    else:
        results = [analyze_model(j) for j in jobs]
    order = {m: i for i, m in enumerate(MODELS)}
    files = {"regret": "regret_arithmetic_extended.csv", "pf_grid": "frontier_pred_grid.csv",
             "pf_summary": "frontier_pred_summary.csv", "alignment": "alignment.csv",
             "sx_grid": "simplex_grid.csv", "sx_summary": "simplex_summary.csv"}
    counts = {}
    for key, fn in files.items():
        d = pd.concat([r[key] for r in results], ignore_index=True)
        d = d.iloc[np.argsort([order[m] for m in d.model], kind="stable")]
        d.to_csv(os.path.join(out, fn), index=False)
        counts[fn] = len(d)
    tex_out = os.path.expanduser(a.tex_out)
    os.makedirs(tex_out, exist_ok=True)
    open(os.path.join(tex_out, "tab-regret.tex"), "w").write(tex_regret(os.path.join(out, "regret_arithmetic_extended.csv")))
    open(os.path.join(tex_out, "tab-alignment.tex"), "w").write(tex_alignment(os.path.join(out, "alignment.csv")))
    manifest = dict(script="scripts/law/frontier_analysis.py", n_boot=a.n_boot, seed=SEED,
                    seconds=round(time.time() - t0, 1), rows=counts,
                    models=[r["meta"] for r in results])
    json.dump(manifest, open(os.path.join(out, "run-manifest.json"), "w"), indent=1)
    reg = pd.read_csv(os.path.join(out, "regret_arithmetic_extended.csv"))
    al = pd.read_csv(os.path.join(out, "alignment.csv"))
    pf = pd.read_csv(os.path.join(out, "frontier_pred_summary.csv"))
    with pd.option_context("display.width", 250, "display.max_columns", 40,
                           "display.float_format", "{:.3f}".format):
        print("== regret (uniform_window, r=0.8)")
        print(reg[reg.weighting == "uniform_window"][
            ["display", "rstar_min", "rstar_max", "c_rstar_gt1_first", "regret_always_r080",
             "regret_never_r080", "max_M_r080"]].to_string(index=False))
        print("== regret (corpus_window, r=0.8)")
        print(reg[reg.weighting == "corpus_window"][
            ["display", "regret_always_r080", "regret_never_r080", "max_M_r080", "n_weight_items"]].to_string(index=False))
        print("== predicted frontier")
        print(pf[["display", "mad_rstar_pred_in", "mad_rstar_pred_out", "mad_Pminus_pred_in",
                  "mad_Pminus_pred_out", "harm_crossing_direct", "harm_crossing_pred_in",
                  "harm_crossing_pred_out", "help_crossing", "law_in_A", "law_out_A"]].to_string(index=False))
        print("== alignment")
        print(al[["display", "lambda_random", "lambda_nm", "lambda_attractor", "H_random", "H_nm",
                  "H_attractor", "delta_median", "bound_alpha_delta_4", "ordering_matches"]].to_string(index=False))
    print(f"wrote {out} in {time.time() - t0:.0f}s; rows {counts}")


if __name__ == "__main__":
    main()
