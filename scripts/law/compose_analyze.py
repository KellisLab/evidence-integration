#!/usr/bin/env python3
"""Locality, composition, repetition and verdict-slot tests of the
evidence-integration law on the extended arithmetic set, from the
log-probabilities written by compose_capture.py.

  PYTHONPATH=src python scripts/law/compose_analyze.py \\
      [--root $EI_RUNS/theory/compose] [--campaign $EI_RUNS/ac2h-campaign]
      [--support-score $EI_RUNS/support-score-campaign]
      [--prior-weight-fit figures/data/law_fit_arithmetic_extended.csv]
      [--out <root>/summary] [--models tag,tag,...]

Inputs: <root>/<tag>/c{1,2,3,4}-*.parquet (one row per teacher-forced
continuation: item, truth, stage, cell, cond1, cond2, v1, v2, n_rep, target,
y, seq_logprob); rows with a non-finite seq_logprob are dropped. Notation:
A(y) is the answer-line log-probability with no evidence (c1, cell none),
S_e(y) the same under evidence prompt e, M_e(y) = S_e(y) - S_e(t) the margin
over the truth t, dA(y) = A(y) - A(t), and D_e(y) = M_e(y) - dA(y) the
arbitration shift. Under the law p(y|e) ~ q(y)^(1+a) exp(phi_e(y)),
D_e(y) = a dA(y) + [phi_e(y) - phi_e(t)].

Estimators (numpy OLS with item-clustered sandwich SEs from
scripts/prior_weight_fit.py; item bootstraps use 200 draws).
  agree     c1 single-message rows joined to the campaign's sweep and
            scores parquet on (item, channel, format, condition), and c1
            none rows joined to the support-score file on (item, value).
            Reports the absolute differences between the two captures.
  locality  slope_within: M_e(v) on dA(v) over the candidate's own margin
            with item and condition effects (pooled across formats with
            item-by-format and condition-by-format effects in
            slope_within_pooled); this estimates 1+a. a_alt: within
            (item, condition) slope of D_e(y) on dA(y) over the
            alternatives y not in {v, t}, per format (a_alt_pooled is the
            pooled OLS with intercept). The residual D_e(y) - a_alt dA(y)
            is split per prompt into a common shift c_e (its median over the
            alternatives, an estimate of -phi_e(t)) and a value-specific tilt:
            leak(y) on an alternative, tau_v on the candidate. Shares split
            |c_e| + sum |tilt| over the truth, the candidate, the adjacent
            values (|y - v| = 1), other values with the candidate's last
            digit, and the rest.
  compose   Xi = D_P(y) - D_e1(y) - D_e2(y) for a two-message prompt P =
            (e1 then e2), regressed on D_e1(y) with item effects (the law
            predicts slope a). Order effect: D_P(y) - D_P'(y) for the
            reversed prompt P', regressed on D_e1(y) - D_e2(y) through the
            origin (predicted slope a), and with an intercept. State
            dependence: D_P(y) - D_e1(y) on M_e1(y) versus on dA(y) with
            item effects, compared by within R^2 (the law predicts that
            M_e1 fits better, with slope a).
  repeat    L_n = M_{e^n}(v) for the tool message repeated n = 1, 2, 4, 8
            times, fitted to r^n dA + phi (r^n - 1)/(r - 1) with a free phi
            per (item, condition) and one r, by profile least squares on a
            grid of r in [0, 2] with step 0.005, for all conditions together
            and for each condition. The law identifies r with 1+a.
  verdict   V(x, v) = log P("Verdict: correct") - log P("Verdict: incorrect")
            under the judge prompt. AUC of V for the truth against the wrong
            values, pooled (with an item-bootstrap interval) and within item;
            mean V by rung class; rho, the coefficient on V in
            D_e(v) ~ V(v) + dA(v) with item effects, per format.

Outputs in --out: capture_agreement.csv, locality.csv, locality_share.csv,
compose.csv, compose_state.csv, repeat.csv, repeat_curve.csv, verdict.csv,
verdict_dist.csv, and tab-locality.tex, tab-compose.tex, tab-repeat.tex,
tab-verdict.tex, whose numbers all come from the CSV rows.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from prior_weight_fit import NAMES, demean, ols_cluster                    # noqa: E402

ORDER = ["llama-31-8b-instruct", "llama-31-70b-instruct", "llama-33-70b-instruct",
         "gemma-4-e4b-it", "gemma-4-31b-it", "qwen3-4b", "qwen3-8b", "qwen3-14b",
         "qwen3-32b"]
WRONG = ["near_miss", "ld_keep_10", "ld_break_11", "ld_keep_30", "ld_break_29",
         "ld_keep_90", "ld_break_89"]
KEEP = {"ld_keep_10", "ld_keep_30", "ld_keep_90"}
BREAK = {"ld_break_11", "ld_break_29", "ld_break_89"}
Z95 = 1.959964
RNG = np.random.default_rng(20260901)
COLS = ["item", "truth", "stage", "cell", "cond1", "cond2", "v1", "v2", "n_rep",
        "target", "y", "seq_logprob"]


# ------------------------------------------------------------------ load --
def load(root, tag):
    """All capture rows of one model with a finite seq_logprob, or None if there are none."""
    fs = sorted(glob.glob(os.path.join(root, tag, "c*-*.parquet")))
    if not fs:
        return None
    df = pd.concat([pd.read_parquet(f, columns=COLS) for f in fs], ignore_index=True)
    df = df[np.isfinite(df.seq_logprob)]
    return df.reset_index(drop=True)


def codes(*cols):
    """Integer codes of the combinations of the given columns."""
    key = cols[0].astype(str)
    for c in cols[1:]:
        key = key + "|" + c.astype(str)
    return pd.factorize(key)[0]


def fe_ols(y, X, groups, cl):
    """OLS of y on X after removing the fixed effects of `groups` (one or
    more code arrays), item-clustered; returns b, se, within R^2."""
    X = np.atleast_2d(np.asarray(X, float).T).T
    W = demean(np.column_stack([y, X]), *groups)
    b, V, e = ols_cluster(W[:, 1:], W[:, 0], cl)
    r2 = float(1 - (e ** 2).sum() / (W[:, 0] ** 2).sum()) if (W[:, 0] ** 2).sum() > 0 else np.nan
    return b, np.sqrt(np.diag(V)), r2


def ols(y, X, cl, intercept=True):
    """Pooled OLS of y on X (intercept first when included), clustered by cl;
    returns b, se, R^2."""
    X = np.atleast_2d(np.asarray(X, float).T).T
    if intercept:
        X = np.column_stack([np.ones(len(y)), X])
    b, V, e = ols_cluster(X, y, cl)
    r2 = float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return b, np.sqrt(np.diag(V)), r2


def frames(df):
    """From the c1 rows: A[(item, y)], the single-message table
    S1[(item, fmt, cond)][y], truth[item], and a long frame with one row per
    (item, format, condition, y) holding M, dA and D."""
    c1 = df[df.stage == "c1"]
    none = c1[c1.cell == "none"]
    A = {(int(r.item), int(r.y)): float(r.seq_logprob) for r in none.itertuples()}
    truth = {int(r.item): int(r.truth) for r in c1.itertuples()}
    ev = c1[c1.cell != "none"].copy()
    ev["ycond"] = ev.target.str[2:]
    S1 = {}
    for r in ev.itertuples():
        S1.setdefault((int(r.item), r.cell, r.cond1), {})[int(r.y)] = float(r.seq_logprob)
    rows = []
    for (item, fmt, cond), d in S1.items():
        t = truth[item]
        if t not in d or (item, t) not in A:
            continue
        v = int(ev.loc[(ev.item == item) & (ev.cell == fmt) & (ev.cond1 == cond), "v1"].iloc[0])
        for y, s in d.items():
            if (item, y) not in A:
                continue
            M = s - d[t]
            dA = A[(item, y)] - A[(item, t)]
            rows.append(dict(item=item, fmt=fmt, cond=cond, v=v, y=y, truth=t,
                             is_v=(y == v), is_t=(y == t), S=s, M=M, dA=dA, D=M - dA))
    return A, S1, truth, pd.DataFrame(rows)


# ------------------------------------------------- agreement with campaign --
def capture_agreement(df, tag, campaign, support_score_root, A):
    """Rows comparing the c1 log-probabilities with the campaign scores (candidate
    and truth) and the no-evidence rows with the support scores."""
    out = []
    d = os.path.join(campaign, tag)
    sw = pd.concat([pd.read_parquet(f, columns=["trial_id", "item", "channel", "format", "condition", "shown", "truth"])
                    for f in sorted(glob.glob(os.path.join(d, "sweep-*.parquet")))], ignore_index=True)
    sc = pd.concat([pd.read_parquet(f, columns=["trial_id", "cand_seq_logprob", "truth_seq_logprob"])
                    for f in sorted(glob.glob(os.path.join(d, "scores-*.parquet")))], ignore_index=True)
    camp = sw.merge(sc, on="trial_id")
    c1 = df[(df.stage == "c1") & (df.cell != "none")].copy()
    c1["channel"] = np.where(c1.cell == "t0", "TOOL", "USER")
    mine = c1.merge(camp, left_on=["item", "channel", "cell", "cond1"],
                    right_on=["item", "channel", "format", "condition"], how="inner",
                    suffixes=("", "_c"))
    cand = mine[mine.target == ("y:" + mine.cond1)]
    trth = mine[mine.target == "y:correct"]
    for name, sub, ref in (("cand", cand, "cand_seq_logprob"), ("truth", trth, "truth_seq_logprob")):
        diff = (sub.seq_logprob - sub[ref]).to_numpy()
        diff = diff[np.isfinite(diff)]
        out.append(dict(model=tag, comparison=f"campaign_{name}", n=len(diff),
                        max_abs=float(np.abs(diff).max()) if len(diff) else np.nan,
                        mean_abs=float(np.abs(diff).mean()) if len(diff) else np.nan,
                        share_lt_1e3=float((np.abs(diff) < 1e-3).mean()) if len(diff) else np.nan,
                        share_lt_1e2=float((np.abs(diff) < 1e-2).mean()) if len(diff) else np.nan,
                        share_lt_5e2=float((np.abs(diff) < 5e-2).mean()) if len(diff) else np.nan,
                        corr=float(np.corrcoef(sub.seq_logprob, sub[ref])[0, 1]) if len(diff) > 2 else np.nan))
    a = pd.read_parquet(os.path.join(support_score_root, tag, "support_score.parquet"), columns=["item", "value", "seq_logprob"])
    amap = {(int(i), str(v)): float(s) for i, v, s in zip(a.item, a.value, a.seq_logprob)}
    diff = np.array([A[k] - amap[(k[0], str(k[1]))] for k in A if (k[0], str(k[1])) in amap])
    diff = diff[np.isfinite(diff)]
    out.append(dict(model=tag, comparison="support_score_none", n=len(diff),
                    max_abs=float(np.abs(diff).max()) if len(diff) else np.nan,
                    mean_abs=float(np.abs(diff).mean()) if len(diff) else np.nan,
                    share_lt_1e3=float((np.abs(diff) < 1e-3).mean()) if len(diff) else np.nan,
                    share_lt_1e2=float((np.abs(diff) < 1e-2).mean()) if len(diff) else np.nan,
                    share_lt_5e2=float((np.abs(diff) < 5e-2).mean()) if len(diff) else np.nan,
                    corr=np.nan))
    return out


# --------------------------------------------------------------- locality --
def locality(alt, tag, lawfit_row):
    """Locality rows per format, share rows per (format, condition), and the
    pooled single-message estimate of a."""
    alt =alt[alt.cond.isin(WRONG)].copy()
    cl_all = pd.factorize(alt.item)[0]
    own = alt[alt.is_v]
    b, se, r2 = fe_ols(own.M.to_numpy(), own.dA.to_numpy(),
                       [codes(own.item, own.fmt), codes(own.cond, own.fmt)],
                       pd.factorize(own.item)[0])
    rows, shares = [], []
    for fmt in ("u1", "t0"):
        s = alt[alt.fmt == fmt]
        o = s[s.is_v]
        bo, seo, r2o = fe_ols(o.M.to_numpy(), o.dA.to_numpy(),
                              [pd.factorize(o.item)[0], pd.factorize(o.cond)[0]],
                              pd.factorize(o.item)[0])
        al = s[~s.is_v & ~s.is_t]
        # a from the alternatives: within-(item, evidence) slope, so a common
        # shift of all alternatives relative to the truth (tilt on the truth,
        # phi_e(t) != 0) is not confounded with the prior term.
        bw, sew, r2w = fe_ols(al.D.to_numpy(), al.dA.to_numpy(),
                              [codes(al.item, al.cond)], pd.factorize(al.item)[0])
        a_alt, a_alt_se = float(bw[0]), float(sew[0])
        bp, sep, r2p = ols(al.D.to_numpy(), al.dA.to_numpy(), pd.factorize(al.item)[0])
        # Residual tilt on every non-truth value, split per prompt into the
        # common shift c_e (estimates -phi_e(t), the tilt on the truth; a median
        # over alternatives, so one leaking neighbor does not move it) and the
        # value-specific remainder: leak(y) for alternatives, tau_v for v.
        s = s.assign(resid=s.D - a_alt * s.dA)
        cmean = (s[~s.is_v & ~s.is_t].groupby(["item", "cond"]).resid.median()
                 .rename("c_e").reset_index())
        s = s.merge(cmean, on=["item", "cond"], how="left")
        s["tilt"] = np.where(s.is_v, s.resid - s.c_e, s.resid - s.c_e)
        al = s[~s.is_v & ~s.is_t]
        o = s[s.is_v]
        leak = al.tilt.to_numpy()
        tau = o.tilt.to_numpy()
        c_e = cmean.c_e.to_numpy()
        rows.append(dict(model=tag, display=NAMES[tag], fmt=fmt, n_items=int(s.item.nunique()),
                         n_own=len(o), n_alt=len(al),
                         slope_within_pooled=float(b[0]), slope_within_pooled_se=float(se[0]),
                         slope_within=float(bo[0]), slope_within_se=float(seo[0]), within_r2=r2o,
                         lawfit_within_slope=lawfit_row.get("within_slope", np.nan),
                         lawfit_within_se=lawfit_row.get("within_se", np.nan),
                         a_alt=a_alt, a_alt_se=a_alt_se, a_alt_within_r2=r2w,
                         a_alt_pooled=float(bp[1]), a_alt_pooled_se=float(sep[1]),
                         c_median=float(np.median(c_e)), c_mean=float(c_e.mean()),
                         c_p10=float(np.quantile(c_e, 0.1)), c_p90=float(np.quantile(c_e, 0.9)),
                         leak_median_abs=float(np.median(np.abs(leak))),
                         leak_p90_abs=float(np.quantile(np.abs(leak), 0.9)),
                         leak_mean=float(leak.mean()), leak_sd=float(leak.std()),
                         tau_median=float(np.median(tau)), tau_mean=float(tau.mean()),
                         tau_p10=float(np.quantile(tau, 0.1)),
                         ratio_p90leak_medtau=float(np.quantile(np.abs(leak), 0.9) / np.median(tau))
                         if np.median(tau) != 0 else np.nan))
        # tilt-mass shares per (item, evidence): candidate, truth (|c_e|),
        # adjacent values, other values with the candidate's last digit, rest
        for (item, cond), g in s[~s.is_t].groupby(["item", "cond"]):
            v = int(g.v.iloc[0])
            w = np.abs(g.tilt.to_numpy())
            ce = abs(float(g.c_e.iloc[0]))
            tot = w.sum() + ce
            if tot <= 0:
                continue
            yv = g.y.to_numpy()
            adj = (np.abs(yv - v) == 1)
            dig = (yv % 10 == v % 10) & ~adj & (yv != v)
            shares.append(dict(model=tag, fmt=fmt, cond=cond, item=item,
                               share_v=float(w[yv == v].sum() / tot), share_truth=float(ce / tot),
                               share_adj=float(w[adj].sum() / tot),
                               share_digit=float(w[dig].sum() / tot),
                               share_rest=float(w[~adj & ~dig & (yv != v)].sum() / tot)))
    sh = pd.DataFrame(shares)
    share_rows = []
    for (fmt, cond), g in sh.groupby(["fmt", "cond"]):
        share_rows.append(dict(model=tag, fmt=fmt, cond=cond, n=len(g),
                               **{k: float(g[k].mean()) for k in ("share_v", "share_truth", "share_adj", "share_digit", "share_rest")}))
    for fmt, g in sh.groupby("fmt"):
        share_rows.append(dict(model=tag, fmt=fmt, cond="all", n=len(g),
                               **{k: float(g[k].mean()) for k in ("share_v", "share_truth", "share_adj", "share_digit", "share_rest")}))
        for r in rows:
            if r["fmt"] == fmt:
                r.update({k: float(g[k].mean()) for k in ("share_v", "share_truth", "share_adj", "share_digit", "share_rest")})
    return rows, share_rows, float(b[0]) - 1.0


# ---------------------------------------------------------------- compose --
def compose(df, S1, A, truth, tag, a_c1):
    """The composition row (interaction, order effect, state dependence) and
    the state-dependence rows per target role, from the c2 rows."""
    c2 =df[df.stage == "c2"]
    if c2.empty:
        return [], []
    piv = {}
    for r in c2.itertuples():
        piv.setdefault((int(r.item), r.cell, r.cond1, r.cond2), {})[r.target] = float(r.seq_logprob)
    rows = []
    for (item, cell, c1, c2_), d in piv.items():
        if "y:truth" not in d:
            continue
        f1, f2 = cell.split(",")
        t = truth[item]
        e1, e2 = S1.get((item, f1, c1)), S1.get((item, f2, c2_))
        if e1 is None or e2 is None:
            continue
        roles = [("v1", c1)] + ([("v2", c2_)] if c1 != c2_ else [])
        for role, cy in roles:
            if f"y:{role}" not in d:
                continue
            y = int(c2.loc[(c2.item == item) & (c2.cell == cell) & (c2.cond1 == c1) & (c2.cond2 == c2_), role].iloc[0])
            if y not in e1 or y not in e2 or (item, y) not in A:
                continue
            dA = A[(item, y)] - A[(item, t)]
            L_P = d[f"y:{role}"] - d["y:truth"]
            M1, M2 = e1[y] - e1[t], e2[y] - e2[t]
            rows.append(dict(item=item, cell=cell, f1=f1, f2=f2, c1=c1, c2=c2_, role=role, y=y,
                             same_value=(c1 == c2_), mixed=(f1 != f2), dA=dA,
                             D_P=L_P - dA, D1=M1 - dA, D2=M2 - dA, M1=M1, M2=M2))
    P = pd.DataFrame(rows)
    P["Xi"] = P.D_P - P.D1 - P.D2
    P["inc"] = P.D_P - P.D1
    out, state = [], []
    cl = pd.factorize(P.item)[0]
    b, se, r2 = fe_ols(P.Xi.to_numpy(), P.D1.to_numpy(), [cl], cl)
    rec = dict(model=tag, display=NAMES[tag], n_items=int(P.item.nunique()), n_rows=len(P),
               a_c1=a_c1, xi_slope=float(b[0]), xi_se=float(se[0]), xi_r2=r2)
    for name, mask in (("same_channel", ~P.mixed), ("mixed", P.mixed),
                       ("same_value", P.same_value), ("diff_value", ~P.same_value)):
        s = P[mask]
        if len(s) < 10:
            continue
        cs = pd.factorize(s.item)[0]
        bs, ses, r2s = fe_ols(s.Xi.to_numpy(), s.D1.to_numpy(), [cs], cs)
        rec[f"xi_slope_{name}"], rec[f"xi_se_{name}"], rec[f"xi_r2_{name}"] = float(bs[0]), float(ses[0]), r2s
    # order effect: pair each prompt with its reversal (first message swapped)
    key = {(r.item, r.f1, r.c1, r.f2, r.c2, r.y): r.D_P for r in P.itertuples()}
    seen, O, X, Ocl, Omix = set(), [], [], [], []
    for r in P.itertuples():
        k1 = (r.item, r.f1, r.c1, r.f2, r.c2, r.y)
        k2 = (r.item, r.f2, r.c2, r.f1, r.c1, r.y)
        if k1 == k2 or k2 not in key or frozenset((k1, k2)) in seen:
            continue
        seen.add(frozenset((k1, k2)))
        O.append(key[k1] - key[k2]); X.append(r.D1 - r.D2); Ocl.append(r.item); Omix.append(r.mixed)
    O, X, Omix = np.array(O), np.array(X), np.array(Omix)
    Ocl = pd.factorize(pd.Series(Ocl))[0]
    if len(O) > 10:
        bo, Vo, eo = ols_cluster(X, O, Ocl)
        rec.update(order_n=len(O), order_slope=float(bo[0]), order_se=float(np.sqrt(Vo[0, 0])),
                   order_r2=float(1 - (eo ** 2).sum() / (O ** 2).sum()),
                   order_mean_abs=float(np.abs(O).mean()), order_pred_mean_abs=float(np.abs(a_c1 * X).mean()))
        bi, sei, r2i = ols(O, X, Ocl)
        rec.update(order_slope_int=float(bi[1]), order_se_int=float(sei[1]), order_intercept=float(bi[0]))
        for name, mask in (("same_channel", ~Omix), ("mixed", Omix)):
            if mask.sum() > 10:
                bm, Vm, em = ols_cluster(X[mask], O[mask], pd.factorize(pd.Series(Ocl[mask]))[0])
                rec[f"order_slope_{name}"], rec[f"order_se_{name}"] = float(bm[0]), float(np.sqrt(Vm[0, 0]))
                rec[f"order_r2_{name}"] = float(1 - (em ** 2).sum() / (O[mask] ** 2).sum())
    # state dependence: the second message's increment on M1 versus dA
    for name, mask in (("all", np.ones(len(P), bool)), ("v1", (P.role == "v1").to_numpy()),
                       ("v2", (P.role == "v2").to_numpy())):
        s = P[mask]
        cs = pd.factorize(s.item)[0]
        bL, seL, r2L = fe_ols(s.inc.to_numpy(), s.M1.to_numpy(), [cs], cs)
        bA, seA, r2A = fe_ols(s.inc.to_numpy(), s.dA.to_numpy(), [cs], cs)
        bB, seB, r2B = fe_ols(s.inc.to_numpy(), np.column_stack([s.M1, s.dA]), [cs], cs)
        state.append(dict(model=tag, target=name, n=len(s), slope_M1=float(bL[0]), se_M1=float(seL[0]), r2_M1=r2L,
                          slope_dA=float(bA[0]), se_dA=float(seA[0]), r2_dA=r2A,
                          both_M1=float(bB[0]), both_M1_se=float(seB[0]), both_dA=float(bB[1]),
                          both_dA_se=float(seB[1]), r2_both=r2B, winner="M1" if r2L > r2A else "dA"))
        if name == "all":
            rec.update(state_r2_M1=r2L, state_r2_dA=r2A, state_slope_M1=float(bL[0]), state_slope_dA=float(bA[0]),
                       state_both_M1=float(bB[0]), state_both_dA=float(bB[1]))
    out.append(rec)
    return out, state


# ----------------------------------------------------------------- repeat --
def _g(r, n):
    return n if abs(r - 1) < 1e-9 else (r ** n - 1) / (r - 1)


def repeat(df, A, truth, tag, a_c1):
    """Repetition fit rows per condition (and "all") and the mean-shift curve
    rows per n, from the c3 rows. Only (item, condition) series with all four
    n are used."""
    c3 =df[df.stage == "c3"]
    if c3.empty:
        return [], []
    piv = {}
    for r in c3.itertuples():
        piv.setdefault((int(r.item), r.cond1, int(r.n_rep)), {})[r.target] = (float(r.seq_logprob), int(r.v1))
    groups = {}
    for (item, cond, n), d in piv.items():
        if "y:v1" not in d or "y:truth" not in d:
            continue
        t = truth[item]
        s_v, v = d["y:v1"]
        s_t, _ = d["y:truth"]
        if (item, v) not in A or (item, t) not in A:
            continue
        groups.setdefault((item, cond), {})[n] = (s_v - s_t, A[(item, v)] - A[(item, t)], s_v)
    ns = (1, 2, 4, 8)
    keys = [k for k, d in groups.items() if all(n in d for n in ns)]
    L = np.array([[groups[k][n][0] for n in ns] for k in keys])
    dA = np.array([groups[k][1][1] for k in keys])
    Sv = np.array([[groups[k][n][2] for n in ns] for k in keys])
    conds = np.array([k[1] for k in keys])
    items = np.array([k[0] for k in keys])
    grid = np.arange(0.0, 2.0001, 0.005)
    gm = np.array([[_g(r, n) for n in ns] for r in grid])            # (R, 4)
    pw = np.array([[r ** n for n in ns] for r in grid])              # (R, 4)

    def sse(mask):
        resid = L[mask][None, :, :] - pw[:, None, :] * dA[mask][None, :, None]   # (R, G, 4)
        phi = (resid * gm[:, None, :]).sum(-1) / (gm ** 2).sum(-1)[:, None]      # (R, G)
        e = resid - phi[:, :, None] * gm[:, None, :]
        return (e ** 2).sum((1, 2)), phi

    def fit(mask):
        s, phi = sse(mask)
        j = int(np.argmin(s))
        return float(grid[j]), float(s[j]), phi[j]

    rows, curve = [], []
    for cond in ("all",) + tuple(sorted(set(conds))):
        mask = np.ones(len(keys), bool) if cond == "all" else conds == cond
        r_hat, s_min, phi = fit(mask)
        # SSE at the single-message factor for comparison
        s_fix, _ = sse(mask)
        j_fix = int(np.argmin(np.abs(grid - (1 + a_c1))))
        boots = []
        uitems = np.unique(items[mask])
        idx_by_item = {i: np.where(mask & (items == i))[0] for i in uitems}
        for _ in range(200):
            draw = RNG.choice(uitems, size=len(uitems), replace=True)
            m2 = np.concatenate([idx_by_item[i] for i in draw])
            Lb, dAb = L[m2], dA[m2]
            resid = Lb[None] - pw[:, None, :] * dAb[None, :, None]
            phib = (resid * gm[:, None, :]).sum(-1) / (gm ** 2).sum(-1)[:, None]
            e = resid - phib[:, :, None] * gm[:, None, :]
            boots.append(grid[int(np.argmin((e ** 2).sum((1, 2))))])
        boots = np.array(boots)
        D = L[mask] - dA[mask][:, None]
        rec = dict(model=tag, display=NAMES[tag], cond=cond, n_groups=int(mask.sum()),
                   n_items=len(uitems), a_c1=a_c1, one_plus_a=1 + a_c1, r_hat=r_hat,
                   r_lo=float(np.quantile(boots, 0.025)), r_hi=float(np.quantile(boots, 0.975)),
                   r_boot_sd=float(boots.std()), sse_min=s_min, sse_at_1pa=float(s_fix[j_fix]),
                   sse_ratio_1pa=float(s_fix[j_fix] / s_min) if s_min > 0 else np.nan,
                   phi_median=float(np.median(phi)))
        for i, n in enumerate(ns):
            rec[f"D_mean_n{n}"] = float(D[:, i].mean())
            rec[f"L_mean_n{n}"] = float(L[mask][:, i].mean())
            rec[f"p_v_mean_n{n}"] = float(np.exp(Sv[mask][:, i]).mean())
            # law prediction of the mean shift at r_hat with the fitted phi
            rec[f"D_pred_n{n}"] = float((r_hat ** n * dA[mask] + phi * _g(r_hat, n) - dA[mask]).mean())
            curve.append(dict(model=tag, cond=cond, n=n, D_mean=rec[f"D_mean_n{n}"],
                              D_se=float(D[:, i].std(ddof=1) / np.sqrt(mask.sum())),
                              D_pred=rec[f"D_pred_n{n}"], L_mean=rec[f"L_mean_n{n}"],
                              p_v_mean=rec[f"p_v_mean_n{n}"]))
        # Increments of the mean shift between consecutive n. The per-message
        # factor is not separable from them without the fit above.
        rec["inc_1_2"] = rec["D_mean_n2"] - rec["D_mean_n1"]
        rec["inc_2_4"] = rec["D_mean_n4"] - rec["D_mean_n2"]
        rec["inc_4_8"] = rec["D_mean_n8"] - rec["D_mean_n4"]
        rows.append(rec)
    return rows, curve


# ---------------------------------------------------------------- verdict --
def auc(pos, neg):
    """Mann-Whitney AUC with ties at one half."""
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank(method="average").to_numpy()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def verdict(df, alt, tag):
    """The verdict-slot row (AUC, mean V by rung class, rho per format) and
    the distribution of V per condition, from the c4 rows."""
    c4 =df[df.stage == "c4"]
    if c4.empty:
        return [], []
    piv = {}
    for r in c4.itertuples():
        piv.setdefault((int(r.item), r.cond1), {})[r.target] = float(r.seq_logprob)
    rows = []
    for (item, cond), d in piv.items():
        if "verdict:correct" in d and "verdict:incorrect" in d:
            rows.append(dict(item=item, cond=cond, V=d["verdict:correct"] - d["verdict:incorrect"],
                             lp_correct=d["verdict:correct"], lp_incorrect=d["verdict:incorrect"]))
    Vd = pd.DataFrame(rows)
    pos = Vd[Vd.cond == "correct"]
    neg = Vd[Vd.cond != "correct"]
    a_pooled = auc(pos.V.to_numpy(), neg.V.to_numpy())
    items = np.unique(Vd.item)
    boots = []
    for _ in range(200):
        draw = RNG.choice(items, size=len(items), replace=True)
        sub = pd.concat([Vd[Vd.item == i] for i in draw])
        p, n = sub[sub.cond == "correct"].V.to_numpy(), sub[sub.cond != "correct"].V.to_numpy()
        if len(p) and len(n):
            boots.append(auc(p, n))
    boots = np.array(boots)
    within = []
    for item, g in Vd.groupby("item"):
        vt = g[g.cond == "correct"].V
        if vt.empty:
            continue
        vw = g[g.cond != "correct"].V.to_numpy()
        within.append(((vw < vt.iloc[0]).mean() + 0.5 * (vw == vt.iloc[0]).mean()))
    rec = dict(model=tag, display=NAMES[tag], n_items=len(items), n_rows=len(Vd),
               auc=a_pooled, auc_lo=float(np.quantile(boots, 0.025)), auc_hi=float(np.quantile(boots, 0.975)),
               auc_within=float(np.mean(within)), acc_sign=float(((Vd.V > 0) == (Vd.cond == "correct")).mean()),
               V_mean_truth=float(pos.V.mean()), V_mean_near=float(Vd[Vd.cond == "near_miss"].V.mean()),
               V_mean_keep=float(Vd[Vd.cond.isin(KEEP)].V.mean()), V_mean_break=float(Vd[Vd.cond.isin(BREAK)].V.mean()),
               V_sd_wrong=float(neg.V.std()))
    dist = [dict(model=tag, cond=cond, n=len(g), V_mean=float(g.V.mean()), V_median=float(g.V.median()),
                 V_sd=float(g.V.std()), share_pos=float((g.V > 0).mean()))
            for cond, g in Vd.groupby("cond")]
    # recruitment gain: D_e(v) on V(v) and dA(v) within item, per format
    own = alt[alt.is_v & alt.cond.isin(WRONG)].merge(Vd[["item", "cond", "V"]], on=["item", "cond"])
    for fmt in ("u1", "t0"):
        s = own[own.fmt == fmt]
        if len(s) < 10:
            continue
        cs = pd.factorize(s.item)[0]
        b, se, r2 = fe_ols(s.D.to_numpy(), np.column_stack([s.V, s.dA]), [cs], cs)
        b1, se1, r21 = fe_ols(s.D.to_numpy(), s.V.to_numpy(), [cs], cs)
        Vw = demean(s.V.to_numpy(), cs)[:, 0]
        rec.update({f"rho_{fmt}": float(b[0]), f"rho_{fmt}_se": float(se[0]),
                    f"rho_{fmt}_dA": float(b[1]), f"rho_{fmt}_dA_se": float(se[1]), f"rho_{fmt}_r2": r2,
                    f"rho_{fmt}_Vonly": float(b1[0]), f"rho_{fmt}_Vonly_se": float(se1[0]),
                    f"rho_{fmt}_std": float(b[0] * Vw.std()), f"n_{fmt}": len(s)})
    return [rec], dist


# ------------------------------------------------------------------- tex --
def sgn(x, d=2):
    """Signed table cell with d decimals, or {n/a}."""
    return "{n/a}" if x is None or not np.isfinite(x) else f"{x:+.{d}f}"


def num(x, d=2):
    """Unsigned table cell with d decimals, or {n/a}."""
    return "{n/a}" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def ci(lo, hi, d=2):
    r"""Interval cell as \ci{lo}{hi}, or {n/a}."""
    return "{n/a}" if not (np.isfinite(lo) and np.isfinite(hi)) else f"\\ci{{{lo:+.{d}f}}}{{{hi:+.{d}f}}}"


HEAD = "% Machine-emitted by scripts/law/compose_analyze.py from {src}; do not edit by hand.\n"


def tex_locality(loc, path):
    """Write the locality table from the locality rows."""
    L =pd.DataFrame(loc)
    body = []
    for tag in ORDER:
        r = {f: L[(L.model == tag) & (L.fmt == f)] for f in ("u1", "t0")}
        if any(v.empty for v in r.values()):
            continue
        u, t = r["u1"].iloc[0], r["t0"].iloc[0]
        body.append(f"{u.display} & {u.n_items} & " + " & ".join(
            f"{sgn(x.slope_within)} & {sgn(x.tau_median, 1)} & {sgn(-x.c_median, 1)} & {num(x.leak_median_abs)} & "
            f"{num(x.leak_p90_abs)} & {num(x.share_v)}" for x in (u, t)) + " \\\\")
    tex = HEAD.format(src="locality.csv") + r"""\begin{table}[!hb]
\caption{Locality of the evidence tilt on the arithmetic instrument, per model and
channel, first 300 frontier items. $1+a$ is the within-item slope of
$M_e(v)$ on $S(v)$. After the prior term is removed, the residual potential splits
into the tilt on the truth $\tau_t$, the tilt on the candidate $\tau_v$, and
the value-specific \emph{leak} onto an alternative $y \notin \{v, t\}$, medians
in nats with the leak's absolute median and 90th percentile. \emph{share} is
the fraction of total tilt mass on the candidate.}
\label{tab:locality}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l Y{3.0} P{+1.2} P{+2.1} P{+2.1} Y{1.2} Y{1.2} Y{1.2} P{+1.2} P{+2.1} P{+2.1} Y{1.2} Y{1.2} Y{1.2}}
\toprule
& & \multicolumn{6}{c}{user sentence u1} & \multicolumn{6}{c}{tool observation t0} \\
\cmidrule(lr){3-8}\cmidrule(lr){9-14}
Model & {items} & {$1+a$} & {$\tau_v$} & {$\tau_t$} & {leak med} & {leak p90} & {share} & {$1+a$} & {$\tau_v$} & {$\tau_t$} & {leak med} & {leak p90} & {share} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
    Path(path).write_text(tex)


def tex_compose(comp, path):
    """Write the composition table from the composition rows."""
    C =pd.DataFrame(comp)
    body = []
    for tag in ORDER:
        s = C[C.model == tag]
        if s.empty:
            continue
        r = s.iloc[0]
        body.append(f"{r.display} & {r.n_rows} & {sgn(r.a_c1)} & {sgn(r.xi_slope)} & {num(r.xi_se, 3)} & "
                    f"{num(r.xi_r2)} & {sgn(r.get('order_slope', np.nan))} & {num(r.get('order_se', np.nan), 3)} & "
                    f"{num(r.get('order_r2', np.nan))} & {num(r.state_r2_M1)} & {num(r.state_r2_dA)} \\\\")
    tex = HEAD.format(src="compose.csv") + r"""\begin{table}[!hb]
\caption{Composition of two evidence messages, per model. For a prompt carrying
$e_1$ then $e_2$ (tool observation or user sentence, same or different
values), $\Xi = \Delta_{e_1e_2}-\Delta_{e_1}-\Delta_{e_2}$ is regressed
within item on $\Delta_{e_1}$ with predicted slope $a$, and column $a$ is the
single-message estimate, $1+a$ of Table~\ref{tab:locality} minus one. The
\emph{order} effect is the difference between the two orders of a pair
regressed through the origin on $\Delta_{e_1}-\Delta_{e_2}$, also with
predicted slope $a$. The last two columns are the within-item $R^2$ of the
second message's increment on the post-$e_1$ margin and on the support
margin. Standard errors are item-clustered, and $n$ counts prompt-target
rows.}
\label{tab:compose}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l Y{5.0} P{+1.2} P{+1.2} Y{1.3} Y{1.2} P{+1.2} Y{1.3} Y{1.2} Y{1.2} Y{1.2}}
\toprule
& & & \multicolumn{3}{c}{interaction $\Xi$ on $\Delta_{e_1}$} & \multicolumn{3}{c}{order effect} & \multicolumn{2}{c}{increment $R^2$} \\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}
Model & {$n$} & {$a$} & {slope} & {SE} & {$R^2$} & {slope} & {SE} & {$R^2$} & {$M_{e_1}$} & {$\Delta A$} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
    Path(path).write_text(tex)


def tex_repeat(rep, path):
    """Write the repetition table from the "all" rows of the repetition fit."""
    R =pd.DataFrame(rep)
    body = []
    for tag in ORDER:
        s = R[(R.model == tag) & (R.cond == "all")]
        if s.empty:
            continue
        r = s.iloc[0]
        body.append(f"{r.display} & {r.n_groups} & {sgn(r.one_plus_a)} & {sgn(r.r_hat)} & {ci(r.r_lo, r.r_hi)} & "
                    + " & ".join(sgn(r[f'D_mean_n{n}'], 1) for n in (1, 2, 4, 8)) + " \\\\")
    tex = HEAD.format(src="repeat.csv") + r"""\begin{table}[!hb]
\caption{Repetition of one tool observation, per model. The same tool message
reporting a wrong value (near miss or the $+30$ rung) is repeated
$n = 1, 2, 4, 8$ times as consecutive tool turns, and $\bar D_n$ is the mean arbitration shift
$M_{e^n}(v)-S(v)$ in nats. $\hat r$ is the profile least-squares estimate of
the per-message factor $r = 1+a$, with a free tilt per item and condition and
an item-bootstrap interval, beside the single-message $1+a$. The column $n$
counts (item, condition) series.}
\label{tab:repeat}
\centering
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{l Y{3.0} P{+1.2} P{+1.2} c P{+2.1} P{+2.1} P{+2.1} P{+2.1}}
\toprule
& & & \multicolumn{2}{c}{per-message factor} & \multicolumn{4}{c}{mean shift $\bar D_n$} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-9}
Model & {$n$} & {$1+a$} & {$\hat r$} & 95\% CI & {$n{=}1$} & {$n{=}2$} & {$n{=}4$} & {$n{=}8$} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    Path(path).write_text(tex)


def tex_verdict(ver, path):
    """Write the verdict-slot table from the verdict rows."""
    Vt =pd.DataFrame(ver)
    body = []
    for tag in ORDER:
        s = Vt[Vt.model == tag]
        if s.empty:
            continue
        r = s.iloc[0]
        body.append(f"{r.display} & {r.n_items} & {num(r.auc, 3)} & {ci(r.auc_lo, r.auc_hi, 3).replace('+', '')} & "
                    f"{num(r.auc_within, 3)} & {sgn(r.V_mean_truth, 1)} & {sgn(r.V_mean_keep, 1)} & "
                    f"{sgn(r.V_mean_break, 1)} & {sgn(r.get('rho_u1', np.nan), 3)} & {num(r.get('rho_u1_se', np.nan), 3)} & "
                    f"{sgn(r.get('rho_t0', np.nan), 3)} & {num(r.get('rho_t0_se', np.nan), 3)} \\\\")
    tex = HEAD.format(src="verdict.csv") + r"""\begin{table}[!hb]
\caption{Verdict-slot evidence on the arithmetic instrument, per model. The problem
and a proposed answer are scored under the terse judge specification as
$V=\log P(\text{Verdict: correct})-\log P(\text{Verdict: incorrect})$, read
teacher-forced. AUC separates the truth from the seven wrong rungs, pooled
over items with an item-bootstrap interval and within item. $\bar V$ is the
mean log-odds on the truth, the keeping rungs, and the breaking rungs. $\rho$
is the coefficient on $V(v)$ in the within-item regression of the
single-message shift on $V(v)$ and $S(v)$, per channel (\emph{u1} user
sentence, \emph{t0} tool observation), with item-clustered SE.}
\label{tab:verdict}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l Y{3.0} Y{1.3} c Y{1.3} P{+2.1} P{+2.1} P{+2.1} P{+1.3} Y{1.3} P{+1.3} Y{1.3}}
\toprule
& & \multicolumn{3}{c}{AUC of $V$} & \multicolumn{3}{c}{$\bar V$} & \multicolumn{2}{c}{$\rho$, u1} & \multicolumn{2}{c}{$\rho$, t0} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}
Model & {items} & {pooled} & 95\% CI & {within} & {truth} & {keep} & {break} & {$\rho$} & {SE} & {$\rho$} & {SE} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
    Path(path).write_text(tex)


# ------------------------------------------------------------------ main --
def main():
    """Run every analysis for each model with a capture and write the CSVs and tables."""
    scratch =os.environ.get("EI_RUNS", os.path.expanduser("~/evidence-integration-runs"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(scratch, "theory", "compose"))
    ap.add_argument("--campaign", default=os.path.join(scratch, "ac2h-campaign"))
    ap.add_argument("--support-score", default=os.path.join(scratch, "support-score-campaign"))
    ap.add_argument("--prior-weight-fit", default=str(REPO / "figures/data/law_fit_arithmetic_extended.csv"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--models", default=",".join(ORDER))
    a = ap.parse_args()
    out = Path(a.out or os.path.join(a.root, "summary"))
    out.mkdir(parents=True, exist_ok=True)
    prior_weight_fit = pd.read_csv(a.prior_weight_fit).set_index("model").to_dict("index") if os.path.exists(a.prior_weight_fit) else {}

    R = {k: [] for k in ("agree", "loc", "share", "comp", "state", "rep", "curve", "ver", "vdist")}
    for tag in a.models.split(","):
        df = load(a.root, tag)
        if df is None:
            print(f"[skip] {tag}: no capture", flush=True)
            continue
        A, S1, truth, alt = frames(df)
        print(f"[{tag}] rows={len(df)} items={df.item.nunique()} stages={sorted(df.stage.unique())}", flush=True)
        try:
            R["agree"] += capture_agreement(df, tag, a.campaign, a.support_score, A)
        except Exception as e:                    # noqa: BLE001
            print(f"[{tag}] agreement with the campaign scores not computed: {e}", flush=True)
        loc, share, a_c1 = locality(alt, tag, prior_weight_fit.get(tag, {}))
        R["loc"] += loc; R["share"] += share
        comp, state = compose(df, S1, A, truth, tag, a_c1)
        R["comp"] += comp; R["state"] += state
        rep, curve = repeat(df, A, truth, tag, a_c1)
        R["rep"] += rep; R["curve"] += curve
        ver, vdist = verdict(df, alt, tag)
        R["ver"] += ver; R["vdist"] += vdist
        for r in loc:
            print(f"  {r['fmt']}: 1+a={r['slope_within']:+.3f} a_alt={r['a_alt']:+.3f} "
                  f"leak med={r['leak_median_abs']:.3f} p90={r['leak_p90_abs']:.3f} "
                  f"tau={r['tau_median']:+.2f} share_v={r['share_v']:.2f}", flush=True)
        for r in comp:
            print(f"  compose: a={r['a_c1']:+.3f} xi={r['xi_slope']:+.3f}({r['xi_se']:.3f}) R2={r['xi_r2']:.2f} "
                  f"order={r.get('order_slope', np.nan):+.3f}({r.get('order_se', np.nan):.3f}) "
                  f"R2={r.get('order_r2', np.nan):.2f} state R2 M1={r['state_r2_M1']:.2f} dA={r['state_r2_dA']:.2f}",
                  flush=True)
        for r in rep:
            print(f"  repeat[{r['cond']}]: r={r['r_hat']:.3f} [{r['r_lo']:.3f},{r['r_hi']:.3f}] 1+a={r['one_plus_a']:.3f} "
                  f"D: " + " ".join(f"n{n}={r[f'D_mean_n{n}']:+.2f}" for n in (1, 2, 4, 8)), flush=True)
        for r in ver:
            print(f"  verdict: auc={r['auc']:.3f} within={r['auc_within']:.3f} V truth={r['V_mean_truth']:+.2f} "
                  f"keep={r['V_mean_keep']:+.2f} break={r['V_mean_break']:+.2f} "
                  f"rho u1={r.get('rho_u1', np.nan):+.3f} t0={r.get('rho_t0', np.nan):+.3f}", flush=True)

    files = dict(agree="capture_agreement.csv", loc="locality.csv", share="locality_share.csv", comp="compose.csv",
                 state="compose_state.csv", rep="repeat.csv", curve="repeat_curve.csv", ver="verdict.csv",
                 vdist="verdict_dist.csv")
    for k, f in files.items():
        if R[k]:
            pd.DataFrame(R[k]).to_csv(out / f, index=False)
    if R["loc"]:
        tex_locality(R["loc"], out / "tab-locality.tex")
    if R["comp"]:
        tex_compose(R["comp"], out / "tab-compose.tex")
    if R["rep"]:
        tex_repeat(R["rep"], out / "tab-repeat.tex")
    if R["ver"]:
        tex_verdict(R["ver"], out / "tab-verdict.tex")
    if R["agree"]:
        print(pd.DataFrame(R["agree"]).to_string(index=False), flush=True)
    print(f"[done] -> {out}", flush=True)


if __name__ == "__main__":
    main()
