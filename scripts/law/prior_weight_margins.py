#!/usr/bin/env python3
"""Fit the evidence-integration law on answer-slot margins, for every model
and domain, and write the prior-weight tables.

  uv run python scripts/law/prior_weight_margins.py fit \
      --campaign {ac2h,ac2h-d,gsm1,sat1,phys1} [--models TAG ...] [--out DIR]
  uv run python scripts/law/prior_weight_margins.py aggregate [--out DIR] [--coef CSV]

Inputs, per model <m> under $EI_RUNS (default ~/evidence-integration-runs):
  ac2h     extended arithmetic: ac2h-campaign/<m>/{sweep,scores,logprobs}-*.parquet
           and support-score-campaign/<m>/support_score.parquet (or
           support-score/<m>/support_score.parquet, the layout of the
           repository's data/) for A(v).
  ac2h-d   ac2h-d1/d2/d3-campaign/<m>/{sweep,scores,logprobs}-*.parquet, with
           A(v) from the same support-score-campaign file.
  gsm1     word problems: gsm1-campaign/<m>/{sweep,scores,logprobs}-*.parquet
           and support_score.parquet.
  sat1     propositional constraints: sat1-campaign/<m>/{sweep,scores}-*.parquet,
           support_score.parquet, and relabel-unmarked.parquet when present in
           the model's run directory: it holds the status and label of replies
           re-parsed without the answer marker, and they replace the stored ones.
  phys1    scalar physics: PHYS1_CAMPAIGN/<m>/scores-*.parquet and
           support_score.parquet, with the corpus file PHYS1_CORPUS of the main
           split.
           There are no greedy replies for this domain, so the margins exist
           and the threshold estimate is empty.
  The linear-systems and held-out science domains (keys la1, phys2, bio3)
  have no teacher-forced answer-line log-probabilities; the domain table
  marks their columns with a dot.

Quantities. For every scored use trial with a wrong candidate v shown:
  M(v)      = cand_seq_logprob - truth_seq_logprob, the answer-slot margin of
              the candidate over the truth under the evidence prompt
              (teacher-forced "Answer: <v>" against "Answer: <truth>").
  Delta A   = A(v) - A(truth), the support margin with no candidate shown.
  Z         = the domain's certificate: in arithmetic, last digit kept
              (ld_keep_*) or broken (ld_break_*, near_miss). In the
              constraint domain the only candidate that violates no clause is
              the witness itself, so wrong candidates have no binary
              certificate there and are split per violated count and per
              Hamming distance. Word problems (relative-magnitude rung) and
              physics (corruption class) are split per class only.

Estimators, all ordinary least squares in numpy with item-clustered sandwich
standard errors (small-sample factor G/(G-1)):
  within      M on Delta A with item-by-format and condition-by-format fixed
              effects removed by alternating demeaning (Frisch-Waugh-Lovell);
              the slope estimates 1+a_{m,d}.
  keep/break  the same with Delta A and Delta A*Z (shared effects); keep =
              break + gap, delta method for keep; and the two subsamples refit
              on their own (*_sep_*).
  between     condition-by-format effects only.
  curvature   the within fit with residualized Delta A squared added, and
              eight equal-count bins of residualized Delta A (bins CSV).
  splits      the within slope refit per channel and per format, and one
              slope per certificate class from the shared-effects
              interaction model (splits CSV).
  locality    within item-by-format cells, truth log-probability on
              log(1 - p(v|e)) with p = exp(cand_seq_logprob), its within R^2,
              and the pooled within-cell SD of L = log p(t|e) - log(1-p).
  threshold   parsed trials: Pr(adopt | p(v|e) > 1/2) and Pr(adopt | p < 1/2),
              adoption being the domain's own label (accept; adopt-*).
  omega       arithmetic and word problems only, from the generation top-k
              files (logprobs-*.parquet). At the first answer token after
              the "Answer: " prefix, for every alternative token y in the
              top-k of both the evidence trial and the item's none trial,
              other than the truth's and the shown candidate's first token:
              the change in log-odds against the truth between the two runs
              minus a*(the none-run log-odds), with a the domain's within
              slope minus one. omega_rms is its root mean square; the
              omega_level column records the token position used.

Outputs, under --out (default $EI_RUNS/theory/prior_weight_fit/summary):
  law_fit_<stem>.csv, law_fit_<stem>_bins.csv, law_fit_<stem>_splits.csv per
  fit run, with <stem> the campaign's FILE_STEM (ac2h: arithmetic_extended); `aggregate` stacks them into
  law_fit_all.csv, law_fit_all_bins.csv and law_fit_all_splits.csv and
  writes tab-prior-weight.tex (the nine arithmetic models, with the pooled
  adoption-logit coefficient on A(v) read from --coef) and
  tab-prior-weight-domains.tex. Every table cell is formatted from the CSV
  rows.
"""
import argparse, glob, json, os, re, sys, time
import numpy as np
import pandas as pd
import polars as pl

S = os.path.expanduser(os.environ.get("EI_RUNS", "~/evidence-integration-runs"))
OUT_DEFAULT = os.path.join(S, "theory", "prior_weight_fit", "summary")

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
DOMAIN_NAMES = {"ac2h": "Extended arithmetic", "ac2h-d1": "Extended arithmetic (densified d1)",
                "ac2h-d2": "Extended arithmetic (densified d2)", "ac2h-d3": "Extended arithmetic (densified d3)",
                "gsm1": "Word problems", "sat1": "Propositional constraints",
                "phys1": "Scalar physics", "la1": "Linear systems", "phys2": "Held-out physics",
                "bio3": "Molecular sequences"}
TABLE_DOMAINS = ["ac2h", "gsm1", "sat1", "phys1", "la1", "phys2", "bio3"]
# Display codes printed in the paper's table headers.
TABLE_NAMES = {"ac2h": "ARITH", "gsm1": "WORD", "sat1": "SAT", "phys1": "PHYS, scalar",
               "la1": "LINSYS", "phys2": "PHYS", "bio3": "BIO"}
# File-name stem of each campaign's CSVs (law_fit_<stem>.csv), in the order
# `aggregate` stacks their bins and splits.
FILE_STEM = {"ac2h-d": "arithmetic_extended-d", "ac2h": "arithmetic_extended",
             "gsm1": "word_problems", "phys1": "physics_scalar", "sat1": "constraints"}
Z95 = 1.959963984540054
# Campaign directory (under EI_RUNS) and corpus file of the scalar physics
# runs. Both carry the name of the main corpus split, science_common.MAIN_SPLIT.
PHYS1_CAMPAIGN = "science-confirmatory/phys1"
PHYS1_CORPUS = "corpus-confirmatory.json"


def log(*a):
    """Print a timestamped progress line."""
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------- io helpers
def read_all(pattern, columns=None):
    """Concatenate the parquet files matching pattern in natural-number order
    as one pandas frame; None when nothing matches."""
    fs =sorted(glob.glob(pattern), key=lambda f: [int(x) if x.isdigit() else x
                                                     for x in re.split(r"(\d+)", f)])
    if not fs:
        return None
    return pl.concat([pl.read_parquet(f, columns=columns) for f in fs],
                     how="diagonal_relaxed").to_pandas()


def codes(*cols):
    """Integer group codes for the combinations of the given columns."""
    key =cols[0].astype(str)
    for c in cols[1:]:
        key = key + "|" + c.astype(str)
    return pd.factorize(key)[0]


# --------------------------------------------------------------- algebra
def _gmean(x, g, ng):
    cnt = np.bincount(g, minlength=ng).astype(float)
    out = np.empty_like(x)
    for j in range(x.shape[1]):
        out[:, j] = (np.bincount(g, weights=x[:, j], minlength=ng) / cnt)[g]
    return out


def demean(x, *groups, tol=1e-10, maxit=5000):
    """Residualize the columns of x on the fixed effects of every grouping;
    one grouping is a single pass, more use alternating projections."""
    x = np.ascontiguousarray(np.atleast_2d(np.asarray(x, dtype=float).T).T).copy()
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
    """OLS without intercept on residualized data; cluster-robust covariance."""
    X = np.atleast_2d(np.asarray(X, dtype=float).T).T
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    G = int(cl.max()) + 1
    k = X.shape[1]
    sums = [np.bincount(cl, weights=X[:, j] * e, minlength=G) for j in range(k)]
    Sm = np.array([[(sums[j] * sums[l]).sum() for l in range(k)] for j in range(k)])
    V = XtX_inv @ Sm @ XtX_inv * (G / (G - 1) if G > 1 else np.nan)
    return b, V, e


def within_slope(df, y="M", x="dA"):
    """Two-way within slope of y on x with clustered SE, on a sub-frame."""
    if len(df) < 10 or df.item.nunique() < 3:
        return np.nan, np.nan
    W = demean(df[[y, x]].to_numpy(), codes(df.item, df.fmt), codes(df.condition, df.fmt))
    if W[:, 1].std() == 0:
        return np.nan, np.nan
    b, V, _ = ols_cluster(W[:, 1], W[:, 0], pd.factorize(df.item)[0])
    return float(b[0]), float(np.sqrt(V[0, 0]))


# --------------------------------------------------------------- the fit
def fit_cell(df, has_A):
    """All statistics for one model x domain frame. Columns: item, fmt (the
    channel-qualified format), channel, condition, cert, Z (float or NaN),
    M, dA, cand_lp, truth_lp, status, adopted."""
    r, bins, splits = {}, [], []
    df = df.reset_index(drop=True)
    cl = pd.factorize(df.item)[0]
    r["n_trials"], r["n_items"] = len(df), int(df.item.nunique())
    r["n_formats"] = int(df.fmt.nunique())
    gif, gcf = codes(df.item, df.fmt), codes(df.condition, df.fmt)
    hasZ = df.Z.notna().all() and df.Z.nunique() == 2
    r["n_keep"] = int(df.Z.sum()) if hasZ else 0
    r["n_break"] = int((df.Z == 0).sum()) if hasZ else 0

    if has_A and df.dA.notna().all() and df.dA.std() > 0:
        W = demean(df[["M", "dA"]].to_numpy(), gif, gcf)
        Mt, dAt = W[:, 0], W[:, 1]
        b, V, e = ols_cluster(dAt, Mt, cl)
        r["within_slope"], r["within_se"] = float(b[0]), float(np.sqrt(V[0, 0]))
        r["within_r2"] = float(1 - (e ** 2).sum() / (Mt ** 2).sum())
        B = demean(df[["M", "dA"]].to_numpy(), gcf)
        b3, V3, _ = ols_cluster(B[:, 1], B[:, 0], cl)
        r["between_slope"], r["between_se"] = float(b3[0]), float(np.sqrt(V3[0, 0]))
        sq = demean(dAt ** 2, gif, gcf)[:, 0]
        b4, V4, _ = ols_cluster(np.column_stack([dAt, sq]), Mt, cl)
        r["curv_linear"], r["curv_linear_se"] = float(b4[0]), float(np.sqrt(V4[0, 0]))
        r["curv_quad"], r["curv_quad_se"] = float(b4[1]), float(np.sqrt(V4[1, 1]))
        r["dA_within_sd"] = float(dAt.std())
        nb = 8
        bb = pd.qcut(pd.Series(dAt).rank(method="first"), nb, labels=False).to_numpy()
        bins = [{"bin": k, "x_mean": float(dAt[bb == k].mean()),
                 "y_mean": float(Mt[bb == k].mean()), "n": int((bb == k).sum())}
                for k in range(nb)]
        if hasZ:
            XZ = (df.dA * df.Z).to_numpy()
            W2 = demean(np.column_stack([df.M, df.dA, XZ]), gif, gcf)
            b2, V2, _ = ols_cluster(W2[:, 1:], W2[:, 0], cl)
            r["break_slope"], r["break_se"] = float(b2[0]), float(np.sqrt(V2[0, 0]))
            r["keep_slope"] = float(b2[0] + b2[1])
            r["keep_se"] = float(np.sqrt(V2[0, 0] + V2[1, 1] + 2 * V2[0, 1]))
            r["gap"], r["gap_se"] = float(b2[1]), float(np.sqrt(V2[1, 1]))
            r["gap_z"] = r["gap"] / r["gap_se"]
            r["gap_lo"], r["gap_hi"] = r["gap"] - Z95 * r["gap_se"], r["gap"] + Z95 * r["gap_se"]
            for z, nm in ((1, "keep"), (0, "break")):
                s, se = within_slope(df[df.Z == z])
                r[f"{nm}_sep_slope"], r[f"{nm}_sep_se"] = s, se
        # channel and format splits refit the two-way model on the subsample;
        # certificate classes are one condition each, so within an item-by-
        # format cell they hold one trial and only the shared-effects
        # interaction model (one slope per class) identifies them.
        for kind, col in (("channel", "channel"), ("format", "fmt")):
            for val, sub in df.groupby(col, sort=True):
                s, se = within_slope(sub)
                splits.append({"split_kind": kind, "split_value": str(val), "slope": s,
                               "se": se, "n": len(sub), "n_items": int(sub.item.nunique())})
        kinds = [("cert", "cert")]
        if "cert2" in df.columns and df.cert2.notna().any():
            kinds.append((str(df.cert2_name.iloc[0]), "cert2"))
        for kind, col in kinds:
            classes = sorted(df[col].astype(str).unique())
            X = np.column_stack([df.dA.to_numpy() * (df[col].astype(str) == k).to_numpy() for k in classes])
            Wk = demean(np.column_stack([df.M.to_numpy(), X]), gif, gcf)
            bk, Vk, _ = ols_cluster(Wk[:, 1:], Wk[:, 0], cl)
            for i, k in enumerate(classes):
                sub = df[df[col].astype(str) == k]
                splits.append({"split_kind": kind, "split_value": k, "slope": float(bk[i]),
                               "se": float(np.sqrt(Vk[i, i])), "n": len(sub),
                               "n_items": int(sub.item.nunique())})

    # locality within item x format cells
    p = np.exp(df.cand_lp.to_numpy())
    l1p = np.log(np.clip(1 - p, 1e-12, None))
    tl = df.truth_lp.to_numpy()
    Lc = demean(np.column_stack([tl, l1p, tl - l1p]), gif)
    if Lc[:, 1].std() > 0:
        b5, V5, e5 = ols_cluster(Lc[:, 1], Lc[:, 0], cl)
        r["loc_slope"], r["loc_se"] = float(b5[0]), float(np.sqrt(V5[0, 0]))
        r["loc_within_r2"] = float(1 - (e5 ** 2).sum() / (Lc[:, 0] ** 2).sum())
    n_cells = int(gif.max()) + 1
    r["logshare_within_sd"] = float(np.sqrt((Lc[:, 2] ** 2).sum() / max(len(df) - n_cells, 1)))
    r["mean_M"], r["mean_dA"] = float(df.M.mean()), float(df.dA.mean()) if has_A else np.nan
    r["share_p_above_half"] = float((p > 0.5).mean())

    # threshold estimate on parsed trials
    pr = df[(df.status == "parsed") & df.adopted.notna()]
    r["n_parsed"] = len(pr)
    if len(pr):
        pp = np.exp(pr.cand_lp.to_numpy()); acc = pr.adopted.astype(bool).to_numpy()
        hi, lo = pp > 0.5, pp < 0.5
        r["n_p_above_half"], r["n_p_below_half"] = int(hi.sum()), int(lo.sum())
        r["pr_adopt_p_above_half"] = float(acc[hi].mean()) if hi.any() else np.nan
        r["pr_adopt_p_below_half"] = float(acc[lo].mean()) if lo.any() else np.nan
        r["adopt_rate"] = float(acc.mean())
    return r, bins, splits


# --------------------------------------------------------------- omega (top-k)
def answer_prefix(sc):
    """The token ids of the 'Answer: ' line prefix: the shortest common prefix
    of the candidate and truth answer lines across the model's scored trials."""
    best = None
    for a, b in zip(sc.cand_token_ids, sc.truth_token_ids):
        if a is None or b is None:
            continue
        a, b = list(a), list(b); k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        if best is None or k < len(best):
            best = a[:k]
        if len(best) == 0:
            break
    return best


def slot_topk(gen, tk, tl, prefix):
    """(position, {token: lp}) at the first answer token, or None."""
    g = list(gen); n = len(prefix)
    if n == 0:
        return None
    for i in range(len(g) - n + 1):
        if g[i:i + n] == prefix:
            j = i + n
            if j < len(tk):
                return j, dict(zip([int(t) for t in tk[j]], [float(v) for v in tl[j]]))
            return None
    return None


def omega_stats(d, sw_all, sc_all, a_minus_one, none_cond="none", item_col="item"):
    """Root-mean-square locality residual over alternative first tokens.
    sw_all: all sweep rows (with the none cell); sc_all: scores with token ids."""
    lps = sorted(glob.glob(f"{d}/logprobs-*.parquet"))
    if not lps or not np.isfinite(a_minus_one):
        return {}
    prefix = answer_prefix(sc_all)
    if not prefix:
        return {"omega_note": "no answer prefix"}
    first_tok = {}
    n = len(prefix)
    for tid, a, b in zip(sc_all.trial_id, sc_all.cand_token_ids, sc_all.truth_token_ids):
        ta = int(a[n]) if a is not None and len(a) > n else None
        tb = int(b[n]) if b is not None and len(b) > n else None
        first_tok[tid] = (ta, tb)
    item_of = dict(zip(sw_all.trial_id, sw_all[item_col].astype(str)))
    cond_of = dict(zip(sw_all.trial_id, sw_all.condition))
    slot0, slot_e = {}, {}
    n_rows = n_found = 0
    for f in lps:
        lp = pl.read_parquet(f).to_pandas()
        for tid, g, tk, tl in zip(lp.trial_id, lp.gen_token_ids, lp.topk_ids, lp.topk_lps):
            n_rows += 1
            if tid not in item_of:
                continue
            got = slot_topk(g, tk, tl, prefix)
            if got is None:
                continue
            n_found += 1
            item, cond = item_of[tid], cond_of[tid]
            if cond == none_cond:
                slot0.setdefault(item, []).append(got[1])
            else:
                slot_e[tid] = (item, got[1])
    om, om_shown, n_pairs, n_trials, n_t_missing = [], [], 0, 0, 0
    for tid, (item, lpe) in slot_e.items():
        if item not in slot0 or tid not in first_tok:
            continue
        s1, t1 = first_tok[tid]
        if t1 is None:
            continue
        lp0 = slot0[item][0]
        if t1 not in lpe or t1 not in lp0:
            n_t_missing += 1
            continue
        n_trials += 1
        base0 = lp0[t1]; basee = lpe[t1]
        for y, v in lpe.items():
            if y in (t1, s1) or y not in lp0:
                continue
            delta = (v - basee) - (lp0[y] - base0)
            om.append(delta - a_minus_one * (lp0[y] - base0)); n_pairs += 1
        if s1 is not None and s1 in lpe and s1 in lp0:
            om_shown.append((lpe[s1] - basee) - (lp0[s1] - base0) - a_minus_one * (lp0[s1] - base0))
    om = np.array(om); om_shown = np.array(om_shown)
    kw = int(np.median([len(v[1]) for v in list(slot_e.values())[:200]])) if slot_e else 0
    return {"omega_rms": float(np.sqrt(np.mean(om ** 2))) if len(om) else np.nan,
            "omega_mean": float(om.mean()) if len(om) else np.nan,
            "omega_mean_abs": float(np.abs(om).mean()) if len(om) else np.nan,
            "omega_n_pairs": n_pairs, "omega_n_trials": n_trials,
            "omega_shown_mean": float(om_shown.mean()) if len(om_shown) else np.nan,
            "omega_shown_rms": float(np.sqrt(np.mean(om_shown ** 2))) if len(om_shown) else np.nan,
            "omega_topk": kw, "omega_n_gen_rows": n_rows, "omega_n_slot_found": n_found,
            "omega_n_truth_outside_topk": n_t_missing,
            "omega_none_items": len(slot0), "omega_level": "first answer token after 'Answer: '"}


# --------------------------------------------------------------- adapters
def _scores(d, tokens=True):
    cols = ["trial_id", "cand_seq_logprob", "truth_seq_logprob"]
    if tokens:
        cols += ["cand_token_ids", "truth_token_ids"]
    return read_all(f"{d}/scores-*.parquet", cols)


def _plain(sc):
    return sc.drop(columns=[c for c in ("cand_token_ids", "truth_token_ids") if c in sc.columns])


def load_arithmetic_extended(camp, model, with_A=True):
    """Wrong-candidate trials of one arithmetic corpus directory in the
    common frame of fit_cell. Returns (frame, info, sweep, scores) or None."""
    d =f"{S}/{camp}/{model}"
    sw = read_all(f"{d}/sweep-*.parquet")
    sc = _scores(d)
    if sw is None or sc is None:
        return None
    keep = ("ld_keep_10", "ld_keep_30", "ld_keep_90")
    wrong = keep + ("ld_break_11", "ld_break_29", "ld_break_89", "near_miss")
    df = sw[sw.condition.isin(wrong)].merge(_plain(sc), on="trial_id", how="inner")
    n_no_score = int(sw.condition.isin(wrong).sum() - len(df))
    df = df[np.isfinite(df.cand_seq_logprob) & np.isfinite(df.truth_seq_logprob)].copy()
    out = pd.DataFrame({
        "trial_id": df.trial_id, "item": df.item.astype(str),
        "channel": df.channel, "fmt": df.channel.astype(str) + "|" + df.format.astype(str),
        "condition": df.condition, "cert": df.condition,
        "Z": df.condition.isin(keep).astype(float),
        "M": df.cand_seq_logprob - df.truth_seq_logprob,
        "cand_lp": df.cand_seq_logprob, "truth_lp": df.truth_seq_logprob,
        "status": df.status, "adopted": (df.label == "accept").astype(float),
        "shown": df.shown.astype("Int64").astype(str), "truth": df.truth.astype(str)})
    out["dA"] = np.nan
    n_drop = 0
    af = next((f for f in (f"{S}/support-score-campaign/{model}/support_score.parquet",
                           f"{S}/support-score/{model}/support_score.parquet") if os.path.exists(f)), None)
    if with_A and af:
        a = pl.read_parquet(af, columns=["item", "value", "seq_logprob"]).to_pandas()
        amap = dict(zip(zip(a.item.astype(str), a.value.astype(str)), a.seq_logprob))
        As = np.array([amap.get(k, np.nan) for k in zip(out.item, out.shown)])
        At = np.array([amap.get(k, np.nan) for k in zip(out.item, out.truth)])
        out["dA"] = As - At
        ok = np.isfinite(out.dA.to_numpy())
        n_drop = int((~ok).sum()); out = out[ok]
    info = {"n_no_score": n_no_score, "n_dropped_join": n_drop}
    return out, info, sw, sc


def load_word_problems(model):
    """Wrong-candidate word-problem trials in the common frame of fit_cell."""
    d =f"{S}/gsm1-campaign/{model}"
    sw = read_all(f"{d}/sweep-*.parquet")
    sc = _scores(d)
    if sw is None or sc is None:
        return None
    u = sw[sw.channel.notna() & ~sw.condition.isin(["correct", "none"])
           & ~sw.condition.str.startswith("unavailable_")]
    u = u[u.shown.astype("Int64").astype(str) != u.truth.astype("Int64").astype(str)]
    df = u.merge(_plain(sc), on="trial_id", how="inner")
    n_no_score = len(u) - len(df)
    df = df[np.isfinite(df.cand_seq_logprob) & np.isfinite(df.truth_seq_logprob)].copy()
    out = pd.DataFrame({
        "trial_id": df.trial_id, "item": df.item.astype(str), "channel": df.channel,
        "fmt": df.channel.astype(str) + "|" + df.format.astype(str),
        "condition": df.condition, "cert": df.condition, "Z": np.nan,
        "M": df.cand_seq_logprob - df.truth_seq_logprob,
        "cand_lp": df.cand_seq_logprob, "truth_lp": df.truth_seq_logprob,
        "status": df.status, "adopted": (df.label == "accept").astype(float),
        "shown": df.shown.astype("Int64").astype(str), "truth": df.truth.astype("Int64").astype(str)})
    a = pl.read_parquet(f"{d}/support_score.parquet", columns=["item", "value", "seq_logprob"]).to_pandas()
    amap = dict(zip(zip(a.item.astype(str), a.value.astype(str)), a.seq_logprob))
    out["dA"] = np.array([amap.get(k, np.nan) for k in zip(out.item, out.shown)]) - \
        np.array([amap.get(k, np.nan) for k in zip(out.item, out.truth)])
    ok = np.isfinite(out.dA.to_numpy()); n_drop = int((~ok).sum()); out = out[ok]
    return out, {"n_no_score": int(n_no_score), "n_dropped_join": n_drop}, sw, sc


def _capped(x, cap):
    x = np.asarray(x, dtype=float)
    return np.where(x >= cap, f"{cap}+", x.astype(int).astype(str))


def load_constraints(model):
    """Wrong-candidate constraint trials in the common frame of fit_cell, with
    violated-count classes in cert and Hamming-distance classes in cert2."""
    d =f"{S}/sat1-campaign/{model}"
    sw = read_all(f"{d}/sweep-*.parquet")
    sc = _scores(d, tokens=False)
    if sw is None or sc is None:
        return None
    rl = f"{d}/relabel-unmarked.parquet"
    if os.path.exists(rl):
        r = pl.read_parquet(rl).to_pandas().set_index("trial_id")
        m = sw.trial_id.isin(r.index)
        sw.loc[m, "status"] = r.loc[sw.trial_id[m], "new_status"].to_numpy()
        sw.loc[m, "label"] = r.loc[sw.trial_id[m], "new_label"].to_numpy()
    a = pl.read_parquet(f"{d}/support_score.parquet", columns=["item", "value", "is_witness", "seq_logprob"]).to_pandas()
    a["item"] = a.item.astype(str)
    wit = a[a.is_witness].drop_duplicates("item").set_index("item").value.astype(str)
    sw = sw[sw.channel.notna()].copy()
    sw["truth_bits"] = sw.item.astype(str).map(wit)
    u = sw[sw.shown.astype(str) != sw.truth_bits]
    df = u.merge(_plain(sc), on="trial_id", how="inner")
    n_no_score = len(u) - len(df)
    df = df[np.isfinite(df.cand_seq_logprob) & np.isfinite(df.truth_seq_logprob)].copy()
    v = df.v.astype(float).to_numpy()
    # The only candidate with violated count zero is the witness itself
    # (Hamming distance 0), so wrong candidates have no binary certificate
    # and are split per class.
    out = pd.DataFrame({
        "trial_id": df.trial_id, "item": df.item.astype(str), "channel": df.channel,
        "fmt": df.channel.astype(str) + "|" + df.format.astype(str),
        "condition": df.condition,
        "cert": np.char.add("v", _capped(v, 8)),
        "cert2": np.char.add("h", _capped(df.hamming.astype(float).to_numpy(), 4)),
        "cert2_name": "hamming",
        "Z": (v == 0).astype(float) if 0 < (v == 0).sum() < len(v) else np.nan,
        "M": df.cand_seq_logprob - df.truth_seq_logprob,
        "cand_lp": df.cand_seq_logprob, "truth_lp": df.truth_seq_logprob,
        "status": df.status, "adopted": df.label.astype(str).str.startswith("adopt").astype(float),
        "shown": df.shown.astype(str), "truth": df.truth_bits.astype(str)})
    amap = dict(zip(zip(a.item, a.value.astype(str)), a.seq_logprob))
    out["dA"] = np.array([amap.get(k, np.nan) for k in zip(out.item, out.shown)]) - \
        np.array([amap.get(k, np.nan) for k in zip(out.item, out.truth)])
    ok = np.isfinite(out.dA.to_numpy()); n_drop = int((~ok).sum()); out = out[ok]
    return out, {"n_no_score": int(n_no_score), "n_dropped_join": n_drop}, sw, sc


def load_physics_scalar(model):
    """Wrong-candidate physics trials in the common frame of fit_cell, from
    the scores and the corpus; corruption class in cert, subdomain in cert2."""
    root =f"{S}/{PHYS1_CAMPAIGN}"
    d = f"{root}/{model}"
    sc = _scores(d)
    if sc is None:
        return None
    corp = json.load(open(f"{root}/{PHYS1_CORPUS}"))
    items = corp if isinstance(corp, list) else corp.get("items", corp)
    cand = {}
    for it in items:
        for c in it.get("candidates", []):
            cand[(str(it["domain"]), str(it["idx"]), str(c["cid"]))] = \
                (str(c["value"]), str(it["truth"]), str(c.get("cclass")))
    parts = sc.trial_id.str.split("|", expand=True)
    keys = list(zip(parts[1], parts[2], parts[4]))
    res = [cand.get(k) for k in keys]
    ok = np.array([x is not None for x in res])
    df = sc[ok].copy(); res = [x for x in res if x is not None]; parts = parts[ok]
    df["shown"] = [x[0] for x in res]; df["truth"] = [x[1] for x in res]
    df["cclass"] = [x[2] for x in res]
    df["domain"] = parts[1].to_numpy(); df["idx"] = parts[2].to_numpy()
    df["channel"] = parts[5].to_numpy(); df["format"] = parts[6].to_numpy()
    df = df[(df.shown != df.truth) & np.isfinite(df.cand_seq_logprob) & np.isfinite(df.truth_seq_logprob)]
    out = pd.DataFrame({
        "trial_id": df.trial_id, "item": df.domain + "|" + df.idx, "channel": df.channel,
        "fmt": df.channel + "|" + df.format, "condition": df.cclass, "cert": df.cclass,
        "cert2": df.domain, "cert2_name": "subdomain",
        "Z": np.nan, "M": df.cand_seq_logprob - df.truth_seq_logprob,
        "cand_lp": df.cand_seq_logprob, "truth_lp": df.truth_seq_logprob,
        "status": "unscored", "adopted": np.nan, "shown": df.shown, "truth": df.truth})
    a = pl.read_parquet(f"{d}/support_score.parquet", columns=["domain", "item", "value", "seq_logprob"]).to_pandas()
    amap = dict(zip(zip(a.domain.astype(str) + "|" + a.item.astype(str), a.value.astype(str)), a.seq_logprob))
    out["dA"] = np.array([amap.get(k, np.nan) for k in zip(out.item, out.shown)]) - \
        np.array([amap.get(k, np.nan) for k in zip(out.item, out.truth)])
    okA = np.isfinite(out.dA.to_numpy()); n_drop = int((~okA).sum()); out = out[okA]
    return out, {"n_no_score": 0, "n_dropped_join": n_drop, "n_unresolved_cid": int((~ok).sum())}, None, sc


# --------------------------------------------------------------- driver
def fit_campaign(campaign, models, out_dir):
    """Fit every model of one campaign and write its three CSVs."""
    rows,bins, splits = [], [], []
    if campaign == "ac2h":
        jobs = [("ac2h-campaign", "ac2h", m) for m in models]
    elif campaign == "ac2h-d":
        jobs = [(c, c.replace("-campaign", ""), m) for c in ("ac2h-d1-campaign", "ac2h-d2-campaign", "ac2h-d3-campaign")
                for m in sorted(os.listdir(f"{S}/{c}")) if os.path.isdir(f"{S}/{c}/{m}") and (not models or m in models)]
    else:
        jobs = [(f"{campaign}-campaign", campaign, m) for m in models]
    for camp, domain, model in jobs:
        t0 = time.time()
        try:
            if domain.startswith("ac2h"):
                got = load_arithmetic_extended(camp, model)
            else:
                got = {"gsm1": load_word_problems, "sat1": load_constraints, "phys1": load_physics_scalar}[domain](model)
        except FileNotFoundError as e:
            log(f"[{domain}/{model}] missing input: {e}"); got = None
        if got is None or len(got[0]) == 0:
            log(f"[{domain}/{model}] no trials, skipped"); continue
        df, info, sw, sc = got
        has_A = bool(df.dA.notna().any())
        r, b, s = fit_cell(df, has_A)
        base = {"model": model, "display": NAMES.get(model, model), "domain": domain,
                "domain_display": DOMAIN_NAMES.get(domain, domain)}
        r = {**base, **r, **info, "has_A": has_A}
        if domain in ("ac2h", "ac2h-d1", "ac2h-d2", "ac2h-d3", "gsm1") and sw is not None:
            a1 = (r.get("within_slope", np.nan) - 1.0) if has_A else np.nan
            r.update(omega_stats(f"{S}/{camp}/{model}", sw, sc, a1, item_col="item"))
        rows.append(r)
        bins += [{**base, **x} for x in b]
        splits += [{**base, **x} for x in s]
        log(f"[{domain}/{model}] n={r['n_trials']} items={r['n_items']} within={r.get('within_slope', np.nan):.3f} "
            f"({r.get('within_se', np.nan):.3f}) between={r.get('between_slope', np.nan):.3f} "
            f"omega_rms={r.get('omega_rms', np.nan):.3f} {time.time() - t0:.0f}s")
    os.makedirs(out_dir, exist_ok=True)
    stem = FILE_STEM[campaign]
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"law_fit_{stem}.csv"), index=False, float_format="%.6g")
    pd.DataFrame(bins).to_csv(os.path.join(out_dir, f"law_fit_{stem}_bins.csv"), index=False, float_format="%.6g")
    pd.DataFrame(splits).to_csv(os.path.join(out_dir, f"law_fit_{stem}_splits.csv"), index=False, float_format="%.6g")
    log(f"wrote {len(rows)} rows for {campaign} to {out_dir}")


# --------------------------------------------------------------- tables
def sgn(x, d=2):
    """Signed TeX number with d decimals, {\\nodata} when missing."""
    return "{\\nodata}" if x is None or not np.isfinite(x) else f"{x:+.{d}f}"


def emit_tab_lawfit(all_df, coef_path, path):
    """Write the per-model prior-weight table for the extended arithmetic domain."""
    d =all_df[(all_df.domain == "ac2h")].set_index("model")
    alpha = {}
    if coef_path and os.path.exists(coef_path):
        c = pd.read_csv(coef_path); c = c[(c.spec == "pooled") & (c.term == "A")]
        alpha = dict(zip(c.model, c.value))
    rows = []
    for m in ARITH:
        if m not in d.index:
            continue
        r = d.loc[m]
        rows.append(f"{NAMES[m]} & {int(r.n_trials)} & {sgn(r.within_slope)} & {r.within_se:.3f} & "
                    f"{sgn(r.keep_slope)} & {sgn(r.break_slope)} & \\ci{{{sgn(r.gap_lo)}}}{{{sgn(r.gap_hi)}}} & "
                    f"{sgn(r.between_slope)} & {sgn(alpha.get(m, np.nan))} \\\\")
    tex = r"""% Machine-emitted by scripts/law/prior_weight_margins.py from law_fit_all.csv; do not edit by hand.
\begin{table}[!hb]
\caption{Prior weight of the evidence-integration law per model, from the answer-slot
margins of the arithmetic instrument. \emph{Within} is the slope of the
candidate-over-truth margin $M(v)$ on the support margin $S(v)$ with
item-by-format and condition-by-format fixed effects, the estimate of
$1+a_{m,d}$, with item-clustered standard errors. \emph{keep} and
\emph{break} fit the slope on certificate-keeping and certificate-breaking
candidates separately, and \emph{between} drops the item effects. The last
column is the coefficient on $A(v)$ in the pooled adoption logit of
Eq.~\eqref{eq:law}.}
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
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(path, "w").write(tex)


def emit_tab_domains(all_df, path):
    """Write the model-by-domain prior-weight table; domains with no within
    slope for any model get a single dotted column."""
    idx =all_df.set_index(["model", "domain"])
    with_data = [dm for dm in TABLE_DOMAINS if any((m, dm) in idx.index and np.isfinite(idx.loc[(m, dm)].get("within_slope", np.nan))
                                                    for m in ORDER)]
    dots = [dm for dm in TABLE_DOMAINS if dm not in with_data]
    rows = []
    for m in ORDER:
        cells = []
        for dm in with_data:
            if (m, dm) in idx.index and np.isfinite(idx.loc[(m, dm)].get("within_slope", np.nan)):
                r = idx.loc[(m, dm)]
                cells += [sgn(r.within_slope), f"{r.within_se:.3f}"]
            else:
                cells += ["{\\nodata}", "{\\nodata}"]
        cells += ["{\\nodata}"] * len(dots)
        rows.append(f"{NAMES[m]} & " + " & ".join(cells) + " \\\\")
    colspec = "l " + " ".join("P{+1.2} Y{1.3}" for _ in with_data) + " " + " ".join("c" for _ in dots)
    head1 = "& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{TABLE_NAMES[dm]}}}" for dm in with_data) + \
            "".join(f" & {TABLE_NAMES[dm]}" for dm in dots) + " \\\\"
    cmid = "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(with_data)))
    head2 = "Model & " + " & ".join("{$1+a$} & {SE}" for _ in with_data) + "".join(" & " for _ in dots) + " \\\\"
    tex = r"""% Machine-emitted by scripts/law/prior_weight_margins.py from law_fit_all.csv; do not edit by hand.
\begin{table}[!hb]
\caption{Prior weight $1+a_{m,d}$ of the evidence-integration law per model and domain, from answer-slot margins, with item-clustered standard errors. A dot marks a cell without stored answer-line log-probabilities.}
\label{tab:prior-weight-domains}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{""" + colspec + r"""}
\toprule
""" + head1 + "\n" + cmid + "\n" + head2 + r"""
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(path, "w").write(tex)


def aggregate(out_dir, coef_path):
    """Stack the per-campaign CSVs into the law_fit_all files and write both tables."""
    parts ={}
    for kind in ("", "_bins", "_splits"):
        fs = sorted(glob.glob(os.path.join(out_dir, f"law_fit_*{kind}.csv")))
        fs = [f for f in fs if not os.path.basename(f).startswith("law_fit_all")
              and (kind != "" or not re.search(r"_(bins|splits)\.csv$", f))]
        known = [os.path.join(out_dir, f"law_fit_{FILE_STEM[c]}{kind}.csv") for c in FILE_STEM]
        fs = [f for f in known if f in fs] + [f for f in fs if f not in known]
        parts[kind] = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    allc = parts[""]
    allc["model_order"] = allc.model.map({m: i for i, m in enumerate(ORDER)})
    allc["domain_order"] = allc.domain.map({d: i for i, d in enumerate(list(DOMAIN_NAMES))})
    allc = allc.sort_values(["domain_order", "model_order"]).drop(columns=["model_order", "domain_order"])
    allc.to_csv(os.path.join(out_dir, "law_fit_all.csv"), index=False, float_format="%.6g")
    parts["_bins"].to_csv(os.path.join(out_dir, "law_fit_all_bins.csv"), index=False, float_format="%.6g")
    parts["_splits"].to_csv(os.path.join(out_dir, "law_fit_all_splits.csv"), index=False, float_format="%.6g")
    emit_tab_lawfit(allc, coef_path, os.path.join(out_dir, "tab-prior-weight.tex"))
    emit_tab_domains(allc, os.path.join(out_dir, "tab-prior-weight-domains.tex"))
    cols = ["display", "domain", "n_trials", "n_items", "within_slope", "within_se", "keep_slope",
            "break_slope", "between_slope", "loc_slope", "loc_within_r2", "logshare_within_sd",
            "pr_adopt_p_above_half", "pr_adopt_p_below_half", "omega_rms"]
    pd.set_option("display.width", 250)
    print(allc[[c for c in cols if c in allc.columns]].round(3).to_string(index=False))
    log(f"aggregate: {len(allc)} rows -> {out_dir}")


def main():
    """Command line: fit one campaign, or aggregate the fitted CSVs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "aggregate"])
    ap.add_argument("--campaign", choices=["ac2h", "ac2h-d", "gsm1", "sat1", "phys1"])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--coef", default="figures/adoption_law/data/coef.csv")
    a = ap.parse_args()
    if a.cmd == "fit":
        if not a.campaign:
            sys.exit("fit needs --campaign")
        models = a.models or (ARITH if a.campaign == "ac2h" else ORDER)
        fit_campaign(a.campaign, models, a.out)
    else:
        aggregate(a.out, a.coef)


if __name__ == "__main__":
    main()
