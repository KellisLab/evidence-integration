#!/usr/bin/env python3
"""Bounds on the linear-systems adoption fits for replies that hit the token
cap without an answer.

  .venv/bin/python scripts/robustness/linear_systems_nonterm_bounds.py \
      --la1 $EI_RUNS/la1-campaign --out OUTDIR [--workers 12] [--models tag ...]

Population and outcome. Rows come from cross_domain_fit.load_linear_systems.
A trial showing a wrong candidate is classed as
  adopt     parsed and labelled an adoption (trial_schema.ADOPT_WRONG),
  other     parsed and not an adoption,
  nonterm   not parsed and at the 2048-token cap,
  unread    not parsed below the cap (dropped from every fit).

Shares. Per model, channel and family (key `la1-f1`, `la1-f2`, `la1-in`), the
shares of the four classes over all wrong-candidate trials and over those on
frontier items, and the at-cap share over all use trials.

Fits. Per model and family (Z is the number of satisfied rows for F1, minus the
residual band for F2, minus the norm-gap rung for IN) and per model pooled over
the three families (family fixed effects, family-specific Z), on frontier items
and on all items, with the covariates of cross_domain_fit.design (format fixed
effects per channel, TOOL, comp, Z):
  conditional  parsed trials, y = adopt;
  upper        parsed and nonterm trials, nonterm counted as adoption;
  lower        parsed and nonterm trials, nonterm counted as non-adoption;
  multinomial  parsed and nonterm trials, other (baseline) / adopt / nonterm.
Binary fits are reported by maximum likelihood (cross_domain_fit._logit) and
by Firth's penalized likelihood, with LP separation flags. Intervals are
200-draw item-cluster percentile bootstraps (stratified by family in the pooled
fit), with the same draws for every variant of a cell so the bounds are paired.
The multinomial is maximum likelihood with a 1e-6 ridge, with separation of
each category against the baseline flagged.

Outputs (OUTDIR): shares.csv, fits.csv (one row per model x block x scope x
variant x term, with the per-family conditional estimate from the
--reported fit file beside it), sign_stability.csv (TOOL and comp per model x block x scope:
the signs across conditional / upper / lower and whether every interval
excludes zero), nonterm-bounds.json (all of the above).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "analysis"), str(REPO / "src"), str(REPO / "scripts")]
import cross_domain_fit as uf                                         # noqa: E402
from _logit_tools import firth_w, ml_paper_w, mnl_w, separation, unique_rows  # noqa: E402

N_BOOT = 200
SEED = 20261107
FORMS = ("la1-f1", "la1-f2", "la1-in")
TERMS = ("TOOL", "comp", "Z")
VARIANTS = ("conditional", "upper", "lower")


def shares(df: pl.DataFrame, tag: str) -> list[dict]:
    """Outcome-class and at-cap shares per population, family and channel."""
    out = []
    d = df.with_columns(
        cls=pl.when(pl.col("parsed") & pl.col("adopt")).then(pl.lit("adopt"))
        .when(pl.col("parsed")).then(pl.lit("other"))
        .when(pl.col("nonterm")).then(pl.lit("nonterm")).otherwise(pl.lit("unread")))
    for pop, sub in (("all_use_trials", d), ("wrong_all_items", d.filter(~pl.col("correct_arm"))),
                     ("wrong_frontier", d.filter(~pl.col("correct_arm") & pl.col("in_frontier")))):
        for form in ("all",) + FORMS:
            s1 = sub if form == "all" else sub.filter(pl.col("domain") == form)
            for ch in ("all", "USER", "TOOL"):
                s2 = s1 if ch == "all" else s1.filter(pl.col("channel") == ch)
                n = len(s2)
                cnt = dict(zip(*s2["cls"].value_counts().to_dict(as_series=False).values())) if n else {}
                rec = {"model": tag, "population": pop, "form": form, "channel": ch, "n": n}
                for c in ("adopt", "other", "nonterm", "unread"):
                    rec[f"share_{c}"] = round(cnt.get(c, 0) / n, 4) if n else None
                rec["share_at_cap_flag"] = round(float(s2["at_cap"].fill_null(False).mean()), 4) if n else None
                out.append(rec)
    return out


def _pct(D, j):
    v = D[:, j]
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None


def fit_cell(sub: pl.DataFrame, pooled: bool, rng) -> dict | None:
    """Fit every variant of one cell on the same rows and bootstrap draws.

    Returns None when fewer than 50 wrong-candidate rows are parsed or
    nonterminating. Bootstrap draws resample items within each family and
    enter the fits as row weights."""
    sub = sub.filter(~pl.col("correct_arm") & pl.col("c_axis").is_not_null()
                     & (pl.col("parsed") | pl.col("nonterm")))
    if len(sub) < 50:
        return None
    X, names = uf.design(sub, pooled)
    parsed = sub["parsed"].to_numpy()
    adopt = (sub["adopt"].to_numpy() & parsed).astype(float)
    nont = sub["nonterm"].to_numpy().astype(bool) & ~parsed
    Y = {"conditional": adopt[parsed], "upper": np.maximum(adopt, nont), "lower": adopt}
    rows = {"conditional": np.flatnonzero(parsed), "upper": np.arange(len(sub)),
            "lower": np.arange(len(sub))}
    keys = (sub["domain"] + "|" + sub["cluster"]).to_numpy()
    uniq = np.unique(keys)
    dom_of = np.array([k.split("|")[0] for k in uniq])
    inv = np.searchsorted(uniq, keys)
    picks = []
    for _ in range(N_BOOT):
        pk = []
        for d in np.unique(dom_of):
            pos = np.flatnonzero(dom_of == d)
            pk.append(pos[rng.choice(len(pos), len(pos))])
        cnt = np.bincount(np.concatenate(pk), minlength=len(uniq))
        picks.append(cnt[inv])                                   # row weight = times its item was drawn
    out = {"n_rows_parsed": int(parsed.sum()), "n_nonterm": int(nont.sum()),
           "n_clusters": len(uniq), "names": names, "variants": {}}
    for v in VARIANTS:
        r = rows[v]
        Xv, yv = X[r], Y[v]
        rec = {"n": len(r), "rate": float(yv.mean()) if len(r) else None}
        if len(r) < 50 or yv.min() == yv.max():
            rec["note"] = "too few rows or constant outcome"
            out["variants"][v] = rec
            continue
        Xu, yu, inv_u, cnt_u = unique_rows(Xv, yv)
        b_ml = ml_paper_w(Xu, yu, cnt_u)[0]
        sep = separation(Xu, yu, names)
        b_f, fi = firth_w(Xu, yu, cnt_u)
        Dm, Df = [], []
        for row_w in picks:
            w = np.bincount(inv_u, weights=row_w[r].astype(float), minlength=len(yu))
            yy = yu[w > 0]
            if yy.min() == yy.max():
                continue
            Dm.append(ml_paper_w(Xu, yu, w)[0])
            bf, fii = firth_w(Xu, yu, w, b0=b_f)
            Df.append(bf if fii["converged"] else np.full_like(bf, np.nan))
        Dm, Df = np.array(Dm), np.array(Df)
        rec.update({"separation": sep["separation"], "infinite_ml": sep["infinite"],
                    "rank_deficient": sep.get("rank_deficient", False),
                    "collinear": sep.get("collinear", []),
                    "firth_converged": fi["converged"], "n_boot_ok": len(Dm),
                    "coef": {nm: {"ml": float(b_ml[j]), "ml_ci95": _pct(Dm, j),
                                  "firth": float(b_f[j]), "firth_ci95": _pct(Df, j),
                                  "infinite_ml": sep["infinite"].get(nm, "")}
                             for j, nm in enumerate(names) if not nm.startswith("fmt:") and nm != "const"}})
        out["variants"][v] = rec
    # multinomial: other (0) / adopt (1) / nonterm (2)
    cat = np.where(nont, 2, np.where(adopt == 1, 1, 0))
    Ym = np.eye(3)[cat]
    rec = {"n": len(cat), "counts": [int((cat == k).sum()) for k in range(3)]}
    if (Ym.sum(0) > 0).all():
        Xm, cu, inv_m, cnt_m = unique_rows(X, cat.astype(float))
        Ymu = np.eye(3)[cu.astype(int)]
        B, info = mnl_w(Xm, Ymu, cnt_m)
        sep_nt = separation(*unique_rows(X[cat != 1], (cat[cat != 1] == 2).astype(float))[:2], names)
        sep_ad = separation(*unique_rows(X[cat != 2], (cat[cat != 2] == 1).astype(float))[:2], names)
        Dm = []
        for row_w in picks:
            w = np.bincount(inv_m, weights=row_w.astype(float), minlength=len(cu))
            if not ((w[:, None] * Ymu).sum(0) > 0).all():
                continue
            Dm.append(mnl_w(Xm, Ymu, w)[0])
        Dm = np.array(Dm)
        rec.update({"converged": info["converged"],
                    "separation_adopt_vs_other": sep_ad["separation"],
                    "separation_nonterm_vs_other": sep_nt["separation"],
                    "infinite_nonterm_vs_other": sep_nt["infinite"],
                    "coef": {f"{nm}|{lab}": {"est": float(B[j, k]),
                                             "ci95": _pct(Dm[:, :, k], j) if len(Dm) else None}
                             for k, lab in enumerate(("adopt", "nonterm"))
                             for j, nm in enumerate(names)
                             if not nm.startswith("fmt:") and nm != "const"}})
    else:
        rec["note"] = "a category is empty: multinomial not fitted"
    out["multinomial"] = rec
    return out


def y_const(y, r, w):
    """True if the rows `r` with positive weight have no outcome variation."""
    yy = y[w[r] > 0]
    return yy.size == 0 or yy.min() == yy.max()


def run_model(args):
    """Shares and all fit cells for one (model tag, run directory) pair."""
    tag, d = args
    t0 = time.time()
    df, _ = uf.load_linear_systems(Path(d))
    rng = np.random.default_rng([SEED, sum(map(ord, tag))])
    rec = {"model": tag, "shares": shares(df, tag), "cells": {}}
    for scope, sub in (("frontier", df.filter(pl.col("in_frontier"))), ("all_items", df)):
        for form in FORMS:
            rec["cells"][f"{form}|{scope}"] = fit_cell(sub.filter(pl.col("domain") == form), False, rng)
        rec["cells"][f"la1-pooled|{scope}"] = fit_cell(sub, True, rng)
    rec["seconds"] = round(time.time() - t0, 1)
    print(f"[done] {tag} {rec['seconds']}s", flush=True)
    return rec


def main():
    """Fit every model directory under --la1 in parallel and write the outputs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--la1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--reported", default=str(REPO / "tables/cross_domain/cross-domain-fit.json"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.la1)
    dirs = sorted(p for p in root.iterdir() if p.is_dir())
    jobs = [(p.name, str(p)) for p in dirs if not a.models or p.name in a.models]
    with get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:   # polars is not fork-safe
        recs = pool.map(run_model, jobs)
    reported = json.load(open(a.reported))["models"]
    share_rows = [r for m in recs for r in m["shares"]]
    fit_rows, stab_rows = [], []
    for m in recs:
        tag = m["model"]
        for ck, c in m["cells"].items():
            block, scope = ck.split("|")
            if c is None:
                continue
            cm = {}
            if block != "la1-pooled":
                cm = ((reported.get(tag, {}).get("domains", {}).get(block) or {})
                      .get("fit_frontier" if scope == "frontier" else "fit_all_items") or {}).get("coef") or {}
            for v, vr in c["variants"].items():
                for nm, cc in (vr.get("coef") or {}).items():
                    fit_rows.append({
                        "model": tag, "block": block, "scope": scope, "variant": v, "term": nm,
                        "n": vr["n"], "rate": round(vr["rate"], 4), "separation": vr["separation"],
                        "infinite_ml": cc["infinite_ml"], "ml_est": cc["ml"],
                        "ml_lo": (cc["ml_ci95"] or [None, None])[0], "ml_hi": (cc["ml_ci95"] or [None, None])[1],
                        "firth_est": cc["firth"], "firth_lo": (cc["firth_ci95"] or [None, None])[0],
                        "firth_hi": (cc["firth_ci95"] or [None, None])[1],
                        "reported_est": (cm.get(nm) or {}).get("est") if v == "conditional" else None})
            mn = c.get("multinomial") or {}
            for nm, cc in (mn.get("coef") or {}).items():
                fit_rows.append({
                    "model": tag, "block": block, "scope": scope, "variant": "multinomial", "term": nm,
                    "n": mn["n"], "rate": None,
                    "separation": f"adopt:{mn['separation_adopt_vs_other']};nonterm:{mn['separation_nonterm_vs_other']}",
                    "infinite_ml": mn["infinite_nonterm_vs_other"].get(nm.split("|")[0], "") if nm.endswith("nonterm") else "",
                    "ml_est": cc["est"], "ml_lo": (cc["ci95"] or [None, None])[0],
                    "ml_hi": (cc["ci95"] or [None, None])[1], "firth_est": None, "firth_lo": None,
                    "firth_hi": None, "reported_est": None})
            for term in ("TOOL", "comp"):
                rec = {"model": tag, "block": block, "scope": scope, "term": term,
                       "n_parsed": c["n_rows_parsed"], "n_nonterm": c["n_nonterm"]}
                for est in ("ml", "firth"):
                    sg, excl = [], []
                    for v in VARIANTS:
                        cc = ((c["variants"].get(v) or {}).get("coef") or {}).get(term)
                        if not cc:
                            sg.append(None); excl.append(None)
                            continue
                        x, ci = cc[est], cc[f"{est}_ci95"]
                        vr = c["variants"][v]
                        if (not np.isfinite(x) or cc["infinite_ml"] == "+-"
                                or term in (vr.get("collinear") or [])
                                or (ci is not None and ci[1] - ci[0] < 1e-6)):
                            # not estimable: collinear, a contrast of two saturated
                            # cells (infinite both ways), or a degenerate bootstrap
                            rec[f"{est}_{v}"] = None
                            rec.setdefault("not_estimable", []).append(v)
                            sg.append(None); excl.append(None)
                            continue
                        rec[f"{est}_{v}"] = round(x, 3)
                        rec[f"{est}_{v}_ci"] = None if ci is None else [round(ci[0], 3), round(ci[1], 3)]
                        sg.append(int(np.sign(x)))
                        excl.append(None if ci is None else bool(ci[0] > 0 or ci[1] < 0))
                    if None in sg:
                        rec[f"{est}_sign_stable"] = None          # not estimable in some variant
                        rec[f"{est}_all_ci_exclude_0_same_sign"] = None
                    else:
                        rec[f"{est}_sign_stable"] = len(set(sg)) == 1
                        rec[f"{est}_all_ci_exclude_0_same_sign"] = rec[f"{est}_sign_stable"] and all(excl)
                if "not_estimable" in rec:
                    rec["not_estimable"] = ";".join(sorted(set(rec["not_estimable"])))
                rec["infinite_ml_any_variant"] = ";".join(
                    f"{v}:{(c['variants'].get(v) or {}).get('infinite_ml', {}).get(term, '')}"
                    for v in VARIANTS if (c["variants"].get(v) or {}).get("infinite_ml", {}).get(term))
                stab_rows.append(rec)
    for name, rows in (("shares.csv", share_rows), ("fits.csv", fit_rows), ("sign_stability.csv", stab_rows)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    (out / "nonterm-bounds.json").write_text(json.dumps(
        {"n_boot": N_BOOT, "seed": SEED,
         "models": {m["model"]: m for m in recs}}, indent=1, default=float))
    print(f"[ok] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
