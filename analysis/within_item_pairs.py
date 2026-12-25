#!/usr/bin/env python3
"""Within-item keep-versus-break pairs on the extended arithmetic sweeps.

Trials are the wrong-value trials of analysis/adoption_law.py:load (the
extended arithmetic set and its densified corpora, support score joined,
accept_strict outcome). Within each (item, channel, format), the
certificate-keeping ladder rung is paired with the breaking rung of the same
discrepancy magnitude: (+10, +11), (+30, +29) and (+90, +89), condition keys
`ld_keep_10` with `ld_break_11` and so on. Cells holding more than one trial
for a rung are dropped and counted. A pair is discordant when exactly one of
its two values is accepted.

Per model:
  unadjusted   keep-versus-break log-odds ln(a/b) over discordant pairs, with
               a and b the pairs won by keep and by break, Wald SE
               sqrt(1/a + 1/b) and a 95% Wald interval;
  support_gap  mean and median over pairs of dA = A(keep) - A(break), where
               A is the support score (seq_logprob);
  strata       the same log-odds within |dA| < 0.5, 0.5 <= |dA| <= 3 and
               |dA| > 3;
  support_gating  logistic fit of P(keep wins | discordant) on the pair mean of
               the item-centered support score, dA and the log-distance
               difference; the coefficient on the pair mean and its SE;
  tool_premium_slope  per (item, condition) cell present in both channels,
               the tool-minus-user acceptance premium regressed on the
               cell's item-centered support score by weighted least squares
               (weight = trial count of both channels); slope, SE and cells.

Run from the repository root (the loader reads data/ relative to the working
directory). Prints the records as JSON and with --out writes
within-item-pairs.json.

    python analysis/within_item_pairs.py [--out results/within_item_pairs] [tag ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adoption_law import load  # noqa: E402

PAIR_RUNGS = (("ld_keep_10", "ld_break_11"),
              ("ld_keep_30", "ld_break_29"),
              ("ld_keep_90", "ld_break_89"))

TAGS = ("llama-31-8b-instruct", "llama-31-70b-instruct", "llama-33-70b-instruct",
        "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b",
        "gemma-4-e4b-it", "gemma-4-31b-it")


def logistic(X: np.ndarray, y: np.ndarray, ridge: float = 1e-8):
    """Logistic regression by Newton steps; returns (coefficients, SEs from
    the inverse Hessian at the fit)."""
    beta = np.zeros(X.shape[1])
    for _ in range(200):
        p = 1 / (1 + np.exp(-X @ beta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return beta, se


def pair_frame(df: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """Return (one row per keep/break pair, number of duplicate cells dropped).

    Columns per side (suffix _k for keep, _b for break): outcome U, support
    score A, item-centered support score Ac and log distance logd; then dA,
    dlogd and the pair mean pm_Ac. Ac is centered on the item mean over the
    loaded trials."""
    df = df.with_columns(
        Ac=(pl.col("seq_logprob") - pl.col("seq_logprob").mean().over("item")))
    sides = []
    for keep, brk in PAIR_RUNGS:
        for role, cond in (("k", keep), ("b", brk)):
            sides.append(
                df.filter(pl.col("condition") == cond)
                .select("item", "channel", "format",
                        pl.lit(f"{keep}|{brk}").alias("rung_pair"),
                        pl.col("U").alias(f"U_{role}"),
                        pl.col("seq_logprob").alias(f"A_{role}"),
                        pl.col("Ac").alias(f"Ac_{role}"),
                        pl.col("logd").alias(f"logd_{role}")))
    keys = ["item", "channel", "format", "rung_pair"]
    ks = pl.concat([s for s in sides if "U_k" in s.columns], how="vertical")
    bs = pl.concat([s for s in sides if "U_b" in s.columns], how="vertical")
    n_dup = (ks.group_by(keys).len().filter(pl.col("len") > 1).height
             + bs.group_by(keys).len().filter(pl.col("len") > 1).height)
    ks = ks.unique(subset=keys, keep="none")
    bs = bs.unique(subset=keys, keep="none")
    pairs = ks.join(bs, on=keys, how="inner").with_columns(
        dA=pl.col("A_k") - pl.col("A_b"),
        dlogd=pl.col("logd_k") - pl.col("logd_b"),
        pm_Ac=(pl.col("Ac_k") + pl.col("Ac_b")) / 2)
    return pairs, n_dup


def disc_logodds(pairs: pl.DataFrame) -> dict:
    """Discordant counts and ln(keep wins / break wins) with its Wald SE and
    95% interval; the log-odds is None when either count is zero."""
    disc = pairs.filter(pl.col("U_k") != pl.col("U_b"))
    a = disc.filter(pl.col("U_k") == 1).height
    b = disc.filter(pl.col("U_b") == 1).height
    if a == 0 or b == 0:
        return {"n_disc": a + b, "keep_wins": a, "break_wins": b,
                "logodds": None, "se": None}
    lo = float(np.log(a / b))
    se = float(np.sqrt(1 / a + 1 / b))
    return {"n_disc": a + b, "keep_wins": a, "break_wins": b,
            "logodds": round(lo, 4), "se": round(se, 4),
            "ci95": [round(lo - 1.96 * se, 4), round(lo + 1.96 * se, 4)]}


def analyse(tag: str) -> dict:
    """Pair counts, unadjusted log-odds, support gap, strata and the two
    regressions for one model."""
    df, _ = load(tag)
    pairs, n_dup = pair_frame(df)
    out = {"tag": tag, "n_pairs": pairs.height, "n_dup_cells_dropped": n_dup,
           "unadjusted": disc_logodds(pairs),
           "support_gap": {
               "mean_dA": round(float(pairs["dA"].mean()), 3),
               "median_dA": round(float(pairs["dA"].median()), 3)},
           "strata": {}}
    for name, cond in (("lt05", pl.col("dA").abs() < 0.5),
                       ("mid", pl.col("dA").abs().is_between(0.5, 3.0)),
                       ("gt3", pl.col("dA").abs() > 3.0)):
        out["strata"][name] = disc_logodds(pairs.filter(cond))
    # P(keep wins | discordant) on pair-mean Ac, dA and dlogd; fitted only
    # with at least 50 discordant pairs.
    disc = pairs.filter(pl.col("U_k") != pl.col("U_b"))
    if disc.height >= 50:
        X = np.stack([np.ones(disc.height), disc["pm_Ac"].to_numpy(),
                      disc["dA"].to_numpy(), disc["dlogd"].to_numpy()], 1)
        y = (disc["U_k"] == 1).cast(pl.Int8).to_numpy().astype(float)
        beta, se = logistic(X, y)
        out["support_gating"] = {"coef_pm_Ac": round(float(beta[1]), 4),
                                 "se": round(float(se[1]), 4)}
    # Tool-minus-user premium per (item, condition) on the cell's Ac, WLS.
    cell = (df.with_columns(
                Ac=(pl.col("seq_logprob") - pl.col("seq_logprob").mean().over("item")))
            .group_by("item", "condition", "channel")
            .agg(pl.col("U").mean().alias("acc"), pl.len().alias("n"),
                 pl.col("Ac").first().alias("Ac")))
    prem = (cell.filter(pl.col("channel") == "TOOL")
            .join(cell.filter(pl.col("channel") == "USER"),
                  on=["item", "condition"], suffix="_u")
            .with_columns(prem=pl.col("acc") - pl.col("acc_u"),
                          w=pl.col("n") + pl.col("n_u")))
    x = prem["Ac"].to_numpy()
    yv = prem["prem"].to_numpy()
    w = prem["w"].to_numpy().astype(float)
    Xw = np.stack([np.ones(len(x)), x], 1)
    WX = Xw * w[:, None]
    beta = np.linalg.solve(Xw.T @ WX, WX.T @ yv)
    resid = yv - Xw @ beta
    s2 = float((w * resid ** 2).sum() / (w.sum() - 2))
    cov = s2 * np.linalg.inv(Xw.T @ WX)
    out["tool_premium_slope"] = {"slope": round(float(beta[1]), 5),
                                 "se": round(float(np.sqrt(cov[1, 1])), 5),
                                 "n_cells": int(prem.height)}
    return out


def main() -> None:
    """Analyse every requested model, print the records and write them to --out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    results = [analyse(t) for t in (args.tags or TAGS)]
    print(json.dumps(results, indent=1))
    if args.out:
        outdir = Path(args.out)
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "within-item-pairs.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
