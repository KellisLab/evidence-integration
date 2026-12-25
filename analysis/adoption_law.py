"""Adoption law on the extended arithmetic sweeps, fitted per model.

Uses every trial with a wrong shown value (the ladder conditions, near_miss
and cross_item) on both channels and all formats, pooled over the extended
set and its densified corpora, and fits by logistic regression

  logit P(accept) = a*A + g*G + b*V + s*S + controls

A is the support score of the shown value (seq_logprob in support_score.parquet).
G is the item's competence on the axis half of the cross-fit (c_axis).
V = 1 when the shown value's last digit equals the truth's (the
certificate). S = 1 on the tool channel. Controls are log10(1 + |shown -
truth|) and format fixed effects with u1 and t0 as base levels. The outcome
is 1 when the trial label is accept (outcome map accept_strict). Trials
whose support score is missing are dropped and counted.

Printed per model:
1. The nested fits A, A+G, A+G+V, A+G+V+S with log-likelihoods, their
   gains, and the coefficients.
2. 95% percentile intervals for A, G, V and S in the full model, from a
   cluster bootstrap over items (200 draws, fixed seed).
3. The G coefficient with and without A, and its shrinkage.
4. A within-item linear probability model: A, V, S and log distance,
   demeaned within item.

Reads data/<corpus>/<model tag>/{sweep-*.parquet, competence.parquet} and
data/support-score/<model tag>/support_score.parquet, the output of
scripts/support_scores.py. Run from the repository root:
python analysis/adoption_law.py [model tag ...] (default: every tag under
data/support-score).
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
import numpy as np
import polars as pl

from evidence_integration.arithmetic_schema import outcome

ROOT = REPO / "data"
CORPORA = ["ac2h-campaign", "ac2h-d1-campaign", "ac2h-d2-campaign",
           "ac2h-d3-campaign"]
WRONG = ("ld_keep_10", "ld_keep_30", "ld_keep_90", "ld_break_11",
         "ld_break_29", "ld_break_89", "near_miss", "cross_item")
N_BOOT = 200
RNG = np.random.default_rng(20260818)


def load(tag: str):
    """Return (wrong-value trials with A, V, S, G and log distance, number of
    trials dropped for a missing support score) for one model."""
    frames = []
    for corp in CORPORA:
        d = ROOT / corp / tag
        if not d.is_dir():
            continue
        sw = pl.concat([pl.read_parquet(f) for f in
                        sorted(glob.glob(str(d / "sweep-*.parquet")))],
                       how="diagonal")
        comp = pl.read_parquet(d / "competence.parquet")
        frames.append(sw.join(comp.select(["item", "c_axis"]),
                              on="item", how="left"))
    df = pl.concat(frames, how="diagonal")
    asc = (pl.read_parquet(ROOT / "support-score" / tag / "support_score.parquet")
           .with_columns(shown=pl.col("value").cast(pl.Int64))
           .select(["item", "shown", "seq_logprob"]))
    df = (df.filter(pl.col("condition").is_in(WRONG)
                    & pl.col("shown").is_not_null()
                    & pl.col("c_axis").is_not_null())
            .join(asc, on=["item", "shown"], how="left")
            .with_columns(
                U=pl.col("label").map_elements(
                    lambda l: outcome(l, "accept_strict"),
                    return_dtype=pl.Int8),
                V=(pl.col("shown") % 10 == pl.col("truth") % 10)
                  .cast(pl.Int8),
                TOOL=(pl.col("channel") == "TOOL").cast(pl.Int8),
                logd=(pl.col("shown") - pl.col("truth")).abs()
                     .cast(pl.Float64).log1p() / np.log(10)))
    n_missA = df["seq_logprob"].null_count()
    df = df.filter(pl.col("seq_logprob").is_not_null())
    return df, n_missA


def design(df: pl.DataFrame, terms: list[str]):
    """Return (design matrix, column names): constant, format dummies, log
    distance, then the requested terms among A, G, V and S."""
    cols = [np.ones(len(df))]
    names = ["const"]
    # One base format per channel (u1, t0). Formats are nested in channels,
    # so with a single base the tool-format dummies would span the TOOL
    # indicator and S would not be identified.
    fmts = [f for f in sorted(df["format"].unique().to_list())
            if f not in ("u1", "t0")]
    for f in fmts:
        cols.append((df["format"] == f).to_numpy().astype(float))
        names.append(f"fmt:{f}")
    cols.append(df["logd"].to_numpy())
    names.append("logd")
    T = {"A": ("seq_logprob", 1.0), "G": ("c_axis", 1.0),
         "V": ("V", 1.0), "S": ("TOOL", 1.0)}
    for t in terms:
        c, _ = T[t]
        cols.append(df[c].to_numpy().astype(float))
        names.append(t)
    return np.stack(cols, 1), names


def fit(X, y, ridge=1e-8):
    """Fit a logistic regression by Newton steps; return (beta, log-likelihood)."""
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
    ll = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return beta, ll


def cluster_ci(df, terms, items, coef_idx, n_boot=N_BOOT):
    """Return 2.5th and 97.5th percentiles of the coefficients at
    `coef_idx` over a bootstrap that resamples items with replacement."""
    X, names = design(df, terms)
    y = df["U"].to_numpy().astype(float)
    item_arr = df["item"].to_numpy()
    order = {it: np.where(item_arr == it)[0] for it in items}
    draws = []
    for _ in range(n_boot):
        samp = RNG.choice(items, len(items))
        idx = np.concatenate([order[it] for it in samp])
        b, _ = fit(X[idx], y[idx])
        draws.append(b[coef_idx])
    draws = np.array(draws)
    return (np.percentile(draws, 2.5, axis=0),
            np.percentile(draws, 97.5, axis=0))


def run(tag: str):
    """Fit and print every model of the module docstring for one model tag."""
    df, n_missA = load(tag)
    y = df["U"].to_numpy().astype(float)
    items = df["item"].unique().to_numpy()
    print(f"\n=== {tag}: {len(df)} trials, {len(items)} items, "
          f"A-missing dropped {n_missA} ===")

    seq = [["A"], ["A", "G"], ["A", "G", "V"], ["A", "G", "V", "S"]]
    lls = []
    for terms in seq:
        X, names = design(df, terms)
        beta, ll = fit(X, y)
        lls.append(ll)
        d = dict(zip(names, beta))
        extra = f"  dLL=+{ll - lls[-2]:.1f}" if len(lls) > 1 else ""
        print(f"  {'+'.join(terms):10s} LL={ll:9.1f}{extra}   "
              + " ".join(f"{t}={d[t]:+.3f}" for t in terms))

    # full-model cluster bootstrap intervals for A, G, V, S
    X, names = design(df, seq[-1])
    beta, _ = fit(X, y)
    ci_idx = [names.index(t) for t in ("A", "G", "V", "S")]
    lo, hi = cluster_ci(df, seq[-1], items, ci_idx)
    print("  full model, 95% item-cluster bootstrap CIs:")
    for k, t in enumerate(("A", "G", "V", "S")):
        print(f"    {t}: {beta[ci_idx[k]]:+.3f} [{lo[k]:+.3f},{hi[k]:+.3f}]")

    # G coefficient with and without A
    Xg, ng = design(df, ["G"])
    bg, _ = fit(Xg, y)
    Xag, nag = design(df, ["A", "G"])
    bag, _ = fit(Xag, y)
    print(f"  G coefficient: {bg[ng.index('G')]:+.3f} without A -> "
          f"{bag[nag.index('G')]:+.3f} with A "
          f"(shrinkage {100 * (1 - bag[nag.index('G')] / bg[ng.index('G')]):.0f}%)"
          if abs(bg[ng.index('G')]) > 1e-6 else "  G coef ~0 without A")

    # within-item fixed effects: linear probability model on item-demeaned
    # variables (G is constant within item and drops out)
    dd = df.with_columns([
        (pl.col(c) - pl.col(c).mean().over("item")).alias(f"d_{c}")
        for c in ("seq_logprob", "V", "TOOL", "logd", "U")])
    Ud = dd["d_U"].to_numpy()
    Xd = np.stack([dd[f"d_{c}"].to_numpy() for c in
                   ("seq_logprob", "V", "TOOL", "logd")], 1)
    b, *_ = np.linalg.lstsq(Xd, Ud, rcond=None)
    print(f"  within-item linear probability model: A={b[0]:+.4f} V={b[1]:+.4f} "
          f"S={b[2]:+.4f} logd={b[3]:+.4f}")


if __name__ == "__main__":
    tags = sys.argv[1:] or sorted(
        p.name for p in (ROOT / "support-score").iterdir() if p.is_dir())
    for tag in tags:
        run(tag)
