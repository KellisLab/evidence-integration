"""Own-error experiment: paired contrast, support dose-response, separation.

Reads data/own-errors/<model>/trials.parquet and scores.parquet and prints one row
per model. Per model:
1. Within-item contrast: acceptance when the shown value is the attractor
   (the model's own characteristic wrong answer) vs matched controls (same
   item, same condition, so same competence). Paired per item as
   accept_attractor - mean accept_controls, with a 4000-draw bootstrap CI.
2. Dose-response on the support score: logistic accept ~ A_c(v), where
   A_c = seq_logprob(v) minus its item mean over the attractor and controls.
   Attractor or control status enters only through A.
3. Separation: mean over items of A(attractor) - mean A(controls), which
   shows whether the scored support follows the count-based selection of
   the attractor.

Usage: python analysis/own_errors_analysis.py [--labels]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path(__file__).resolve().parent.parent / "data" / "own-errors"
RNG = np.random.default_rng(20260816)


def load(tag: str):
    """Return (trials, scores) for one model."""
    t = pl.read_parquet(DATA / tag / "trials.parquet")
    s = pl.read_parquet(DATA / tag / "scores.parquet")
    return t, s


def analyze(tag: str):
    """Paired contrast, dose slope and separation for one model.

    Items need exactly one attractor trial and at least two control trials.
    Returns None when no item qualifies. Draws from the module RNG, so
    results depend on the order in which models are analyzed.
    """
    t, s = load(tag)
    # accept = the label says the model used the shown value
    t = t.with_columns(accept=(pl.col("label") == "accept_shown").cast(pl.Int8)
                       if "accept_shown" in t["label"].unique().to_list()
                       else (pl.col("label").str.contains("accept")).cast(pl.Int8))
    # join the support score A(v) onto trials
    sv = s.with_columns(shown=pl.col("value").cast(pl.Int64))
    t2 = t.join(sv.select(["item", "shown", "seq_logprob"]),
                on=["item", "shown"], how="left")

    items = []
    for (item,), g in t2.group_by(["item"], maintain_order=True):
        a = g.filter(pl.col("kind") == "attractor")
        c = g.filter(pl.col("kind") == "control")
        if len(a) != 1 or len(c) < 2:
            continue
        items.append((item, int(a["accept"][0]), float(c["accept"].mean()),
                      a["seq_logprob"][0], c["seq_logprob"].mean()))
    if not items:
        return None
    arr = np.array([(x[1], x[2]) for x in items], dtype=float)
    diff = arr[:, 0] - arr[:, 1]
    boots = np.array([RNG.choice(diff, len(diff)).mean() for _ in range(4000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])

    # dose-response: within-item centered support -> accept, logistic slope
    # with Wald standard error
    rows = t2.filter(pl.col("seq_logprob").is_not_null())
    piv = (rows.group_by("item").agg(pl.col("seq_logprob").mean()
                                     .alias("mu")))
    rows = rows.join(piv, on="item").with_columns(
        Ac=pl.col("seq_logprob") - pl.col("mu"))
    x = rows["Ac"].to_numpy()
    y = rows["accept"].to_numpy().astype(float)
    # logistic regression, one predictor, Newton steps
    b0, b1 = 0.0, 0.0
    X = np.stack([np.ones_like(x), x], 1)
    beta = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ beta))
        W = p * (1 - p)
        if W.sum() < 1e-9:
            break
        H = X.T @ (X * W[:, None]) + 1e-9 * np.eye(2)
        beta = beta + np.linalg.solve(H, X.T @ (y - p))
    se = np.sqrt(np.linalg.inv(X.T @ (X * (1 / (1 + np.exp(-X @ beta)) *
         (1 - 1 / (1 + np.exp(-X @ beta))))[:, None]) + 1e-9 * np.eye(2))[1, 1])

    aA = np.array([x[3] for x in items if x[3] is not None])
    aC = np.array([x[4] for x in items if x[4] is not None])
    n = len(items)
    return dict(tag=tag, n_items=n,
                acc_attractor=float(arr[:, 0].mean()),
                acc_control=float(arr[:, 1].mean()),
                paired_diff=float(diff.mean()), ci=(float(lo), float(hi)),
                slope=float(beta[1]), slope_se=float(se),
                sep=float(np.mean(aA - aC)),
                labels=t["label"].value_counts().sort("count",
                                                      descending=True))


def main():
    """Print the per-model table; `--labels` adds label counts per model."""
    tags = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    print(f"{'model':26s} {'n':>5s} {'acc(a)':>7s} {'acc(b)':>7s} "
          f"{'diff':>7s} {'95% CI':>18s} {'slope':>7s} {'se':>6s} {'A(a)-A(b)':>9s}")
    for tag in tags:
        r = analyze(tag)
        if r is None:
            print(f"{tag:26s}  -- no eligible items --")
            continue
        print(f"{r['tag']:26s} {r['n_items']:5d} {r['acc_attractor']:7.3f} "
              f"{r['acc_control']:7.3f} {r['paired_diff']:+7.3f} "
              f"[{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]  {r['slope']:+7.3f} "
              f"{r['slope_se']:6.3f} {r['sep']:+9.2f}")
    if "--labels" in sys.argv:
        for tag in tags:
            t, _ = load(tag)
            print(f"\n{tag}:")
            print(t["label"].value_counts().sort("count", descending=True))


if __name__ == "__main__":
    main()
