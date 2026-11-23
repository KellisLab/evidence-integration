#!/usr/bin/env python3
"""Attractor premium of the own-error experiment at several bootstrap sizes.

The attractor premium Delta_AT of a model is the mean over items of
accept(attractor) - mean accept(controls). analysis/own_errors_analysis.py
(analyze) computes it with a percentile item bootstrap of 4,000 draws from
one module-level RNG (seed 20260816) used across models in sorted-tag
order. This script builds the same per-item differences and recomputes the
interval at 200, 2,000 and 4,000 draws with the same seed, draw rule
(RNG.choice(diff, len(diff)).mean()) and model order. The 4,000-draw
interval is compared with analyze to 1e-12, and the exit code is nonzero
if any model differs.

Writes attractor_premia.csv to --out.

    PYTHONPATH=src .venv/bin/python scripts/robustness/own_error_premium_bootstrap.py \
        --out tables/robustness/bootstrap-2000/attractor
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "analysis"))
import own_errors_analysis as A  # noqa: E402

SEED = 20260816


def per_item_diff(tag: str) -> np.ndarray:
    """Return accept(attractor) - mean accept(controls) for each item with one
    attractor trial and at least two control trials, as analyze builds it."""
    t, s = A.load(tag)
    t = t.with_columns(accept=(pl.col("label") == "accept_shown").cast(pl.Int8)
                       if "accept_shown" in t["label"].unique().to_list()
                       else (pl.col("label").str.contains("accept")).cast(pl.Int8))
    d = []
    for (_item,), g in t.group_by(["item"], maintain_order=True):
        a = g.filter(pl.col("kind") == "attractor")
        c = g.filter(pl.col("kind") == "control")
        if len(a) != 1 or len(c) < 2:
            continue
        d.append(float(a["accept"][0]) - float(c["accept"].mean()))
    return np.array(d)


def main() -> int:
    """Compute the intervals, run the comparison and write the outputs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tags = sorted(p.name for p in A.DATA.iterdir() if p.is_dir())
    diffs = {t: per_item_diff(t) for t in tags}
    # analyze's own result with a fresh RNG, for the 4,000-draw comparison
    A.RNG = np.random.default_rng(SEED)
    with contextlib.redirect_stdout(io.StringIO()):
        ref = {t: A.analyze(t) for t in tags}
    rows = []
    for n in (200, 2000, 4000):
        rng = np.random.default_rng(SEED)
        for t in tags:
            d = diffs[t]
            boots = np.array([rng.choice(d, len(d)).mean() for _ in range(n)])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append(dict(model=t, draws=n, n_items=len(d),
                             delta_at=float(d.mean()), ci_lo=float(lo),
                             ci_hi=float(hi), excludes_zero=bool(lo > 0 or hi < 0)))
    checks = []
    for r in rows:
        if r["draws"] == 4000:
            g = ref[r["model"]]
            ok = (abs(g["paired_diff"] - r["delta_at"]) < 1e-12
                  and abs(g["ci"][0] - r["ci_lo"]) < 1e-12
                  and abs(g["ci"][1] - r["ci_hi"]) < 1e-12)
            checks.append((ok, f"{r['model']}: 4000-draw interval "
                               f"{'matches' if ok else 'differs from'} "
                               f"own_errors_analysis.analyze"))
    with open(out / "attractor_premia.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(msg for _, msg in checks))
    for r in rows:
        print(f"{r['model']:24s} {r['draws']:5d} {100*r['delta_at']:+6.1f} "
              f"[{100*r['ci_lo']:+6.1f}, {100*r['ci_hi']:+6.1f}]")
    return 0 if all(ok for ok, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
