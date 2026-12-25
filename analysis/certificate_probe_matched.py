#!/usr/bin/env python3
"""Certificate probe restricted to item pairs matched on support.

Measures whether the keep versus break signal is separate from the support
score A(v), the log-probability of `Answer: v` when no candidate is shown.
The probe is that of certificate_probe_analysis.py: within-item (keep - break)
difference vectors, mean-difference direction, grouped five-fold
cross-validated sign accuracy, a label-shuffled null, and positions strictly
after the shown value. It is run on three sets of items: all items, the half
with the smaller |A(keep) - A(break)| (median split), and the items with
|A(keep) - A(break)| < 0.5. The probe is estimated on sets of at least 40
items; a smaller set carries its size and that minimum (`min_n`).

Reads feats.npy and trials.parquet (scripts/certificate_probe.py) and
support_scores.parquet (scripts/certificate_probe_support.py) from
$EI_RUNS/certificate-probe/<model tag>/.

    python analysis/certificate_probe_matched.py [--out results/certificate_probe]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

ROOT = (Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
        / "certificate-probe")
TAGS = ("gemma-4-e4b-it", "llama-31-8b-instruct")
FOLDS, SEED, MIN_N = 5, 7, 40


def probe(diffs: np.ndarray, rng) -> tuple[float, float]:
    """Cross-validated sign accuracy and its label-shuffled null."""
    n = len(diffs)
    order = rng.permutation(n)
    folds = np.array_split(order, FOLDS)
    hits = nulls = tot = 0
    for f in folds:
        tr = np.setdiff1d(order, f)
        if len(tr) < 4:
            continue
        d = diffs[tr].mean(0)
        if np.linalg.norm(d) > 0:
            hits += int((diffs[f] @ d > 0).sum())
        sgn = rng.choice([-1.0, 1.0], size=len(tr))[:, None]
        dn = (diffs[tr] * sgn).mean(0)
        if np.linalg.norm(dn) > 0:
            nulls += int((diffs[f] @ dn > 0).sum())
        tot += len(f)
    return hits / max(tot, 1), nulls / max(tot, 1)


def analyse(tag: str) -> dict:
    """Peak post-shown probe accuracy of one model in each support-matched set."""
    root = ROOT / tag
    tr = pl.read_parquet(root / "trials.parquet").to_dicts()
    X = np.load(root / "feats.npy", mmap_mode="r")
    asc = pl.read_parquet(root / "support_scores.parquet")
    av = {(r["item"], r["label"]): r["a_v"]
          for r in asc.iter_rows(named=True) if r["a_v"] == r["a_v"]}

    idx_k = {r["item"]: i for i, r in enumerate(tr) if r["label"] == "keep"}
    idx_b = {r["item"]: i for i, r in enumerate(tr) if r["label"] == "break"}
    items = sorted(set(idx_k) & set(idx_b))
    joined = [i for i in items if (i, "keep") in av and (i, "break") in av]
    dA = {i: av[(i, "keep")] - av[(i, "break")] for i in joined}
    abs_da = np.array([abs(dA[i]) for i in joined])
    med = float(np.median(abs_da))
    strata = {
        "all": joined,
        "low_half": [i for i in joined if abs(dA[i]) <= med],
        "lt05": [i for i in joined if abs(dA[i]) < 0.5],
    }

    L1, W = X.shape[1], X.shape[2]
    # positions where the two prompts differ, and those after the shown value
    probe_items = joined[:8]
    zero = np.array([bool(np.all(np.stack(
        [np.asarray(X[idx_k[i], L1 - 1, p], np.float32)
         - np.asarray(X[idx_b[i], L1 - 1, p], np.float32)
         for i in probe_items]) == 0)) for p in range(W)])
    live = ~zero
    first_live = int(np.argmax(live)) if live.any() else W
    post = np.zeros(W, bool)
    post[first_live + 1:] = True

    rng = np.random.default_rng(SEED)
    out = {"tag": tag, "n_items": len(items), "n_joined": len(joined),
           "median_abs_dA": round(med, 3),
           "mean_dA": round(float(np.mean([dA[i] for i in joined])), 3),
           "strata": {}}
    for name, sel in strata.items():
        if len(sel) < MIN_N:
            out["strata"][name] = {"n": len(sel), "min_n": MIN_N}
            continue
        acc = np.zeros((L1, W))
        null = np.zeros((L1, W))
        for ly in range(L1):
            block = np.asarray(X[:, ly], dtype=np.float32)
            d_all = np.stack([block[idx_k[i]] - block[idx_b[i]] for i in sel])
            for p in np.where(post)[0]:
                acc[ly, p], null[ly, p] = probe(d_all[:, p], rng)
        pk = np.unravel_index(np.argmax(np.where(post[None, :], acc, 0)),
                              acc.shape)
        out["strata"][name] = {
            "n": len(sel),
            "peak_acc_post_shown": round(float(acc[pk]), 3),
            "peak_layer": int(pk[0]),
            "peak_pos_from_end": int(W - 1 - pk[1]),
            "null_at_peak": round(float(null[pk]), 3),
        }
    return out


def main() -> None:
    """Run both models and print or write the summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    results = [analyse(t) for t in TAGS]
    text = json.dumps(results, indent=1)
    print(text)
    if args.out:
        outdir = Path(args.out)
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "matched-probe.json").write_text(text)


if __name__ == "__main__":
    main()
