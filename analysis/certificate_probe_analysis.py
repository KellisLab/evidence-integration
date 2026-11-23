"""Cross-item probe of the certificate: is keep versus break linearly readable?

Every item contributes a keep and a break prompt that are aligned by position,
so the probe works on the within-item difference x_keep - x_break at each
layer and position. The direction is the mean difference over the training
items, and it is scored on held-out items by the sign of the projection
(grouped five-fold cross-validation). Within an item the two prompts differ
in the shown value, so only a direction fitted on other items shows that
certificate consistency has a linear address shared across items.

A label-shuffled null is reported beside each accuracy: the sign of every
training pair is randomized before the direction is fitted. Chance is 0.5.

Reads feats.npy, trials.parquet and run_manifest.json written by
scripts/certificate_probe.py. Writes <model tag>_probe_acc.npy and
<model tag>_probe_null.npy ([layers, positions]) and probe_summary.json.

    python analysis/certificate_probe_analysis.py --roots DIR [DIR ...] --out results/certificate_probe
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))


def probe(diffs: np.ndarray, n_folds: int, rng) -> tuple[float, float]:
    """Cross-validated sign accuracy and its label-shuffled null.

    diffs: [n_items, D] within-item (keep - break) vectors at one layer and position.
    """
    n = len(diffs)
    order = rng.permutation(n)
    folds = np.array_split(order, n_folds)
    hits, nulls, tot = 0, 0, 0
    for f in folds:
        tr = np.setdiff1d(order, f)
        if len(tr) < 4:
            continue
        d = diffs[tr].mean(0)
        nd = np.linalg.norm(d)
        if nd > 0:
            hits += int((diffs[f] @ d > 0).sum())
        sgn = rng.choice([-1.0, 1.0], size=len(tr))[:, None]
        dn = (diffs[tr] * sgn).mean(0)
        if np.linalg.norm(dn) > 0:
            nulls += int((diffs[f] @ dn > 0).sum())
        tot += len(f)
    return (hits / max(tot, 1)), (nulls / max(tot, 1))


def main() -> int:
    """Fit and score the probe for every run directory in --roots."""
    import polars as pl

    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    report = {}
    for rt in args.roots:
        root = Path(rt)
        meta = json.loads((root / "run_manifest.json").read_text())
        tr = pl.read_parquet(root / "trials.parquet").to_dicts()
        X = np.load(root / "feats.npy", mmap_mode="r")
        tag = meta["model_tag"]
        L1, W = X.shape[1], X.shape[2]

        idx_keep = {r["item"]: i for i, r in enumerate(tr)
                    if r["label"] == "keep"}
        idx_break = {r["item"]: i for i, r in enumerate(tr)
                     if r["label"] == "break"}
        items = sorted(set(idx_keep) & set(idx_break))
        print(f"[probe] {tag}: {len(items)} paired items, "
              f"{L1} layers x {W} positions, d={X.shape[3]}", flush=True)

        rng = np.random.default_rng(args.seed)
        acc = np.zeros((L1, W))
        null = np.zeros((L1, W))
        for ly in range(L1):
            block = np.asarray(X[:, ly], dtype=np.float32)   # [N, W, D]
            for p in range(W):
                d = np.stack([block[idx_keep[i], p] - block[idx_break[i], p]
                              for i in items])
                a, nl = probe(d, args.folds, rng)
                acc[ly, p], null[ly, p] = a, nl
            if ly % 8 == 0:
                print(f"[probe]   layer {ly}/{L1}", flush=True)
        np.save(out / f"{tag}_probe_acc.npy", acc.astype(np.float32))
        np.save(out / f"{tag}_probe_null.npy", null.astype(np.float32))

        best = np.unravel_index(np.argmax(acc), acc.shape)
        # Positions before the shown value are identical in the two prompts,
        # so their difference vectors are zero. They are left out of the
        # aggregates. The position of the shown value is left out of the
        # headline peak, because the two prompts differ in that token and a
        # probe could score there by reading token identity.
        zero = np.array([[bool(np.all(np.stack(
            [np.asarray(X[idx_keep[i], ly, p], np.float32)
             - np.asarray(X[idx_break[i], ly, p], np.float32)
             for i in items[:8]]) == 0)) for p in range(W)]
            for ly in [L1 - 1]])[0]
        live = ~zero
        post = np.zeros(W, bool)
        first_live = int(np.argmax(live)) if live.any() else W
        post[first_live + 1:] = True        # strictly after the shown value
        # the model's own answer margin under keep and under break, same trials
        m_keep = float(np.mean([tr[idx_keep[i]]["m"] for i in items]))
        m_break = float(np.mean([tr[idx_break[i]]["m"] for i in items]))
        report[tag] = dict(
            model=meta["model"], n_items=len(items), n_layers=L1, window=W,
            d_model=int(X.shape[3]),
            n_live_positions=int(live.sum()),
            n_zero_positions=int(zero.sum()),
            peak_acc=float(acc.max()),
            peak_layer=int(best[0]), peak_pos_from_end=int(W - 1 - best[1]),
            peak_acc_post_shown=float(acc[:, post].max()) if post.any() else None,
            peak_layer_post_shown=(int(np.unravel_index(
                np.argmax(acc[:, post]), acc[:, post].shape)[0])
                if post.any() else None),
            peak_acc_pct_depth=round(100 * best[0] / (L1 - 1), 1),
            null_at_peak=float(null[best]),
            mean_acc_live=float(acc[:, live].mean()),
            mean_null_live=float(null[:, live].mean()),
            answer_slot_best_acc=float(acc[:, -1].max()),
            answer_slot_best_layer=int(np.argmax(acc[:, -1])),
            margin_keep=m_keep, margin_break=m_break,
            margin_keep_minus_break=m_keep - m_break)
        print(json.dumps(report[tag], indent=2))

    if len(report) == 2:
        a, b = list(report.values())
        report["comparison"] = dict(
            models=[a["model"], b["model"]],
            peak_acc=[a["peak_acc"], b["peak_acc"]],
            peak_pct_depth=[a["peak_acc_pct_depth"], b["peak_acc_pct_depth"]],
            null=[a["null_at_peak"], b["null_at_peak"]],
            margin_keep_minus_break=[a["margin_keep_minus_break"],
                                     b["margin_keep_minus_break"]])
    (out / "probe_summary.json").write_text(json.dumps(report, indent=2))
    print("[probe] wrote", out / "probe_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
