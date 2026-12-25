#!/usr/bin/env python3
"""Acceptance change under certificate steering, per model, beside the certificate residue.

For each steered model, the steering effect is the paired per-(item, label)
change in acceptance of the shown value between alpha = +3 and alpha = -3
along the certificate direction, read from steer_generate.parquet written
by scripts/certificate_steering.py under $EI_RUNS/steering/<tag>/. The
same change under the norm-matched random direction is stored alongside.
95% intervals are a bootstrap over items (both labels of an item are
resampled together), 2000 draws, seed 0.

Two models use fixed values from
figures/steering_battery/data/steering-accept-summary.json:
gemma-4-e4b +0.160 [+0.110, +0.210] (random +0.015) and llama-31-8b -0.010
[-0.050, +0.030].

Each model's support-matched certificate residue (RESIDUE) is stored with
the effects, together with the Spearman correlation between residue and
effect over the six models. Writes <out>/summary.json.

    python analysis/steering_all_models.py [--out results/steering_all_models]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))

# Support-matched certificate residue per model (fixed inputs).
RESIDUE = {
    "gemma-4-31b": 1.41,
    "gemma-4-e4b": 0.94,
    "qwen3-14b": 0.69,
    "qwen3-32b": 0.60,
    "qwen3-8b": -0.24,
    "llama-31-8b": 0.00,
}

ACCEPT_SUMMARY = "figures/steering_battery/data/steering-accept-summary.json"
FROM_SUMMARY = {
    "gemma-4-e4b": dict(cert_delta=0.160, ci=[0.110, 0.210],
                        random_delta=0.015, source=ACCEPT_SUMMARY),
    "llama-31-8b": dict(cert_delta=-0.010, ci=[-0.050, 0.030],
                        random_delta=None, source=ACCEPT_SUMMARY),
}

NEW_ARMS = {          # model -> output directory tag under steering
    "qwen3-8b": "qwen3-8b",
    "qwen3-14b": "qwen3-14b",
    "qwen3-32b": "qwen3-32b",
    "gemma-4-31b": "gemma-4-31b-it",
}


def paired_delta(df: pl.DataFrame, arm: str):
    """Per-(item, label) accept(+3) - accept(-3) for one arm; returns
    (deltas, item ids)."""
    a = (df.filter((pl.col("arm") == arm) & (pl.col("alpha") == 3.0))
           .select("item", "label", "accept")
           .rename({"accept": "hi"}))
    b = (df.filter((pl.col("arm") == arm) & (pl.col("alpha") == -3.0))
           .select("item", "label", "accept")
           .rename({"accept": "lo"}))
    j = a.join(b, on=["item", "label"], how="inner")
    d = (j["hi"] - j["lo"]).to_numpy().astype(float)
    return d, j["item"].to_numpy()


def boot_ci(deltas, items, n=2000, seed=0):
    """95% interval of the mean delta, resampling items with replacement."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(items)
    means = np.empty(n)
    for i in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        mask = np.concatenate([np.flatnonzero(items == u) for u in pick])
        means[i] = deltas[mask].mean()
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def spearman(x, y):
    """Spearman rho by the closed-form formula, which assumes no ties."""
    def rank(v):
        order = np.argsort(-np.asarray(v))
        r = np.empty(len(v))
        r[order] = np.arange(1, len(v) + 1)
        return r
    rx, ry = rank(x), rank(y)
    d2 = ((rx - ry) ** 2).sum()
    n = len(x)
    return float(1 - 6 * d2 / (n * (n * n - 1)))


def main() -> int:
    """Compute the effects and rho, and write summary.json."""
    ap =argparse.ArgumentParser()
    ap.add_argument("--out", default="results/steering_all_models")
    args = ap.parse_args()

    realized = {}
    for ckpt, info in FROM_SUMMARY.items():
        realized[ckpt] = dict(info, n_units=None, from_summary=True)
    for ckpt, tag in NEW_ARMS.items():
        f = SCRATCH / "steering" / tag / "steer_generate.parquet"
        df = pl.read_parquet(f)
        d, it = paired_delta(df, "certificate")
        rd, _ = paired_delta(df, "random")
        realized[ckpt] = dict(
            cert_delta=float(d.mean()), ci=boot_ci(d, it),
            random_delta=float(rd.mean()), n_units=int(len(d)),
            from_summary=False, source=str(f.relative_to(SCRATCH)))

    for ckpt in sorted(realized, key=lambda c: -RESIDUE[c]):
        r = realized[ckpt]
        tag = "summary" if r["from_summary"] else f"n={r['n_units']}"
        print(f"  {ckpt:12s} residue {RESIDUE[ckpt]:+.2f}  "
              f"cert Δ {r['cert_delta']:+.3f} [{r['ci'][0]:+.3f},"
              f"{r['ci'][1]:+.3f}]  random Δ "
              f"{'n/a' if r['random_delta'] is None else format(r['random_delta'], '+.3f')}"
              f"  ({tag})", flush=True)

    cs = list(RESIDUE)
    rho = spearman([RESIDUE[c] for c in cs],
                   [realized[c]["cert_delta"] for c in cs])
    print(f"\n  spearman rho (residue, effect): {rho:+.3f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(dict(
        residues=RESIDUE, realized=realized, spearman_rho=rho), indent=1))
    print(f"[steering_all_models] wrote {out/'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
