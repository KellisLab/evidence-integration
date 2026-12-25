#!/usr/bin/env python3
"""Steering dose-response slopes compared with the certificate residue.

Reads $EI_RUNS/steering/<tag>/random_panel.parquet per model, written by
scripts/steering_random_panel.py. dir_seed 0 is the model's certificate
direction and 1 to 10 are random directions. Doses are alpha in units of kb
on the grid {-3, -2, -1, -0.5, -0.25, 0, +0.25, +0.5, +1, +2, +3}, and m is
the margin logit(shown value) - logit(truth) at the answer slot, in nats.

- Slope: per-(item, label) least-squares slope of m on alpha over the
  low-dose window alpha in [-1, +1], median over units, 95% interval by
  item bootstrap of the median (2000 draws, seed 0).
- Regime: a direction is out of regime if its mean-margin curve over the
  window has a consecutive step against the window's net direction larger
  than 0.02 nats. A model is not measurable if its certificate direction is
  out of regime or more than 5 of the 10 random directions are.
- Random null: the 2.5% to 97.5% range of the median slopes of the
  in-regime random directions. `null_at_site` marks a certificate slope
  inside it.
- Normalized response: median certificate slope divided by the median
  |m| at alpha = 0, the distance to a flip.

Each model's support-matched certificate residue (RESIDUE) is stored with
the slopes, together with the Spearman correlation between residue and
normalized response over the measurable models. Writes <out>/summary.json.

    python analysis/steering_dose_response.py [--out results/steering_dose_response]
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

RESIDUE = {
    "gemma-4-31b": 1.41, "gemma-4-e4b": 0.94, "qwen3-14b": 0.69,
    "qwen3-32b": 0.60, "qwen3-8b": -0.24, "llama-31-8b": 0.00,
}
TAGS = {
    "gemma-4-31b": "gemma-4-31b-it", "gemma-4-e4b": "gemma-4-e4b-it",
    "qwen3-14b": "qwen3-14b", "qwen3-32b": "qwen3-32b",
    "qwen3-8b": "qwen3-8b", "llama-31-8b": "llama-31-8b-instruct",
}
# gemma-4-31b's panel uses kb/8 as the dose unit (EI_STEER_DOSE_DIV=8), so
# its fitted slopes are multiplied by 8 to express them per kb.
DOSE_DIV = {"gemma-4-31b": 8.0}
WINDOW = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
TOL = 0.02


def unit_slopes(df: pl.DataFrame, seed_dir: int):
    """Per-(item, label) OLS slope of m on alpha over WINDOW for one
    direction, over the units that have every window dose. Returns
    (slopes, item ids)."""
    d = (df.filter((pl.col("dir_seed") == seed_dir)
                   & pl.col("alpha").is_in(WINDOW))
           .sort("alpha"))
    out, items = [], []
    for (it, lb), g in d.group_by(["item", "label"], maintain_order=True):
        a = g["alpha"].to_numpy()
        m = g["m"].to_numpy()
        if len(a) != len(WINDOW):
            continue
        A = np.vstack([a, np.ones_like(a)]).T
        out.append(float(np.linalg.lstsq(A, m, rcond=None)[0][0]))
        items.append(int(it))
    return np.array(out), np.array(items)


def curve_regime(df: pl.DataFrame, seed_dir: int):
    """(in_regime, mean-margin curve over WINDOW)."""
    d = (df.filter((pl.col("dir_seed") == seed_dir)
                   & pl.col("alpha").is_in(WINDOW))
           .group_by("alpha").agg(pl.col("m").mean()).sort("alpha"))
    mm = d["m"].to_list()
    net = mm[-1] - mm[0]
    s = 1.0 if net >= 0 else -1.0
    steps = [mm[i + 1] - mm[i] for i in range(len(mm) - 1)]
    bad = any(s * st < -TOL for st in steps)
    return (not bad), [round(v, 4) for v in mm]


def boot_ci(vals, items, n=2000, seed=0):
    """95% interval of the median, resampling items with replacement."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(items)
    med = np.empty(n)
    for i in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        mask = np.concatenate([np.flatnonzero(items == u) for u in pick])
        med[i] = np.median(vals[mask])
    return [float(np.quantile(med, 0.025)), float(np.quantile(med, 0.975))]


def spearman(x, y):
    """Spearman rho by the closed-form formula, which assumes no ties."""
    def rank(v):
        order = np.argsort(-np.asarray(v))
        r = np.empty(len(v))
        r[order] = np.arange(1, len(v) + 1)
        return r
    rx, ry = rank(x), rank(y)
    n = len(x)
    return float(1 - 6 * ((rx - ry) ** 2).sum() / (n * (n * n - 1)))


def main() -> int:
    """Score every model, correlate with the residues and write summary.json."""
    ap =argparse.ArgumentParser()
    ap.add_argument("--out", default="results/steering_dose_response")
    args = ap.parse_args()

    res = {}
    for ckpt, tag in TAGS.items():
        f = SCRATCH / "steering" / tag / "random_panel.parquet"
        df = pl.read_parquet(f)
        base = (df.filter((pl.col("dir_seed") == 0) & (pl.col("alpha") == 0.0))
                  .unique(subset=["item", "label"])["m"])
        m0 = float(base.abs().median())
        div = DOSE_DIV.get(ckpt, 1.0)
        cert_ok, cert_curve = curve_regime(df, 0)
        sl, it = unit_slopes(df, 0)
        sl = sl * div
        cert_med = float(np.median(sl))
        ci = boot_ci(sl, it)
        panel_meds, n_out = [], 0
        for sd in range(1, 11):
            ok, _ = curve_regime(df, sd)
            if not ok:
                n_out += 1
                continue
            ps, _ = unit_slopes(df, sd)
            panel_meds.append(float(np.median(ps * div)))
        measurable = cert_ok and n_out <= 5
        lo, hi = (float(np.quantile(panel_meds, 0.025)),
                  float(np.quantile(panel_meds, 0.975))) if panel_meds else (None, None)
        null_at_site = (measurable and lo is not None
                        and lo <= cert_med <= hi)
        res[ckpt] = dict(
            cert_slope=cert_med, ci=ci, m0=m0,
            norm_response=cert_med / m0 if m0 else None,
            cert_in_regime=cert_ok, panel_out_of_regime=n_out,
            panel_interval=[lo, hi], null_at_site=bool(null_at_site),
            measurable=bool(measurable), n_units=int(len(sl)),
            cert_curve=cert_curve, dose_unit=float(df["dose_unit"][0]),
            source=str(f.relative_to(SCRATCH)))
        print(f"  {ckpt:12s} residue {RESIDUE[ckpt]:+.2f}  slope "
              f"{cert_med:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]  |m0| {m0:6.2f}"
              f"  norm {cert_med/m0 if m0 else float('nan'):+.5f}  panel "
              f"[{lo if lo is None else round(lo,4)},"
              f"{hi if hi is None else round(hi,4)}] out={n_out}  "
              f"{'measurable' if measurable else 'not measurable'}"
              f"{', null at site' if null_at_site else ''}", flush=True)

    live = [c for c in RESIDUE if res[c]["measurable"]]
    rho = (spearman([RESIDUE[c] for c in live],
                    [res[c]["norm_response"] for c in live])
           if len(live) > 1 else None)
    print(f"\n  spearman rho (residue, normalized response) over {len(live)} "
          f"measurable models: {rho if rho is None else round(rho, 3)}",
          flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(dict(
        residues=RESIDUE, results=res, spearman_rho=rho), indent=1))
    print(f"[steering_dose_response] wrote {out/'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
