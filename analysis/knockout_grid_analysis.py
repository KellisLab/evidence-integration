"""Fractional-depth knockout band summarized across models.

Reads head_knockout.parquet and run_manifest.json from each model directory
written by scripts/head_knockout.py (--roots) and writes grid_summary.json
to --out. The band is defined as 62 to 88 percent of depth so that models
with different layer counts are compared at the same relative position.

Per model: the bootstrap mean and 95% interval of the change in attractor
log-probability under the band knockout and under its random-key control,
the paired per-item contrast (knockout minus control), a sliding-window
profile on the fractional-depth axis, and the fraction of the model's own
uptake (clean minus no-reference gap) that the paired contrast removes.

Usage: knockout_grid_analysis.py --roots <model dir> [...] --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

FAMILY = {"llama": "Llama", "qwen": "Qwen", "gemma": "Gemma"}


def boot(x, n=2000, seed=0):
    """(mean, 2.5th, 97.5th percentile) of the bootstrap mean over finite values."""
    x =np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return None, None, None
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return (float(x.mean()), float(np.percentile(bs, 2.5)),
            float(np.percentile(bs, 97.5)))


def main() -> int:
    """Summarize every model directory that has a knockout table."""
    import polars as pl

    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = {}
    for rt in args.roots:
        root = Path(rt)
        if not (root / "head_knockout.parquet").exists():
            continue
        d = pl.read_parquet(root / "head_knockout.parquet").with_columns(
            (pl.col("lp_attr") - pl.col("lp_clean")).alias("dl"))
        meta = json.loads((root / "run_manifest.json").read_text())
        tag = meta["model_tag"]
        fam = next((v for k, v in FAMILY.items() if k in tag), "?")

        def arm(a):
            s = d.filter((pl.col("exp") == "frac_band") & (pl.col("arm") == a))
            m, lo, hi = boot(s["dl"].to_list())
            return None if m is None else dict(delta=m, ci=[lo, hi], n=len(s))

        shown, rand = arm("shown_value"), arm("random_ctrl")
        # per-item paired contrast of the band knockout against its random-key
        # control on the same item
        sv = {r["item"]: r["lp_attr"] for r in d.filter(
            (pl.col("exp") == "frac_band") &
            (pl.col("arm") == "shown_value")).to_dicts()}
        rc = {r["item"]: r["lp_attr"] for r in d.filter(
            (pl.col("exp") == "frac_band") &
            (pl.col("arm") == "random_ctrl")).to_dicts()}
        common = sorted(set(sv) & set(rc))
        pm, plo, phi = boot([sv[i] - rc[i] for i in common])

        # window profile in fractional depth, so the models are comparable
        w = d.filter(pl.col("exp") == "window")
        prof = []
        for a in sorted(set(w["arm"]),
                        key=lambda x: int(x[1:].split("_")[0])):
            s = w.filter(pl.col("arm") == a)
            lo_l = int(a[1:].split("_")[0])
            prof.append(dict(start=lo_l,
                             frac=round(100 * lo_l / meta["n_layers"], 1),
                             delta=float(s["dl"].mean())))
        # The gap between the clean attractor-shown run and the no-reference
        # run is the model's whole uptake effect, the most a knockout can
        # remove. The fraction of it removed is comparable across models; raw
        # nats mostly track how much uptake each model shows.
        clean = float(d["lp_clean"].mean())
        none = float(d["lp_none"].mean())
        span = abs(none - clean)
        FLOOR = 0.30          # nats; below this the fraction is left undefined
                              # because its denominator is near zero
        # signed: positive toward the no-reference value, negative away from it
        frac = (pm / (none - clean) if (span >= FLOOR and pm is not None) else None)
        rows[tag] = dict(
            uptake_span=span, frac_of_uptake_removed=frac,
            measurable_uptake=bool(span >= FLOOR),
            model=meta["model"], family=fam, n_layers=meta["n_layers"],
            n_heads=meta["n_heads"], n_items=meta["n_items"],
            band_layers=[meta["band_layers"][0], meta["band_layers"][-1]],
            frac_band=meta["frac_band"],
            lp_clean=float(d["lp_clean"].mean()),
            lp_none=float(d["lp_none"].mean()),
            shown=shown, random=rand,
            paired_delta=pm, paired_ci=[plo, phi], paired_n=len(common),
            ratio=(abs(shown["delta"]) / max(abs(rand["delta"]), 1e-9)
                   if shown and rand else None),
            window=prof)

    order = sorted(rows, key=lambda t: (rows[t]["family"], rows[t]["n_layers"]))
    summary = dict(
        n_models=len(rows), models=order,
        description="knockout of the shown-value read path over 62-88% of "
                    "depth; deltas are from each model's own clean run",
        per_model=rows,
        measurable={t: rows[t]["measurable_uptake"] for t in order},
        uptake_floor=0.30)
    (out / "grid_summary.json").write_text(json.dumps(_finite(summary),
                                                      indent=2))
    print(f"{'model':22s} {'L':>4s} {'band':>9s} {'uptake':>7s} "
          f"{'paired':>8s} {'95% CI':>17s} {'frac':>7s}")
    for t in order:
        r = rows[t]
        fr = ("  n/a  " if r["frac_of_uptake_removed"] is None
              else f"{r['frac_of_uptake_removed']:7.2f}")
        print(f"{t:22s} {r['n_layers']:4d} "
              f"{r['band_layers'][0]:3d}-{r['band_layers'][1]:<5d} "
              f"{r['uptake_span']:7.3f} {r['paired_delta']:8.3f} "
              f"[{r['paired_ci'][0]:+7.3f},{r['paired_ci'][1]:+7.3f}] {fr}")
    meas = [t for t in order if rows[t]["measurable_uptake"]]
    print(f"\n{len(meas)}/{len(order)} models have a clean-vs-no-reference "
          f"gap of at least {0.30} nats.")
    return 0


def _finite(o):
    if isinstance(o, dict):
        return {k: _finite(x) for k, x in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(x) for x in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, (np.floating, np.integer)):
        return _finite(o.item())
    return o


if __name__ == "__main__":
    raise SystemExit(main())
