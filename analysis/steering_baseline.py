#!/usr/bin/env python3
"""Change in the decision margin under certificate steering, with each trial's
own unsteered margin as the baseline.

scripts/certificate_steering.py writes steer.parquet with one row per
(item, label, arm, alpha): the steered margin m and the unsteered margin
m_clean of the same item and label. Every item has two labels (a
certificate-keeping and a certificate-breaking candidate), so the change is
dm = m - m_clean row by row, and it is exactly zero at alpha = 0.

For each run and model the summary holds, per arm (certificate, random) and
steering strength alpha: the mean change over items (the two labels of an
item are averaged first), a 95% interval from a bootstrap over items
(ci_item, 2000 draws, seed 0), and the interval of a bootstrap over rows
(ci_flat). The endpoint of an arm is its largest absolute mean change at
the largest |alpha|. ratio is the certificate endpoint over the random
endpoint, with an item-bootstrap interval. The two cert_endpoint_cis_span_zero
flags say whether every endpoint interval of the certificate arm contains
zero.

The two runs are the steering site chosen by transfer (transfer_site, run
directory steering-transfer-site) and the fixed site on disjoint items (fixed_site,
run directory steering-fixed-site), each for Gemma-4-E4B and Llama-3.1-8B.

    python analysis/steering_baseline.py [--root $EI_RUNS] [--out results/steering_baseline]

Reads <root>/<run directory>/<model tag>/steer.parquet and writes
<out>/summary.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parent.parent
RUNS = {"transfer_site": "steering-transfer-site", "fixed_site": "steering-fixed-site"}
MODELS = ["gemma-4-e4b-it", "llama-31-8b-instruct"]
NB = 2000


def boot_rows(x, n=NB, seed=0):
    """Mean and 95% interval of x from a bootstrap over rows."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def endpoint(pts, amax):
    """Largest absolute mean change at the largest |alpha|."""
    return max(abs(p["dm"]) for p in pts if abs(p["alpha"]) == amax)


def summarize(d, seed=0):
    """Curves, endpoints and the certificate-over-random ratio for one model."""
    d = d.with_columns((pl.col("m") - pl.col("m_clean")).alias("dm"))
    zero = d.filter(pl.col("alpha") == 0.0)["dm"].abs().max()
    items = np.array(sorted(set(d["item"])))
    alphas = sorted(set(d["alpha"]))
    amax = max(abs(a) for a in alphas)
    # items x alphas matrix per arm; each cell is the mean over the item's two labels
    g = d.group_by(["item", "arm", "alpha"]).agg(pl.col("dm").mean()).sort(["item", "arm", "alpha"])
    idx = {it: i for i, it in enumerate(items)}
    arms = sorted(set(d["arm"]))
    M = {arm: np.full((len(items), len(alphas)), np.nan) for arm in arms}
    for r in g.to_dicts():
        M[r["arm"]][idx[r["item"]], alphas.index(r["alpha"])] = r["dm"]
    rng = np.random.default_rng(seed)
    B = rng.integers(0, len(items), (NB, len(items)))
    out, boots = {}, {}
    for arm in arms:
        pts = []
        bmeans = np.stack([np.nanmean(M[arm][b], axis=0) for b in B])  # draws x alphas
        boots[arm] = bmeans
        for j, a in enumerate(alphas):
            rows = d.filter((pl.col("arm") == arm) & (pl.col("alpha") == a))["dm"].to_numpy()
            _, flo, fhi = boot_rows(rows)
            pts.append(dict(alpha=float(a), dm=float(np.nanmean(M[arm][:, j])),
                            ci_item=[float(np.percentile(bmeans[:, j], 2.5)),
                                     float(np.percentile(bmeans[:, j], 97.5))],
                            ci_flat=[flo, fhi], n_rows=int(len(rows))))
        out[arm] = pts
    ends = [j for j, a in enumerate(alphas) if abs(a) == amax]
    end_b = {arm: np.abs(boots[arm][:, ends]).max(1) for arm in arms}
    ratio_b = end_b["certificate"] / np.maximum(end_b["random"], 1e-9)
    ce, re_ = endpoint(out["certificate"], amax), endpoint(out["random"], amax)
    at_end = [p for p in out["certificate"] if abs(p["alpha"]) == amax]
    return dict(n_items=int(len(items)), max_abs_dm_at_alpha0=float(zero), amax=float(amax), curves=out,
                cert_endpoint=ce, random_endpoint=re_, ratio=ce / re_,
                ratio_ci_item=[float(np.percentile(ratio_b, 2.5)), float(np.percentile(ratio_b, 97.5))],
                cert_endpoint_cis_span_zero_item=all(p["ci_item"][0] < 0 < p["ci_item"][1] for p in at_end),
                cert_endpoint_cis_span_zero_flat=all(p["ci_flat"][0] < 0 < p["ci_flat"][1] for p in at_end))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=os.environ.get("EI_RUNS", str(Path.home() / "evidence-integration-runs")),
                    help="directory holding the run directories")
    ap.add_argument("--out", default=str(REPO / "results/steering_baseline"))
    a = ap.parse_args()
    rep = {}
    for name, run in RUNS.items():
        for m in MODELS:
            p = Path(a.root) / run / m / "steer.parquet"
            if not p.exists():
                raise SystemExit(f"missing {p}; run scripts/certificate_steering.py for this model first")
            rep[f"{name}/{m}"] = summarize(pl.read_parquet(p))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(rep, indent=1))
    for k, c in rep.items():
        print(f"{k:36s} n={c['n_items']} ratio {c['ratio']:.2f} "
              f"[{c['ratio_ci_item'][0]:.2f}, {c['ratio_ci_item'][1]:.2f}]  "
              f"certificate {c['cert_endpoint']:.3f} random {c['random_endpoint']:.3f}")
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
