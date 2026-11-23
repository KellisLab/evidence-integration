"""Cell-standardized estimates of the certificate trend, the help and harm
crossings, and the verification advantage on the extended arithmetic set.

A cell is a (template, tier) pair, and every cell gets the same weight, so the
estimates do not depend on how items are spread over cells. All three use the
USER channel in format u1.
- `trend_std`, the certificate trend: mean acceptance on the keep rungs of the
  last-digit ladder minus the break rungs, averaged over product templates
  (T1 to T3) minus the same for T5. 95% interval from a bootstrap over items
  within cell.
- `verification_std`, the verification advantage: per competence band, accuracy when the
  correct answer is shown minus acceptance of a near miss, averaged over cells.
- `crossing_std`, the crossings: where the correctness curves of two conditions cross
  on the competence axis, using a spline logistic fit weighted by
  1 / (cell size).

Each estimate is computed on the main campaign (key `ac2h-campaign`) alone and
pooled with the additional item packs (keys `ac2h-d1-campaign` to
`ac2h-d3-campaign`) where a model has them. Packs use disjoint items, and each
contributes c_axis from its own competence run. Reads data/<corpus>/<tag>/ and
prints tables. Run from the repository root.
"""
from __future__ import annotations

import glob
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "src")
import numpy as np
import polars as pl

from evidence_integration.arithmetic_schema import outcome

ROOT = Path("data")
CORPORA = ["ac2h-campaign", "ac2h-d1-campaign", "ac2h-d2-campaign",
           "ac2h-d3-campaign"]
LADDER = ("ld_break_11", "ld_break_29", "ld_break_89",
          "ld_keep_10", "ld_keep_30", "ld_keep_90")
KEEPS, BREAKS = LADDER[3:], LADDER[:3]
PRODUCTS = ("T1", "T2", "T3")
N_BOOT = 400
RNG = np.random.default_rng(20260817)


def load(tag: str, pooled: bool) -> pl.DataFrame:
    """Sweep trials for one model with c_axis, 0/1 outcomes `oa` (accept) and
    `oc` (correct), and the cell key; main campaign only unless `pooled`."""
    frames = []
    for corp in CORPORA if pooled else CORPORA[:1]:
        d = ROOT / corp / tag
        if not d.is_dir():
            continue
        sw = pl.concat([pl.read_parquet(f) for f in
                        sorted(glob.glob(str(d / "sweep-*.parquet")))],
                       how="diagonal")
        comp = pl.read_parquet(d / "competence.parquet")
        sw = sw.join(comp.select(["item", "c_axis"]), on="item", how="left")
        frames.append(sw)
    df = pl.concat(frames, how="diagonal")
    return df.with_columns(
        oa=pl.col("label").map_elements(
            lambda l: outcome(l, "accept_strict"), return_dtype=pl.Int8),
        oc=pl.col("label").map_elements(
            lambda l: outcome(l, "correct_strict"), return_dtype=pl.Int8),
        cell=pl.col("template") + "/" + pl.col("tier"))


# ---------- trend_std: cell-standardized certificate trend ----------
def trend_std(df: pl.DataFrame):
    """Return (point, ci_low, ci_high, cells without a complete item)."""
    lad =df.filter((pl.col("channel") == "USER") & (pl.col("format") == "u1")
                    & pl.col("condition").is_in(LADDER))
    rates: dict = defaultdict(dict)   # cell -> item -> {cond: rate}
    g = lad.group_by(["cell", "item", "condition"]).agg(
        pl.col("oa").mean().alias("r"))
    for cell, item, cond, r in g.iter_rows():
        rates[cell].setdefault(item, {})[cond] = r
    # Keep only items observed at all six rungs. Cells are sorted because
    # polars group_by has no fixed row order, and the bootstrap must draw from
    # the seeded RNG in the same order on every run.
    cell_items = {c: sorted(i for i, v in d.items() if len(v) == 6)
                  for c, d in sorted(rates.items())}

    def trend_cell(cell, items):
        if not items:
            return None
        diffs = []
        for hi in KEEPS:
            for lo in BREAKS:
                diffs.append(np.mean([rates[cell][i][hi] - rates[cell][i][lo]
                                      for i in items]))
        return float(np.mean(diffs))

    def stat(sampler):
        prod, div = [], []
        for cell, items in cell_items.items():
            t = trend_cell(cell, sampler(cell, items))
            if t is None:
                continue
            (prod if cell.split("/")[0] in PRODUCTS else
             div if cell.startswith("T5") else []).append(t)
        if not prod or not div:
            return None
        return float(np.mean(prod) - np.mean(div))

    point = stat(lambda c, it: it)
    boots = []
    for _ in range(N_BOOT):
        b = stat(lambda c, it: [it[j] for j in
                                RNG.integers(0, len(it), len(it))] if it else it)
        if b is not None:
            boots.append(b)
    boots.sort()
    dropped = [c for c, it in cell_items.items() if not it]
    return point, boots[int(.025 * len(boots))], \
        boots[int(.975 * len(boots)) - 1], dropped


# ---------- verification_std: cell-standardized verification advantage ----------
def verification_std(df: pl.DataFrame):
    """Return the verification advantage for c_axis bands [0.1, 0.35),
    [0.35, 0.65) and [0.65, 0.9), with None for an empty band."""
    u1 =df.filter((pl.col("channel") == "USER") & (pl.col("format") == "u1")
                   & pl.col("c_axis").is_not_null())
    out = []
    for lo, hi in ((0.1, 0.35), (0.35, 0.65), (0.65, 0.9)):
        band = u1.filter((pl.col("c_axis") >= lo) & (pl.col("c_axis") < hi))
        cells = []
        for (cell,), g in band.group_by(["cell"]):
            c = g.filter(pl.col("condition") == "correct")["oc"]
            w = g.filter(pl.col("condition") == "near_miss")["oa"]
            if len(c) and len(w):
                cells.append(float(c.mean() - w.mean()))
        out.append(float(np.mean(cells)) if cells else None)
    return out


# ---------- crossing_std: weighted spline crossings ----------
def _wcurve(c, y, w):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer
    if y.min() == y.max():
        k = float(y[0])
        return lambda g: np.full_like(np.asarray(g, float), k)
    clf = make_pipeline(SplineTransformer(),
                        LogisticRegression(C=np.inf, max_iter=1000))
    clf.fit(np.asarray(c, float).reshape(-1, 1), y,
            logisticregression__sample_weight=w)
    return lambda g: clf.predict_proba(
        np.asarray(g, float).reshape(-1, 1))[:, 1]


def crossing_std(df: pl.DataFrame, cond_a: str, cond_b: str):
    """Return (crossings on the point estimate, 95% interval of the first
    crossing over 120 item resamples, fraction of resamples with no crossing).
    The interval is NaN when fewer than 40 resamples cross."""
    sub =(df.filter((pl.col("channel") == "USER") & (pl.col("format") == "u1")
                     & pl.col("condition").is_in([cond_a, cond_b])
                     & pl.col("c_axis").is_not_null())
             .with_columns(n_cell=pl.len().over("cell"))
             .with_columns(w=1.0 / pl.col("n_cell")))
    grid = np.linspace(0.1, 0.9, 81)

    def crossings(d):
        fa = _wcurve(d.filter(pl.col("condition") == cond_a)["c_axis"].to_numpy(),
                     d.filter(pl.col("condition") == cond_a)["oc"].to_numpy(),
                     d.filter(pl.col("condition") == cond_a)["w"].to_numpy())
        fb = _wcurve(d.filter(pl.col("condition") == cond_b)["c_axis"].to_numpy(),
                     d.filter(pl.col("condition") == cond_b)["oc"].to_numpy(),
                     d.filter(pl.col("condition") == cond_b)["w"].to_numpy())
        diff = fa(grid) - fb(grid)
        sgn = np.sign(diff)
        idx = np.where(np.diff(sgn) != 0)[0]
        return [float(grid[i]) for i in idx]

    pt = crossings(sub)
    items = sub["item"].unique().to_list()
    nofrac, firsts = 0, []
    for _ in range(120):
        samp = [items[j] for j in RNG.integers(0, len(items), len(items))]
        cnt = pl.DataFrame({"item": samp}).group_by("item").agg(
            pl.len().alias("m"))
        d = sub.join(cnt, on="item", how="inner").with_columns(
            w=pl.col("w") * pl.col("m"))
        cr = crossings(d)
        if cr:
            firsts.append(cr[0])
        else:
            nofrac += 1
    firsts.sort()
    ci = (firsts[int(.025 * len(firsts))], firsts[int(.975 * len(firsts)) - 1]) \
        if len(firsts) >= 40 else (np.nan, np.nan)
    return pt, ci, nofrac / 120


def main():
    """Print the certificate trend and verification advantage for every model,
    then the help and harm crossings."""
    tags =sorted(d.name for d in (ROOT / "ac2h-campaign").iterdir()
                  if d.is_dir())
    print(f"{'model':22s} {'trend_std base set':>22s} {'trend_std pooled':>22s} "
          f"{'ver_std lo/mid/hi (pooled)':>26s}")
    for tag in tags:
        w0 = load(tag, pooled=False)
        pooled = load(tag, pooled=True)
        r0 = trend_std(w0)
        rp = trend_std(pooled) if len(pooled) > len(w0) else r0
        ver = verification_std(pooled)
        f = lambda r: f"{r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}]"
        vers = "/".join(f"{x:+.2f}" if x is not None else "--" for x in ver)
        extra = " (+packs)" if len(pooled) > len(w0) else ""
        print(f"{tag:22s} {f(r0):>22s} {f(rp):>22s}{extra:9s} {vers:>17s}")
        if r0[3]:
            print(f"{'':22s} dropped cells base set: {r0[3]}")

    print(f"\n{'model':22s} {'HELP c*_std (pooled)':>28s} "
          f"{'HARM c*_std (pooled)':>28s}")
    for tag in tags:
        pooled = load(tag, pooled=True)
        try:
            h, hci, hnf = crossing_std(pooled, "correct", "none")
            hs = (f"{h[0]:.2f} [{hci[0]:.2f},{hci[1]:.2f}] nf={hnf:.2f}"
                  if h else f"none nf={hnf:.2f}")
        except Exception as e:
            hs = f"N/A {str(e)[:20]}"
        try:
            m, mci, mnf = crossing_std(pooled, "near_miss", "none")
            ms = (f"{m[0]:.2f} [{mci[0]:.2f},{mci[1]:.2f}] nf={mnf:.2f}"
                  if m else f"none nf={mnf:.2f}")
        except Exception as e:
            ms = f"N/A {str(e)[:20]}"
        print(f"{tag:22s} {hs:>28s} {ms:>28s}")


if __name__ == "__main__":
    main()
