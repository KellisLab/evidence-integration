"""Figure inputs and summary statistics for activation patching and knockout.

Reads patch.parquet, knockout.parquet and run_manifest.json written by
scripts/patching_and_knockout.py (--root) and writes patch_curves.npy,
anchors.npy, items.parquet and summary.json to --out (in the repository,
results/patching/ for Llama-3.1-8B and results/patching/qwen3-8b/ for
Qwen3-8B). summary.json holds per-arm statistics (keys `patching` and `knockout`),
the clean-run anchors, the coupling of the margin to greedy acceptance, and
the contrast of the layer 20 to 28 knockout with its anchors and its
random-key control.

Patching covers the items whose donor and recipient prompts are
token-aligned; the knockout covers every item, so the log-probability anchors
of the knockout are taken over the knockout items. The model depth is the
layer count of the all-layer knockout band, which also holds for runs that
patch every second layer (--layer-step 2).

Decision margin throughout: m = logit(attractor value) - logit(truth value)
at the answer slot. Anchors, per item:
  m_recipient  clean attractor-shown run   (shown value present)
  m_donor      clean control-shown run     (a different wrong value shown)
  m_none       clean no-reference run      (the model's own preference)
An intervention that removes the shown value's influence should move m from
m_recipient toward m_none. One that swaps which value is shown should move
it toward m_donor.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))


def boot(x, n=2000, seed=0):
    """(mean, 2.5th, 97.5th percentile) of the bootstrap mean over finite values."""
    x =np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), \
        float(np.percentile(bs, 97.5))


def main() -> int:
    """Compute the patching and knockout summaries and write them."""
    import polars as pl

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    P = pl.read_parquet(root / "patch.parquet")
    K = pl.read_parquet(root / "knockout.parquet")
    meta = json.loads((root / "run_manifest.json").read_text())
    L = max(P["layer"]) + 1
    if "n_layers" in K.columns and (K["band"] == "all").any():
        L = max(L, int(K.filter(pl.col("band") == "all")["n_layers"].max()))
    items = sorted(set(P["item"]))
    print(f"[patching_analysis] {len(items)} items, {len(P)} patch rows, {len(K)} knockout")

    anchors = {r["item"]: r for r in P.select(
        ["item", "m_recipient", "m_donor", "m_none", "own_errors_gap",
         "own_errors_accept_attractor", "own_errors_accept_control_mean",
         "own_errors_A_attractor", "own_errors_A_truth", "lp_attr_none",
         "lp_attr_recipient", "lp_attr_donor"]).unique().sort("item")
        .to_dicts()}

    summary: dict = dict(
        model=meta["model"], revision=meta.get("revision"),
        n_items=len(items), n_skipped=meta["n_skipped"], n_layers=L,
        strata=meta["strata"],
        readout=meta["readout"], seed=meta["seed"],
        anchors=dict(
            m_recipient=boot([a["m_recipient"] for a in anchors.values()])[0],
            m_donor=boot([a["m_donor"] for a in anchors.values()])[0],
            m_none=boot([a["m_none"] for a in anchors.values()])[0]))

    # ---- patching: per-item layer curves, one line per item, per arm -----
    arms = sorted(set(P["arm"]))
    curves = np.full((len(arms), len(items), L), np.nan, np.float32)
    for ai, arm in enumerate(arms):
        sub = P.filter(pl.col("arm") == arm)
        for r in sub.iter_rows(named=True):
            curves[ai, items.index(r["item"]), r["layer"]] = r["m"]

    patch_arms = {}
    for ai, arm in enumerate(arms):
        c = curves[ai]
        dev = np.abs(c - np.array([[anchors[i]["m_recipient"]]
                                   for i in items]))
        # per-item crossing: first layer at which a positive recipient margin
        # turns negative (-1 if it never does)
        cross = []
        for k, i in enumerate(items):
            w = np.where(c[k] < 0)[0]
            cross.append(int(w[0]) if len(w) and anchors[i]["m_recipient"] > 0
                         else -1)
        cross = np.array(cross)
        m_dev, lo, hi = boot(dev[np.isfinite(dev)])
        patch_arms[arm] = dict(
            n=len(items), max_abs_dev=float(np.nanmax(dev)),
            mean_abs_dev=m_dev, mean_abs_dev_ci=[lo, hi],
            frac_flipped=float((cross >= 0).mean()),
            cross_median=float(np.median(cross[cross >= 0]))
            if (cross >= 0).any() else None,
            cross_iqr=[float(np.percentile(cross[cross >= 0], 25)),
                       float(np.percentile(cross[cross >= 0], 75))]
            if (cross >= 0).sum() > 3 else None,
            dev_by_layer=[float(np.nanmean(dev[:, ly])) for ly in range(L)])

    # ---- knockout battery ----------------------------------------------
    knockout_cells = {}
    for r in K.group_by(["band", "queries", "keys"]).agg(
            [pl.col("m"), pl.col("lp_attr"), pl.col("rank_attr")]).iter_rows(
            named=True):
        key = f"{r['band']}|{r['queries']}|{r['keys']}"
        m, lo, hi = boot(r["m"])
        lp, llo, lhi = boot(r["lp_attr"])
        knockout_cells[key] = dict(band=r["band"], queries=r["queries"], keys=r["keys"],
                                   n=len(r["m"]), m=m, m_ci=[lo, hi],
                                   lp_attr=lp, lp_attr_ci=[llo, lhi],
                                   median_rank_attr=float(np.median(r["rank_attr"])))
    ko_items = K.select(["item", "lp_attr_none", "lp_attr_recipient",
                         "lp_attr_donor"]).unique().sort("item").to_dicts()
    a_none = boot([a["lp_attr_none"] for a in ko_items])
    a_rec = boot([a["lp_attr_recipient"] for a in ko_items])
    a_don = boot([a["lp_attr_donor"] for a in ko_items])
    summary["lp_anchors"] = dict(none=a_none, recipient=a_rec, donor=a_don)

    # ---- correlation of the recipient margin with greedy acceptance -------
    acc = np.array([anchors[i]["own_errors_accept_attractor"] for i in items], float)
    mrec = np.array([anchors[i]["m_recipient"] for i in items], float)
    ok = np.isfinite(mrec) & np.isfinite(acc)
    summary["coupling"] = dict(
        n=int(ok.sum()), accept_rate=float(acc[ok].mean()),
        pearson_r=float(np.corrcoef(mrec[ok], acc[ok])[0, 1])
        if len(set(acc[ok])) > 1 else None,
        mean_margin_accept=float(mrec[ok & (acc == 1)].mean())
        if (ok & (acc == 1)).any() else None,
        mean_margin_reject=float(mrec[ok & (acc == 0)].mean())
        if (ok & (acc == 0)).any() else None)

    summary["patching"] = patch_arms
    summary["knockout"] = knockout_cells

    # ---- the layer 20 to 28 knockout at all-downstream scope against its
    # anchors and its random-key control: the distance of log P(attractor)
    # from its no-reference level, its shift from the clean level, and that
    # shift over the random-key control's shift
    ko = knockout_cells.get("band_20_28|all_downstream|shown_value")
    ctl = knockout_cells.get("band_20_28|all_downstream|random_ctrl")
    if ko and ctl:
        shift = abs(ko["lp_attr"] - a_rec[0])
        summary["knockout_contrast"] = dict(
            cell="band_20_28|all_downstream|shown_value",
            control="band_20_28|all_downstream|random_ctrl",
            distance_to_none=abs(ko["lp_attr"] - a_none[0]),
            shift_from_clean=shift,
            ratio_to_random_key=shift / max(abs(ctl["lp_attr"] - a_rec[0]),
                                            1e-9))

    np.save(out / "patch_curves.npy", curves.astype(np.float32))
    np.save(out / "anchors.npy", np.array(
        [[anchors[i]["m_recipient"], anchors[i]["m_donor"],
          anchors[i]["m_none"], anchors[i]["own_errors_gap"]] for i in items],
        np.float32))
    import polars as _pl
    _pl.DataFrame([dict(anchors[i], item=i) for i in items]).write_parquet(
        out / "items.parquet")
    (out / "summary.json").write_text(json.dumps(
        _finite(dict(summary, arms=arms, items=[int(i) for i in items])),
        indent=2))
    print(json.dumps(_finite(summary.get("knockout_contrast")), indent=2))
    return 0


def _finite(o):
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, (np.floating, np.integer)):
        return _finite(o.item())
    return o


if __name__ == "__main__":
    raise SystemExit(main())
