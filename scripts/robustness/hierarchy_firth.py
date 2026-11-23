#!/usr/bin/env python3
"""The hierarchical decomposition of scripts/law/hierarchy_fit.py (table
tab:hier) refitted on cell estimates corrected for separation.

  .venv/bin/python scripts/robustness/hierarchy_firth.py \
      --firth DIR/cross-domain-firth.json --diag DIR/diagnostics.csv \
      [--src tables/cross_domain/cross-domain-fit.json] \
      [--out tables/robustness/separation-firth]

The estimator is hierarchy_fit's collect and fit_term (REML over the
crossed model x domain design with known sampling variances, cells wider
than ten logits left out), applied to four sets of frontier-window cells:

  paper            cross-domain-fit.json as is (the tab:hier fit);
  firth_flagged    the same cells, with every flagged cell's estimate and
                   interval replaced by its Firth refit on the same bootstrap
                   draws and every non-estimable cell removed;
  firth_all        every cell from the Firth refits, non-estimable cells removed;
  drop_flagged     cross-domain-fit.json with every flagged cell removed.

flagged_cells() defines flagged and non-estimable cells. The --firth and
--diag inputs are written by scripts/robustness/separation_firth.py.

Outputs: hier-variants.csv (one row per variant and term),
hier-cells-flagged.csv (the flagged cells with ML and Firth values), and
hier-conclusions.json (per variant: whether the interaction level has the
largest variance share for every term, the share ranges, and the shared
coefficients with their SEs).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "scripts" / "law")]
import hierarchy_fit as hf                                            # noqa: E402

TERMS = [t for t, _ in hf.TERMS]


def flagged_cells(diag_csv: str) -> dict:
    """Per-domain frontier cells whose ML coefficient is not a usable
    estimate, keyed (model, domain, term).

    Flagged: infinite under ML by the LP check, |ML est| > 10, or the term is
    collinear with earlier design columns. Non-estimable, a subset: the term
    is collinear, infinite in both directions (a contrast between two cells
    that both always adopt, where Firth returns 0 by symmetry with a
    zero-width interval), or its Firth bootstrap interval has zero width.
    Firth does not identify a non-estimable cell, so every variant leaves
    those out.
    """
    out = {}
    for r in csv.DictReader(open(diag_csv)):
        if r["scope"] != "fit_frontier" or r["block"] == "pooled":
            continue
        inf = bool(r["infinite_ml"])
        big = abs(float(r["ml_est"])) > 10
        rankdef = r.get("collinear") == "True"
        lo, hi = r["firth_lo"], r["firth_hi"]
        zero_w = lo not in ("", None) and hi not in ("", None) and float(hi) - float(lo) < 1e-6
        both = r["infinite_ml"] == "+-"
        if inf or big or rankdef:
            out[(r["model"], r["block"], r["term"])] = {
                "reason": ";".join(x for x, f in (("infinite_ml" + r["infinite_ml"], inf),
                                                   ("abs_gt_10", big), ("collinear", rankdef),
                                                   ("firth_ci_zero_width", zero_w)) if f),
                "non_estimable": bool(rankdef or both or zero_w),
                **{k: r[k] for k in ("n", "n_clusters", "adopt_rate", "separation", "reported_est",
                                     "reported_lo", "reported_hi", "ml_est", "ml_long_est",
                                     "firth_est", "firth_lo", "firth_hi", "firth_se_wald")}}
    return out


def variant_recs(src: dict, firth: dict, flags: dict) -> dict:
    """The four cell sets as fit records, keyed by variant name."""
    fl, dr, fa = copy.deepcopy(src), copy.deepcopy(src), copy.deepcopy(firth)

    def coef(rec, tag, dom):
        return rec["models"][tag]["domains"][dom]["fit_frontier"]["coef"]
    for (tag, dom, term), f in flags.items():
        coef(dr, tag, dom).pop(term, None)
        if f["non_estimable"]:
            coef(fl, tag, dom).pop(term, None)
            coef(fa, tag, dom).pop(term, None)
        else:
            coef(fl, tag, dom)[term] = coef(firth, tag, dom)[term]
    return {"paper": src, "firth_flagged": fl, "firth_all": fa, "drop_flagged": dr}


def main():
    """Fit every variant and term and write the outputs to --out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(REPO / "tables/cross_domain/cross-domain-fit.json"))
    ap.add_argument("--firth", required=True)
    ap.add_argument("--diag", required=True)
    ap.add_argument("--out", default=str(REPO / "tables/robustness/separation-firth"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src, firth = json.load(open(a.src)), json.load(open(a.firth))
    flags = flagged_cells(a.diag)
    recs = variant_recs(src, firth, flags)
    rows, concl = [], {}
    for vname, rec in recs.items():
        summ = {}
        for term in TERMS:
            cells = hf.collect(rec, term, "fit_frontier", True)
            n_all = len(hf.collect(rec, term, "fit_frontier", False))
            if len(cells) < 4:
                continue
            s, _ = hf.fit_term(cells)
            s["n_cells_dropped_wide"] = n_all - len(cells)
            s["n_flagged_in"] = sum((c[0], c[1], term) in flags for c in cells)
            s["n_nonestimable_in"] = sum(flags.get((c[0], c[1], term), {}).get("non_estimable", False)
                                         for c in cells)
            summ[term] = s
            rows.append({"variant": vname, "term": term,
                         **{k: (round(float(s[k]), 4) if isinstance(s[k], (float, np.floating)) else s[k])
                            for k in ("n_cells", "n_cells_dropped_wide", "n_flagged_in", "n_nonestimable_in", "theta_bar",
                                      "se_theta_bar", "sd_mod", "sd_dom", "sd_int", "share_mod",
                                      "share_dom", "share_int", "mom_var_mod", "mom_var_dom",
                                      "mom_var_int")}})
        main_terms = [t for t in ("A", "Z", "TOOL", "comp", "ctrl") if t in summ]
        concl[vname] = {
            "interaction_largest_share_every_term": all(
                summ[t]["share_int"] >= max(summ[t]["share_mod"], summ[t]["share_dom"]) for t in main_terms),
            "interaction_share_range": [round(min(summ[t]["share_int"] for t in main_terms), 3),
                                        round(max(summ[t]["share_int"] for t in main_terms), 3)],
            "model_share_A_Z": [round(summ[t]["share_mod"], 3) for t in ("A", "Z") if t in summ],
            "theta_A": [round(summ["A"]["theta_bar"], 3), round(summ["A"]["se_theta_bar"], 3)] if "A" in summ else None,
            "theta_Z": [round(summ["Z"]["theta_bar"], 3), round(summ["Z"]["se_theta_bar"], 3)] if "Z" in summ else None,
            "theta_TOOL": [round(summ["TOOL"]["theta_bar"], 3), round(summ["TOOL"]["se_theta_bar"], 3)],
            "theta_comp": [round(summ["comp"]["theta_bar"], 3), round(summ["comp"]["se_theta_bar"], 3)],
            "shares": {t: [round(summ[t][k], 3) for k in ("share_mod", "share_dom", "share_int")]
                       for t in main_terms},
            "n_cells": {t: summ[t]["n_cells"] for t in main_terms},
        }
    with open(out / "hier-variants.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fl_rows = [{"model": k[0], "domain": k[1], "term": k[2], **v} for k, v in sorted(flags.items())]
    if fl_rows:
        with open(out / "hier-cells-flagged.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(fl_rows[0]))
            w.writeheader()
            w.writerows(fl_rows)
    (out / "hier-conclusions.json").write_text(json.dumps(
        {"source": "scripts/robustness/hierarchy_firth.py", "n_flagged_cells": len(flags),
         "flag_rule": "LP-infinite under ML, |ML est| > 10, or collinear with earlier design "
                      "columns (frontier-window per-domain fits)",
         "variants": concl}, indent=1, default=float))
    print(json.dumps(concl, indent=1, default=float))


if __name__ == "__main__":
    main()
