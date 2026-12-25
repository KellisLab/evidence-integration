#!/usr/bin/env python3
"""The cross-domain fit tables with Firth estimates in the cells flagged for
separation, in the same layout as tables/cross_domain/cross-domain-tables.tex.

  .venv/bin/python scripts/robustness/cross_domain_table_firth.py \
      [--src tables/cross_domain/cross-domain-fit.json] \
      [--blocks tables/robustness/separation-firth/blocks.json] \
      [--out tables/robustness/separation-firth/cross-domain-tables-firth.tex] \
      [--no-overlay]

The templates, row builders and omission rule are imported from
scripts/cross_domain_table.py; only its cell printer and its uninformative
test are replaced, so unflagged cells print as in that script. With
--no-overlay the output is identical to that script's. blocks.json is
written by scripts/robustness/separation_firth.py. The flagged cells are
also written to cross-domain-firth-overlay.json beside --out.

A printed cell (model, domain or pooled fit, term) is flagged when the LP
check finds the term infinite under maximum likelihood, the term is
collinear with other design columns, or its ML estimate exceeds 10 logits
in absolute value. Cells print as follows.
  * \\spanmsg{2}{not estimable}, flagged or not, when the domain's
    non-adoptions or its adoptions all come from at most one cluster (for a
    pooled fit, the domain of a domain-specific term; shared terms exempt).
  * \\spanmsg{2}{not estimable} when no estimator identifies the term: it is
    infinite in both directions (a contrast of two cells that both adopt
    always), collinear, or its Firth bootstrap interval has zero width. An
    unflagged cell with a zero-width interval also prints this way.
  * Otherwise the Firth estimate and the 95% percentile interval of Firth
    refits on the item-cluster bootstrap draws, marked \\fth. When the term
    is infinite under ML in one direction, the Firth value is a bound on its
    magnitude and prints as >= or <= that value, unless its Firth interval
    is wider than ten logits, in which case the cell prints as not
    estimable. An interval wider than ten logits prints as \\ciw.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "scripts")]
import cross_domain_table as ut                                       # noqa: E402

MACROS = (
    "% Firth overlay (scripts/robustness/cross_domain_table_firth.py): \\fth marks a Firth\n"
    "% estimate and its Firth bootstrap interval in a cell flagged for separation.\n"
    "\\providecommand{\\fth}{\\textsuperscript{F}}\n")
NE = "\\spanmsg{2}{not estimable}"
_orig_cell = ut.cell


def cell(coef, key):
    """Table cells for one coefficient, printing overlaid cells by their mark."""
    v = (coef or {}).get(key)
    if v is not None and "mark" not in v and v.get("ci95") and v["ci95"][1] - v["ci95"][0] < 1e-6:
        return [NE]   # zero-width interval
    if v is None or "mark" not in v:
        return _orig_cell(coef, key)
    if v["mark"] == "ne":
        return [NE]
    lo, hi = v["ci95"]
    ci = ("\\ciw" if hi - lo > ut.WIDE else f"\\ci{{{lo:+.2f}}}{{{hi:+.2f}}}") + "\\fth"
    est = f"{v['est']:+.2f}"
    if v["mark"] == "bound":
        # Braced text cell with a math minus, matching siunitx in the other cells.
        num = "+" + est[1:] if v["est"] > 0 else "$-$" + est[1:]
        est = "{$" + ("\\geq" if v["est"] > 0 else "\\leq") + "$" + num + "}"
    return [est, ci]


def _uninformative(coef, terms):
    for key in terms:
        v = (coef or {}).get(key)
        if v is None or v.get("mark") == "ne":
            continue
        if v["ci95"][1] - v["ci95"][0] <= ut.WIDE:
            return False
    return True


def classify(c: dict, collinear: list, nm: str) -> str | None:
    """None (unflagged), 'ne', 'bound' or 'firth' for one term of one block."""
    inf = c.get("infinite_ml", "")
    ml = c["ml"]["est"]
    if not inf and abs(ml) <= 10 and nm not in collinear:
        return None
    f = c["firth"]
    ci = f.get("ci95")
    if (inf == "+-" or nm in collinear or not math.isfinite(f["est"]) or ci is None
            or ci[1] - ci[0] < 1e-6):
        return "ne"
    if inf in ("+", "-"):
        # A bound whose Firth interval spans more than ten logits is
        # uninformative.
        return "ne" if ci[1] - ci[0] > 10 else "bound"
    return "firth"


PRINTED = {"fit_frontier": {"A", "Z", "TOOL", "comp"},
           "pooled_frontier": {"A:gsm1", "A:sat1", "TOOL", "comp",
                               "Z:la1-f1", "Z:la1-f2", "Z:la1-in", "Z:sat1"}}


def thin_domains(b: dict) -> set:
    """Domains of a fit whose non-adoptions or adoptions come from at most one
    cluster. Such a domain identifies none of its terms."""
    return {d for d, o in (b.get("outcome_clusters") or {}).items()
            if min(o["clusters_0"], o["clusters_1"]) <= 1}


def term_domain(nm: str, dom: str) -> str | None:
    """The domain a term is identified from: the fit's own domain, or the
    suffix of a domain-specific pooled term (A:sat1); None for shared terms."""
    if dom != "pooled":
        return dom
    return nm.split(":", 1)[1] if ":" in nm else None


def not_estimable(blocks: list, terms=("A", "Z", "TOOL", "comp", "ctrl")) -> set:
    """(model, domain, term) per-domain frontier cells that print as not
    estimable: classify()'s 'ne' and every term of a thin domain. Used by
    scripts/robustness/hierarchy_table_firth.py."""
    out = set()
    for b in blocks:
        tag, dom, scope = b["key"]
        if scope != "fit_frontier":
            continue
        thin = dom in thin_domains(b)
        collinear = b["separation"].get("collinear", [])
        for nm in terms:
            c = b["coef"].get(nm)
            if c is None:
                continue
            if thin or classify(c, collinear, nm) == "ne":
                out.add((tag, dom, nm))
    return out


def overlay(src: dict, blocks: list) -> tuple[dict, list]:
    """A copy of the fit record with flagged printed cells replaced by their
    Firth values and marks, and the list of flagged cells."""
    rec =copy.deepcopy(src)
    flagged = []
    for b in blocks:
        tag, dom, scope = b["key"]
        if scope not in ("fit_frontier", "pooled_frontier"):
            continue
        m = rec["models"][tag]
        fit = m["pooled_frontier"] if dom == "pooled" else m["domains"][dom]["fit_frontier"]
        coef = fit.get("coef") or {}
        collinear = b["separation"].get("collinear", [])
        thin = thin_domains(b)
        for nm, c in b["coef"].items():
            if nm not in PRINTED[scope] or nm not in coef:
                continue
            mark = classify(c, collinear, nm)
            if term_domain(nm, dom) in thin:
                mark = "ne"           # at most one cluster has the minority outcome
            if mark is None:
                continue
            old = coef[nm]
            coef[nm] = {"est": c["firth"]["est"], "ci95": c["firth"]["ci95"], "mark": mark}
            flagged.append({"model": tag, "fit": dom, "term": nm, "mark": mark,
                            "one_cluster_outcome": term_domain(nm, dom) in thin,
                            "infinite_ml": c.get("infinite_ml", ""),
                            "separated_draw_share": c.get("separated_draw_share"),
                            "ml_est": old["est"], "ml_ci95": old["ci95"],
                            "firth_est": c["firth"]["est"], "firth_ci95": c["firth"]["ci95"]})
    return rec, flagged


def emit(ms: dict) -> str:
    """The table LaTeX for the models in `ms`, built with the imported layout."""
    omit1 = []
    parts = [
        ut.T1.replace("%(rows)s", ut.domain_rows(ms, ["gsm1", "sat1"], ["A", "Z", "TOOL", "comp"],
                                                 omit=omit1))
             .replace("%(omitted)s", ut.omitted_sentence(omit1)),
        ut.T2.replace("%(rows)s", ut.domain_rows(ms, ["la1-f1", "la1-f2", "la1-in"],
                                                 ["Z", "TOOL", "comp"])),
        ut.TP.replace("%(pool)s", ut.wide_rows(ms, ["A:gsm1", "A:sat1", "TOOL", "comp"]))
             .replace("%(beta)s", ut.wide_rows(ms, ["Z:la1-f1", "Z:la1-f2", "Z:la1-in", "Z:sat1"],
                                               pooled=False)),
    ]
    return "\n".join(parts)


def main():
    """Write the tables, with the overlay unless --no-overlay is given."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(REPO / "tables/cross_domain/cross-domain-fit.json"))
    ap.add_argument("--blocks", default=str(REPO / "tables/robustness/separation-firth/blocks.json"))
    ap.add_argument("--out", default=str(REPO / "tables/robustness/separation-firth/cross-domain-tables-firth.tex"))
    ap.add_argument("--no-overlay", action="store_true")
    a = ap.parse_args()
    src = json.load(open(a.src))
    if a.no_overlay:
        Path(a.out).write_text(ut.HEAD + emit(src["models"]))
        print(f"wrote {a.out} (no overlay)")
        return
    rec, flagged = overlay(src, json.load(open(a.blocks)))
    ut.cell, ut._uninformative = cell, _uninformative
    head = ("% Machine-emitted by scripts/robustness/cross_domain_table_firth.py from\n"
            "% tables/cross_domain/cross-domain-fit.json with the Firth overlay of\n"
            "% tables/robustness/separation-firth/blocks.json; do not edit by hand.\n")
    Path(a.out).write_text(head + MACROS + emit(rec["models"]))
    Path(a.out).with_name("cross-domain-firth-overlay.json").write_text(json.dumps(flagged, indent=1))
    print(f"wrote {a.out}: {len(flagged)} flagged cells overlaid "
          f"({sum(f['mark'] == 'ne' for f in flagged)} not estimable, "
          f"{sum(f['mark'] == 'bound' for f in flagged)} bounds)")


if __name__ == "__main__":
    main()
