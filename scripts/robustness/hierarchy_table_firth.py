#!/usr/bin/env python3
"""The hierarchical decomposition table (tab:hier) with Firth estimates in
flagged cells, in the layout of tables/hierarchy/tab-hierarchy.tex.

  python scripts/robustness/hierarchy_table_firth.py \
      [--variant firth_flagged | firth_all | drop_flagged | paper] \
      [--out tables/robustness/separation-firth/tab-hierarchy-firth.tex]

The estimator is collect and fit_term from scripts/law/hierarchy_fit.py. The
cell inputs are the variants built by scripts/robustness/hierarchy_firth.py.
The script takes tab-hierarchy.tex as a template and replaces its two data
blocks with new rows. Before writing, it checks that the paper variant
reproduces tab-hierarchy.tex byte for byte. For any other variant it removes
the cells that print as not estimable, writes their list to
hierarchy-firth-dropped.json and the per-term summaries to
hierarchy-firth-summary.json next to the output, marks Firth cells with a
superscript F, and replaces the caption sentence and header comment.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "scripts" / "law")]
import hierarchy_fit as hf                                            # noqa: E402
from hierarchy_firth import flagged_cells, variant_recs               # noqa: E402
from cross_domain_table_firth import not_estimable                    # noqa: E402

CURRENT = REPO / "tables/hierarchy/tab-hierarchy.tex"
SEP = REPO / "tables/robustness/separation-firth"
DOMAIN_NAME = {"gsm1": "WORD", "sat1": "SAT", "la1-f1": "LINSYS rows",
               "la1-f2": "LINSYS residual", "la1-in": "LINSYS norm gap"}
CAPTION_OLD = ("Cells wider than ten logits are left out and counted under \\emph{wide}, "
               "and \\emph{dom.} counts domains.")
CAPTION_NEW = ("Cells whose maximum-likelihood coefficient is infinite or exceeds ten logits "
               "enter with their Firth estimates and Firth bootstrap variances, marked F in "
               "the lower panel, and cells that "
               "no estimator identifies are left out. Cells wider than ten logits are left out "
               "and counted under \\emph{wide}, and \\emph{dom.} counts domains.")
HEAD_OLD = ("% Machine-emitted by scripts/law/hierarchy_fit.py from cross-domain-fit.json; "
            "do not edit by hand.\n")
HEAD_NEW = ("% Machine-emitted by scripts/robustness/hierarchy_table_firth.py (hierarchy_fit.py's estimator)\n"
            "% from cross-domain-fit.json with Firth estimates in flagged cells; do not edit by hand.\n"
            "\\providecommand{\\fth}{\\textsuperscript{F}}\n")


def summarize(rec: dict, flags: dict):
    """Fit each term over its identified frontier cells (at least four).

    Returns the per-term summaries and the cell rows; a cell's "firth" field
    is true when it is flagged in `flags` and estimable.
    """
    summary, cells = {}, []
    for term, _ in hf.TERMS:
        rows = hf.collect(rec, term, "fit_frontier", True)
        n_all = len(hf.collect(rec, term, "fit_frontier", False))
        if len(rows) < 4:
            continue
        s, cs = hf.fit_term(rows)
        s["n_cells_dropped_wide"] = n_all - len(rows)
        summary[term] = s
        for c in cs:
            c["term"] = term
            c["firth"] = (c["model"], c["domain"], term) in flags and \
                not flags[(c["model"], c["domain"], term)]["non_estimable"]
        cells += cs
    return summary, cells


def body(summary, cells, mark_firth: bool):
    """LaTeX rows: one per term (upper panel), and the three widest cells of
    each of the first four terms (lower panel)."""
    up = []
    for term, label in hf.TERMS:
        s = summary.get(term)
        if not s:
            continue
        up.append(f"{label} & {s['n_cells']} & {s['n_cells_dropped_wide']} & {s['n_domains']} & "
                  f"{hf.f2(s['theta_bar'])} & {hf.f3(s['se_theta_bar'])} & {hf.f2u(s['sd_mod'])} & "
                  f"{hf.f2u(s['sd_dom'])} & {hf.f2u(s['sd_int'])} & {hf.f2u(s['share_mod'])} & "
                  f"{hf.f2u(s['share_dom'])} & {hf.f2u(s['share_int'])} \\\\")
    lo = []
    for term, label in hf.TERMS[:4]:
        cs = sorted((c for c in cells if c["term"] == term), key=lambda c: -c["se"])
        for c in cs[:3]:
            wide = c["se"] * 2 * hf.Z975 > 10
            se = "\\ciw" if wide else f"{c['se']:.2f}"
            if mark_firth and c["firth"]:
                se += "\\fth"
            lo.append(f"{label} & {hf.NAMES[c['model']]} & {DOMAIN_NAME[c['domain']]} & {c['n']} & "
                      f"{hf.f2(c['est'])} & {se} & {hf.f2(c['blup'])} & {c['own_weight']:.2f} \\\\")
    return up, lo


def render(template: str, up: list, lo: list) -> str:
    """Replace the two data blocks of the template with new rows."""
    parts = template.split("\\midrule\n")
    assert len(parts) == 3, "unexpected tab-hierarchy.tex layout"
    first_tail = parts[1][parts[1].index("\\bottomrule"):]
    second_tail = parts[2][parts[2].index("\\bottomrule"):]
    return (parts[0] + "\\midrule\n" + "\n".join(up) + "\n" + first_tail
            + "\\midrule\n" + "\n".join(lo) + "\n" + second_tail)


def main():
    """Build the chosen variant's table and write it with its side files."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(REPO / "tables/cross_domain/cross-domain-fit.json"))
    ap.add_argument("--firth", default=str(SEP / "cross-domain-firth.json"))
    ap.add_argument("--diag", default=str(SEP / "diagnostics.csv"))
    ap.add_argument("--blocks", default=str(SEP / "blocks.json"))
    ap.add_argument("--variant", default="firth_flagged",
                    choices=("paper", "firth_flagged", "firth_all", "drop_flagged"))
    ap.add_argument("--out", default=str(SEP / "tab-hierarchy-firth.tex"))
    a = ap.parse_args()
    template = CURRENT.read_text()
    src, firth = json.load(open(a.src)), json.load(open(a.firth))
    flags = flagged_cells(a.diag)
    recs = variant_recs(src, firth, flags)
    # layout check: the paper variant must reproduce the template exactly
    s0, c0 = summarize(recs["paper"], {})
    if render(template, *body(s0, c0, False)) != template:
        raise SystemExit("the paper variant does not reproduce the current tab-hierarchy.tex")
    if a.variant != "paper":
        # cells the tables print as not estimable leave the fit entirely
        # (cross_domain_table_firth.not_estimable)
        dropped = []
        for tag, dom, term in sorted(not_estimable(json.load(open(a.blocks)))):
            coef = recs[a.variant]["models"][tag]["domains"][dom]["fit_frontier"].get("coef") or {}
            if coef.pop(term, None) is not None:
                dropped.append([tag, dom, term])
        Path(a.out).with_name("hierarchy-firth-dropped.json").write_text(json.dumps(dropped, indent=1))
    s1, c1 = summarize(recs[a.variant], flags)
    tex = render(template, *body(s1, c1, a.variant != "paper"))
    if a.variant != "paper":
        assert tex.count(CAPTION_OLD) == 1 and tex.count(HEAD_OLD) == 1
        tex = tex.replace(CAPTION_OLD, CAPTION_NEW).replace(HEAD_OLD, HEAD_NEW)
    Path(a.out).write_text(tex)
    if a.variant != "paper":
        Path(a.out).with_name("hierarchy-firth-summary.json").write_text(json.dumps(
            {t: {k: v for k, v in d.items() if not isinstance(v, (list, dict))}
             for t, d in s1.items()}, indent=1, default=float))
    print(f"wrote {a.out} ({a.variant}); layout check against {CURRENT.name} passed")


if __name__ == "__main__":
    main()
