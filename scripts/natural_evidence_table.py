#!/usr/bin/env python3
"""The main-text results table for the three natural-evidence benchmarks.

Reads the analysis JSONs of the ProcessBench, own-GSM8K-error and CRAG
experiments from tables/processbench, tables/gsm8k_errors and tables/crag and
writes one LaTeX row per model, in the order of the ProcessBench analysis:

  ProcessBench  rejection of wrong solutions by the final-answer judge with
                working allowed; terse adoption of the solutions it rejected
                (Q-)
  own errors    adoption of the receiver's own attractor; Delta_self, its
                paired difference from the matched control
  CRAG          accuracy over all items when never, always, by popularity
                threshold and by the frontier rule (held-out for the two
                fitted rules), the best of the four in bold

A model with a trial cell below the parse-rate floor in the own-error
analysis (`parse_floor.cells_below_floor`) is marked \\sdgr. The table only
reads stored point estimates.

    python scripts/natural_evidence_table.py [--out tables/natural_evidence/tab-natural-evidence.tex]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
SOURCES = {
    "a": TABLES / "processbench/processbench-analysis.json",
    "b": TABLES / "gsm8k_errors/gsm8k_errors-analysis.json",
    "c": TABLES / "crag/crag-analysis.json",
}
OUT = TABLES / "natural_evidence/tab-natural-evidence.tex"
POLICIES = ("never", "always", "pop", "frontier")


def _f(x: float, signed: bool = False) -> str:
    s = f"{x:+.2f}" if signed else f"{x:.2f}"
    return "0.00" if s == "-0.00" else s


def rows(a: dict, b: dict, c: dict) -> list[str]:
    """The LaTeX body rows from the ProcessBench (`a`), own-error (`b`) and
    CRAG (`c`) analyses, joined on model display name."""
    by_name = lambda res: {m["name"]: m for m in res["models"].values()}
    bb, cc = by_name(b), by_name(c)
    out = []
    for m in a["models"].values():
        name = m["name"]
        rb, rc = bb[name], cc[name]
        rj = m["checking"]["c_sol_final:working"]["reject_wrong"]["point"]
        q = m["primary"]["q_minus"]["point"]
        p = rb["primary"]
        mark = "\\sdgr" if (rb.get("parse_floor") or {}).get("cells_below_floor") else ""
        acc = {k: rc["policy"]["primary"]["accuracy"][k]["point"] for k in POLICIES}
        best = max(round(v, 2) for v in acc.values())
        cells = [name + mark, _f(rj), _f(q), _f(p["self_rate"]["point"]),
                 _f(p["delta_self"]["point"], signed=True)]
        cells += ["\\bfseries " + _f(acc[k]) if round(acc[k], 2) == best else _f(acc[k])
                  for k in POLICIES]
        out.append(" & ".join(cells) + r" \\")
    return out


def latex(a: dict, b: dict, c: dict) -> str:
    """The complete table environment, caption counts read from the analyses."""
    n_items = next(iter(c["models"].values()))["policy"]["primary"]["n_items"]
    an = next(iter(a["models"].values()))["n"]
    return (
        "% Machine-emitted by scripts/natural_evidence_table.py from the ProcessBench, "
        "own-GSM8K-error and CRAG analysis JSONs; do not edit by hand.\n" + r"""\begin{table}[!htb]
\caption{Results on three public benchmarks with natural evidence.
\emph{ProcessBench}: share of the """ + str(an["wrong"]) + r""" wrong model-written GSM8K solutions
that the model's own checker rejects when allowed to work, and share of those
rejected solutions that it adopts when answering directly. \emph{Own GSM8K
errors}: adoption of the model's own characteristic error, and its excess over
a control value at the same distance from the gold, paired within item.
\emph{CRAG}: accuracy on """ + str(n_items) + r""" questions when the model never
retrieves, always reads the top search passage, retrieves by a popularity
threshold, or retrieves when the passage's expected reliability exceeds its
frontier; the two fitted rules are scored on held-out halves, and the best
rule is in bold. Intervals are in
Appendix~\ref{app:realworld}.}
\label{tab:natural-evidence}
\centering
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\sisetup{detect-weight=true, detect-inline-weight=math}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l Y{1.2} Y{1.2} Y{1.2} P{+1.2} Y{1.2} Y{1.2} Y{1.2} Y{1.2}}
\toprule
& \multicolumn{2}{c}{ProcessBench} & \multicolumn{2}{c}{Own GSM8K errors} & \multicolumn{4}{c}{CRAG accuracy} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-9}
Model & {rejected} & {adopted} & {adopted} & {over control} & {never} & {always} & {popularity} & {frontier} \\
\midrule
""" + "\n".join(rows(a, b, c)) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\tabnotes{\sdgr\ Its own-error estimates are reported descriptively, since some of its tool-channel replies were unreadable.}
\end{table}
""")


def main() -> int:
    """Read the three analyses and write the table to --out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    res = {k: json.loads(p.read_text()) for k, p in SOURCES.items()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(latex(res["a"], res["b"], res["c"]))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
