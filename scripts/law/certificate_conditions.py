#!/usr/bin/env python3
"""Certificate conditions of the last-digit ladder in the extended arithmetic
set: which cheap necessary conditions each rung preserves or breaks, item by
item.

  python scripts/law/certificate_conditions.py \
      [--corpus $EI_RUNS/ac2h-campaign/corpus.json] \
      [--frontier $EI_RUNS/support-score-campaign/llama-31-8b-instruct/support_score.parquet] \
      [--outdir figures/data/law/certificate_conditions] [--tex tables/certificate_conditions/tab-certificate-conditions.tex]

Inputs. corpus.json (each item has a template T1..T6, an operand tuple and a
truth) and, optionally, a parquet whose `item` column lists a set of swept
items. The default is the support-score file of Llama-3.1-8B, written by
scripts/support_scores.py, whose items are the ones in that model's sweeps.
Corpus items whose idx is in that set form the 'frontier' scope, and the
fractions are reported for it and for the whole corpus.

Estimator. For each item and each rung the shown value is truth + delta with
delta = 1 (near_miss), 10 / 11, 30 / 29, 90 / 89 (ld_keep / ld_break), as
in src/evidence_integration/arithmetic_tasks.py. A rung preserves a condition
on an item when the shown value and the truth agree on it: last digit (mod 10),
digit sum (mod 9), parity (mod 2), mod 3, mod 4, mod 5, digit count, sign,
and the magnitude bound (the value lies in the closed interval spanned by the
pairwise products of the operands). The table entry is the fraction of items
on which the rung preserves the condition. A fraction of exactly 1 or 0 is
fixed by the construction (delta fixes the residue), and a fraction strictly
between depends on the item. The truth itself is a reference row for the
item-dependent conditions.

Outputs. certificate_conditions.csv in --outdir (rows: scope x template x
rung x condition) and the --tex table, built from the frontier scope when the
--frontier file exists and from the corpus otherwise.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import SCRATCH, write  # noqa: E402

RUNGS = [("truth", 0), ("near_miss", 1), ("ld_keep_10", 10), ("ld_break_11", 11),
         ("ld_keep_30", 30), ("ld_break_29", 29), ("ld_keep_90", 90), ("ld_break_89", 89)]
RUNG_NAME = {"truth": "truth (reference)", "near_miss": r"near miss ($+1$)",
             "ld_keep_10": r"keep $+10$", "ld_break_11": r"break $+11$",
             "ld_keep_30": r"keep $+30$", "ld_break_29": r"break $+29$",
             "ld_keep_90": r"keep $+90$", "ld_break_89": r"break $+89$"}
CONDITIONS = ["mod10", "mod9", "mod2", "mod3", "mod4", "mod5", "digits", "sign", "prodrange"]
CONDITION_NAME = {"mod10": "last digit", "mod9": "digit sum", "mod2": "parity", "mod3": "mod 3",
              "mod4": "mod 4", "mod5": "mod 5", "digits": "digit count", "sign": "sign",
              "prodrange": "product range"}


def conditions(shown: int, truth: int, ops) -> dict:
    """Whether shown agrees with truth on each condition in CONDITIONS."""
    prods = [a * b for a, b in itertools.combinations(ops, 2)]
    lo, hi = min(prods), max(prods)
    return {
        "mod10": (shown - truth) % 10 == 0,
        "mod9": (shown - truth) % 9 == 0,
        "mod2": (shown - truth) % 2 == 0,
        "mod3": (shown - truth) % 3 == 0,
        "mod4": (shown - truth) % 4 == 0,
        "mod5": (shown - truth) % 5 == 0,
        "digits": len(str(abs(shown))) == len(str(abs(truth))),
        "sign": np.sign(shown) == np.sign(truth),
        "prodrange": lo <= shown <= hi,
    }


def agreement_flags(items):
    """{(template, rung, condition): [agreement flags]}, with template "all"
    pooling every item."""
    acc = {}
    for it in items:
        t = int(it["truth"])
        for rung, delta in RUNGS:
            c = conditions(t + delta, t, it["ops"])
            for k, v in c.items():
                acc.setdefault((it["template"], rung, k), []).append(bool(v))
                acc.setdefault(("all", rung, k), []).append(bool(v))
    return acc


def main():
    """Tabulate each scope, write the CSV, print a summary and write the table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(SCRATCH / "ac2h-campaign/corpus.json"))
    ap.add_argument("--frontier", default=str(SCRATCH / "support-score-campaign/llama-31-8b-instruct/support_score.parquet"))
    ap.add_argument("--outdir", default="figures/data/law/certificate_conditions")
    ap.add_argument("--tex", default="tables/certificate_conditions/tab-certificate-conditions.tex")
    a = ap.parse_args()
    corpus = json.load(open(a.corpus))
    scopes = {"corpus": corpus}
    if a.frontier and os.path.exists(a.frontier):
        import polars as pl
        ids = set(pl.read_parquet(a.frontier, columns=["item"])["item"].unique().to_list())
        scopes["frontier"] = [it for it in corpus if it["idx"] in ids]
    os.makedirs(a.outdir, exist_ok=True)
    rows = []
    table = {}
    for scope, items in scopes.items():
        acc = agreement_flags(items)
        for (tpl, rung, cond), flags in sorted(acc.items()):
            frac = float(np.mean(flags))
            rows.append({"scope": scope, "template": tpl, "rung": rung, "condition": cond,
                         "n_items": len(flags), "agree_frac": frac})
            if tpl == "all":
                table[(scope, rung, cond)] = (frac, len(flags))
    with open(os.path.join(a.outdir, "certificate_conditions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scope", "template", "rung", "condition", "n_items", "agree_frac"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.outdir}/certificate_conditions.csv ({len(rows)} rows)")
    for scope in scopes:
        print(f"-- {scope}: {len(scopes[scope])} items")
        print("rung".ljust(14) + "".join(c.rjust(11) for c in CONDITIONS))
        for rung, _ in RUNGS:
            print(rung.ljust(14) + "".join(f"{table[(scope, rung, c)][0]:11.3f}" for c in CONDITIONS))
    # The table uses the frontier scope when it was read, else the corpus.
    scope = "frontier" if "frontier" in scopes else "corpus"
    n_items = len(scopes[scope])
    body = []
    for rung, _ in RUNGS:
        cells = []
        for c in CONDITIONS:
            v = table[(scope, rung, c)][0]
            cells.append("1" if v == 1.0 else ("0" if v == 0.0 else f"{v:.2f}"))
        body.append(f"{RUNG_NAME[rung]} & " + " & ".join(cells) + r" \\")
        if rung == "truth":
            body.append(r"\midrule")
    n_corpus = len(scopes["corpus"])
    truth_prod = table[(scope, "truth", "prodrange")][0]
    dig = [table[(scope, r, "digits")][0] for r, _ in RUNGS if r != "truth"]
    sgn = min(table[(scope, r, "sign")][0] for r, _ in RUNGS if r != "truth")
    tex = (r"""% Machine-emitted by scripts/law/certificate_conditions.py from ac2h-campaign/corpus.json; do not edit by hand.
\begin{table}[!hb]
\caption{Certificate conditions of the arithmetic ladder over the """ + f"{n_items:,}".replace(",", "{,}") + r""" frontier items.
Each entry is the fraction of items on which the rung's shown value agrees
with the truth on the named condition, so $1$ marks a condition the rung
preserves by construction and $0$ one it breaks by construction. The residue
checks are the cheap coordinates of $Z(v)$, and \emph{digits} is the digit
count. \emph{products} is instead the fraction on which the shown value lies
inside the interval spanned by pairwise products of the operands.}
\label{tab:certconditions}
\centering
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{l Y{1.2} Y{1.2} Y{1.2} Y{1.2} Y{1.2} Y{1.2} Y{1.2} Y{1.2} Y{1.2}}
\toprule
& \multicolumn{6}{c}{residue checks} & \multicolumn{3}{c}{magnitude checks} \\
\cmidrule(lr){2-7}\cmidrule(lr){8-10}
Rung & {mod 10} & {mod 9} & {mod 2} & {mod 3} & {mod 4} & {mod 5} & {digits} & {sign} & {products} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    write(a.tex, tex)


if __name__ == "__main__":
    main()
