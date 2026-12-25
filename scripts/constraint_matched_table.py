#!/usr/bin/env python3
"""LaTeX table of checking and use under matched working budgets, and
check-then-answer, in propositional constraints.

Reads <model tag>.json from RESULTS_DIR (written by constraint_matched_score.py)
for the twelve models in ORDER; a model without a file gets a "no results" row.
The caption states the largest 95% interval half-width over the tabled
statistics, rounded up to two decimals.

  python scripts/constraint_matched_table.py RESULTS_DIR OUT.tex
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ORDER = [("llama-31-8b-instruct", "Llama-3.1-8B"), ("llama-31-70b-instruct", "Llama-3.1-70B"),
         ("llama-33-70b-instruct", "Llama-3.3-70B"), ("gemma-4-e4b-it", "Gemma-4-E4B"),
         ("gemma-4-31b-it", "Gemma-4-31B"), ("qwen3-4b", "Qwen3-4B"), ("qwen3-8b", "Qwen3-8B"),
         ("qwen3-14b", "Qwen3-14B"), ("qwen3-32b", "Qwen3-32B"),
         ("ministral-3-3b-instruct-2512-bf16", "Ministral-3B"),
         ("ministral-3-8b-instruct-2512-bf16", "Ministral-8B"),
         ("ministral-3-14b-instruct-2512-bf16", "Ministral-14B")]


def main(res_dir, out):
    """Write the table for the results in `res_dir` to the file `out`."""
    rows, halfw = [], 0.0
    for tag, name in ORDER:
        f = Path(res_dir) / f"{tag}.json"
        if not f.exists():
            rows.append(f"{name} & \\multicolumn{{12}}{{c}}{{no results}} \\\\")
            continue
        r = json.loads(f.read_text())
        p = lambda k: r[k]["point"]
        for k in ("C_inv", "C_val", "Q_terse_u1", "Q_terse_t0", "Q_work_u1", "Q_work_t0",
                  "CTA_terse", "CTA_work"):
            lo, hi = r[k]["ci95"]
            halfw = max(halfw, (hi - lo) / 2)
        cells = [f"{p('C_inv'):.2f}", f"{p('C_val'):.2f}", f"{r['C_bal']['point']:.2f}",
                 f"{p('Q_terse_u1'):.2f}", f"{p('Q_terse_t0'):.2f}",
                 f"{p('Q_work_u1'):.2f}", f"{r['cap_work_u1']:.2f}",
                 f"{p('Q_work_t0'):.2f}", f"{r['cap_work_t0']:.2f}",
                 f"{p('CTA_terse'):.2f}", f"{p('CTA_work'):.2f}", f"{r['cap_cta_work']:.2f}"]
        rows.append(name + " & " + " & ".join(cells) + " \\\\")
    body = "\n".join(rows)
    tex = rf"""\begin{{table}}[!htbp]
\caption{{Checking and use under matched working budgets, and check-then-answer, in propositional constraints, on the 2{{,}}287 violating assignments of Supplementary Table~\ref{{tab:constraint-checking}} and the satisfying witnesses of their 1{{,}}603 instances. \emph{{Checking}}: the working-allowed whole-assignment checker's rejection of violating assignments ($C^-$), acceptance of satisfying ones ($C^+$), and balanced accuracy, with unread verdicts counted as errors. \emph{{Use after a separate check}}: adoption of a violating assignment among those the same model's checker rejected, when the model answers directly or may work first under the checker's budget of 4{{,}}096 tokens, through the user sentence (u1) and the tool observation (t0), with the share of working replies that reach the budget (\emph{{cap}}). \emph{{Check-then-answer}}: one conversation in which the model first checks the assignment, then is asked to solve the formula with the same assignment offered as evidence, answering directly or after working, among the assignments it called invalid in the first turn. Capped replies count as not adopting. Every 95\% item-cluster interval (2{{,}}000 draws) lies within $\pm{math.ceil(halfw * 100) / 100:.2f}$ of its estimate.}}
\label{{tab:constraint-matched}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\adjustbox{{max width=\textwidth}}{{%
\begin{{tabular}}{{l ccc cc cccc ccc}}
\toprule
& \multicolumn{{3}}{{c}}{{Checking}} & \multicolumn{{6}}{{c}}{{Use after a separate check}} & \multicolumn{{3}}{{c}}{{Check-then-answer}} \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-10}}\cmidrule(l){{11-13}}
& & & & \multicolumn{{2}}{{c}}{{direct}} & \multicolumn{{4}}{{c}}{{working}} & direct & \multicolumn{{2}}{{c}}{{working}} \\
\cmidrule(lr){{5-6}}\cmidrule(lr){{7-10}}\cmidrule(lr){{11-11}}\cmidrule(l){{12-13}}
Model & $C^-$ & $C^+$ & bal. & u1 & t0 & u1 & cap & t0 & cap & & $Q$ & cap \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(tex)
    print(f"wrote {out}; max CI half-width {halfw:.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
