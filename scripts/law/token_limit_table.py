#!/usr/bin/env python3
"""Write the linear-systems at-cap-by-channel table (LaTeX) from
figures/data/law/token_limit/token_limit_by_channel.csv, the output of
scripts/law/token_limit_by_channel.py.

  python scripts/law/token_limit_table.py \
      [--csv figures/data/law/token_limit/token_limit_by_channel.csv] \
      [--out tables/token_limit/tab-token-limit.tex]

Rows are the twelve models. Columns are the number of use trials, the number
and share that reached the token cap, and the at-cap share in the USER and
the TOOL channel.
"""
import argparse, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from constraint_checking_table import NAMES, ORDER  # noqa: E402

CAP = ("At-cap nontermination on linear systems by channel. A trial is at cap "
       "when generation reached the $2{,}048$-token limit. \\emph{At cap} counts "
       "those trials over all use trials of the model, and the channel columns give "
       "the share of each channel's trials at the cap.")


def main():
    """Read the CSV and write the table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="figures/data/law/token_limit/token_limit_by_channel.csv")
    ap.add_argument("--out", default="tables/token_limit/tab-token-limit.tex")
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    rows = []
    for m in ORDER:
        al = d[(d.model == m) & (d.split == "all")]
        us = d[(d.model == m) & (d.split == "channel") & (d.level == "USER")]
        to = d[(d.model == m) & (d.split == "channel") & (d.level == "TOOL")]
        if al.empty:
            continue
        rows.append(f"{NAMES[m]} & {int(al.n.iloc[0])} & {int(al.n_at_cap.iloc[0])} & "
                    f"{100*al.at_cap_rate.iloc[0]:.1f} & {100*us.at_cap_rate.iloc[0]:.1f} & "
                    f"{100*to.at_cap_rate.iloc[0]:.1f} \\\\")
    tex = ("% Machine-emitted by scripts/law/token_limit_table.py from token_limit_by_channel.csv; do not edit by hand.\n"
           "\\begin{table}[!htbp]\n\\begin{minipage}[c]{0.56\\textwidth}\n\\centering\n\\footnotesize\n"
           "\\setlength{\\tabcolsep}{5pt}\n\\renewcommand{\\arraystretch}{0.92}\n"
           "\\adjustbox{max width=\\linewidth}{%\n"
           "\\begin{tabular}{l Y{6.0} Y{5.0} Y{2.1} Y{2.1} Y{2.1}}\n\\toprule\n"
           "& & \\multicolumn{2}{c}{At cap} & \\multicolumn{2}{c}{By channel, \\%} \\\\\n"
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
           "Model & {trials} & {trials} & {\\%} & {user} & {tool} \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{minipage}\\hfill\n"
           "\\begin{minipage}[c]{0.41\\textwidth}\n\\caption{\\raggedright " + CAP + "}\n\\label{tab:atcap}\n"
           "\\end{minipage}\n\\end{table}\n")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(tex)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
