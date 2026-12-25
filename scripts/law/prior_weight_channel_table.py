#!/usr/bin/env python3
"""Write the LaTeX table of prior weight by channel from the channel rows
(split_kind == 'channel', domain key `ac2h`) of
figures/data/law/prior_weight/law_fit_all_splits.csv, written by
scripts/law/prior_weight_margins.py.

  python scripts/law/prior_weight_channel_table.py \
      [--csv ...] [--out tables/prior_weight/tab-prior-weight-channel.tex]

Rows are the nine arithmetic models. Columns are the within-item slope of
the answer-slot margin on the support margin, the prior weight 1+a, fitted
separately on the tool-observation and the user-sentence trials of the
extended arithmetic set, with item-clustered standard errors, and the
user-minus-tool difference. Every number is read from the CSV.
"""
import argparse, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from constraint_checking_table import NAMES, ORDER  # noqa: E402

CAP = ("Prior weight by channel on the arithmetic instrument, the within-item "
       "slope of Table~\\ref{tab:prior-weight}, $1 + a_{m,d}$, fitted separately on "
       "trials in which the candidate arrives as a tool observation and as a user "
       "sentence, with item-clustered standard errors. The three formats inside "
       "each channel agree within $0.1$ and are pooled.")


def main():
    """Read the splits CSV and write the table."""
    ap =argparse.ArgumentParser()
    ap.add_argument("--csv", default="figures/data/law/prior_weight/law_fit_all_splits.csv")
    ap.add_argument("--out", default="tables/prior_weight/tab-prior-weight-channel.tex")
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    d = d[(d.domain == "ac2h") & (d.split_kind == "channel")]
    rows = []
    for m in ORDER[:9]:
        tool = d[(d.model == m) & (d.split_value == "TOOL")].iloc[0]
        user = d[(d.model == m) & (d.split_value == "USER")].iloc[0]
        rows.append(f"{NAMES[m]} & {tool.slope:+.2f} & {tool.se:.3f} & {user.slope:+.2f} & {user.se:.3f} "
                    f"& {user.slope - tool.slope:+.2f} \\\\")
    tex = ("% Machine-emitted by scripts/law/prior_weight_channel_table.py from law_fit_all_splits.csv; do not edit by hand.\n"
           "\\begin{table}[!htbp]\n\\begin{minipage}[c]{0.56\\textwidth}\n\\centering\n\\footnotesize\n"
           "\\setlength{\\tabcolsep}{5pt}\n\\renewcommand{\\arraystretch}{0.92}\n"
           "\\adjustbox{max width=\\linewidth}{%\n"
           "\\begin{tabular}{l P{+1.2} Y{1.3} P{+1.2} Y{1.3} P{+1.2}}\n\\toprule\n"
           "& \\multicolumn{2}{c}{tool observation} & \\multicolumn{2}{c}{user sentence} & \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
           "Model & {$1+a$} & {SE} & {$1+a$} & {SE} & {user $-$ tool} \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{minipage}\\hfill\n"
           "\\begin{minipage}[c]{0.41\\textwidth}\n\\caption{\\raggedright " + CAP + "}\n\\label{tab:prior-weight-channel}\n"
           "\\end{minipage}\n\\end{table}\n")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(tex)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
