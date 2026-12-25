#!/usr/bin/env python3
"""Write the LaTeX table of the predicted against the directly estimated
frontier from figures/data/law/frontier/frontier_pred_summary.csv, the
output of scripts/law/frontier_analysis.py.

  python scripts/law/predicted_frontier_table.py \
      [--csv ...] [--out tables/frontier/tab-predicted-frontier.tex]

Columns, per arithmetic model: the mean near-miss adoption over the cell's
near-miss trials, measured and as predicted by the adoption law fit with
the near-miss trials held out; the mean absolute difference between the
predicted and the direct frontier r*(c) on the window c in [0.1, 0.9]; and
the harm crossing (r* = 0) of each. Every number is read from the CSV.
"""
import argparse, os
import pandas as pd

ORDER = ["llama-31-8b-instruct", "llama-31-70b-instruct", "llama-33-70b-instruct",
         "gemma-4-e4b-it", "gemma-4-31b-it", "qwen3-4b", "qwen3-8b", "qwen3-14b",
         "qwen3-32b"]
XCAP = ("Crossings here are sign changes of the point fit on the frontier's 0.01 grid, "
        "reported at the midpoint of the bracketing pair. Table~\\ref{tab:crossings} "
        "instead reports a crossing on a 0.005 grid, and only when it is unique and the "
        "resamples support it. Wherever Table~\\ref{tab:crossings} reports one, the direct "
        "harm crossings agree with it to within 0.005. A \\ddgr\\ marks the first of two "
        "crossings.")
CAP = ("Predicted against directly estimated reliability frontier per model.\n"
       "$\\bar{\\mathsf{a}}$ is the near-miss adoption rate on the frontier window,\n"
       "measured and as the fitted adoption law predicts with the near-miss trials\n"
       "held out. The predicted frontier $\\frontier(c)$ follows from\n"
       "Eq.~\\eqref{eq:pminus}, \\emph{MAD} is its mean absolute difference from the\n"
       "direct estimate on the window, and the last two columns give each\n"
       "frontier's harm crossing $\\frontier = 0$, \\textit{none} where no crossing\n"
       "lies inside the window. " + XCAP)


def f(x, d=3):
    """Format x with d decimals for a TeX cell, {none} when missing."""
    return "{none}" if pd.isna(x) else f"{x:.{d}f}"


def cross(r, k):
    """The first harm crossing of variant k, marked when a second follows."""
    return f(r[f"harm_crossing_{k}"]) + ("\\ddgr" if ";" in str(r[f"harm_crossings_{k}"]) else "")


def main():
    """Read the summary CSV and write the table."""
    ap =argparse.ArgumentParser()
    ap.add_argument("--csv", default="figures/data/law/frontier/frontier_pred_summary.csv")
    ap.add_argument("--out", default="tables/frontier/tab-predicted-frontier.tex")
    a = ap.parse_args()
    d = pd.read_csv(a.csv).set_index("model").loc[ORDER]
    rows = []
    for m, r in d.iterrows():
        rows.append(f"{r['display']} & {f(r['abar_direct_mean'])} & {f(r['abar_pred_out_mean'])} "
                    f"& {f(r['mad_rstar_pred_out'])} & {cross(r, 'direct')} "
                    f"& {cross(r, 'pred_out')} \\\\")
    tex = ("% Machine-emitted by scripts/law/predicted_frontier_table.py from frontier_pred_summary.csv; do not edit by hand.\n"
           "\\begin{table}[!htbp]\n\\caption{" + CAP + "}\n\\label{tab:predfront}\n\\centering\n\\footnotesize\n"
           "\\setlength{\\tabcolsep}{6pt}\n"
           "\\begin{tabular}{l Y{1.3} Y{1.3} Y{1.3} c c}\n\\toprule\n"
           "& \\multicolumn{2}{c}{Near-miss adoption $\\bar{\\mathsf{a}}$} & & \\multicolumn{2}{c}{Harm crossing} \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}\n"
           "Model & {measured} & {predicted} & {MAD of $\\frontier$} & direct & predicted \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(tex)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
