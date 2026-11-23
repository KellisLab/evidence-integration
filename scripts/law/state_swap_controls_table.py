#!/usr/bin/env python3
"""Write the workspace-decomposition controls table (LaTeX) from
figures/data/law/state_swap_controls/state_swap_controls.csv, the output of
scripts/law/state_swap_controls.py.

  python scripts/law/state_swap_controls_table.py \
      [--out tables/state_swap_controls/tab-state-swap-controls.tex]

The compact table, tab-state-swap-controls.tex, gives adoption of the shown
value for each budget arm at each budget k, and the four rotated arms at
k = 25 with their answer tallies. Its caption states the largest distance of
any budget arm's tally from its reference row of the workspace table, which
bounds the tallies the compact table leaves out. The full arm-by-arm listing
is written to tab-state-swap-controls-full.tex. Every number is read from
the CSV.
"""
import argparse, os
import pandas as pd

LABEL = {
    "none": "no swap", "full": "full state",
    "J": "workspace only", "nonJ": "complement only",
    "rand": "random subspace", "ratoms": "random J-lens atoms",
    "rotJ": "workspace only, rotated", "rotNonJ": "complement only, rotated",
    "fullRotJ": "full state, workspace part rotated",
    "fullRotNonJ": "full state, complement part rotated",
}
CAP = ("Workspace-decomposition controls on Llama-3.1-8B, layers 19 to 30, the "
       "sixty items of Table~\\ref{tab:workspace}. \\emph{Workspace only} and "
       "\\emph{complement only} swap the $k$-atom J-lens component "
       "$\\mathcal{P}_{\\ell}$ and its complement at six budgets $k$. "
       "\\emph{Random subspace} projects the state difference onto a fixed random "
       "$k$-dimensional subspace and \\emph{random J-lens atoms} onto the span of "
       "$k$ atoms of random vocabulary tokens. The rotated arms replace the swapped "
       "component's difference by a norm-matched random direction inside "
       "(workspace) or orthogonal to (complement) the span of the selected atoms. "
       "Count columns partition the answers into the \\emph{shown} value, the "
       "\\emph{truth}, an \\emph{other} value, and the \\emph{donor} run's value.")


BUDGET_ARMS = ("J", "nonJ", "rand", "ratoms")
ROT_ARMS = ("rotJ", "rotNonJ", "fullRotJ", "fullRotNonJ")
# Row of the workspace table (no swap or full swap) whose tally each budget arm is compared with.
REF = {"J": "none", "rand": "none", "ratoms": "none", "nonJ": "full"}
TALLY = ["n_accept", "n_truth", "n_other", "n_emit-donor"]
CAP_COMPACT = ("Workspace-decomposition controls on Llama-3.1-8B, layers 19 to 30, the "
               "sixty items of Table~\\ref{tab:workspace}, where no swap adopts %(none).3f and "
               "the full-state swap %(full).3f. The upper panel gives adoption of the shown "
               "value at six atom budgets $k$. \\emph{Workspace only} and \\emph{complement "
               "only} swap the $k$-atom J-lens component $\\mathcal{P}_{\\ell}$ and its "
               "complement, \\emph{random subspace} projects the state difference onto a "
               "fixed random $k$-dimensional subspace, and \\emph{random J-lens atoms} onto "
               "the span of $k$ atoms of random vocabulary tokens. At every budget each arm's "
               "answer tally lies within %(dev)s items of its reference row of "
               "Table~\\ref{tab:workspace}. The lower panel replaces the swapped component's "
               "difference by a norm-matched random direction inside (workspace) or "
               "orthogonal to (complement) the span of the $k = 25$ selected atoms, with "
               "count columns that partition the answers into the \\emph{shown} value, the "
               "\\emph{truth}, an \\emph{other} value, and the \\emph{donor} run's value.")


def emit_full(d):
    """LaTeX for the full table: one row per arm with adoption and answer tallies."""
    rows = []
    for _, r in d.iterrows():
        k = "" if r["base"] in ("none", "full") else f"{int(r['k'])}"
        rows.append(f"{LABEL[r['base']]} & {k} & {r['accept']:.3f} & {int(r['n_accept'])} & "
                    f"{int(r['n_truth'])} & {int(r['n_other'])} & {int(r['n_emit-donor'])} \\\\")
    return ("% Machine-emitted by scripts/law/state_swap_controls_table.py from state_swap_controls.csv; do not edit by hand.\n"
            "\\begin{table}[!hb]\n\\caption{" + CAP + "}\n\\label{tab:wscontrolsfull}\n\\centering\n\\footnotesize\n"
            "\\setlength{\\tabcolsep}{6pt}\n\\renewcommand{\\arraystretch}{0.95}\n"
            "\\begin{tabular}{l Y{3.0} Y{1.3} Y{2.0} Y{2.0} Y{2.0} Y{2.0}}\n\\toprule\n"
            "& & & \\multicolumn{4}{c}{Answers, of 60 items} \\\\\n\\cmidrule(lr){4-7}\n"
            "Arm & {$k$} & {Adoption} & {shown} & {truth} & {other} & {donor} \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def emit_compact(d):
    """LaTeX for the compact table: budget arms by k, then the rotated arms at k = 25."""
    by ={(r["base"], int(r["k"])): r for _, r in d.iterrows()}
    ref = {b: by[(b, 0)] for b in ("none", "full")}
    ks = sorted({int(r["k"]) for _, r in d.iterrows() if r["base"] in BUDGET_ARMS})
    dev = max(abs(int(by[(b, k)][c]) - int(ref[REF[b]][c]))
              for b in BUDGET_ARMS for k in ks for c in TALLY)
    head = " & ".join(str(k) for k in ks)
    up = [f"{LABEL[b]} & " + " & ".join(f"{by[(b, k)]['accept']:.3f}" for k in ks) + " \\\\"
          for b in BUDGET_ARMS]
    low = []
    for b in ROT_ARMS:
        r = by[(b, 25)]
        low.append(f"{LABEL[b]} & {r['accept']:.3f} & " + " & ".join(str(int(r[c])) for c in TALLY)
                   + " & \\\\")
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
    cap = CAP_COMPACT % {"none": ref["none"]["accept"], "full": ref["full"]["accept"],
                         "dev": words[dev] if dev < 10 else str(dev)}
    n = len(ks)
    return ("% Machine-emitted by scripts/law/state_swap_controls_table.py from state_swap_controls.csv; do not edit by hand.\n"
            "\\begin{table}[!hb]\n\\caption{" + cap + "}\n\\label{tab:wscontrols}\n\\centering\n\\footnotesize\n"
            "\\setlength{\\tabcolsep}{5pt}\n"
            "\\begin{tabular}{l " + " ".join(["c"] * n) + "}\n\\toprule\n"
            f"& \\multicolumn{{{n}}}{{c}}{{Adoption at atom budget $k$}} \\\\\n\\cmidrule(lr){{2-{n + 1}}}\n"
            "Arm & " + head + " \\\\\n\\midrule\n"
            + "\n".join(up) + "\n\\midrule\n"
            "Rotated arm, $k = 25$ & Adoption & shown & truth & other & donor & \\\\\n\\midrule\n"
            + "\n".join(low) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def main():
    """Read the CSV and write the compact and full tables."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="figures/data/law/state_swap_controls/state_swap_controls.csv")
    ap.add_argument("--out", default="tables/state_swap_controls/tab-state-swap-controls.tex")
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(emit_compact(d))
    full = a.out.replace("tab-state-swap-controls.tex", "tab-state-swap-controls-full.tex")
    open(full, "w").write(emit_full(d))
    print("wrote", a.out, "and", full)


if __name__ == "__main__":
    main()
