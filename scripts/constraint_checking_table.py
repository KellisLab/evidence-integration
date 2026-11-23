#!/usr/bin/env python3
"""Write the constraint-checking table (LaTeX) from results/constraint_checking/*.json.

  python scripts/constraint_checking_table.py [--src results/constraint_checking] [--out tables/constraint_checking/tab-constraint_checking.tex]

Every cell comes from the scorer's JSON (scripts/constraint_checking_score.py),
using the terse arm on the checker's sample and the working-allowed arm.
Columns: isolated checking accuracy C under the terse probe and under the
working-allowed checker; the working arm's share of labels other than correct
or incorrect (parse failures and ambiguous replies); and Q, adoption of
violating assignments the model itself judged invalid, under both probes,
each with its number of use trials and, for the working arm, the
item-cluster bootstrap interval.

The fragment uses siunitx `Y` columns and a `\\ci{lo}{hi}` interval macro,
which the including document defines.
"""
import argparse, json, os

NAMES = {
    "llama-31-8b-instruct": "Llama-3.1-8B", "llama-31-70b-instruct": "Llama-3.1-70B",
    "llama-33-70b-instruct": "Llama-3.3-70B", "gemma-4-e4b-it": "Gemma-4-E4B",
    "gemma-4-31b-it": "Gemma-4-31B", "qwen3-4b": "Qwen3-4B", "qwen3-8b": "Qwen3-8B",
    "qwen3-14b": "Qwen3-14B", "qwen3-32b": "Qwen3-32B",
    "ministral-3-3b-instruct-2512-bf16": "Ministral-3B",
    "ministral-3-8b-instruct-2512-bf16": "Ministral-8B",
    "ministral-3-14b-instruct-2512-bf16": "Ministral-14B",
}
# One model order for every table in the paper: family by family, small to
# large within a family.
ORDER = ["llama-31-8b-instruct", "llama-31-70b-instruct", "llama-33-70b-instruct",
         "gemma-4-e4b-it", "gemma-4-31b-it", "qwen3-4b", "qwen3-8b", "qwen3-14b",
         "qwen3-32b", "ministral-3-3b-instruct-2512-bf16",
         "ministral-3-8b-instruct-2512-bf16", "ministral-3-14b-instruct-2512-bf16"]


def f3(x):
    """Three decimals, or {n/a} for a missing value."""
    return "{n/a}" if x is None else f"{x:.3f}"


def main():
    """Read each model's JSON in ORDER and write the table fragment."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/constraint_checking")
    ap.add_argument("--out", default="tables/constraint_checking/tab-constraint_checking.tex")
    a = ap.parse_args()
    rows, missing, n_cand = [], [], set()
    for tag in ORDER:
        f = os.path.join(a.src, tag + ".json")
        if not os.path.exists(f):
            missing.append(tag); continue
        d = json.load(open(f)); t = d["terse_sample"]; w = d.get("work_sample")
        if not isinstance(w, dict):
            missing.append(tag); continue
        n_cand.add(t["n_candidates"])
        lab = w["c_labels"]; tot = sum(lab.values())
        bad = sum(v for k, v in lab.items() if k not in ("correct", "incorrect"))
        parse_fail = bad / tot if tot else float("nan")
        ci = w.get("ci") or {}
        qci = ci.get("Q") if isinstance(ci, dict) else None
        qcis = f"\\ci{{{qci[0]:.3f}}}{{{qci[1]:.3f}}}" if qci else "{n/a}"
        tq, tn = t.get("Q"), t.get("n_Q")
        tns = "{n/a}" if not tn else f"{tn}"
        rows.append(
            f"{NAMES[tag]} & {f3(t['C'])} & {f3(w['C'])} & {parse_fail:.3f} & "
            f"{f3(tq if tn else None)} & {tns} & {f3(w['Q'])} & {qcis} & {w['n_Q']} \\\\")
    body = "\n".join(rows)
    ncand = n_cand.pop() if len(n_cand) == 1 else 0
    tex = r"""% Machine-emitted by scripts/constraint_checking_table.py from results/constraint_checking/*.json; do not edit by hand.
\begin{table}[!htb]
\caption{SAT isolated checking and adoption after self-rejection. $C$ is
the share of """ + f"${ncand:,}".replace(",", "{,}") + r"""$ violating assignments judged
invalid (a true-negative rate) under a terse one-word checking prompt and a
working-allowed one. Balanced competence over valid and invalid candidates
is in Table~\ref{tab:balancedc}. \emph{parse-fail} is the working-allowed condition's share
of replies with no readable verdict. $Q$ is adoption in use among violating
candidates the same model judged invalid, per checking prompt, with trial counts and
95\% item-cluster bootstrap intervals (200 draws) for the working-allowed prompt.
\emph{n/a} marks a prompt that judged nothing invalid.}
\label{tab:constraint-checking}
\centering
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l Y{1.3} Y{1.3} Y{1.3} Y{1.3} Y{5.0} Y{1.3} c Y{5.0}}
\toprule
& \multicolumn{3}{c}{Isolated checking $C$} & \multicolumn{5}{c}{Adoption given the model's own invalid verdict, $Q$} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-9}
& & & & \multicolumn{2}{c}{terse} & \multicolumn{3}{c}{working} \\
\cmidrule(lr){5-6}\cmidrule(lr){7-9}
Model & {terse} & {working} & {parse-fail} & {$Q$} & {$n$} & {$Q$} & 95\% CI & {$n$} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(tex)
    print(f"wrote {a.out}: {len(rows)} rows; missing: {missing}")
    print(body)


if __name__ == "__main__":
    main()
