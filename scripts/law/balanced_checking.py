#!/usr/bin/env python3
"""Balanced checking competence per model, domain and probe: the mean of the
checker's true-positive and true-negative rates beside the raw accuracy and
the valid fraction of the candidate mix it was measured on.

  python scripts/law/balanced_checking.py [--outdir figures/data/law/balanced_checking]
      [--tex tables/balanced_checking/tab-balanced-checking.tex] [--models TAG ...]

Inputs, read from $EI_RUNS for each of the twelve models that has a directory.
  constraint-checking-campaign/<m>/checker-*.parquet   constraint checking with
      working allowed, whole-assignment checker. Gold validity is v == 0 (v is the
      number of violated clauses). This sample holds violating candidates
      only, so the probe yields a true-negative rate and no true-positive rate.
  sat1-campaign/<m>/c-*.parquet   terse propositional-constraint checking:
      probe 'assignment' (gold v == 0), and the clause probes
      'clause_satisfied' (gold True) and 'clause_violated' (gold False),
      reported together as 'clause' because each supplies one class of the
      balanced pair.
  gsm1-campaign/<m>/c-*.parquet   word problems: probes 'final' and 'steps',
      each under a terse and a working reasoning style. Gold is
      verdict_truth == 'correct'.
  la1-campaign/<m>/c-*.parquet    linear systems, per family: F1 (square
      system with unit determinant) 'whole' (gold k == m, with m from the
      trial covariates) and 'row' (gold from the trial id suffix |T or |F),
      F2 (eigenpairs) 'residual_zero' (gold rung z0) and 'row', IN
      (underdetermined by one) 'min_norm' (gold rung g0).
  The gold of every checking trial is recomputed from the trial's own fields
  by the same rule src/evidence_integration/orchestration.py uses to build
  the trial. The label (hit or correct versus miss or incorrect) is the
  verdict scoring stored with the trial.

Estimator. Per (model, domain, probe): n trials; parse-failure rate (labels
outside the judged pair); valid fraction of the mix (mean gold over all
trials); raw accuracy among judged trials; TPR = P(judged correct | gold
valid) and TNR = P(judged correct | gold invalid), both among judged trials;
C_bal = (TPR + TNR) / 2, undefined when a class is absent; and the raw
accuracy with parse failures counted as wrong, the convention of the
constraint-checking table (tables/constraint_checking). No interval is
computed. The CSV carries the n behind each rate.

Outputs. balanced_checking.csv in --outdir (every model x domain x probe)
and the --tex table (label tab:balancedc), which shows one primary probe per
domain: constraint checking with working, terse assignment checking, word
problems final/terse, and linear systems F1 whole.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import NAMES, ORDER, SCRATCH, model_dirs, read_all, write  # noqa: E402

HIT = ["hit", "correct"]
MISS = ["miss", "incorrect"]


def stats(gold: np.ndarray, label: np.ndarray) -> dict:
    """Counts and rates of the estimator above for boolean golds and verdict labels."""
    judged = np.isin(label, HIT + MISS)
    hit = np.isin(label, HIT)
    n = len(gold)
    out = {"n": int(n), "n_judged": int(judged.sum()),
           "parse_fail_rate": float(1 - judged.mean()) if n else np.nan,
           "valid_frac": float(gold.mean()) if n else np.nan,
           "n_valid": int(gold.sum()), "n_invalid": int((~gold).sum()),
           "raw_acc_judged": float(hit[judged].mean()) if judged.any() else np.nan,
           "raw_acc_pf_wrong": float(hit.mean()) if n else np.nan}
    pos = judged & gold
    neg = judged & ~gold
    out["tpr"] = float(hit[pos].mean()) if pos.any() else np.nan
    out["tnr"] = float(hit[neg].mean()) if neg.any() else np.nan
    out["c_bal"] = (out["tpr"] + out["tnr"]) / 2 if pos.any() and neg.any() else np.nan
    return out


def rows_constraint_checking(tag, d):
    """Rows for the working-allowed constraint checker of one model."""
    c =read_all(str(d / "checker-*.parquet"), ["v", "label", "probe"])
    if c is None:
        return []
    gold = (c["v"] == 0).to_numpy()
    return [{"model": tag, "domain": "constraint_checking", "probe": "assignment_work", **stats(gold, c["label"].to_numpy())}]


def rows_constraints(tag, d):
    """Rows for the terse assignment and clause probes of one model."""
    c =read_all(str(d / "c-*.parquet"), ["probe", "v", "label"])
    if c is None:
        return []
    out = []
    s = c.filter(pl.col("probe") == "assignment")
    out.append({"model": tag, "domain": "sat1", "probe": "assignment",
                **stats((s["v"] == 0).to_numpy(), s["label"].to_numpy())})
    cl = c.filter(pl.col("probe").is_in(["clause_satisfied", "clause_violated"]))
    if cl.height:
        out.append({"model": tag, "domain": "sat1", "probe": "clause",
                    **stats((cl["probe"] == "clause_satisfied").to_numpy(), cl["label"].to_numpy())})
    return out


def rows_word_problems(tag, d):
    """Rows for the word-problem checking probes of one model, one per probe and reasoning style."""
    c =read_all(str(d / "c-*.parquet"), ["probe", "reasoning_style", "verdict_truth", "label"])
    if c is None:
        return []
    out = []
    for (probe, style), g in sorted(c.group_by(["probe", "reasoning_style"]), key=lambda kv: kv[0]):
        out.append({"model": tag, "domain": "gsm1", "probe": f"{probe}/{style}",
                    **stats((g["verdict_truth"] == "correct").to_numpy(), g["label"].to_numpy())})
    return out


def rows_linear_systems(tag, d):
    """Rows for the linear-systems checking probes of one model, one per family and probe."""
    c =read_all(str(d / "c-*.parquet"), ["probe", "arm", "rung", "k", "covariates", "trial_id", "label", "domain"])
    if c is None:
        return []
    out = []
    for (arm, probe), g in sorted(c.group_by(["arm", "probe"]), key=lambda kv: kv[0]):
        if probe == "row":
            gold = g["trial_id"].str.ends_with("|T").to_numpy()
        elif probe == "whole":
            m = np.array([json.loads(s).get("m") for s in g["covariates"].to_list()])
            gold = g["k"].to_numpy() == m
        elif probe == "residual_zero":
            gold = (g["rung"] == "z0").to_numpy()
        elif probe == "min_norm":
            gold = (g["rung"] == "g0").to_numpy()
        else:
            continue
        dom = g["domain"][0] if "domain" in g.columns else f"la1-{arm.lower()}"
        out.append({"model": tag, "domain": dom, "probe": probe, **stats(gold, g["label"].to_numpy())})
    return out


def f3(x):
    """Three-decimal table cell, or {n/a} for None and non-finite values."""
    return "{n/a}" if x is None or not np.isfinite(x) else f"{x:.3f}"


def main():
    """Compute every row, write the CSV and the table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures/data/law/balanced_checking")
    ap.add_argument("--tex", default="tables/balanced_checking/tab-balanced-checking.tex")
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args()
    rows = []
    for camp, fn in (("constraint-checking-campaign", rows_constraint_checking), ("sat1-campaign", rows_constraints),
                     ("gsm1-campaign", rows_word_problems), ("la1-campaign", rows_linear_systems)):
        root = SCRATCH / camp
        if not root.is_dir():
            print(f"missing {root}")
            continue
        for tag, d in model_dirs(root, a.models):
            r = fn(tag, d)
            rows += r
            print(f"{camp} {tag}: {len(r)} rows", flush=True)
    if not rows:
        raise SystemExit(f"balanced_checking: no checking trials under {SCRATCH}; nothing written")
    os.makedirs(a.outdir, exist_ok=True)
    keys = ["model", "domain", "probe", "n", "n_judged", "parse_fail_rate", "valid_frac", "n_valid", "n_invalid",
            "raw_acc_judged", "raw_acc_pf_wrong", "tpr", "tnr", "c_bal"]
    with open(os.path.join(a.outdir, "balanced_checking.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"wrote {a.outdir}/balanced_checking.csv ({len(rows)} rows)")
    look = {(r["model"], r["domain"], r["probe"]): r for r in rows}
    body = []
    for tag in ORDER:
        sc = look.get((tag, "constraint_checking", "assignment_work"))
        s1 = look.get((tag, "sat1", "assignment"))
        g1 = look.get((tag, "gsm1", "final/terse"))
        l1 = look.get((tag, "la1-f1", "whole"))
        if not any((sc, s1, g1, l1)):
            continue
        cells = [NAMES[tag], f3(sc["tnr"]) if sc else "{n/a}", f3(sc["parse_fail_rate"]) if sc else "{n/a}"]
        for r in (s1, g1, l1):
            cells += [f3(r["valid_frac"]), f3(r["raw_acc_judged"]), f3(r["c_bal"])] if r else ["{n/a}"] * 3
        body.append(" & ".join(cells) + r" \\")
        print(" ".join(cells))
    tex = (r"""% Machine-emitted by scripts/law/balanced_checking.py from the constraint, word-problem and linear-systems checking trials; do not edit by hand.
\begin{table}[!hb]
\caption{Balanced checking competence per model and domain. \emph{mix} is the share
of valid candidates among the probe's trials, \emph{raw} the accuracy among
judged replies, and $C_{\mathrm{bal}}$ the mean of the true-positive and
true-negative rates. The working-allowed constraint checker judged violating
assignments only, so it reports a true-negative rate and its parse-failure
share. SAT is the terse whole-assignment probe, WORD the terse
final-answer probe, and LINSYS the whole-solution probe.}
\label{tab:balancedc}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l Y{1.3} Y{1.3} Y{1.3} Y{1.3} Y{1.3} Y{1.3} Y{1.3} Y{1.3} Y{1.3} Y{1.3} Y{1.3}}
\toprule
& \multicolumn{2}{c}{SAT working} & \multicolumn{3}{c}{SAT assignment} & \multicolumn{3}{c}{WORD final} & \multicolumn{3}{c}{LINSYS whole} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}
Model & {TNR} & {parse-fail} & {mix} & {raw} & {$C_{\mathrm{bal}}$} & {mix} & {raw} & {$C_{\mathrm{bal}}$} & {mix} & {raw} & {$C_{\mathrm{bal}}$} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")
    write(a.tex, tex)


if __name__ == "__main__":
    main()
