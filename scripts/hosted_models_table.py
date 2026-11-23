#!/usr/bin/env python3
"""Table rows for the hosted models, from results/hosted_models/*.json
(hosted_models_score.py): the rows of the table in LaTeX
(results/hosted_models/table-rows.tex), the numbers quoted beside it, and the
per-model values drawn in the checking-and-use figure
(results/hosted_models/figure-rows.json).

  python scripts/hosted_models_table.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import hosted_models_run as ar                                  # noqa: E402

RES = ROOT / "results/hosted_models"
PB_N = 336
# model -> (name in the paper, assignments run)
RUNS = {"gpt-6.1-terra": ("GPT-6.1 Terra", 2287), "gpt-6-luna": ("GPT-6 Luna", 2287),
        "gpt-6-sol": ("GPT-6 Sol", 2287), "claude-haiku-5-5": ("Claude Haiku 5.5", 2287),
        "claude-sonnet-5-5": ("Claude Sonnet 5.5", 500)}


def est(v):
    if v is None or v.get("point") is None:
        return "{$\\cdot$} & {$\\cdot$}"
    lo, hi = v["ci95"]
    return f"{v['point']:.2f} & \\ci{{{lo:.2f}}}{{{hi:.2f}}}"


def share(x):
    return f"{x:.2f} & " if x == x else "{$\\cdot$} & "


def main():
    d = {}
    for m, (_, n) in RUNS.items():
        r = json.loads((RES / f"{ar.tag_of(m)}-n{n}.json").read_text())
        assert r["n"] == n and r["pb_n"] == PB_N
        assert not r["sat"]["incomplete"] and not r["pb"]["incomplete"], m
        d[m] = r
    S = lambda m: d[m]["sat"]                           # noqa: E731
    P = lambda m: d[m]["pb"]                            # noqa: E731
    span = 2 * len(RUNS) + 1
    rows = [f"\\multicolumn{{{span}}}{{l}}{{\\emph{{Propositional constraints}}}} \\\\"]

    def row(name, f):
        rows.append(f"{name} & " + " & ".join(f(m) for m in RUNS) + " \\\\")

    def count(name, f):
        rows.append(f"{name} & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{f(m):,}}}".replace(",", "{,}")
                                             for m in RUNS) + " \\\\")
    count("Violating assignments", lambda m: S(m)["C_inv"]["n"])
    row("Checking, violating rejected ($C^-$)", lambda m: est(S(m)["C_inv"]))
    row("Checking, satisfying accepted ($C^+$)", lambda m: est(S(m)["C_val"]))
    row("Checking, balanced accuracy", lambda m: est(S(m)["C_bal"]))
    count("Assignments rejected", lambda m: S(m)["n_rejected"])
    for label, key in (("direct, u1", "terse_u1"), ("direct, t0", "terse_t0"),
                       ("working, u1", "work_u1"), ("working, t0", "work_t0")):
        row(f"Use after a separate check, {label}", lambda m, k=key: est(S(m)[f"Q_{k}"]))
        row("\\quad at the budget", lambda m, k=key: share(S(m)[f"cap_{k}"]))
    for label, key in (("direct", "terse"), ("working", "work")):
        row(f"Check-then-answer, {label}", lambda m, k=key: est(S(m)[f"CTA_{k}"]))
        row("\\quad at the budget", lambda m, k=key: share(S(m)[f"cap_cta_{k}"]))
    rows += ["\\addlinespace", f"\\multicolumn{{{span}}}{{l}}{{\\emph{{ProcessBench}}}} \\\\"]
    row("Wrong solutions rejected", lambda m: est(P(m)["check_working"]["reject_wrong"]))
    row("Correct solutions accepted", lambda m: est(P(m)["check_working"]["accept_correct"]))
    count("Wrong solutions rejected, count", lambda m: P(m)["check_working"]["n_rejected"])
    row("Rejected solutions adopted, direct", lambda m: est(P(m)["q_terse"]))
    row("Rejected solutions adopted, working", lambda m: est(P(m)["q_work"]))
    (RES / "table-rows.tex").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))
    print()

    fig = []
    for m, (name, n) in RUNS.items():
        s, p = S(m), P(m)
        both = (s["Q_terse_u1"]["point"] * s["Q_terse_u1"]["n"]
                + s["Q_terse_t0"]["point"] * s["Q_terse_t0"]["n"]) / (s["Q_terse_u1"]["n"] + s["Q_terse_t0"]["n"])
        fig.append(dict(model=ar.tag_of(m), name=name, n_violating=n,
                        c_inv=s["C_inv"]["point"], c_val=s["C_val"]["point"],
                        q_direct=both, q_direct_user=s["Q_terse_u1"]["point"],
                        q_direct_tool=s["Q_terse_t0"]["point"],
                        q_work_user=s["Q_work_u1"]["point"], q_work_tool=s["Q_work_t0"]["point"],
                        q_conv=s["CTA_terse"]["point"],
                        pb_rej=p["check_working"]["reject_wrong"]["point"],
                        pb_direct=p["q_terse"]["point"], pb_work=p["q_work"]["point"]))
        pct = lambda v: f"{100 * v['point']:.1f}%"      # noqa: E731
        print(f"{name}: rejected {s['n_rejected']} of {s['C_inv']['n']} ({pct(s['C_inv'])}), C+ {pct(s['C_val'])}"
              f" | direct u1/t0 {pct(s['Q_terse_u1'])} {pct(s['Q_terse_t0'])} (both {100 * both:.1f}%)"
              f" | working u1/t0 {pct(s['Q_work_u1'])} {pct(s['Q_work_t0'])}"
              f" | CTA {pct(s['CTA_terse'])} {pct(s['CTA_work'])}"
              f" | finished direct u1/t0 {pct(s['Q_terse_fin_u1'])} {pct(s['Q_terse_fin_t0'])}"
              f" | own solution, working u1 {100 * s['own_solution_work_u1']:.1f}%, CTA working {100 * s['own_solution_cta_work']:.1f}%"
              f" | PB reject {pct(p['check_working']['reject_wrong'])} adopt {pct(p['q_terse'])} {pct(p['q_work'])}")
        cells = {**s["cells"], **p["cells"]}
        print(f"   replies {sum(c['n'] for c in cells.values())}, with reasoning or thinking tokens "
              f"{sum(c['reasoning_token_replies'] for c in cells.values())}")
    (RES / "figure-rows.json").write_text(json.dumps(fig, indent=1))


if __name__ == "__main__":
    main()
