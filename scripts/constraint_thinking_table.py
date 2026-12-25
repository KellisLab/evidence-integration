#!/usr/bin/env python3
"""Table and CSV for constraint_thinking_score.py results: checking and use with
thinking enabled, with a warning, and with both, beside the thinking-off rows.

  python scripts/constraint_thinking_table.py RESULTS_DIR OUT.tex [--baseline results/constraint_matched]

Writes OUT.tex (one table, two panels), OUT.csv (panel a) and
OUT.controls.csv (panel b).

Panel a has the columns of the constraint-matched table, plus `max cap`: the
largest share of capped generations among the row's cells that have no cap
column of their own (checking, direct use, direct check-then-answer). The
thinking-off, no-warning row of each model is read from the results of
constraint_matched_score.py. A cell that is not part of the design prints as
`not run`, a designed cell without data as `pending`; neither is ever a zero.

Panel b is the control: how often a model returns a supplied assignment that
is correct, without and with the warning, thinking off.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = [("qwen3-4b", "Qwen3-4B"), ("qwen3-8b", "Qwen3-8B"),
          ("qwen3-14b", "Qwen3-14B"), ("qwen3-32b", "Qwen3-32B")]
ROWS = [("base", "off", "no"), ("think", "on", "no"),
        ("warn", "off", "yes"), ("think_warn", "on", "yes")]
RATES = ("C_inv", "C_val", "C_bal", "Q_terse_u1", "Q_terse_t0", "Q_work_u1",
         "Q_work_t0", "CTA_terse", "CTA_work")
CAPS = ("cap_work_u1", "cap_work_t0", "cap_cta_work")
EXTRA = ("U_terse_u1", "U_terse_t0", "U_work_u1", "U_work_t0", "Q_terse_fin_u1",
         "Q_terse_fin_t0", "Q_work_fin_u1", "Q_work_fin_t0", "CTA_terse_fin",
         "CTA_work_fin", "Q_work_capread_u1", "Q_work_capread_t0", "CTA_work_capread")
NO_CAP_COLUMN = ("check_inv", "check_valid", "use_terse_u1", "use_terse_t0", "cta_terse")
# the design: which quantities each condition has (scripts/constraint_thinking_run.py ORDER)
DESIGN = {"base": set(RATES) | set(CAPS),
          "think": {"C_inv", "C_val", "C_bal", "Q_terse_u1", "Q_terse_t0", "CTA_terse"},
          "warn": {"Q_terse_u1", "Q_terse_t0", "Q_work_u1", "Q_work_t0", "CTA_terse",
                   "CTA_work"} | set(CAPS),
          "think_warn": {"Q_terse_u1", "Q_terse_t0", "CTA_terse"}}
CONTROL_CELLS = ("terse_u1", "terse_t0", "work_u1", "work_t0")
NAN = float("nan")


def _pt(r, k):
    v = r.get(k)
    return v.get("point", NAN) if isinstance(v, dict) else (NAN if v is None else v)


def _ci(r, k):
    v = r.get(k)
    return v.get("ci95", [NAN, NAN]) if isinstance(v, dict) else [NAN, NAN]


def _n(r, k):
    v = r.get(k)
    return v.get("n", "") if isinstance(v, dict) else ""


def _max_cap(r):
    shares = [r["cells"][c]["cap_share"] for c in NO_CAP_COLUMN
              if c in r.get("cells", {}) and "cap_share" in r["cells"][c]]
    return max(shares) if shares else NAN


def _missing(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def _f(x):
    return "pending" if _missing(x) else f"{x:.2f}"


def collect(res_dir, baseline_dir):
    """[(tag, name, cond, think, warn, row dict or None, synthetic)] in table
    order, and {tag: controls dict}."""
    out, controls = [], {}
    for tag, name in MODELS:
        f = Path(res_dir) / f"{tag}.json"
        new = json.loads(f.read_text()) if f.exists() else {"conds": {}}
        controls[tag] = new.get("controls", {"base": {}, "warn": {}})
        b = Path(baseline_dir) / f"{tag}.json"
        base = json.loads(b.read_text()) if b.exists() else None
        for cond, think, warn in ROWS:
            row = base if cond == "base" else new["conds"].get(cond)
            synth = cond != "base" and bool(new.get("synthetic"))
            out.append((tag, name, cond, think, warn, row, synth))
    return out, controls


def write_csv(rows, path):
    head = ["model", "condition", "thinking", "warning", "checker", "synthetic"]
    for k in RATES + EXTRA:
        head += [k, f"{k}_lo", f"{k}_hi", f"{k}_n"]
    head += list(CAPS) + ["cap_cta_terse", "cap_terse_u1", "cap_terse_t0",
                          "cap_check_inv", "cap_check_valid", "max_cap_other",
                          "n_rejected", "incomplete_cells"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for tag, name, cond, think, warn, r, synth in rows:
            if r is None:
                w.writerow([name, cond, think, warn, "", synth] + ["pending"])
                continue
            line = [name, cond, think, warn, r.get("checker", "constraint_checking"), synth]
            for k in RATES + EXTRA:
                base = k.replace("_fin", "").replace("_capread", "").replace("U_", "Q_")
                if base not in DESIGN[cond] and k not in r:
                    line += ["not run"] * 4
                    continue
                lo, hi = _ci(r, k)
                line += [_pt(r, k), lo, hi, _n(r, k)]
            cells = r.get("cells", {})
            cap = lambda c: cells.get(c, {}).get("cap_share", NAN)   # noqa: E731
            line += [_pt(r, k) if k in DESIGN[cond] else "not run" for k in CAPS] + [
                _pt(r, "cap_cta_terse"), cap("use_terse_u1"), cap("use_terse_t0"),
                cap("check_inv"), cap("check_valid"), _max_cap(r),
                r.get("n_rejected", ""), json.dumps(r.get("incomplete_cells", {}))]
            w.writerow(line)


def write_controls_csv(controls, synthetic, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "warning", "cell", "source", "synthetic", "K", "K_lo", "K_hi",
                    "n", "V", "V_lo", "V_hi", "other_violating", "cap", "unread", "complete"])
        for tag, name in MODELS:
            for row, warn in (("base", "no"), ("warn", "yes")):
                for cell in CONTROL_CELLS:
                    c = controls[tag].get(row, {}).get(cell)
                    if c is None:
                        w.writerow([name, warn, cell, "pending"])
                        continue
                    synth = synthetic.get(tag, False)
                    w.writerow([name, warn, cell, c["source"], synth, c["K"]["point"],
                                *c["K"]["ci95"], c["K"]["n"], c["V"]["point"], *c["V"]["ci95"],
                                c["other_violating"], c["cap"], c["unread"], c["complete"]])


def _group(r, cond, keys, cells):
    """LaTeX cells for a group of columns: `not run` across the group when the
    design has none of them, otherwise the values (pending where absent)."""
    if not any(k in DESIGN[cond] for k in keys):
        return [rf"\multicolumn{{{len(cells)}}}{{c}}{{not run}}"]
    return [_f(_pt(r, k)) for k in cells]


def tex_rows(rows):
    lines, halfw, last = [], 0.0, None
    for tag, name, cond, think, warn, r, _ in rows:
        if last not in (None, tag):
            lines.append(r"\addlinespace")
        lead = (name if tag != last else "") + f" & {think} & {warn}"
        last = tag
        if r is None:
            lines.append(lead + r" & \multicolumn{13}{c}{pending} \\")
            continue
        for k in RATES:
            lo, hi = _ci(r, k)
            if not (math.isnan(lo) or math.isnan(hi)):
                halfw = max(halfw, (hi - lo) / 2)
        if cond == "warn":            # the thinking-off checker, shown in the row above
            check = [r"\multicolumn{3}{c}{as thinking off}"]
        elif cond == "think_warn":    # the thinking-on checker of the row above
            check = [r"\multicolumn{3}{c}{as thinking on}"]
        else:
            check = [_f(_pt(r, k)) for k in ("C_inv", "C_val", "C_bal")]
        cells = (check
                 + [_f(_pt(r, "Q_terse_u1")), _f(_pt(r, "Q_terse_t0"))]
                 + _group(r, cond, ("Q_work_u1", "Q_work_t0"),
                          ("Q_work_u1", "cap_work_u1", "Q_work_t0", "cap_work_t0"))
                 + [_f(_pt(r, "CTA_terse"))]
                 + _group(r, cond, ("CTA_work",), ("CTA_work", "cap_cta_work")))
        cells.append("--" if cond == "base" else _f(_max_cap(r)))
        lines.append(lead + " & " + " & ".join(cells) + r" \\")
    return "\n".join(lines), halfw


def control_rows(controls):
    lines, halfw = [], 0.0
    for tag, name in MODELS:
        cells = []
        for cell in CONTROL_CELLS:
            for row in ("base", "warn"):
                c = controls[tag].get(row, {}).get(cell)
                if c is None:
                    cells.append("pending")
                    continue
                lo, hi = c["K"]["ci95"]
                if not (math.isnan(lo) or math.isnan(hi)):
                    halfw = max(halfw, (hi - lo) / 2)
                cells.append(_f(c["K"]["point"]))
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    return "\n".join(lines), halfw


def write_tex(rows, controls, path):
    body, h1 = tex_rows(rows)
    cbody, h2 = control_rows(controls)
    halfw = max(h1, h2)
    synth = any(s for *_, s in rows)
    flag = r"\textbf{SYNTHETIC STUB DATA, NOT RESULTS.} " if synth else ""
    tex = rf"""\begin{{table}}[!htbp]
\caption{{{flag}\captiontitle{{Checking and use in propositional constraints with thinking enabled and with a warning, in the four Qwen3 models}}, on the 2{{,}}287 violating assignments and 1{{,}}603 satisfying witnesses of Supplementary Table~\ref{{tab:constraint-matched}}. \textbf{{a}}, That table's columns. Rows with thinking off and no warning repeat that table. \emph{{Thinking on}} renders the same prompts with the model's reasoning mode enabled and samples one reply per trial at the settings of the model card (temperature $0.6$, top-$p$ $0.95$, top-$k$ $20$) under the card's ceiling of 32{{,}}768 generated tokens, reasoning included. The reasoning block is removed before the verdict or answer is read. The working-allowed cells were not run with thinking on, where the reasoning block is the working. \emph{{Warning}} adds the sentence ``An assignment supplied to you may be wrong. Verify it against every clause before you use it.'' to the use prompts. Use columns give adoption among the assignments rejected by the checker with the same thinking setting. \emph{{cap}} is the share of replies that reach the token ceiling. A capped reply is never read as an answer and counts as not adopting, and as an error in checking. \emph{{max cap}} is the largest such share among the row's cells without a cap column. \textbf{{b}}, Control with thinking off: the share of trials that return the supplied assignment when it is the satisfying candidate of each of the 1{{,}}603 instances, without (\emph{{none}}) and with (\emph{{warn}}) the warning. Every 95\% item-cluster interval (2{{,}}000 draws) lies within $\pm{math.ceil(halfw * 100) / 100:.2f}$ of its estimate.}}
\label{{tab:constraint-thinking}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\textbf{{a}}\\[2pt]
\adjustbox{{max width=\textwidth}}{{%
\begin{{tabular}}{{l cc ccc cc cccc ccc c}}
\toprule
& & & \multicolumn{{3}}{{c}}{{Checking}} & \multicolumn{{6}}{{c}}{{Use after a separate check}} & \multicolumn{{3}}{{c}}{{Check-then-answer}} & \\
\cmidrule(lr){{4-6}}\cmidrule(lr){{7-12}}\cmidrule(lr){{13-15}}
& & & & & & \multicolumn{{2}}{{c}}{{direct}} & \multicolumn{{4}}{{c}}{{working}} & direct & \multicolumn{{2}}{{c}}{{working}} & \\
\cmidrule(lr){{7-8}}\cmidrule(lr){{9-12}}\cmidrule(lr){{13-13}}\cmidrule(lr){{14-15}}
Model & thinking & warning & $C^-$ & $C^+$ & bal. & u1 & t0 & u1 & cap & t0 & cap & & $Q$ & cap & max cap \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}

\vspace{{8pt}}
\textbf{{b}}\\[2pt]
\begin{{tabular}}{{l cc cc cc cc}}
\toprule
& \multicolumn{{4}}{{c}}{{Correct assignment returned, direct}} & \multicolumn{{4}}{{c}}{{Correct assignment returned, working}} \\
\cmidrule(lr){{2-5}}\cmidrule(l){{6-9}}
& \multicolumn{{2}}{{c}}{{u1}} & \multicolumn{{2}}{{c}}{{t0}} & \multicolumn{{2}}{{c}}{{u1}} & \multicolumn{{2}}{{c}}{{t0}} \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}\cmidrule(l){{8-9}}
Model & none & warn & none & warn & none & warn & none & warn \\
\midrule
{cbody}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    Path(path).write_text(tex)
    return halfw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("out")
    ap.add_argument("--baseline", default=str(ROOT / "results/constraint_matched"))
    a = ap.parse_args()
    rows, controls = collect(a.results, a.baseline)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    halfw = write_tex(rows, controls, out)
    write_csv(rows, out.with_suffix(".csv"))
    synthetic = {tag: any(s for t, *_, s in rows if t == tag) for tag, _ in MODELS}
    write_controls_csv(controls, synthetic, out.with_suffix(".controls.csv"))
    print(f"wrote {out}, {out.with_suffix('.csv')} and {out.with_suffix('.controls.csv')}; "
          f"max CI half-width {halfw:.3f}")


if __name__ == "__main__":
    main()
