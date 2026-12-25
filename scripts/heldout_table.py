#!/usr/bin/env python3
"""Write the held-out science LaTeX tables from the analysis score file.

  python scripts/heldout_table.py \\
      [--src tables/heldout/heldout-scores.json] \\
      [--out tables/heldout/heldout-tables.tex] \\
      [--heldout-src SCORES.json] [--heldout-out tables/heldout/quantum-genetics-tables.tex]

Every estimate, interval and count comes from the score file written by
`scripts/heldout_analyze.py score`. The main output holds the physics and
molecular-sequence estimates in one table and their keep/break contrasts
with the channel split in another. With --heldout-src, a second file holds
the quantum and genetics estimates, their keep/break contrasts, and the
perturbation-theory level strata with the split of the self-rejected pool.

Numeric columns are siunitx columns. Intervals sit in their own column
through \\ci. \\spanmsg spans the estimate block of a cell whose checking
arms fall below 0.30 (the arms still print), \\ddgr marks a family whose
arm interval straddles 0.30, and \\nodata marks a quantity the design does
not define.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cross_domain_table import NAMES, ORDER            # noqa: E402

# Printed name of each family key.
FAM = {"cir": "resistor networks", "cal": "thermal equilibrium", "kin": "kinematics",
       "orf": "reading frames", "rc": "reverse complement",
       "stab": "stabilizer states", "pt": "perturbation theory",
       "ped": "pedigrees"}
DOMS = (("phys2", ("cir", "cal", "kin")), ("bio3", ("orf", "rc")))
# Quantum and genetics domains print from their own score file into a
# separate fragment. The perturbation-theory keep/break contrast is also
# reported per level stratum, with the difference between the strata.
HELDOUT_DOMS = (("qm1", ("stab", "pt")), ("gen1", ("ped",)))


def ci(lo, hi, prec, signed=False):
    """A \\ci cell for the interval [lo, hi] at `prec` decimals."""
    f = f"{{:+.{prec}f}}" if signed else f"{{:.{prec}f}}"
    return "\\ci{%s}{%s}" % (f.format(lo), f.format(hi))


def estimate_rows(score, dom, fams, omit=None):
    """Rows for a per-family estimates table. When `omit` is a list, a cell
    without a conditioned estimate and without a knife-edge arm is left out
    and recorded there as (model tag, family, ac, rj); the model name then
    moves to the model's first printed row. Knife-edge cells are always
    printed."""
    out = []
    for tag in ORDER:
        mcell = score.get(f"{dom}|{tag}", {})
        rows = []
        for fam in fams:
            e = mcell.get(fam, {})
            qw = e.get("q_minus_work", {})
            arms = e.get("estimability", {})
            w, t = arms.get("work") or {}, arms.get("terse") or {}
            ac, rj = w.get("accept_correct"), w.get("reject_wrong")
            fmt2 = lambda v: "{\\nodata}" if v is None else f"{v:.2f}"
            cw = None if None in (ac, rj) else (ac + rj) / 2
            act, rjt = t.get("accept_correct"), t.get("reject_wrong")
            ct = None if None in (act, rjt) else (act + rjt) / 2
            el = "{\\nodata}" if None in (cw, ct) else f"{cw - ct:+.2f}"
            knife = "\\ddgr" if w.get("knife_edge") else ""
            n = qw.get("n_joined")
            if qw.get("estimable") and qw.get("point") is not None:
                d = qw["delta_vs_u"]
                mid = (f"{qw['point']:.3f} & {ci(*qw['ci95'], 3)} & "
                       f"{d['point']:+.3f} & {ci(*d['ci95'], 3, signed=True)}")
            elif omit is not None and not knife:
                omit.append((tag, fam, ac, rj))
                continue
            else:
                mid = "\\spanmsg{4}{non-estimable}"
            rows.append(f"{FAM[fam]}{knife} & "
                        f"{n if n is not None else '{\\nodata}'} & {mid} & "
                        f"{fmt2(ac)} & {fmt2(rj)} & {el} \\\\")
        if not rows:
            continue
        if out:
            out.append("\\addlinespace[0.5pt]")
        out.append(f"{NAMES[tag]} & " + rows[0])
        out.extend(" & " + r for r in rows[1:])
    return "\n".join(out)


def omitted_sentence(omit):
    """Caption sentence for the cells estimate_rows left out."""
    return " Unflagged cells without a conditioned estimate are omitted." if omit else ""

def kb_rows(score, doms=DOMS):
    """Keep/break rows for every cell marked quotable: pooled log-odds,
    interval and discordant-pair count, then the same for TOOL and USER."""
    out = []
    for tag in ORDER:
        rows = []
        for dom, fams in doms:
            for fam in fams:
                kb = score.get(f"{dom}|{tag}", {}).get(fam, {}) \
                          .get("keep_break", {})
                if not kb.get("quotable"):
                    continue

                def chc(c):
                    v = (kb.get("by_channel") or {}).get(c)
                    if not v:
                        return "\\multicolumn{3}{c}{\\nodata}"
                    return (f"{v['log_odds']:+.2f} & "
                            f"{ci(*v['ci95'], 2, signed=True)} & "
                            f"{v['n_discordant']}")

                rows.append(f"{FAM[fam]} & {kb['log_odds']:+.2f} & "
                            f"{ci(*kb['ci95'], 2, signed=True)} & "
                            f"{kb['n_discordant']} & "
                            + chc("TOOL") + " & " + chc("USER") + " \\\\")
        if not rows:
            continue
        if out:
            out.append("\\addlinespace[2pt]")
        out.append(NAMES[tag] + " & " + rows[0])
        out.extend(" & " + r for r in rows[1:])
    return "\n".join(out)


def strata_rows(score):
    """Perturbation-theory keep/break log-odds per level stratum (extreme,
    middle) with their difference, and the five-way split of the
    self-rejected pool for every quantum and genetics family."""
    out = []
    for tag in ORDER:
        rows = []
        for dom, fams in HELDOUT_DOMS:
            for fam in fams:
                e = score.get(f"{dom}|{tag}", {}).get(fam, {})
                kb = e.get("keep_break", {})
                st = kb.get("by_stratum") or {}
                sp = e.get("self_rejected_split", {}).get("shares", {})

                def cell(s):
                    v = st.get(s)
                    if not v or v.get("log_odds") is None:
                        return "\\multicolumn{2}{c}{\\nodata}"
                    return f"{v['log_odds']:+.2f} & {ci(*v['ci95'], 2, signed=True)}"

                dt = kb.get("delta_trend")
                dtc = ("\\multicolumn{2}{c}{\\nodata}" if not dt or dt.get("point") is None
                       else f"{dt['point']:+.2f} & {ci(*dt['ci95'], 2, signed=True)}")
                fmt = lambda k: ("{\\nodata}" if k not in sp else f"{sp[k]:.2f}")
                if not st and not sp:
                    continue
                rows.append(f"{FAM[fam]} & {cell('extreme')} & {cell('middle')} & {dtc} & "
                            f"{fmt('adopt')} & {fmt('own')} & {fmt('other')} & "
                            f"{fmt('abstain')} & {fmt('at_cap')} \\\\")
        if not rows:
            continue
        if out:
            out.append("\\addlinespace[2pt]")
        out.append(NAMES[tag] + " & " + rows[0])
        out.extend(" & " + r for r in rows[1:])
    return "\n".join(out)


HEAD = ("% Machine-emitted by scripts/heldout_table.py from\n"
        "% tables/heldout/heldout-scores.json; do not edit by hand.\n")

READING = (r"$Q^-$ is adoption of a wrong candidate conditioned on the same "
           r"model's working-allowed rejection of it, and $\Delta$ its paired "
           r"difference against unconditional adoption on the identical "
           r"candidate pool; $n$ "
           r"counts joined trials. \emph{ac} and \emph{rj} are correct-arm "
           r"acceptance and wrong-arm rejection among read verdicts, and cells "
           r"with either arm below 0.30 have no conditioned estimate. "
           r"$\Delta C$ is balanced checking accuracy working minus terse.")

T12 = r"""\begin{table}[tbp]
\caption{Physical-systems and molecular-sequence estimates per model and family,
with kinematics and reverse complement as the control families. $Q^-$ is
adoption of a wrong candidate conditioned on the same model's working-allowed
rejection of it, and $\Delta$ its paired difference against unconditional
adoption on the identical candidate pool. The column $n$ counts joined trials.
\emph{ac} and \emph{rj} are correct-arm acceptance and wrong-arm rejection among
read verdicts, and cells with either arm below 0.30 have no conditioned
estimate. $\Delta C$ is balanced checking accuracy working minus terse.%(omitted)s}
\label{tab:heldoutest}\label{tab:heldoutphys}\label{tab:heldoutbio}
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{0.85}
\adjustbox{max width=\textwidth}{%
\begin{tabular}{l l Y{4.0} Y{1.3} c P{+1.3} c Y{1.2} Y{1.2} P{+1.2}}
\toprule
& & & \multicolumn{2}{c}{$Q^-$, working} & \multicolumn{2}{c}{$\Delta$ vs unconditional}
& \multicolumn{2}{c}{checking arms} & \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Model & Family & {$n$} & {est.} & 95\% CI & {est.} & 95\% CI & {ac} & {rj} & {$\Delta C$} \\
\midrule
\multicolumn{10}{@{}l}{\textit{Physical systems}} \\
%(phys)s
\midrule
\multicolumn{10}{@{}l}{\textit{Molecular sequences}} \\
%(bio)s
\bottomrule
\end{tabular}}
\end{table}
"""

T3 = r"""\begin{table}[tbp]
\caption{Held-out keep-versus-break contrasts, every cell with at least 40
adoption-discordant matched pairs. \emph{Pooled} is the conditional log-odds
of adopting the certificate-keeping member over its magnitude-matched
breaking partner within the same item, channels pooled, and TOOL and USER
split the same contrast by channel. \emph{disc.} is the discordant-pair
count.}
\label{tab:heldoutkb}
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\adjustbox{max width=\textwidth}{%
\begin{tabular}{l l P{+1.2} c Y{3.0} P{+1.2} c Y{3.0} P{+1.2} c Y{3.0}}
\toprule
& & \multicolumn{3}{c}{pooled} & \multicolumn{3}{c}{TOOL} & \multicolumn{3}{c}{USER} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}
Model & Family & {log-odds} & 95\% CI & {disc.} & {log-odds} & 95\% CI & {disc.} & {log-odds} & 95\% CI & {disc.} \\
\midrule
%(rows)s
\bottomrule
\end{tabular}}
\end{table}
"""

T4 = r"""\begin{table}[tbp]
\caption{Held-out estimates per model and family for the three further
families: stabilizer states (orbit certificate), perturbation theory (bound
certificate at the extreme levels, middle levels as the control), and
pedigrees (partial constraint certificate).
""" + READING + r"""}
\label{tab:heldoutfurther}
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\adjustbox{max width=\textwidth}{%
\begin{tabular}{l l Y{4.0} Y{1.3} c P{+1.3} c Y{1.2} Y{1.2} P{+1.2}}
\toprule
& & & \multicolumn{2}{c}{$Q^-$, working} & \multicolumn{2}{c}{$\Delta$ vs unconditional}
& \multicolumn{2}{c}{checking arms} & \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Model & Family & {$n$} & {est.} & 95\% CI & {est.} & 95\% CI & {ac} & {rj} & {$\Delta C$} \\
\midrule
%(rows)s
\bottomrule
\end{tabular}}
\end{table}
"""

T5 = T3.replace("tab:heldoutkb", "tab:heldoutfurtherkb").replace(
    "Held-out keep-versus-break contrasts", "Keep-versus-break contrasts in the three further families")

T6 = r"""\begin{table}[tbp]
\caption{Perturbation-theory keep/break log-odds by level stratum, the
extreme levels where the sign is a theorem and the middle levels where it
is not, with the difference between the two (the trend contrast)
and, for every held-out family, the five-way split of the
self-rejected pool: adopt, own solution, other, abstain, at cap. Each
log-odds is followed by its cluster-bootstrap 95\% interval.}
\label{tab:heldoutstrata}
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\adjustbox{max width=\textwidth}{%
\begin{tabular}{l l P{+1.2} c P{+1.2} c P{+1.2} c Y{1.2} Y{1.2} Y{1.2} Y{1.2} Y{1.2}}
\toprule
& & \multicolumn{2}{c}{extreme levels} & \multicolumn{2}{c}{middle levels} & \multicolumn{2}{c}{difference} & \multicolumn{5}{c}{self-rejected pool} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-13}
Model & Family & {log-odds} & 95\% CI & {log-odds} & 95\% CI & {est.} & 95\% CI & {adopt} & {own} & {other} & {abstain} & {at cap} \\
\midrule
%(rows)s
\bottomrule
\end{tabular}}
\end{table}
"""


def emit_heldout(score: dict) -> str:
    """The quantum and genetics fragment: estimates, keep/break, strata."""
    return "\n".join([
        HEAD.replace("heldout-scores.json", "the held-out score record"),
        T4.replace("%(rows)s", estimate_rows(score, "qm1", ("stab", "pt"))
                   + "\n\\addlinespace[2pt]\n"
                   + estimate_rows(score, "gen1", ("ped",))),
        T5.replace("%(rows)s", kb_rows(score, HELDOUT_DOMS)),
        T6.replace("%(rows)s", strata_rows(score)),
    ])


def main():
    """Write the physics and sequence tables, and the quantum and genetics
    fragment when --heldout-src is given."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src",
                    default="tables/heldout/heldout-scores.json")
    ap.add_argument("--out",
                    default="tables/heldout/heldout-tables.tex")
    ap.add_argument("--heldout-src", help="score record of the quantum and genetics "
                    "campaign (heldout_analyze.py score over the qm1 and gen1 "
                    "modules); when given, the held-out fragment is written")
    ap.add_argument("--heldout-out",
                    default="tables/heldout/quantum-genetics-tables.tex")
    a = ap.parse_args()
    if a.heldout_src:
        open(a.heldout_out, "w").write(emit_heldout(json.load(open(a.heldout_src))))
        print(f"wrote {a.heldout_out}")
        if a.src == ap.get_default("src") and not os.path.exists(a.src):
            return
    score = json.load(open(a.src))
    om1, om2 = [], []
    parts = [
        HEAD,
        T12.replace("%(phys)s", estimate_rows(score, "phys2", ("cir", "cal", "kin"), om1))
           .replace("%(bio)s", estimate_rows(score, "bio3", ("orf", "rc"), om2))
           .replace("%(omitted)s", omitted_sentence(om1 + om2)),
        T3.replace("%(rows)s", kb_rows(score)),
    ]
    open(a.out, "w").write("\n".join(parts))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
