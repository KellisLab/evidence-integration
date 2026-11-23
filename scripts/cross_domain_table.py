#!/usr/bin/env python3
"""Write the cross-domain fit tables (LaTeX) from the fit's JSON record.

  python scripts/cross_domain_table.py \
      [--src tables/cross_domain/cross-domain-fit.json] \
      [--out tables/cross_domain/cross-domain-tables.tex]

Every estimate, interval, trial count and cluster count is read from
cross-domain-fit.json, written by analysis/cross_domain_fit.py. The tables
are the per-domain fits on the word-problem and propositional-constraint
domains, the same fits on the three certificate forms of the linear-systems
domain, and the pooled per-model fit, whose shared terms and domain-specific
certificate terms are two panels of one table.

The output uses siunitx numeric columns and macros of the paper's table
style, which is not part of this repository: \\ci for an interval in its own
column, \\ciw for an interval wider than WIDE logits, \\nodata for a term the
domain does not define, and \\spanmsg for a line where a whole cell block
has no estimate.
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
# One model order for every table in the paper.
ORDER = ["llama-31-8b-instruct", "llama-31-70b-instruct", "llama-33-70b-instruct",
         "gemma-4-e4b-it", "gemma-4-31b-it", "qwen3-4b", "qwen3-8b", "qwen3-14b",
         "qwen3-32b", "ministral-3-3b-instruct-2512-bf16",
         "ministral-3-8b-instruct-2512-bf16", "ministral-3-14b-instruct-2512-bf16"]

# Printed name of each domain key, or for the linear-systems domain, of each
# certificate form.
DOMAIN = {"gsm1": "WORD", "sat1": "SAT",
          "la1-f1": "satisfied rows", "la1-f2": "residual band",
          "la1-in": "norm-gap rung"}

# Intervals wider than this many logits are treated as uninformative: the
# estimate is printed and the interval cell is marked instead.
WIDE = 10.0


def cell(coef, key):
    """The estimate and interval cells for one coefficient of one fit, as a
    list of LaTeX cells. A term the domain does not define spans both."""
    v = (coef or {}).get(key)
    if v is None:
        return ["\\multicolumn{2}{c}{\\nodata}"]
    lo, hi = v["ci95"]
    ci = "\\ciw" if hi - lo > WIDE else f"\\ci{{{lo:+.2f}}}{{{hi:+.2f}}}"
    return [f"{v['est']:+.2f}", ci]


def n_and_clusters(fit):
    """Trial count and cluster count of a fit as table cells."""
    n = fit.get("n", 0)
    c = fit.get("n_clusters")
    return f"{n}", ("{\\nodata}" if c is None else f"{c}")


def _uninformative(coef, terms):
    """True when no term of the fit identifies anything: every interval is
    wider than WIDE logits or the term is undefined."""
    for key in terms:
        v = (coef or {}).get(key)
        if v is not None and v["ci95"][1] - v["ci95"][0] <= WIDE:
            return False
    return True


def domain_rows(models, doms, terms, omit=None):
    """Rows for a per-domain table: one line per model-domain pair. When
    `omit` is a list, cells that identify no coefficient are left out and
    their (model, domain) pairs appended to it; the model name then moves to
    the model's first printed row."""
    out = []
    for i, tag in enumerate(ORDER):
        m = models[tag]
        rows = []
        for dom in doms:
            fit = m["domains"][dom]["fit_frontier"]
            n, cl = n_and_clusters(fit)
            coef = fit.get("coef") or {}
            if omit is not None and _uninformative(coef, terms):
                omit.append((tag, dom))
                continue
            if not coef:
                note = "no trials" if fit.get("n", 0) == 0 else "no estimable variation"
                rows.append(f"{DOMAIN[dom]} & {n} & {cl} & "
                            f"\\spanmsg{{{2 * len(terms)}}}{{{note}}} \\\\")
                continue
            cells = []
            for key in terms:
                cells += cell(coef, key)
            rows.append(f"{DOMAIN[dom]} & {n} & {cl} & " + " & ".join(cells) + " \\\\")
        if not rows:
            continue
        if out:
            out.append("\\addlinespace[2pt]")
        out.append(f"{NAMES[tag]} & " + rows[0])
        out.extend(" & " + r for r in rows[1:])
    return "\n".join(out)


PROSE = {"gsm1": "word-problem", "sat1": "propositional-constraint"}


def omitted_sentence(omit):
    """Caption sentence naming the cells domain_rows left out."""
    if not omit:
        return ""
    doms = sorted({d for _, d in omit})
    names = [NAMES[t] for t in ORDER if any(t == u for u, _ in omit)]
    lst = names[0] if len(names) == 1 else ", ".join(names[:-1]) + ", and " + names[-1]
    where = " and ".join(PROSE[d] for d in doms)
    return (f" {where[0].upper() + where[1:]} cells that identify no coefficient, every "
            f"interval wider than ten logits or without estimable variation, are omitted: {lst}.")


def wide_rows(models, keys, pooled=True):
    """Rows for a pooled table: one line per model, with the count columns
    when `pooled` is true."""
    out = []
    for tag in ORDER:
        fit = models[tag]["pooled_frontier"]
        coef = fit.get("coef") or {}
        cells = []
        for key in keys:
            cells += cell(coef, key)
        if pooled:
            n, cl = n_and_clusters(fit)
            out.append(f"{NAMES[tag]} & {n} & {cl} & " + " & ".join(cells) + " \\\\")
        else:
            out.append(f"{NAMES[tag]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out)


HEAD = ("% Machine-emitted by scripts/cross_domain_table.py from\n"
        "% tables/cross_domain/cross-domain-fit.json; do not edit by hand.\n")

# Caption text for interval and marker conventions, and for the two count
# columns. Both are empty: the paper states these conventions once for all
# tables.
READING = ""
COUNTS = ""

T1 = r"""\begin{table}[tbp]
\caption{Cross-domain fit of the arbitration law per model and domain on the
naturalistic and constraint domains. Each domain's certificate axis $Z_d$ is in
its own units, so coefficients are read within a domain. The word-problem
domain has no constructed certificate, so $\beta$ is omitted.%(omitted)s}
\label{tab:unified}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\adjustbox{max width=\textwidth}{%
\begin{tabular}{l l Y{5.0} Y{4.0} P{+3.2} c P{+3.2} c P{+3.2} c P{+3.2} c}
\toprule
& & & & \multicolumn{2}{c}{$\alpha$, support $A$} & \multicolumn{2}{c}{$\beta$, certificate $Z_d$}
& \multicolumn{2}{c}{$\gamma$, tool channel} & \multicolumn{2}{c}{$f$, competence $\hat{c}$} \\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}
Model & Domain & {$n$} & {clusters} & {est.} & 95\% CI & {est.} & 95\% CI & {est.} & 95\% CI & {est.} & 95\% CI \\
\midrule
%(rows)s
\bottomrule
\end{tabular}}
\end{table}
"""

T2 = r"""\begin{table}[tbp]
\caption{Per-model fits on the three certificate forms of the linear-systems
domain, the satisfied-row count, the residual band, and the norm-gap rung. The
domain has no no-reference support stage, so $\alpha$ is omitted.}
\label{tab:unifiedla}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\adjustbox{max width=\textwidth}{%
\begin{tabular}{l l Y{5.0} Y{4.0} P{+3.2} c P{+3.2} c P{+3.2} c}
\toprule
& & & & \multicolumn{2}{c}{$\beta$, certificate $Z_d$}
& \multicolumn{2}{c}{$\gamma$, tool channel} & \multicolumn{2}{c}{$f$, competence $\hat{c}$} \\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
Model & Certificate form & {$n$} & {clusters} & {est.} & 95\% CI & {est.} & 95\% CI & {est.} & 95\% CI \\
\midrule
%(rows)s
\bottomrule
\end{tabular}}
\end{table}
"""

TP = r"""\begin{table}[tbp]
\caption{Pooled per-model fit over all of a model's domains, with domain fixed
effects, one shared $\gamma$ and $f$, and domain-specific $\alpha_d$ and
$\beta_d$. The upper panel gives the support and shared terms, the lower panel
the certificate terms $\beta_d$, each in the units of its domain's certificate
axis.}
\label{tab:unifiedpooled}\label{tab:unifiedpool}\label{tab:unifiedbeta}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\adjustbox{max width=\textwidth}{%
\begin{tabular}{l Y{6.0} Y{4.0} P{+3.2} c P{+3.2} c P{+3.2} c P{+3.2} c}
\toprule
& & & \multicolumn{2}{c}{$\alpha$ on WORD} & \multicolumn{2}{c}{$\alpha$ on SAT}
& \multicolumn{2}{c}{$\gamma$, tool channel} & \multicolumn{2}{c}{$f$, competence $\hat{c}$} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
Model & {$n$} & {clusters} & {est.} & 95\% CI & {est.} & 95\% CI & {est.} & 95\% CI & {est.} & 95\% CI \\
\midrule
%(pool)s
\bottomrule
\end{tabular}}

\medskip
\adjustbox{max width=\textwidth}{%
\begin{tabular}{l P{+3.2} c P{+3.2} c P{+3.2} c P{+3.2} c}
\toprule
& \multicolumn{6}{c}{LINSYS certificate form} & \multicolumn{2}{c}{SAT} \\
\cmidrule(lr){2-7}\cmidrule(lr){8-9}
& \multicolumn{2}{c}{satisfied rows} & \multicolumn{2}{c}{residual band}
& \multicolumn{2}{c}{norm-gap rung} & \multicolumn{2}{c}{violated clauses} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Model & {est.} & 95\% CI & {est.} & 95\% CI & {est.} & 95\% CI & {est.} & 95\% CI \\
\midrule
%(beta)s
\bottomrule
\end{tabular}}
\end{table}
"""


def main():
    """Read the fit record and write the tables to --out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="tables/cross_domain/cross-domain-fit.json")
    ap.add_argument("--out", default="tables/cross_domain/cross-domain-tables.tex")
    a = ap.parse_args()
    d = json.load(open(a.src))
    ms = d["models"]
    missing = [t for t in ORDER if t not in ms]
    if missing:
        raise SystemExit(f"missing models in {a.src}: {missing}")

    omit1 = []
    parts = [
        T1.replace("%(rows)s", domain_rows(ms, ["gsm1", "sat1"], ["A", "Z", "TOOL", "comp"],
                                           omit=omit1))
          .replace("%(omitted)s", omitted_sentence(omit1)),
        T2.replace("%(rows)s", domain_rows(ms, ["la1-f1", "la1-f2", "la1-in"],
                                           ["Z", "TOOL", "comp"])),
        TP.replace("%(pool)s", wide_rows(ms, ["A:gsm1", "A:sat1", "TOOL", "comp"]))
          .replace("%(beta)s", wide_rows(ms, ["Z:la1-f1", "Z:la1-f2", "Z:la1-in", "Z:sat1"],
                                         pooled=False)),
    ]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(HEAD + "\n".join(parts))
    print(f"wrote {a.out}: {len(parts)} tables, {len(ORDER)} models, "
          f"{d['n_boot']} bootstrap draws, seed {d['seed']}")


if __name__ == "__main__":
    main()
