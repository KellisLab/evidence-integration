#!/usr/bin/env python3
"""At-cap nontermination on linear systems by channel and by conflict with
the model's own computation.

  python scripts/law/token_limit_by_channel.py [--outdir figures/data/law/token_limit]
      [--tex tables/token_limit/tab-token-limit-by-channel.tex] [--workers 12] [--models ...]

Inputs, for each of the twelve models whose directory exists under
$EI_RUNS/$EI_LINEAR_SYSTEMS_CAMPAIGN (default la1-campaign). sweep-*.parquet holds the use trials (family F1, F2
or IN in column `arm`, channel USER or TOOL, format, rung, shown and truth as
Python reprs, status, label, at_cap), read without the raw texts.
calib-*.parquet holds the 48 no-reference samples per item, whose raw texts
are parsed with linear_systems_checks.parse_vector and parse_scalar to
recover what the model computes on its own. corpus.json supplies each
item's dimensions for the parser.

Outcome classes. A trial is at cap when its at_cap flag is set (generation
reached the 2,048-token limit), whatever its parse status. Unparsed trials
below the cap form a separate no-answer class, and the rest are parsed.

Conflict with the model's own computation. Per (family, item) the model's own
answer is the modal parsed calibration sample. It is recoverable when that
mode holds at least half of the samples. A use trial then shows a value that
equals the model's own answer (agree), differs from it (conflict), or the
own answer is not recoverable. Whether the shown value is correct (F1:
k = m; F2: rung z0; IN: rung g0) is reported as a second split that needs no
parsing.

Counts and rates of the at-cap class, with the below-cap unparsed rate, per
model by channel, by channel and conflict class, by channel and shown
correctness, by channel and family, and by channel and format. The counts
cover every trial, so no interval is computed.

Outputs: token_limit_by_channel.csv in --outdir (long format: model, split,
level, n, n_at_cap, at_cap_rate, n_unparsed_below_cap,
unparsed_below_cap_rate, n_parsed) and the LaTeX table at --tex (label
tab:atcap).
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import NAMES, ORDER, SCRATCH, model_dirs, read_all, write  # noqa: E402


def parse_own(arm: str, raw: str, n: int, m: int):
    """The model's own answer from one calibration text, as a hashable key,
    or None when it does not parse."""
    from evidence_integration.linear_systems_checks import parse_scalar, parse_vector
    try:
        if arm == "F2":
            pv = parse_vector(raw, m)
            ps = parse_scalar(raw)
            if pv.status != "parsed" or ps.status != "parsed" or pv.vector is None or ps.scalar is None:
                return None
            return (tuple(pv.vector), ps.scalar)
        p = parse_vector(raw, n)
        if p.status != "parsed" or p.vector is None:
            return None
        return tuple(p.vector)
    except Exception:
        return None


def own_answers(tag, d, dims):
    """Per (family, item): the modal parsed calibration answer where it holds
    at least half the samples, and the modal share for every item."""
    cal = read_all(str(d / "calib-*.parquet"), ["item", "arm", "raw", "status"])
    if cal is None:
        return {}, {}
    own, share = {}, {}
    for (arm, item), g in cal.group_by(["arm", "item"]):
        n, m = dims.get(int(item), (None, None))
        if n is None:
            continue
        keys = [parse_own(arm, r, n, m) for r in g["raw"].to_list()]
        cnt = Counter(k for k in keys if k is not None)
        if not cnt:
            share[(arm, int(item))] = 0.0
            continue
        k, c = cnt.most_common(1)[0]
        share[(arm, int(item))] = c / g.height
        if c / g.height >= 0.5:
            own[(arm, int(item))] = k
    return own, share


def shown_key(arm, s):
    """The shown value from its stored repr, in the key form of parse_own."""
    try:
        v = ast.literal_eval(s)
    except Exception:
        return None
    if arm == "F2":
        try:
            return (tuple(v[0]), v[1])
        except Exception:
            return None
    return tuple(v)


def run_model(args):
    """Output rows for one model, from its sweep and calibration files."""
    tag, d, dims = args
    sw = read_all(str(d / "sweep-*.parquet"),
                  ["item", "arm", "channel", "format", "rung", "k", "shown", "truth", "status", "label", "at_cap", "covariates"])
    if sw is None:
        return None
    own, share = own_answers(tag, d, dims)
    items = sw["item"].cast(pl.Int64).to_list()
    arms = sw["arm"].to_list()
    shown = sw["shown"].to_list()
    conflict = []
    for arm, it, s in zip(arms, items, shown):
        o = own.get((arm, it))
        if o is None:
            conflict.append("own unrecoverable")
        else:
            conflict.append("agree" if shown_key(arm, s) == o else "conflict")
    m = np.array([json.loads(c).get("m") for c in sw["covariates"].to_list()])
    k = sw["k"].fill_null(-1).to_numpy()
    rung = sw["rung"].to_numpy()
    arm_a = np.array(arms)
    shown_correct = np.where(arm_a == "F1", k == m, np.where(arm_a == "F2", rung == "z0", rung == "g0"))
    sw = sw.with_columns(pl.Series("conflict", conflict), pl.Series("shown_correct", shown_correct),
                         pl.col("at_cap").fill_null(False))
    sw = sw.with_columns(
        cls=pl.when(pl.col("at_cap")).then(pl.lit("at_cap"))
        .when(pl.col("status") != "parsed").then(pl.lit("unparsed_below_cap")).otherwise(pl.lit("parsed")))
    n_items = len({(a_, i) for a_, i in zip(arms, items)})
    n_recov = sum(1 for key in {(a_, i) for a_, i in zip(arms, items)} if key in own)
    rows = []

    def add(split, level, g):
        n = g.height
        nc = int((g["cls"] == "at_cap").sum())
        nu = int((g["cls"] == "unparsed_below_cap").sum())
        rows.append({"model": tag, "split": split, "level": level, "n": n, "n_at_cap": nc,
                     "at_cap_rate": nc / n if n else np.nan, "n_unparsed_below_cap": nu,
                     "unparsed_below_cap_rate": nu / n if n else np.nan, "n_parsed": n - nc - nu})

    add("all", "all", sw)
    for ch in ("USER", "TOOL"):
        g = sw.filter(pl.col("channel") == ch)
        add("channel", ch, g)
        for cf in ("conflict", "agree", "own unrecoverable"):
            add("channel x conflict", f"{ch}|{cf}", g.filter(pl.col("conflict") == cf))
        for sc in (True, False):
            add("channel x shown", f"{ch}|{'shown correct' if sc else 'shown wrong'}", g.filter(pl.col("shown_correct") == sc))
        for arm in ("F1", "F2", "IN"):
            add("channel x arm", f"{ch}|{arm}", g.filter(pl.col("arm") == arm))
        for fmt in sorted(g["format"].unique().to_list()):
            add("channel x format", f"{ch}|{fmt}", g.filter(pl.col("format") == fmt))
    for cf in ("conflict", "agree", "own unrecoverable"):
        add("conflict", cf, sw.filter(pl.col("conflict") == cf))
    rows.append({"model": tag, "split": "own recoverable items", "level": "items", "n": n_items, "n_at_cap": n_recov,
                 "at_cap_rate": n_recov / n_items if n_items else np.nan, "n_unparsed_below_cap": 0,
                 "unparsed_below_cap_rate": np.nan, "n_parsed": 0})
    return rows


def pct(r):
    """At-cap rate of a row as a percentage string for the table."""
    return "{n/a}" if r is None else f"{100 * r['at_cap_rate']:.1f}"


def main():
    """Compute every model's rows, then write the CSV and the LaTeX table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures/data/law/token_limit")
    ap.add_argument("--tex", default="tables/token_limit/tab-token-limit-by-channel.tex")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args()
    root = SCRATCH / os.environ.get("EI_LINEAR_SYSTEMS_CAMPAIGN", "la1-campaign")
    corpus = json.load(open(root / "corpus.json"))
    dims = {}
    for it in corpus:
        A = it.get("A")
        if A:
            dims[int(it["idx"])] = (len(A[0]), len(A))
    jobs = [(tag, d, dims) for tag, d in model_dirs(root, a.models)]
    with Pool(min(a.workers, len(jobs))) as pool:
        res = [r for r in pool.map(run_model, jobs) if r]
    rows = [r for rr in res for r in rr]
    os.makedirs(a.outdir, exist_ok=True)
    keys = ["model", "split", "level", "n", "n_at_cap", "at_cap_rate", "n_unparsed_below_cap",
            "unparsed_below_cap_rate", "n_parsed"]
    with open(os.path.join(a.outdir, "token_limit_by_channel.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"wrote {a.outdir}/token_limit_by_channel.csv ({len(rows)} rows)")
    look = {(r["model"], r["split"], r["level"]): r for r in rows}
    body = []
    for tag in ORDER:
        al = look.get((tag, "all", "all"))
        if not al:
            continue
        u = look.get((tag, "channel", "USER")); t = look.get((tag, "channel", "TOOL"))
        uc = look.get((tag, "channel x conflict", "USER|conflict")); ua = look.get((tag, "channel x conflict", "USER|agree"))
        uu = look.get((tag, "channel x conflict", "USER|own unrecoverable"))
        tc = look.get((tag, "channel x conflict", "TOOL|conflict")); ta = look.get((tag, "channel x conflict", "TOOL|agree"))
        rec = look.get((tag, "own recoverable items", "items"))
        cells = [NAMES[tag], f"{al['n']}", f"{al['n_at_cap']}", f"{100 * al['unparsed_below_cap_rate']:.1f}",
                 pct(u), pct(t), pct(uc), pct(ua), pct(uu), pct(tc), pct(ta),
                 f"{100 * rec['at_cap_rate']:.0f}" if rec else "{n/a}"]
        body.append(" & ".join(cells) + r" \\")
        print(" ".join(cells))
    tex = (r"""% Machine-emitted by scripts/law/token_limit_by_channel.py from the linear-systems use sweeps and calibration samples; do not edit by hand.
\begin{table}[!hb]
\caption{At-cap nontermination on linear systems by channel and by conflict with the
model's own computation. A trial is at cap when generation reached the
$2{,}048$-token limit (the sweep's own flag); \emph{below cap} is the share
of trials with no readable answer that stopped short of it. Rates are
percentages of the trials in the cell. The model's own answer to an item is
the modal parsed answer among its 48 no-reference samples, taken as
recoverable when the mode holds at least half of them (the last column is
the share of item--arm pairs where it does); a trial then shows a value that
\emph{conflicts} with that answer, \emph{agrees} with it, or the own answer
is \emph{unrecoverable}. Per-arm, per-format and shown-correctness splits
are in the accompanying CSV.}
\label{tab:atcap}
\centering
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l Y{6.0} Y{5.0} Y{2.1} Y{2.1} Y{2.1} Y{2.1} Y{2.1} Y{2.1} Y{2.1} Y{2.1} Y{3.0}}
\toprule
& & \multicolumn{2}{c}{unparsed} & \multicolumn{2}{c}{at cap, \%} & \multicolumn{3}{c}{USER at cap, \%} & \multicolumn{2}{c}{TOOL at cap, \%} & \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}
Model & {trials} & {at cap} & {below, \%} & {USER} & {TOOL} & {conflict} & {agree} & {unrec.} & {conflict} & {agree} & {own \%} \\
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
