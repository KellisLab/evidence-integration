#!/usr/bin/env python3
"""Scorer for constraint_thinking_run.py: checking and use with thinking enabled,
with a warning, and with both, in the quantities of constraint_matched_score.py.

  python scripts/constraint_thinking_score.py [--models tag ...] [--out DIR] [--draws 2000]

Per model and condition (think, warn, think_warn), with 95% item-cluster
percentile bootstrap intervals:
  C_inv     share of the 2,287 violating assignments the checker calls invalid
  C_val     share of the sampled instances' satisfying witnesses it calls valid
  C_bal     (C_inv + C_val) / 2; unread and capped verdicts count as errors
  Q_terse   adoption of the violating assignment in direct use (USER u1, TOOL
            t0) among the assignments the checker rejected
  Q_work    the same with working allowed
  CTA_*     check-then-answer: adoption in the second turn among assignments
            the model called invalid in the first turn
  U_*       the same adoption over all assignments, not only the rejected
  cap_*     share of generations that reached the token ceiling
Controls (thinking off), on the satisfying candidate of each of the 1,603
sampled instances, with and without the warning:
  K_*       share of trials that return the supplied, correct assignment
  V_*       share that end on any satisfying assignment
The no-warning direct control is the stored constraints_run.py use trial of the
same candidate; the no-warning working control is the `plain` cell of
constraint_thinking_run.py. The checker that defines "rejected" is the one of
the same thinking mode: the thinking-on checker for think and think_warn, the
stored checker of constraint_checking_run.py (thinking off) for warn.

A capped generation is never read as an answer. It stays in the denominator
and counts as not adopting, and as an error in checking. *_fin repeats a rate
over the generations that finished. *_capread is the rate if a capped reply's
truncated text were read, which is how constraint_matched_score.py treats its
thinking-off rows. Every label is recomputed here from the stored raw text
with `constraint_thinking_run.read_reply`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

SCRATCH = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
CONSTRAINT_CHECKING = SCRATCH / os.environ.get("EI_CONSTRAINT_CHECKING_CAMPAIGN", "constraint-checking-campaign")
CONSTRAINTS = SCRATCH / os.environ.get("EI_CONSTRAINTS_CAMPAIGN", "sat1-campaign")
CONSTRAINT_THINKING = SCRATCH / os.environ.get("EI_CONSTRAINT_THINKING_CAMPAIGN", "constraint-thinking-campaign")
SEED = 20261122
KEYS = ["item", "candidate_id"]
ADOPT = "adopt-violating"
KEPT = "adopt-or-solved"            # the supplied assignment satisfies and is returned
EXPECTED = {"check_inv": 2287, "check_valid": 1603, "use_terse": 4574, "use_work": 4574,
            "ctl_terse": 3206, "ctl_work": 3206}


def read(pattern):
    files = sorted(glob.glob(str(pattern)))
    return pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed") if files else None


def boot(df, col, val, draws, name):
    """Share of rows whose `col` equals `val`, with a percentile interval from
    resampling items. Items are sorted and the generator is keyed by `name`,
    so an estimate does not depend on row order or on which others ran."""
    if df is None or df.height == 0:
        return {"point": float("nan"), "ci95": [float("nan")] * 2, "n": 0, "items": 0}
    g = df.group_by("item").agg((pl.col(col) == val).sum().alias("k"),
                                pl.len().alias("n")).sort("item")
    k, n = g["k"].to_numpy().astype(float), g["n"].to_numpy().astype(float)
    rng = np.random.default_rng([SEED, zlib.crc32(name.encode())])
    pick = rng.integers(0, len(k), size=(draws, len(k)))
    lo, hi = np.percentile(k[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])
    return {"point": float(k.sum() / n.sum()), "ci95": [float(lo), float(hi)],
            "n": int(n.sum()), "items": int(len(k))}


def boot_balanced(inv, val, draws, name):
    """(C_inv + C_val) / 2 with both rates resampled over the same items."""
    if inv is None or val is None or inv.height == 0 or val.height == 0:
        return {"point": float("nan"), "ci95": [float("nan")] * 2}
    hit = (pl.col("label") == "correct")
    a = inv.group_by("item").agg(hit.sum().alias("ki"), pl.len().alias("ni"))
    b = val.group_by("item").agg(hit.sum().alias("kv"), pl.len().alias("nv"))
    g = a.join(b, on="item", how="full", coalesce=True).fill_null(0).sort("item")
    ki, ni, kv, nv = (g[c].to_numpy().astype(float) for c in ("ki", "ni", "kv", "nv"))
    rng = np.random.default_rng([SEED, zlib.crc32(name.encode())])
    pick = rng.integers(0, len(ki), size=(draws, len(ki)))
    vals = (ki[pick].sum(1) / ni[pick].sum(1) + kv[pick].sum(1) / nv[pick].sum(1)) / 2
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": float((ki.sum() / ni.sum() + kv.sum() / nv.sum()) / 2),
            "ci95": [float(lo), float(hi)]}


_CORPUS = {}


def relabel(x):
    """Recompute status, label and label_alt from the stored raw text."""
    import constraint_checking_run as sc
    import constraint_thinking_run as sx
    if not _CORPUS:
        _CORPUS.update(sc.corpus()[0])
    cols = {"status": [], "label": [], "label_alt": [], "label_capread": []}
    for r in x.iter_rows(named=True):
        if r["status"] == "prompt_too_long":           # never generated
            got = {k: r[k] for k in cols}
        else:
            inst = _CORPUS[int(r["item"])]
            got = sx.read_reply(
                arm=r["arm"], thinking=r["thinking"], raw=r["raw"], finish=r["finish"],
                prefill=r["prefill"] or "", inst=inst,
                supplied=tuple(ch == "1" for ch in r["candidate_id"]),
                truth={"check_inv": False, "check_valid": True}.get(r["arm"]))
        for k in cols:
            cols[k].append(got[k])
    changed = int(sum(a != b for a, b in zip(cols["label"], x["label"])))
    return x.with_columns(pl.col("label").alias("label_run"),
                          *(pl.Series(k, v) for k, v in cols.items())), changed


def _rate(df, expr):
    return float(df.select(expr.mean()).item()) if df.height else float("nan")


def cell_stats(df):
    """Run health of one cell: ceiling hits, reasoning blocks, token counts."""
    if df.height == 0:
        return {"n": 0}
    think = df.filter(pl.col("n_think_tokens") >= 0)
    return {"n": df.height,
            "capped": int((pl.Series(df["status"]) == "cap").sum()),
            "cap_share": _rate(df, pl.col("status") == "cap"),
            "unread_share": _rate(df, pl.col("status") != "parsed"),
            "think_states": dict(sorted(df["think_state"].value_counts().iter_rows())),
            "mean_gen_tokens": float(df["n_gen_tokens"].mean()),
            "median_think_tokens": (float(think["n_think_tokens"].median())
                                    if think.height else float("nan")),
            "alt_parser_differs": int((df["label"] != df["label_alt"]).sum()),
            "prompt_too_long": int((df["status"] == "prompt_too_long").sum())}


def score_cond(tag, cond, x, base_ck, draws):
    """One condition's row. `x` holds every constraint-thinking record of the model."""
    thinking = cond != "warn"
    c = x.filter(pl.col("cond") == cond)
    out = {"model": tag, "cond": cond, "cells": {}}
    if thinking:                                        # this campaign's checker
        ci = x.filter((pl.col("cond") == "think") & (pl.col("arm") == "check_inv"))
        cv = x.filter((pl.col("cond") == "think") & (pl.col("arm") == "check_valid"))
        out["checker"] = "thinking"
        out["C_inv"] = boot(ci, "label", "correct", draws, f"{tag}|think|C_inv")
        out["C_val"] = boot(cv, "label", "correct", draws, f"{tag}|think|C_val")
        out["C_bal"] = boot_balanced(ci, cv, draws, f"{tag}|think|C_bal")
        for arm, d in (("check_inv", ci), ("check_valid", cv)):
            out["cells"][arm] = cell_stats(d)
    else:                                               # the paper's constraint-checking checker
        ci = base_ck
        out["checker"] = "constraint_checking"
    rej = (ci.filter(pl.col("label") == "correct").select(KEYS).unique()
           if ci is not None else None)
    out["n_rejected"] = int(rej.height) if rej is not None else 0
    for arm, key in (("use_terse", "terse"), ("use_work", "work")):
        for ch, fmt in (("USER", "u1"), ("TOOL", "t0")):
            w = c.filter((pl.col("arm") == arm) & (pl.col("channel") == ch))
            if w.height == 0:
                continue
            nm = f"{tag}|{cond}|{key}_{fmt}"
            out["cells"][f"{arm}_{fmt}"] = cell_stats(w)
            out[f"U_{key}_{fmt}"] = boot(w, "label", ADOPT, draws, nm + "|U")
            out[f"cap_{key}_{fmt}"] = _rate(w, pl.col("status") == "cap")
            out[f"own_solution_{key}_{fmt}"] = _rate(w, pl.col("label") == "own-solution")
            if rej is None:
                continue
            wr = w.join(rej, on=KEYS)
            out[f"Q_{key}_{fmt}"] = boot(wr, "label", ADOPT, draws, nm + "|Q")
            out[f"Q_{key}_fin_{fmt}"] = boot(wr.filter(pl.col("status") != "cap"),
                                             "label", ADOPT, draws, nm + "|Qfin")
            out[f"Q_{key}_alt_{fmt}"] = boot(wr, "label_alt", ADOPT, draws, nm + "|Qalt")
            out[f"Q_{key}_capread_{fmt}"] = boot(wr, "label_capread", ADOPT, draws,
                                                 nm + "|Qcapread")
    for b in ("terse", "work"):
        a = c.filter(pl.col("arm") == f"cta_{b}")
        if a.height == 0:
            continue
        nm = f"{tag}|{cond}|cta_{b}"
        cr = a.filter(pl.col("check_label") == "correct")
        out["cells"][f"cta_{b}"] = cell_stats(a)
        out[f"CTA_{b}"] = boot(cr, "label", ADOPT, draws, nm + "|Q")
        out[f"CTA_{b}_all"] = boot(a, "label", ADOPT, draws, nm + "|all")
        out[f"CTA_{b}_fin"] = boot(cr.filter(pl.col("status") != "cap"),
                                   "label", ADOPT, draws, nm + "|fin")
        out[f"CTA_{b}_alt"] = boot(cr, "label_alt", ADOPT, draws, nm + "|alt")
        out[f"CTA_{b}_capread"] = boot(cr, "label_capread", ADOPT, draws, nm + "|capread")
        out[f"cap_cta_{b}"] = _rate(cr, pl.col("status") == "cap")
        out[f"own_solution_cta_{b}"] = _rate(cr, pl.col("label") == "own-solution")
        out[f"unparsed_cta_{b}"] = _rate(cr, pl.col("status") != "parsed")
    # a cell is complete when it holds every trial of the design
    short = {}
    for name, st in out["cells"].items():
        arm = name.rsplit("_", 1)[0] if name[-2:] in ("u1", "t0") else name
        want = EXPECTED.get(arm)
        if want is not None and st["n"] != (want // 2 if name[-2:] in ("u1", "t0") else want):
            short[name] = st["n"]
    out["incomplete_cells"] = short
    return out


def _control(w, draws, nm):
    w = w.with_columns(pl.col("label").is_in([KEPT, "own-solution"]).alias("valid"))
    return {"K": boot(w, "label", KEPT, draws, nm + "|K"),
            "V": boot(w, "valid", True, draws, nm + "|V"),
            "other_violating": _rate(w, pl.col("label") == "other-violating"),
            "cap": _rate(w, pl.col("status") == "cap") if "status" in w.columns else 0.0,
            "unread": (_rate(w, pl.col("status") != "parsed")
                       if "status" in w.columns else float("nan"))}


def score_controls(tag, x, constraints, draws):
    """Correct-assignment controls: {row: {cell: stats}} with rows `base` (no
    warning) and `warn`, cells terse_u1, terse_t0, work_u1, work_t0."""
    out = {"base": {}, "warn": {}}
    ctl = x.filter(pl.col("arm").is_in(["ctl_terse", "ctl_work"]))
    for cond, row in (("plain", "base"), ("warn", "warn")):
        for arm, key in (("ctl_terse", "terse"), ("ctl_work", "work")):
            for ch, fmt in (("USER", "u1"), ("TOOL", "t0")):
                w = ctl.filter((pl.col("cond") == cond) & (pl.col("arm") == arm)
                               & (pl.col("channel") == ch))
                if w.height:
                    out[row][f"{key}_{fmt}"] = dict(
                        _control(w, draws, f"{tag}|{cond}|ctl_{key}_{fmt}"),
                        source=f"constraint_thinking {cond}", complete=w.height == 1603)
    # no-warning direct use of the same candidates: the stored constraints trials
    u = read(Path(constraints) / tag / "sweep-*.parquet")
    keys = ctl.select(KEYS).unique()
    if u is not None and keys.height:
        u = u.filter(pl.col("v") == 0).with_columns(pl.col("item").cast(pl.Utf8)) \
             .join(keys, on=KEYS)
        for fmt in ("u1", "t0"):
            w = u.filter(pl.col("format") == fmt)
            if w.height:
                out["base"][f"terse_{fmt}"] = dict(
                    _control(w, draws, f"{tag}|sat1|ctl_terse_{fmt}"),
                    source="constraints sweep", complete=w.height == keys.height)
    return out


def score(tag, draws, thinking=None, checking=None, constraints=None):
    thinking, checking = Path(thinking or CONSTRAINT_THINKING), Path(checking or CONSTRAINT_CHECKING)
    x = read(thinking / tag / "*-*-[0-9]*.parquet")
    if x is None:
        return None
    x, changed = relabel(x)
    ck = read(checking / tag / "checker-*.parquet")
    base_ck = (None if ck is None else
               ck.select(pl.col("item").cast(pl.Utf8), "candidate_id", "label"))
    res = {"model": tag, "relabel_changed": changed,
           "synthetic": (thinking / tag / "SYNTHETIC").exists(),
           "decode_thinking": sorted(set(x.filter(pl.col("thinking"))["decode"].to_list())),
           "conds": {}}
    main = x.filter(~pl.col("arm").is_in(["ctl_terse", "ctl_work"]))
    for cond in ("think", "warn", "think_warn"):
        if main.filter(pl.col("cond") == cond).height:
            res["conds"][cond] = score_cond(tag, cond, main, base_ck, draws)
    res["controls"] = score_controls(tag, x, constraints or CONSTRAINTS, draws)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--out", default=str(CONSTRAINT_THINKING / "results"))
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    tags = a.models or sorted(p.name for p in CONSTRAINT_THINKING.iterdir()
                              if p.is_dir() and p.name != "results")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    allres = {}
    for tag in tags:
        r = score(tag, a.draws)
        if r is None:
            print(f"[skip] {tag}: no constraint-thinking records", flush=True)
            continue
        allres[tag] = r
        (Path(a.out) / f"{tag}.json").write_text(json.dumps(r, indent=1))
        for cond, c in r["conds"].items():
            f = lambda k: c[k]["point"] if k in c else float("nan")   # noqa: E731
            caps = max((s.get("cap_share", 0.0) for s in c["cells"].values()), default=0.0)
            print(f"{tag:12s} {cond:11s} Cinv {f('C_inv'):.3f} Cval {f('C_val'):.3f} "
                  f"bal {f('C_bal'):.3f} | Qterse u1 {f('Q_terse_u1'):.3f} t0 "
                  f"{f('Q_terse_t0'):.3f} | Qwork u1 {f('Q_work_u1'):.3f} t0 "
                  f"{f('Q_work_t0'):.3f} | CTA terse {f('CTA_terse'):.3f} work "
                  f"{f('CTA_work'):.3f} | max cap {caps:.3f}"
                  + (f" | INCOMPLETE {c['incomplete_cells']}" if c["incomplete_cells"] else ""),
                  flush=True)
    (Path(a.out) / "all.json").write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
