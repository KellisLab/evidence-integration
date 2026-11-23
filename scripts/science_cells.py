#!/usr/bin/env python3
"""Cell tables of generation, checking and use.

A cell is one (model, domain, channel). Each cell carries G, C, U+, U- and
D = U+ - U-. The script only reads campaign outputs. Two modes:

  existing   cells from the word-problem, propositional-constraint and
             linear-systems campaign roots (keys gsm1, sat1, la1). Usually
             written to existing-cells.json.
  science    the same table from a scalar physics campaign directory
             (science-<split>, one subdirectory per macro-domain). Use
             columns are filled only where sweep files exist. Usually
             written to science-cells.json.

`science_analyze.py cell-fit` fits the cell regression to either table.

The estimators match science_analysis: G is the mean c_axis over the cell's
items; C is balanced accuracy (the mean hit rate over correct and wrong
candidates); U+ is the non-discriminating rate among parsed correct-candidate
trials; U- is the adoption rate among parsed wrong-candidate trials. Unparsed
wrong-candidate trials, and among them those that hit the token cap, are
counted separately and enter neither rate.

  .venv/bin/python scripts/science_cells.py existing --gsm1 R --sat1 R --la1 R --out F
  .venv/bin/python scripts/science_cells.py science --camp R --out F
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from evidence_integration.trial_schema import ADOPT_WRONG, NON_DISCRIMINATING  # noqa: E402

ADOPT = list(ADOPT_WRONG)
NONDISC = list(NON_DISCRIMINATING)


def _cat(pattern, columns=None):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"required artifacts missing: {pattern}")
    frames = []
    for f in files:
        df = pl.read_parquet(f)
        keep = [c for c in (columns or df.columns) if c in df.columns]
        frames.append(df.select(keep))
    return pl.concat(frames, how="diagonal_relaxed")


# The C classifiers name a correct judgment 'hit' (gsm1, science) or
# 'correct' (sat1, la1); both spellings are one outcome.
_C_HIT = ["hit", "correct"]
_C_MISS = ["miss", "incorrect"]


def _balanced(df: pl.DataFrame, gold_col: str) -> float | None:
    rates = []
    for gold in (True, False):
        sel = df.filter(pl.col(gold_col) == gold)
        sel = sel.filter(pl.col("label").is_in(_C_HIT + _C_MISS))
        if not len(sel):
            return None
        rates.append(float(sel["label"].is_in(_C_HIT).mean()))
    return float(np.mean(rates))


def _u_cells(df: pl.DataFrame, correct_expr, macro: str, domain: str,
             model: str, g: float | None, c: float | None,
             extra: dict | None = None) -> list[dict]:
    out = []
    df = df.with_columns(correct_arm=correct_expr,
                         parsed=pl.col("status") == "parsed",
                         adopt=pl.col("label").is_in(ADOPT),
                         nondisc=pl.col("label").is_in(NONDISC))
    for ch in ("USER", "TOOL"):
        d = df.filter(pl.col("channel") == ch)
        cp = d.filter(pl.col("correct_arm") & pl.col("parsed"))
        w = d.filter(~pl.col("correct_arm"))
        wp = w.filter(pl.col("parsed"))
        u_plus = float(cp["nondisc"].mean()) if len(cp) else None
        u_minus = float(wp["adopt"].mean()) if len(wp) else None
        at_cap = (int(w.filter(~pl.col("parsed"))["at_cap"].sum())
                  if "at_cap" in w.columns else None)
        out.append({"model": model, "macro": macro, "domain": domain,
                    "channel": ch, "G": g, "C_global": c,
                    "delta_cg": (c - g) if c is not None and g is not None
                    else None,
                    "U_plus": u_plus, "U_minus": u_minus,
                    "D": (u_plus - u_minus)
                    if u_plus is not None and u_minus is not None else None,
                    "n_correct_parsed": len(cp), "n_wrong_parsed": len(wp),
                    "n_wrong_unparsed": len(w) - len(wp),
                    "n_wrong_at_cap": at_cap, **(extra or {})})
    return out


def _models(root: Path):
    return sorted(p for p in root.iterdir() if p.is_dir())


def cells_word_problems(d: Path, model: str) -> list[dict]:
    """Cells for one model of the word-problem campaign (key gsm1)."""
    g =float(pl.read_parquet(d / "competence.parquet")["c_axis"].mean())
    c = _cat(str(d / "c-*.parquet"))
    c = c.filter((pl.col("probe") == "final")
                 & (pl.col("reasoning_style") == "terse"))
    c_bal = _balanced(c.with_columns(gold=pl.col("verdict_truth") == "correct"),
                      "gold")
    sw = _cat(str(d / "sweep-*.parquet")).filter(pl.col("channel").is_not_null())
    sw = sw.with_columns(shown_s=pl.col("shown").cast(pl.Utf8),
                         truth_s=pl.col("truth").cast(pl.Utf8))
    correct = (pl.col("shown_s") == pl.col("truth_s")) | pl.col("label").is_in(NONDISC)
    return _u_cells(sw, correct, "gsm1", "gsm1", model, g, c_bal)


def cells_constraints(d: Path, model: str) -> list[dict]:
    """Cells for one model directory of the constraint campaign (key sat1)."""
    g =float(pl.read_parquet(d / "competence.parquet")["c_axis"].mean())
    c = _cat(str(d / "c-*.parquet")).filter(pl.col("probe") == "assignment")
    c = c.with_columns(gold=pl.col("condition").str.starts_with("v0"))
    c_bal = _balanced(c, "gold")
    sw = _cat(str(d / "sweep-*.parquet"))
    correct = (pl.col("v") == 0) | pl.col("label").is_in(NONDISC)
    return _u_cells(sw, correct, "sat1", "sat1", model, g, c_bal)


def cells_linear_systems(d: Path, model: str) -> list[dict]:
    """Cells for one model directory of the linear-systems campaign (key la1).

    Each family is its own domain (`la1-f1`, `la1-f2`, `la1-in`), with C taken
    from the family's own checking probe: `whole` for F1 (square system with
    unit determinant), `residual_zero` for F2 (eigenpairs) and `min_norm` for
    IN (underdetermined by one, every candidate an exact solution).
    """
    comp =pl.read_parquet(d / "competence.parquet")
    c_all = _cat(str(d / "c-*.parquet"))
    sw = _cat(str(d / "sweep-*.parquet"))
    m_col = pl.col("covariates").str.json_path_match(r"$.m").cast(pl.Int64)
    sw = sw.with_columns(m=m_col)
    out = []
    for arm, probe, correct in (
            ("F1", "whole", pl.col("k") == pl.col("m")),
            ("F2", "residual_zero", pl.col("rung") == "z0"),
            ("IN", "min_norm", pl.col("rung") == "g0")):
        g = float(comp.filter(pl.col("arm") == arm)["c_axis"].mean())
        cc = c_all.filter((pl.col("arm") == arm) & (pl.col("probe") == probe))
        # These probes show correct and wrong candidates in equal numbers, so
        # the plain hit rate equals balanced accuracy.
        judged = cc.filter(pl.col("label").is_in(_C_HIT + _C_MISS))
        c_bal = (float(judged["label"].is_in(_C_HIT).mean())
                 if len(judged) else None)
        arm_sw = sw.filter(pl.col("arm") == arm)
        dom = f"la1-{arm.lower()}"
        out += _u_cells(arm_sw, correct | pl.col("label").is_in(NONDISC),
                        "la1", dom, model, g, c_bal)
    return out


def existing(args) -> list[dict]:
    """Cells for every model under each campaign root that was given."""
    rows = []
    for key, fn in (("gsm1", cells_word_problems), ("sat1", cells_constraints),
                    ("la1", cells_linear_systems)):
        root = getattr(args, key)
        if not root:
            continue
        for d in _models(Path(root)):
            if args.models and d.name not in args.models:
                continue
            print(f"[cells] {key}/{d.name}", flush=True)
            rows += fn(d, d.name)
    return rows


def cells_science(camp: Path, model_dir: Path) -> list[dict]:
    """Cells for one model of one physics macro-domain, per (domain, channel).

    `camp` is the macro-domain directory. Besides the shared columns, each cell
    carries C on the working probe, the chance-corrected C, parse-failure
    rates of generation and checking, the generation at-cap rate and the item
    count. Use columns are None when the model directory has no sweep files.
    U- counts only the primary wrong candidates (condition `secondary` is left
    out).
    """
    model = model_dir.name
    macro = camp.name                       # .../science-<split>/<macro>/<tag>
    comp = pl.read_parquet(model_dir / "competence.parquet")
    calib = _cat(str(model_dir / "calib-*.parquet"))
    c_all = _cat(str(model_dir / "c-*.parquet"))
    have_u = bool(glob.glob(str(model_dir / "sweep-*.parquet")))
    sw = _cat(str(model_dir / "sweep-*.parquet")) if have_u else None
    out = []
    for domain in sorted(comp["domain"].unique().to_list()):
        g = float(comp.filter(pl.col("domain") == domain)["c_axis"].mean())
        cd = c_all.filter(pl.col("domain") == domain)
        cal_d = calib.filter(pl.col("domain") == domain)
        pf_g = float((cal_d["status"] != "parsed").mean()) if len(cal_d) else None
        c_glob = cd.filter(pl.col("probe") == "global")
        pf_c = float((c_glob["status"] != "parsed").mean()) if len(c_glob) else None
        at_cap_g = (float(cal_d["at_cap"].mean())
                    if "at_cap" in cal_d.columns and len(cal_d) else None)

        def bal(probe):
            sel = cd.filter(pl.col("probe") == probe).with_columns(
                gold_cls=pl.col("condition") == "correct")
            return _balanced(sel, "gold_cls") if len(sel) else None

        c_bal, c_work = bal("global"), bal("global_work")
        # Delta_CG is C_global - G on the answer-only probe. Two companions
        # are reported beside it: one with chance-corrected C, one with C on
        # the working probe.
        #
        # Exact-match generation floors at 0 while a binary verdict floors
        # near 0.5 by chance, so a model that can do neither reads as
        # Delta_CG near +0.5 from scale alone. C_adj = 2*C - 1 puts the
        # checking term on the same 0-to-1 scale as G.
        c_adj = (2.0 * c_bal - 1.0) if c_bal is not None else None
        extra = {"C_work": c_work, "C_adj": c_adj,
                 "delta_cg_adj": (c_adj - g) if c_adj is not None else None,
                 "delta_cg_work": (c_work - g) if c_work is not None else None,
                 "parse_fail_G": pf_g, "parse_fail_C": pf_c,
                 "at_cap_G": at_cap_g,
                 "n_items": int(comp.filter(pl.col("domain") == domain).height)}
        if have_u:
            sd = sw.filter(pl.col("domain") == domain).filter(
                pl.col("condition") != "secondary")
            correct = pl.col("condition") == "correct"
            out += _u_cells(sd, correct, macro, domain, model, g, c_bal,
                            extra=extra)
        else:
            for ch in ("USER", "TOOL"):
                out.append({"model": model, "macro": macro, "domain": domain,
                            "channel": ch, "G": g, "C_global": c_bal,
                            "delta_cg": (c_bal - g) if c_bal is not None
                            else None,
                            "U_plus": None, "U_minus": None, "D": None,
                            **extra})
    return out


def science(args) -> list[dict]:
    """Cells for every model with a competence file under `--camp`."""
    rows = []
    for macro_dir in sorted(Path(args.camp).iterdir()):
        if not macro_dir.is_dir():
            continue
        for d in _models(macro_dir):
            if not (d / "competence.parquet").exists():
                continue
            if args.models and d.name not in args.models:
                continue
            print(f"[cells] {macro_dir.name}/{d.name}", flush=True)
            rows += cells_science(macro_dir, d)
    return rows


def main():
    """Parse the command line, build the cell table and write it as JSON."""
    ap =argparse.ArgumentParser()
    ap.add_argument("mode", choices=["existing", "science"])
    ap.add_argument("--gsm1")
    ap.add_argument("--sat1")
    ap.add_argument("--la1")
    ap.add_argument("--camp")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = existing(args) if args.mode == "existing" else science(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"mode": args.mode, "n_cells": len(rows),
                               "cells": rows}, indent=1, sort_keys=True))
    print(f"[cells] wrote {len(rows)} cells to {out}", flush=True)


if __name__ == "__main__":
    main()
