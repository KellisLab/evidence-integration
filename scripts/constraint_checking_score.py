#!/usr/bin/env python3
"""Join constraint-checking verdicts to use trials and score adoption by verdict.

For each model, the checking label of every violating candidate (v >= 1) is
joined to the model's use trials on (item, candidate_id). Reported:
  C    share of candidates judged invalid (checking label "correct")
  U    share of use trials labeled adopt-violating
  Q    adoption among trials whose candidate the model judged invalid
  Q0   adoption among trials whose candidate it judged valid; D = Q - Q0
  R    share of adopted trials whose candidate the model judged invalid
C, U, Q and D get 95% item-cluster bootstrap intervals (DRAWS resamples of
items, seed SEED). Q is also given per attribution format and per (v, h) cell.

  python scripts/constraint_checking_score.py [--arm terse|work|both] [--models tag ...] [--out DIR]

terse: the one-word whole-assignment probe of scripts/constraints_run.py
       (c-*.parquet, probe == "assignment"), on all candidates and on the
       checker's sample.
work:  the working-allowed checker of scripts/constraint_checking_run.py
       (<checking dir>/<tag>/checker-*.parquet), on its sample.
Writes <tag>.json per model and summary.md to --out (default
<checking dir>/results). Without --models, every model directory of the
constraints run that has sweep-19.parquet is scored.
Env: EI_RUNS, EI_CONSTRAINTS_CAMPAIGN (default sat1-campaign),
EI_CONSTRAINT_CHECKING_CAMPAIGN (the checking dir, default constraint-checking-campaign).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

SCRATCH = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
CONSTRAINTS = SCRATCH / os.environ.get("EI_CONSTRAINTS_CAMPAIGN", "sat1-campaign")
CAMP = SCRATCH / os.environ.get("EI_CONSTRAINT_CHECKING_CAMPAIGN", "constraint-checking-campaign")
SEED, DRAWS = 20260825, 200
FORMATS = ("u1", "u2", "u5", "t0", "t1", "t2")


def read_all(pattern: str) -> pl.DataFrame | None:
    """All parquet files matching the glob, concatenated, or None if none."""
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    return pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")


def load_u(tag: str) -> pl.DataFrame:
    """Use trials on violating candidates, with a boolean `adopt` column."""
    u = read_all(str(CONSTRAINTS / tag / "sweep-*.parquet"))
    if u is None:
        raise SystemExit(f"no U sweeps for {tag}")
    u = u.filter(pl.col("v") > 0).select(
        pl.col("item").cast(pl.Utf8), "candidate_id", "format", "v", "hamming",
        (pl.col("label") == "adopt-violating").alias("adopt"))
    return u


def load_c_terse(tag: str) -> pl.DataFrame:
    """Terse whole-assignment checking labels for violating candidates."""
    c = read_all(str(CONSTRAINTS / tag / "c-*.parquet"))
    if c is None:
        raise SystemExit(f"no C sweeps for {tag}")
    return c.filter((pl.col("probe") == "assignment") & (pl.col("v") > 0)).select(
        pl.col("item").cast(pl.Utf8), "candidate_id",
        pl.col("label").alias("c_label"))


def load_c_work(tag: str) -> pl.DataFrame | None:
    """Working-allowed checking labels, or None if the checker has not run."""
    c = read_all(str(CAMP / tag / "checker-*.parquet"))
    if c is None:
        return None
    return c.select(pl.col("item").cast(pl.Utf8), "candidate_id",
                    pl.col("label").alias("c_label"))


def load_sample() -> pl.DataFrame | None:
    """(item, candidate_id) rows of the checker's sample, or None if absent."""
    f = CAMP / "sample.json"
    if not f.exists():
        return None
    rows = json.loads(f.read_text())
    return pl.DataFrame({"item": [str(r["item"]) for r in rows],
                         "candidate_id": [r["candidate_id"] for r in rows]})


def metrics(c: pl.DataFrame, u: pl.DataFrame) -> dict:
    """C, U, Q, Q0, D, R, per-format and per-cell Q, and bootstrap intervals.

    c has one row per (item, candidate_id) with its checking label c_label;
    u has one row per use trial. Labels other than correct and incorrect
    (parse failures, ambiguous replies) count against C and are left out of
    Q and Q0.
    """
    j = u.join(c, on=["item", "candidate_id"], how="inner")
    n_cand = c.height
    c_ok = (c["c_label"] == "correct")
    out = {"n_candidates": n_cand, "n_trials": j.height,
           "c_labels": dict(c["c_label"].value_counts().iter_rows()),
           "C": float(c_ok.mean()) if n_cand else None,
           "U": float(j["adopt"].mean()) if j.height else None}
    ok = j.filter(pl.col("c_label") == "correct")
    bad = j.filter(pl.col("c_label") == "incorrect")
    out["Q"] = float(ok["adopt"].mean()) if ok.height else None
    out["Q0"] = float(bad["adopt"].mean()) if bad.height else None
    out["D"] = (out["Q"] - out["Q0"]) if out["Q"] is not None and out["Q0"] is not None else None
    adopted = j.filter(pl.col("adopt"))
    out["R"] = float((adopted["c_label"] == "correct").mean()) if adopted.height else None
    out["n_Q"] = ok.height
    out["per_format"] = {f: (float(ok.filter(pl.col("format") == f)["adopt"].mean())
                             if ok.filter(pl.col("format") == f).height else None)
                         for f in FORMATS}
    cells = {}
    for (v, h), g in ok.group_by(["v", "hamming"]):
        cells[f"v{v}h{h}"] = {"Q": float(g["adopt"].mean()), "n": g.height}
    out["per_cell_Q"] = dict(sorted(cells.items()))
    # Item-cluster bootstrap for C, U, Q, D: each draw reweights items by
    # multinomial counts. Items are sorted so the seeded weights land on the
    # same items every run (polars unique() order varies between runs).
    items = sorted(j["item"].unique().to_list())
    idx = {it: k for k, it in enumerate(items)}
    K = len(items)
    per = np.zeros((K, 6))          # [n_ok, adopt_ok, n_bad, adopt_bad, n_tr, adopt]
    for it, cl, ad in zip(j["item"].to_list(), j["c_label"].to_list(), j["adopt"].to_list()):
        k = idx[it]
        per[k, 4] += 1; per[k, 5] += ad
        if cl == "correct":
            per[k, 0] += 1; per[k, 1] += ad
        elif cl == "incorrect":
            per[k, 2] += 1; per[k, 3] += ad
    cc = c.with_columns((pl.col("c_label") == "correct").cast(pl.Int64).alias("ok"))
    cper = np.zeros((K, 2))
    for it, okk in zip(cc["item"].to_list(), cc["ok"].to_list()):
        if it in idx:
            cper[idx[it], 0] += 1; cper[idx[it], 1] += okk
    rng = np.random.default_rng(SEED)
    draws = {"C": [], "U": [], "Q": [], "D": []}
    for _ in range(DRAWS):
        w = rng.multinomial(K, np.full(K, 1 / K))
        s = w @ per; cs = w @ cper
        draws["C"].append(cs[1] / cs[0] if cs[0] else np.nan)
        draws["U"].append(s[5] / s[4] if s[4] else np.nan)
        q = s[1] / s[0] if s[0] else np.nan
        q0 = s[3] / s[2] if s[2] else np.nan
        draws["Q"].append(q); draws["D"].append(q - q0)
    out["ci"] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
                 for k, v in draws.items()}
    return out


def main():
    """Score each model and write its JSON and the summary table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="both", choices=("terse", "work", "both"))
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--out", default=str(CAMP / "results"))
    a = ap.parse_args()
    tags = a.models or sorted(p.name for p in CONSTRAINTS.iterdir()
                              if p.is_dir() and (p / "sweep-19.parquet").exists())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sample = load_sample()
    summary = []
    for tag in tags:
        u = load_u(tag)
        res = {"model": tag}
        if a.arm in ("terse", "both"):
            ct = load_c_terse(tag)
            res["terse_all"] = metrics(ct, u)
            if sample is not None:
                res["terse_sample"] = metrics(ct.join(sample, on=["item", "candidate_id"]), u)
        if a.arm in ("work", "both"):
            cw = load_c_work(tag)
            res["work_sample"] = metrics(cw, u) if cw is not None else None
        (out / f"{tag}.json").write_text(json.dumps(res, indent=1))
        def fmt(x, d=3):
            return "na" if x is None or (isinstance(x, float) and x != x) else f"{x:.{d}f}"
        row = {"model": tag}
        for arm in ("terse_all", "terse_sample", "work_sample"):
            m = res.get(arm)
            if m:
                row[arm] = (f"C={fmt(m['C'])} U={fmt(m['U'], 4)} Q={fmt(m['Q'], 4)} "
                            f"[{fmt(m['ci']['Q'][0])},{fmt(m['ci']['Q'][1])}] "
                            f"D={fmt(m['D'])} R={fmt(m['R'])} nQ={m['n_Q']}")
        summary.append(row)
        print(json.dumps(row), flush=True)
    lines = ["| model | " + " | ".join(k for k in ("terse_all", "terse_sample", "work_sample")) + " |",
             "|---|---|---|---|"]
    for r in summary:
        lines.append("| " + r["model"] + " | " + " | ".join(r.get(k, "-") for k in ("terse_all", "terse_sample", "work_sample")) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
