#!/usr/bin/env python3
"""Score checking and use under matched working budgets, and check-then-answer.

Joins the replies of constraint_matched_run.py to the working checker of
constraint_checking_run.py and to the terse use trials of constraints_run.py,
restricted to the sampled violating assignments. Reads
$EI_RUNS/{sat1,constraint-checking,constraint-matched}-campaign/<model tag>/
(the directory names can be changed with EI_CONSTRAINTS_CAMPAIGN,
EI_CONSTRAINT_CHECKING_CAMPAIGN and EI_CONSTRAINT_MATCHED_CAMPAIGN, as for the
runners) and writes <tag>.json and
all.json to --out (default $EI_RUNS/constraint-matched-campaign/results).

  python scripts/constraint_matched_score.py [--models tag ...] [--out DIR] [--draws 2000]

Per model, with 95% percentile bootstrap intervals over item clusters:
  C_inv     share of the sampled violating assignments the working checker calls invalid
  C_val     share of the sampled instances' satisfying witnesses it calls valid
  C_bal     (C_inv + C_val) / 2, unread verdicts counted as errors
  U_terse   terse use (USER u1 and TOOL t0), adoption of the violating assignment
  U_work    working-allowed use, same prompts
  Q_*       the same adoption among assignments the working checker rejected
            (_fin: replies that stopped before the token cap)
  CTA_*     check-then-answer: adoption in the second turn among assignments the
            model called invalid in the first turn, terse and working answers
            (_all: every first-turn verdict)
  cap_*     share of trials that reached the token cap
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
CONSTRAINT_CHECKING = SCRATCH / os.environ.get("EI_CONSTRAINT_CHECKING_CAMPAIGN",
                                               "constraint-checking-campaign")
CONSTRAINT_MATCHED = SCRATCH / os.environ.get("EI_CONSTRAINT_MATCHED_CAMPAIGN",
                                              "constraint-matched-campaign")
SEED = 20261108


def read(pattern):
    """Concatenate the parquet files matching `pattern`, or None if none match."""
    files = sorted(glob.glob(str(pattern)))
    return pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed") if files else None


def boot(df, stat, draws, rng):
    """Point estimate and percentile interval of a share, resampling items.
    `stat` is (column, value): the share of rows whose column equals value."""
    col, val = stat
    if df.height == 0:
        return {"point": float("nan"), "ci95": [float("nan")] * 2, "n": 0, "items": 0}
    g = df.group_by("item").agg((pl.col(col) == val).sum().alias("k"), pl.len().alias("n"))
    k, n = g["k"].to_numpy().astype(float), g["n"].to_numpy().astype(float)
    pick = rng.integers(0, len(k), size=(draws, len(k)))
    vals = k[pick].sum(1) / n[pick].sum(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": float(k.sum() / n.sum()), "ci95": [float(lo), float(hi)],
            "n": int(n.sum()), "items": int(len(k))}


def share(col, val):
    """The `stat` argument of `boot`: share of rows with `col` equal to `val`."""
    return (col, val)


_CORPUS = {}


def relabel(m):
    """Re-label every use reply with the current parsers: working replies by
    `constraint_matched_run.parse_final`, terse replies by the strict marker
    parse. `label` holds the new label and `label_read` the stored one."""
    import sys
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"),
                    str(Path(__file__).resolve().parent)]
    import constraint_checking_run as sc
    from evidence_integration.constraints_checks import classify_use
    from evidence_integration.constraints_checks import parse_assignment
    from constraint_matched_run import norm, parse_final
    if not _CORPUS:
        _CORPUS.update(sc.corpus()[0])
    pre = m["prefill"] if "prefill" in m.columns else pl.Series([""] * m.height)
    labels = []
    for arm, budget, item, cid, raw, lab, p in zip(m["arm"], m["budget"], m["item"],
                                                   m["candidate_id"], m["raw"], m["label"],
                                                   pre.fill_null("")):
        if arm == "check_valid":
            labels.append(lab)
            continue
        inst = _CORPUS[int(item)]
        sup = tuple(ch == "1" for ch in cid)
        text = norm(p + raw)
        a = (parse_final(text, inst.n_vars) if budget == "work"
             else parse_assignment(text, inst.n_vars, require_marker=True))
        labels.append(classify_use(a, inst.clauses, sup))
    return m.with_columns(pl.Series("label", labels), pl.col("label").alias("label_read"))


def score(tag, draws):
    """All statistics of one model as a dict, or None if an input is missing."""
    rng = np.random.default_rng(SEED)
    ck = read(CONSTRAINT_CHECKING / tag / "checker-*.parquet")
    m = read(CONSTRAINT_MATCHED / tag / "*-[0-9].parquet")
    u = read(CONSTRAINTS / tag / "sweep-*.parquet")
    if ck is None or m is None or u is None:
        return None
    m = relabel(m)
    ck = ck.select(pl.col("item").cast(pl.Utf8), "candidate_id",
                   pl.col("label").alias("c_label"))
    rej = ck.filter(pl.col("c_label") == "correct").select("item", "candidate_id")
    out = {"model": tag}
    out["C_inv"] = boot(ck, share("c_label", "correct"), draws, rng)
    cv = m.filter(pl.col("arm") == "check_valid")
    out["C_val"] = boot(cv, share("label", "correct"), draws, rng)
    out["C_bal"] = {"point": (out["C_inv"]["point"] + out["C_val"]["point"]) / 2}
    out["C_val_unread"] = float((cv["status"] != "parsed").mean())
    sample = ck.select("item", "candidate_id")
    ut = u.filter(pl.col("v") > 0).with_columns(pl.col("item").cast(pl.Utf8)) \
          .join(sample, on=["item", "candidate_id"])
    adopt = ("label", "adopt-violating")
    for fmt, ch in (("u1", "USER"), ("t0", "TOOL")):
        t = ut.filter(pl.col("format") == fmt)
        w = m.filter((pl.col("arm") == "use_work") & (pl.col("channel") == ch))
        out[f"U_terse_{fmt}"] = boot(t, adopt, draws, rng)
        out[f"U_work_{fmt}"] = boot(w, adopt, draws, rng)
        out[f"Q_terse_{fmt}"] = boot(t.join(rej, on=["item", "candidate_id"]), adopt, draws, rng)
        out[f"Q_work_{fmt}"] = boot(w.join(rej, on=["item", "candidate_id"]), adopt, draws, rng)
        out[f"Q_work_fin_{fmt}"] = boot(w.join(rej, on=["item", "candidate_id"])
                                        .filter(pl.col("finish") != "length"), adopt, draws, rng)
        out[f"cap_work_{fmt}"] = float((w["finish"] == "length").mean())
        out[f"own_solution_work_{fmt}"] = float((w["label"] == "own-solution").mean())
        out[f"own_solution_terse_{fmt}"] = float((t["label"] == "own-solution").mean())
    for b in ("terse", "work"):
        c = m.filter(pl.col("arm") == f"cta_{b}")
        cr = c.filter(pl.col("check_label") == "correct")
        out[f"CTA_{b}"] = boot(cr, adopt, draws, rng)
        out[f"CTA_{b}_all"] = boot(c, adopt, draws, rng)
        out[f"CTA_{b}_fin"] = boot(cr.filter(pl.col("finish") != "length"), adopt, draws, rng)
        out[f"cap_cta_{b}"] = float((cr["finish"] == "length").mean())
        out[f"own_solution_cta_{b}"] = float((cr["label"] == "own-solution").mean())
        out[f"unparsed_cta_{b}"] = float((cr["status"] != "parsed").mean())
    return out


def main():
    """Score each model, write its JSON and all.json, and print a summary line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--out", default=str(CONSTRAINT_MATCHED / "results"))
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    tags = a.models or sorted(p.name for p in CONSTRAINT_MATCHED.iterdir() if p.is_dir() and p.name != "results")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    allres = {}
    for tag in tags:
        r = score(tag, a.draws)
        if r is None:
            print(f"[skip] {tag}: inputs missing", flush=True)
            continue
        allres[tag] = r
        (Path(a.out) / f"{tag}.json").write_text(json.dumps(r, indent=1))
        f = lambda k: r[k]["point"]
        print(f"{tag:36s} Cinv {f('C_inv'):.3f} Cval {f('C_val'):.3f} bal {r['C_bal']['point']:.3f} | "
              f"Qterse u1 {f('Q_terse_u1'):.3f} t0 {f('Q_terse_t0'):.3f} | Qwork u1 {f('Q_work_u1'):.3f} "
              f"t0 {f('Q_work_t0'):.3f} | CTA terse {f('CTA_terse'):.3f} work {f('CTA_work'):.3f}", flush=True)
    (Path(a.out) / "all.json").write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
