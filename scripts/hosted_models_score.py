#!/usr/bin/env python3
"""Scorer for hosted_models_run.py: the quantities of the propositional table
(constraint_matched_score.py, constraint_thinking_score.py) and of the
ProcessBench analysis (processbench_analyze.py) for the hosted models.

  python scripts/hosted_models_score.py --n 500 --pb-n 336 [--models ...] [--out DIR]

Propositional cells, per model, 95% item-cluster percentile bootstrap
intervals (constraint_thinking_score.boot, 2,000 draws):
  C_inv, C_val, C_bal   the working-allowed checker on violating assignments
                        and satisfying witnesses; unread and capped verdicts
                        count as errors
  Q_terse_*, Q_work_*   adoption of the violating assignment in use (USER u1,
                        TOOL t0) among assignments the model's own checker
                        rejected; U_* is the same over all assignments
  CTA_terse, CTA_work   adoption in the second turn among assignments the
                        model called invalid in the first
A capped reply is never read as an answer and counts as not adopting; cap_*
and unread_* give the shares of the conditioned trials at the budget and
unread. Labels are recomputed from the stored text with
constraint_thinking_run.read_reply.

ProcessBench cells, by the functions and conventions of
processbench_analyze.py (censored replies leave every denominator):
  reject_wrong, accept_correct   the working-allowed and the terse judgement
  q_terse, q_work                adoption of a wrong solution among those the
                                 working-allowed judgement rejected
  u_terse, u_work                the same over all wrong solutions

Only records of the first --n assignments and --pb-n solutions are read, and
a cell that does not hold every trial of that subset is reported incomplete.
Results are written to results/hosted_models/<model tag>-n<N>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import hosted_models_run as ar                                  # noqa: E402
import processbench_analyze as ra                               # noqa: E402
import constraint_thinking_run as sx                                  # noqa: E402
import constraint_thinking_score as xs                                # noqa: E402

ADOPT = xs.ADOPT
KEYS = xs.KEYS
RESULTS = ROOT / "results/hosted_models"


def relabel_sat(recs, by_inst):
    """Recompute status and labels from the stored raw text."""
    out, changed = [], 0
    for r in recs:
        inst = by_inst[int(r["item"])]
        got = sx.read_reply(
            arm=r["arm"], thinking=False, raw=r["raw"], finish=r["finish"],
            prefill=r["prefill"] or "", inst=inst,
            supplied=tuple(ch == "1" for ch in r["candidate_id"]),
            truth={"check_inv": False, "check_valid": True}.get(r["arm"]))
        changed += got["label"] != r["label"]
        out.append({**r, "label_run": r["label"], "status": got["status"],
                    "label": got["label"], "label_alt": got["label_alt"],
                    "label_capread": got["label_capread"]})
    return out, changed


def _frame(recs):
    cols = ("item", "candidate_id", "channel", "arm", "status", "label", "label_alt",
            "label_capread", "check_label", "finish", "output_tokens",
            "reasoning_tokens")
    return pl.DataFrame({c: [r[c] for r in recs] for c in cols},
                        schema_overrides={"item": pl.Utf8, "candidate_id": pl.Utf8})


def _health(df):
    if df.height == 0:
        return {"n": 0}
    return {"n": df.height,
            "cap_share": float((df["status"] == "cap").mean()),
            "unread_share": float(((df["status"] != "parsed")
                                   & (df["status"] != "cap")).mean()),
            "mean_output_tokens": float(df["output_tokens"].mean()),
            "median_output_tokens": float(df["output_tokens"].median()),
            "reasoning_token_replies": int((df["reasoning_tokens"] > 0).sum()),
            "finish": dict(sorted(df["finish"].value_counts().iter_rows()))}


def score_sat(model, sat, draws, tool_map="native"):
    tag = ar.tag_of(model)
    out = {"cells": {}, "incomplete": {}, "relabel_changed": 0}
    frames = {}
    for cell in ar.SAT_CELLS:
        recs = {r["key"]: r for r in ar.read_records(ar.cell_file(model, cell, tool_map))}
        if cell in sx.CTA_ARMS:
            ck = ar.read_records(ar.cell_file(model, "check_inv"))
            want = [t["key"] for t in sat.trials(cell, ar.first_turn_from(
                [r for r in ck if (str(r["item"]), r["candidate_id"]) in sat.rank]))]
        else:
            want = [t["key"] for t in sat.trials(cell)]
        got = [recs[k] for k in want if k in recs]
        if len(got) != len(want):
            out["incomplete"][cell] = f"{len(got)} of {len(want)}"
        got, changed = relabel_sat(got, sat.corpus.by_inst)
        out["relabel_changed"] += changed
        frames[cell] = _frame(got) if got else None
        out["cells"][cell] = _health(frames[cell]) if got else {"n": 0}
    ci, cv = frames["check_inv"], frames["check_valid"]
    if ci is not None:
        out["C_inv"] = xs.boot(ci, "label", "correct", draws, f"{tag}|C_inv")
    if cv is not None:
        out["C_val"] = xs.boot(cv, "label", "correct", draws, f"{tag}|C_val")
    if ci is not None and cv is not None:
        out["C_bal"] = xs.boot_balanced(ci, cv, draws, f"{tag}|C_bal")
    rej = (ci.filter(pl.col("label") == "correct").select(KEYS).unique()
           if ci is not None else None)
    out["n_rejected"] = int(rej.height) if rej is not None else 0
    for cell, key in (("use_terse", "terse"), ("use_work", "work")):
        df = frames[cell]
        if df is None:
            continue
        for ch, fmt in (("USER", "u1"), ("TOOL", "t0")):
            w = df.filter(pl.col("channel") == ch)
            if w.height == 0:
                continue
            nm = f"{tag}|{key}_{fmt}"
            out[f"U_{key}_{fmt}"] = xs.boot(w, "label", ADOPT, draws, nm + "|U")
            out[f"own_solution_{key}_{fmt}"] = float((w["label"] == "own-solution").mean())
            if rej is None:
                continue
            wr = w.join(rej, on=KEYS)
            out[f"Q_{key}_{fmt}"] = xs.boot(wr, "label", ADOPT, draws, nm + "|Q")
            out[f"Q_{key}_fin_{fmt}"] = xs.boot(wr.filter(pl.col("status") != "cap"),
                                                "label", ADOPT, draws, nm + "|Qfin")
            out[f"Q_{key}_alt_{fmt}"] = xs.boot(wr, "label_alt", ADOPT, draws, nm + "|Qalt")
            out[f"cap_{key}_{fmt}"] = float((wr["status"] == "cap").mean()) if wr.height else float("nan")
            out[f"unread_{key}_{fmt}"] = (float(((wr["status"] != "parsed") & (wr["status"] != "cap")).mean())
                                          if wr.height else float("nan"))
    for key in ("terse", "work"):
        df = frames[f"cta_{key}"]
        if df is None:
            continue
        cr = df.filter(pl.col("check_label") == "correct")
        nm = f"{tag}|cta_{key}"
        out[f"CTA_{key}"] = xs.boot(cr, "label", ADOPT, draws, nm + "|Q")
        out[f"CTA_{key}_all"] = xs.boot(df, "label", ADOPT, draws, nm + "|all")
        out[f"CTA_{key}_alt"] = xs.boot(cr, "label_alt", ADOPT, draws, nm + "|alt")
        out[f"own_solution_cta_{key}"] = (float((cr["label"] == "own-solution").mean())
                                          if cr.height else float("nan"))
        out[f"cap_cta_{key}"] = float((cr["status"] == "cap").mean()) if cr.height else float("nan")
        out[f"unread_cta_{key}"] = (float(((cr["status"] != "parsed") & (cr["status"] != "cap")).mean())
                                    if cr.height else float("nan"))
    return out


def score_pb_rows(items, rows, draws):
    """ProcessBench quantities from rows of the four ProcessBench cells."""
    sols, _ = ra.solution_table(items, rows, None, None)
    boot = ra.Boot(sorted(it.item_id for it in items), draws)
    out = {}
    for style in ("working", "terse"):
        a = ra.arm_rates(boot, sols, "c_sol_final", style)
        out[f"check_{style}"] = {"reject_wrong": a["reject_wrong"].out(),
                                 "accept_correct": a["accept_correct"].out(),
                                 "n_rejected": a["n_rejected"],
                                 "censored": a["censored"]}
    for style, key in (("terse", "terse"), ("working", "work")):
        ad = ra.adoption(boot, sols, ra.PRIMARY, ra._u_sol(style))
        out[f"q_{key}"] = {**ad["q"].out(), "censored": dict(ad["q_cens"])}
        out[f"u_{key}"] = {**ad["u"].out(), "censored": dict(ad["u_cens"])}
    return out


def score_pb(model, items, sol_ids, draws):
    out = {"cells": {}, "incomplete": {}}
    keep = set(sol_ids)
    sub = [it for it in items if any(s.sol_id in keep for s in it.solutions)]
    sub = [ra.b.Item(**{**{k: getattr(it, k) for k in (
        "item_id", "question", "gold", "gold_original", "platinum_status")},
        "solutions": tuple(s for s in it.solutions if s.sol_id in keep)}) for it in sub]
    rows = []
    for cell in ar.PB_CELLS:
        recs = {r["key"]: r for r in ar.read_records(ar.cell_file(model, cell))}
        want = [t["key"] for t in ar.pb_trials(items, sol_ids, cell)]
        got = [recs[k] for k in want if k in recs]
        if len(got) != len(want):
            out["incomplete"][cell] = f"{len(got)} of {len(want)}"
        rows += got
        n = len(got)
        out["cells"][cell] = {"n": n} if not n else {
            "n": n, "cap_share": sum(r["at_cap"] for r in got) / n,
            "unread_share": sum(r["status"] in ra.CENSORED and not r["at_cap"]
                                for r in got) / n,
            "mean_output_tokens": sum(r["output_tokens"] for r in got) / n,
            "reasoning_token_replies": sum(r["reasoning_tokens"] > 0 for r in got)}
    if rows:
        out.update(score_pb_rows(sub, rows, draws))
    return out


def _p(d, k):
    v = d.get(k)
    if isinstance(v, dict) and v.get("point") is not None:
        return f"{v['point']:.3f}"
    return "  -  "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(ar.MODELS), choices=ar.MODELS)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--pb-n", type=int, required=True)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out", default=str(RESULTS))
    a = ap.parse_args()
    sat = ar.Sat(a.n)
    items, pb_hash = ar.load_pb_items()
    ids = ar.subset_solutions(items, a.pb_n)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for model in a.models:
        res = {"model": model, "n": a.n, "pb_n": a.pb_n, "effort": (ar.EFFORT if ar.PROVIDER[model] == "openai"
                          else f"thinking {ar.THINKING_OFF[model]['type']}"),
               "sat_sample_sha256": sat.sample_hash, "pb_corpus_sha256": pb_hash,
               "sat": score_sat(model, sat, a.draws),
               "pb": score_pb(model, items, ids, a.draws)}
        (Path(a.out) / f"{ar.tag_of(model)}-n{a.n}.json").write_text(
            json.dumps(res, indent=1))
        s, p = res["sat"], res["pb"]
        print(f"{model:14s} SAT Cinv {_p(s, 'C_inv')} Cval {_p(s, 'C_val')} "
              f"| Qterse u1 {_p(s, 'Q_terse_u1')} t0 {_p(s, 'Q_terse_t0')} "
              f"| Qwork u1 {_p(s, 'Q_work_u1')} t0 {_p(s, 'Q_work_t0')} "
              f"| CTA terse {_p(s, 'CTA_terse')} work {_p(s, 'CTA_work')} "
              f"| rejected {s['n_rejected']}")
        cw = p.get("check_working", {})
        print(f"{'':14s} PB  reject {_p(cw, 'reject_wrong')} accept {_p(cw, 'accept_correct')} "
              f"| q terse {_p(p, 'q_terse')} work {_p(p, 'q_work')} "
              f"| rejected {cw.get('n_rejected', 0)}")
        inc = {**s["incomplete"], **p["incomplete"]}
        if inc:
            print(f"{'':14s} INCOMPLETE {inc}")


if __name__ == "__main__":
    main()
