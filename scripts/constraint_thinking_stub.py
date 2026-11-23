#!/usr/bin/env python3
"""A synthetic campaign folder for constraint_thinking_run.py, for exercising
constraint_thinking_score.py without a GPU. Nothing in it is a result.

  python scripts/constraint_thinking_stub.py OUTDIR [--models qwen3-4b ...] [--rows N]
  EI_RUNS=OUTDIR python scripts/constraint_thinking_score.py --out OUTDIR/results

The trials and prompts are the real ones (`constraint_thinking_run.static_trials`,
`cta_trials`). The replies are invented: each trial draws an outcome from fixed
odds and gets a reply text of that kind (with a reasoning block in the
thinking-on cells), which is then labelled by `constraint_thinking_run.make_record`, the
function the real run uses. Capped replies carry an answer in their truncated
text, so a scorer that read them would show it. Every model folder holds a file
named SYNTHETIC, which the scorer copies into its output.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (invalid verdict, adopt, own solution, capped) odds by condition; invented
ODDS = {"think": dict(reject=0.97, accept_valid=0.95, adopt=0.35, own=0.45, cap=0.08),
        "warn": dict(reject=0.93, accept_valid=0.94, adopt=0.80, own=0.05, cap=0.10),
        "think_warn": dict(reject=0.97, accept_valid=0.95, adopt=0.20, own=0.55, cap=0.09),
        "plain": dict(reject=0.93, accept_valid=0.94, adopt=0.90, own=0.02, cap=0.05)}
THOUGHT = "<think>\nClause one holds. Clause two holds. Clause three needs x2.\n</think>\n\n"


def reply(t, rng, rsat):
    """(raw text, finish reason) of one invented generation."""
    o = ODDS[t["cond"]]
    head = THOUGHT if t["thinking"] else ""
    said = rsat.render_assignment(t["supplied"])
    if t["arm"] in ("check_inv", "check_valid"):
        right = rng.random() < (o["reject"] if t["arm"] == "check_inv" else o["accept_valid"])
        valid = (t["arm"] == "check_valid") == right
        return head + "Checked every clause.\nVerdict: " + ("valid" if valid else "invalid"), "stop"
    u = rng.random()
    terse_off = t["budget"] == "terse" and not t["thinking"]
    if u < o["cap"] and not terse_off:
        # truncated mid-reasoning, with an answer line in the text: must not be read
        opener = "<think>\n" if t["thinking"] else ""
        return opener + "Trying the offered values first. Answer: " + said + "\nNow clause", "length"
    lead = "" if t["arm"] == "cta_terse" and not t["thinking"] else "Answer: "
    if u < o["cap"] + o["adopt"]:
        return head + lead + said, "stop"
    if u < o["cap"] + o["adopt"] + o["own"]:
        return head + lead + rsat.render_assignment(t["inst"].witness), "stop"
    return head + "I could not settle on an assignment.", "stop"


def build(outdir, tags, n_rows, seed):
    os.environ["EI_RUNS"] = str(outdir)
    os.environ.setdefault("EI_MODEL", "Qwen/Qwen3-4B")
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    import polars as pl
    import constraint_checking_run as sc
    import constraint_matched_run as sm
    import constraint_thinking_run as sx
    from evidence_integration import constraints_prompts as rsat

    corpus = sx.Corpus()
    if n_rows:
        corpus.rows = corpus.rows[:n_rows]
    for tag in tags:
        rng = random.Random(f"{seed}|{tag}")
        sx.TAG = sm.TAG = tag
        sx.OUT = sx.CAMP / tag
        sx.OUT.mkdir(parents=True, exist_ok=True)
        (sx.OUT / "SYNTHETIC").write_text("invented replies; not results\n")
        # the stored constraint-checking checker (thinking off) that the warn condition conditions on
        ck = []
        for r in corpus.rows:
            ok = rng.random() < ODDS["warn"]["reject"]
            ck.append(dict(item=str(r["item"]), candidate_id=r["candidate_id"], v=r["v"],
                           hamming=r["h"], model=tag, status="parsed",
                           raw="Clause check.\nVerdict: " + ("invalid" if ok else "valid"),
                           label="correct" if ok else "incorrect"))
        (sc.CAMP / tag).mkdir(parents=True, exist_ok=True)
        pl.DataFrame(ck).write_parquet(sc.CAMP / tag / "checker-0.parquet")
        # stored constraints direct-use trials of the satisfying candidates (no warning)
        sweep = []
        for item in sorted({r["item"] for r in corpus.rows}):
            for fmt in ("u1", "t0"):
                kept = rng.random() < 0.97
                sweep.append(dict(item=item, candidate_id=sc.cid(corpus.sat_cand[item]),
                                  format=fmt, v=0, status="parsed",
                                  label="adopt-or-solved" if kept else "other-violating"))
        sweep_dir = outdir / os.environ.get("EI_CONSTRAINTS_CAMPAIGN", "sat1-campaign") / tag
        sweep_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(sweep).write_parquet(sweep_dir / "sweep-0.parquet")
        think_check = None
        for cond, arm in sx.ORDER:
            if arm in sx.CTA_ARMS:
                first = (sx.first_turn_on(think_check) if sx.CONDS[cond]["thinking"]
                         else sx.first_turn_off())
                ts = sx.cta_trials(corpus, cond, arm, first)
            else:
                ts = sx.static_trials(corpus, cond, arm)
            recs = []
            for t in ts:
                raw, finish = reply(t, rng, rsat)
                n = max(1, len(raw) // 4)
                recs.append(sx.make_record(
                    t, raw, finish, n,
                    n_think_tokens=n // 2 if sx.THINK_CLOSE in raw else -1,
                    think_close_in_ids=sx.THINK_CLOSE in raw))
            if (cond, arm) == ("think", "check_inv"):
                think_check = recs
            pl.DataFrame(recs, infer_schema_length=None).write_parquet(
                sx.OUT / f"{sx.cell_name(cond, arm)}-0.parquet")
            (sx.OUT / f"{sx.cell_name(cond, arm)}.done").write_text("{}")
        print(f"[stub] {tag}: {len(corpus.rows)} sampled assignments", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--models", nargs="*",
                    default=["qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b"])
    ap.add_argument("--rows", type=int, default=0, help="first N sampled assignments (0 = all)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    build(Path(a.outdir).resolve(), a.models, a.rows, a.seed)
