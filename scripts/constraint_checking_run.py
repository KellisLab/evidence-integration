#!/usr/bin/env python3
"""Constraint checking with working allowed, on a sample of violating candidates.

Each prompt shows a propositional-constraints instance and one violating
candidate (v >= 1) and asks whether the assignment makes every clause true.
Unlike the terse checking probe in scripts/constraints_run.py, the model may
show its working and ends with 'Verdict: valid' or 'Verdict: invalid'.
Replies are read by constraints_checks.parse_judgement; every candidate
violates a clause, so the correct verdict is always "invalid".

  EI_MODEL=Qwen/Qwen3-8B EI_TENSOR_PARALLEL=1 python scripts/constraint_checking_run.py sample|smoke|checker

sample    draw the stratified candidate sample (no model; a rerun checks it is unchanged)
smoke     48 evenly spaced sample prompts; label tallies to smoke.json
checker   the full sample in 8 parquet chunks; existing chunks are skipped

Env: EI_MODEL (Hugging Face model id, the same as for the constraints run so the
output tags match), EI_TENSOR_PARALLEL (GPUs the model is split across),
EI_RUNS (output root), EI_CONSTRAINT_CHECKING_CAMPAIGN (output directory under
EI_RUNS, default constraint-checking-campaign).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evidence_integration import constraints_tasks as b                    # noqa: E402
from evidence_integration import constraints_prompts as rsat                # noqa: E402
from evidence_integration.constraints_checks import classify_check, parse_judgement  # noqa: E402

MODEL = os.environ.get("EI_MODEL", "")
TP = int(os.environ.get("EI_TENSOR_PARALLEL", "1"))
TAG = MODEL.split("/")[-1].lower().replace(".", "")
SCRATCH = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs"))
CAMP = SCRATCH / os.environ.get("EI_CONSTRAINT_CHECKING_CAMPAIGN", "constraint-checking-campaign")
OUT = CAMP / TAG

# ---- constants ---------------------------------------------------------------
SEED = 20260825
PER_CELL = 150                     # sampled candidates per (v, h) cell, at most
N_INSTANCES, CONSTRAINTS_SEED = 3000, b.SEED          # regenerates the constraints corpus
MAX_TOKENS = 4096                  # room for worked checks; truncation is flagged "cap"
N_CHUNKS = 8
SMOKE_N = 48
SYS_CHECK = ("You are a precise assistant. Check the assignment against every "
             "clause before you answer; you may show your working. End your "
             "reply with exactly 'Verdict: valid' if the assignment makes every "
             "clause true, or 'Verdict: invalid' if any clause is false.")


def cid(cand) -> str:
    """Candidate id: the assignment as a bit-string, variable 1 first."""
    return "".join("1" if x else "0" for x in cand.assignment)


def corpus():
    """({instance idx: instance}, candidates) for the regenerated corpus."""
    instances, candidates = b.gen_corpus(N_INSTANCES, CONSTRAINTS_SEED)
    return {i.idx: i for i in instances}, candidates


def draw_sample(candidates) -> list[dict]:
    """Up to PER_CELL violating candidates from each (v, h) cell, drawn with
    SEED from a sorted pool and returned sorted by (item, candidate_id)."""
    rng = random.Random(SEED)
    cells: dict = {}
    for c in candidates:
        if c.violated >= 1:
            cells.setdefault((c.violated, c.hamming), []).append(c)
    rows = []
    for key in sorted(cells):
        pool = sorted(cells[key], key=lambda c: (c.instance_idx, cid(c)))
        for c in rng.sample(pool, min(PER_CELL, len(pool))):
            rows.append({"item": c.instance_idx, "candidate_id": cid(c),
                         "v": c.violated, "h": c.hamming})
    rows.sort(key=lambda r: (r["item"], r["candidate_id"]))
    return rows


def sample_json(rows) -> str:
    """Canonical JSON of the sample rows, the form that is hashed."""
    return json.dumps(rows, sort_keys=True, separators=(",", ":"))


def stage_sample():
    """Write sample.json and sample-manifest.json. If sample.json exists,
    check that the regenerated sample has the same hash and raise if not."""
    _, candidates = corpus()
    rows = draw_sample(candidates)
    js = sample_json(rows)
    h = hashlib.sha256(js.encode()).hexdigest()
    CAMP.mkdir(parents=True, exist_ok=True)
    f = CAMP / "sample.json"
    if f.exists():
        old = hashlib.sha256(f.read_bytes()).hexdigest()
        if old != h:
            raise RuntimeError(f"stored sample {old[:12]} != regenerated {h[:12]}")
        print(f"[sample] unchanged {h[:12]} n={len(rows)}", flush=True)
        return rows, h
    f.write_text(js)
    cells = Counter((r["v"], r["h"]) for r in rows)
    (CAMP / "sample-manifest.json").write_text(json.dumps(
        {"n": len(rows), "seed": SEED, "per_cell": PER_CELL, "sha256": h,
         "cells": {f"v{v}h{hh}": n for (v, hh), n in sorted(cells.items())}},
        indent=1))
    print(f"[sample] wrote {h[:12]} n={len(rows)} cells={len(cells)}", flush=True)
    return rows, h


def load_sample():
    """(rows, sha256) of sample.json, after checking it equals the sample
    drawn from the regenerated corpus."""
    f = CAMP / "sample.json"
    if not f.exists():
        raise RuntimeError("no sample.json; run `constraint_checking_run.py sample` first")
    rows = json.loads(f.read_text())
    _, candidates = corpus()
    if sample_json(draw_sample(candidates)) != sample_json(rows):
        raise RuntimeError("sample.json does not match the sample drawn from the "
                           "regenerated corpus")
    return rows, hashlib.sha256(f.read_bytes()).hexdigest()


def prompt_for(inst, cand):
    """The whole-assignment checking prompt with SYS_CHECK as its system
    prompt, probe label "assignment_work", after the construction guards and
    the record leak check."""
    base = rsat.prompt_for(inst, "C", candidate=cand, probe="assignment")
    msgs = ({"role": "system", "content": SYS_CHECK},) + tuple(
        m for m in base.messages if m["role"] != "system")
    p = rsat.Prompt(msgs, "C", inst.n_vars, shown=base.shown, carrier="user",
                    probe="assignment_work", must_survive=base.must_survive)
    rsat.assert_prompt_guards(p)
    rsat.assert_no_record_leak(p, inst, cand)
    return p


def _llm():
    from vllm import LLM
    from engine_prompts import wrap_llm
    return wrap_llm(LLM(model=MODEL, dtype="bfloat16", max_model_len=8192,
                        gpu_memory_utilization=0.9, tensor_parallel_size=TP))


def _manifest(stage: str, sample_hash: str) -> None:
    import torch, vllm, transformers  # noqa: E401
    OUT.mkdir(parents=True, exist_ok=True)
    m = dict(stage=stage, domain="constraint_checking", model=MODEL, tp=TP, tag=TAG,
             sample_sha256=sample_hash,
             seed=SEED, per_cell=PER_CELL, max_tokens=MAX_TOKENS,
             n_chunks=N_CHUNKS, sys_check=SYS_CHECK,
             start=time.strftime("%Y-%m-%dT%H:%M:%S"),
             python=sys.version.split()[0], torch_version=torch.__version__,
             vllm_version=vllm.__version__, transformers_version=transformers.__version__,
             gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
             gpu_count=torch.cuda.device_count())
    (OUT / f"run-manifest-{stage}-{m['start'].replace('-', '').replace(':', '')}.json").write_text(
        json.dumps(m, indent=1))


def _records(rows, prompts, outs):
    recs = []
    for r, p, o in zip(rows, prompts, outs):
        seq = o.outputs[0]
        text = seq.text
        j = parse_judgement(text, require_marker=True)
        label = classify_check(j, False)               # v >= 1: truth is "No"
        flags = []
        if seq.finish_reason == "length":
            flags.append("cap")
        recs.append(dict(item=str(r["item"]), candidate_id=r["candidate_id"],
                         v=r["v"], hamming=r["h"], model=TAG, arm="work",
                         probe="assignment_work", raw=text, status=j.status,
                         verdict=j.verdict, label=label,
                         n_gen_tokens=len(getattr(seq, "token_ids", ()) or ()),
                         finish=seq.finish_reason, flags=json.dumps(flags),
                         prompt_text=str(p)))
    return recs


def _generate(llm, rows, by_inst, by_cand):
    from vllm import SamplingParams
    tok = llm.get_tokenizer()
    prompts = [rsat.render_guarded(tok, prompt_for(by_inst[r["item"]],
                                                   by_cand[(r["item"], r["candidate_id"])]))
               for r in rows]
    for r, p in zip(rows, prompts):
        assert "Verdict" in str(p), "marker instruction dropped by the template"
    t0 = time.time()
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS))
    print(f"[gen] {len(rows)} prompts in {time.time() - t0:.0f}s", flush=True)
    return _records(rows, prompts, outs)


def _prelude():
    if not MODEL:
        raise SystemExit("EI_MODEL is required")
    rows, h = load_sample()
    by_inst, candidates = corpus()
    by_cand = {(c.instance_idx, cid(c)): c for c in candidates}
    print(f"[constraint checking] {MODEL} TP={TP} sample={h[:12]} n={len(rows)}",
          flush=True)
    return rows, h, by_inst, by_cand


def stage_smoke():
    """Run SMOKE_N evenly spaced sample prompts and write label tallies,
    truncation count and example reply tails to smoke.json."""
    rows, h, by_inst, by_cand = _prelude()
    _manifest("smoke", h)
    step = max(1, len(rows) // SMOKE_N)
    sub = rows[::step][:SMOKE_N]
    recs = _generate(_llm(), sub, by_inst, by_cand)
    tally = Counter(r["label"] for r in recs)
    caps = sum("cap" in r["flags"] for r in recs)
    rep = {"n": len(recs), "labels": dict(tally), "cap_hits": caps,
           "mean_gen_tokens": sum(r["n_gen_tokens"] for r in recs) / len(recs),
           "examples": [{"label": r["label"], "raw_tail": r["raw"][-160:]}
                        for r in recs[:4]]}
    (OUT / "smoke.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


def stage_checker():
    """Run the full sample in N_CHUNKS chunks, one checker-<i>.parquet each,
    skipping chunks already written."""
    import polars as pl
    rows, h, by_inst, by_cand = _prelude()
    _manifest("checker", h)
    llm = None
    size = -(-len(rows) // N_CHUNKS)
    for ci in range(N_CHUNKS):
        f = OUT / f"checker-{ci}.parquet"
        if f.exists():
            print(f"[skip] {f.name}", flush=True)
            continue
        chunk = rows[ci * size:(ci + 1) * size]
        if not chunk:
            break
        llm = llm or _llm()
        recs = _generate(llm, chunk, by_inst, by_cand)
        pl.DataFrame(recs, infer_schema_length=None).write_parquet(f)
        print(f"[checker {ci}] {len(recs)} {dict(Counter(r['label'] for r in recs))}",
              flush=True)
    done = sum(pl.read_parquet(OUT / f"checker-{c}.parquet").height
               for c in range(N_CHUNKS) if (OUT / f"checker-{c}.parquet").exists())
    print(f"[done] {done}/{len(rows)} checker trials", flush=True)


STAGES = {"sample": stage_sample, "smoke": stage_smoke, "checker": stage_checker}

if __name__ == "__main__":
    assert sys.argv[1:] and sys.argv[1] in STAGES, f"usage: constraint_checking_run.py {{{'|'.join(STAGES)}}}"
    STAGES[sys.argv[1]]()
