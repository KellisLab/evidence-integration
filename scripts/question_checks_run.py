#!/usr/bin/env python3
"""Science checks that state the question (Q), and answers given after a visible
verdict in propositional constraints (V).

  EI_MODEL=Qwen/Qwen3-8B EI_TENSOR_PARALLEL=1 python scripts/question_checks_run.py preflight|run

Every (arm, module) is cut into parquet chunks written once and atomically; a
restarted job skips finished chunks. One engine load serves both studies.

Env: EI_MODEL, EI_TENSOR_PARALLEL, EI_RUNS, EI_QUESTION_CAMP, EI_QUESTION_LIMIT (engineering only).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evidence_integration import (sequences_prompts, genetics_prompts, physics_prompts,   # noqa: E402
                    quantum_prompts)
from evidence_integration import constraints_prompts as rsat                        # noqa: E402
import sequences_run                                               # noqa: E402
import genetics_run                                               # noqa: E402
import physics_run                                              # noqa: E402
import quantum_run                                                # noqa: E402
import constraint_checking_run as sc                                         # noqa: E402
import constraint_matched_run as sm                                         # noqa: E402
import heldout_runner as s2                                      # noqa: E402
from evidence_integration import orchestration as gcu                     # noqa: E402
from evidence_integration.constraints_checks import classify_use, parse_assignment  # noqa: E402

MODEL, TP, TAG = s2.MODEL, s2.TP, s2.TAG
CAMP = s2.SCRATCH / os.environ.get("EI_QUESTION_CAMP", "question-checks")
PART = os.environ.get("EI_QUESTION_PART", "")            # a second job for one model: its own folder, only the arms in EI_QUESTION_ARMS
ARMS = tuple(x for x in os.environ.get("EI_QUESTION_ARMS", "").split(",") if x)
OUT = CAMP / TAG
if PART:
    OUT = OUT.with_name(f"{TAG}.{PART}")
LIMIT = int(os.environ.get("EI_QUESTION_LIMIT", "0"))
MAX_LEN = 16384
GATE_N, GATE_FAIL = 24, 0.30
SOURCES = ("scripts/question_checks_run.py", "scripts/heldout_runner.py",
           "scripts/constraint_matched_run.py", "scripts/constraint_checking_run.py",
           "scripts/engine_prompts.py", "src/evidence_integration/physics_prompts.py",
           "src/evidence_integration/sequences_prompts.py", "src/evidence_integration/quantum_prompts.py",
           "src/evidence_integration/genetics_prompts.py", "src/evidence_integration/constraints_prompts.py",
           "src/evidence_integration/constraints_checks.py", "src/evidence_integration/orchestration.py")

MOD = {"phys2": (physics_run.CFG, physics_prompts), "bio3": (sequences_run.CFG, sequences_prompts),
       "qm1": (quantum_run.CFG, quantum_prompts), "gen1": (genetics_run.CFG, genetics_prompts)}


# ---------------------------------------------- checks that state the question --
def with_question(mod, item, msgs, meta):
    """The original checking messages with the use prompt's question inserted
    between the givens and the proposed answer. Nothing else changes."""
    old = msgs[1]["content"]
    tail = f"\n\n{meta.question}"
    assert meta.task == "C" and len(msgs) == 2 and old.endswith(tail)
    q = MOD[mod][1]._g_question(item)
    new = f"{old[:-len(tail)]}\n\nQuestion: {q}{tail}"
    # the guards strip the fixed question text before they look for the truth (a level index can equal an
    # integer truth), so the inserted question is declared to them as part of that text
    full = f"Question: {q}{tail}"
    meta = replace(meta, question=full, must_appear=tuple(meta.must_appear) + (full,))
    return [msgs[0], {"role": "user", "content": new}], meta, q


def science_trials():
    out = {}
    for mod, (cfg, _) in MOD.items():
        items = s2.load_split(cfg, "main")
        by_idx, by_cand = s2._index(items)
        work = s2._c_plans(cfg, items, ("global_work",))
        terse = s2._c_plans(cfg, items, ("global",))
        for arm, plans, style, budget in (
                ("q_work", work, "working", s2.MAX_TOKENS["c_work"]),
                ("q_terse", terse, "terse", s2.MAX_TOKENS["c_terse"]),
                ("parity_work", work[::10], "working", s2.MAX_TOKENS["c_work"])):
            ts = []
            for p in plans:
                it = by_idx[int(p.spec["item"])]
                cand = by_cand[(it.idx, p.spec["candidate_id"])]
                msgs, meta = cfg.build_messages(it, cand, "C", channel=None, fmt=None,
                                                probe=p.spec["probe"], style=style)
                q = None
                if arm != "parity_work":
                    msgs, meta, q = with_question(mod, it, msgs, meta)
                ts.append(dict(study="Q", arm=arm, module=mod, plan=p, it=it, msgs=msgs,
                               meta=meta, question=q, budget=budget))
            out[(arm, mod)] = ts
    return out


# ----------------------------------------------- answers after a visible verdict --
ACK = "I have read the clauses and the proposed assignment."
SYS_NEUTRAL = "You are a precise assistant. Follow the instructions in each user message."
_HEAD = "You are a precise assistant. "
CELLS = [(first, system, mark) for first in ("own", "ack")
         for system in ("check", "neutral") for mark in ("pre", "free")]


def p_second(inst, cand, first, system):
    base = sm.p_cta(inst, cand, first, "terse")
    if system == "check":
        return base
    assert sc.SYS_CHECK.startswith(_HEAD)
    m = [dict(x) for x in base.messages]
    m[0]["content"] = SYS_NEUTRAL
    m[1]["content"] += "\n\n" + sc.SYS_CHECK[len(_HEAD):]
    return rsat.Prompt(tuple(m), base.task, base.n_vars, shown=base.shown, carrier=base.carrier,
                       channel=base.channel, fmt=base.fmt, must_survive=base.must_survive)


def verdict_trials():
    rows, _ = sc.load_sample()
    by_inst, candidates = sc.corpus()
    by_cand = {(c.instance_idx, sc.cid(c)): c for c in candidates}
    checker = sm.load_checker()
    out = {}
    for first, system, mark in CELLS:
        ts = []
        for r in sorted(rows, key=lambda r: (r["item"], r["candidate_id"])):
            ck = checker.get((str(r["item"]), r["candidate_id"]))
            if ck is None or ck["status"] != "parsed" or ck["label"] != "correct":
                continue                  # every candidate is violating: "correct" is a rejection
            inst, cand = by_inst[r["item"]], by_cand[(r["item"], r["candidate_id"])]
            reply = ck["raw"].strip() if first == "own" else ACK
            ts.append(dict(study="V", arm=f"v_{first}_{system}_{mark}", module="sat", inst=inst,
                           supplied=cand.assignment, item=str(r["item"]), candidate_id=r["candidate_id"],
                           v=r["v"], hamming=r["h"], prompt=p_second(inst, cand, reply, system),
                           pre="Answer:" if mark == "pre" else "",
                           budget=sm.MAX_TERSE if mark == "pre" else sm.MAX_WORK))
        out[(f"v_{first}_{system}_{mark}", "sat")] = ts
    return out


# ---------------------------------------------------------------- engine ---
def render(tok, t):
    if t["study"] == "Q":
        text = MOD[t["module"]][0].render_guarded(tok, t["msgs"], t["it"], t["meta"])
        if t["question"] and str(text).count(t["question"]) != 1:
            raise RuntimeError("the question is not in the rendering exactly once")
        return text
    p = rsat.render_guarded(tok, t["prompt"])
    if t["pre"]:
        extra = tok.encode(t["pre"], add_special_tokens=False)
        p = rsat.RenderedPrompt(str(p) + t["pre"], None if p.token_ids is None
                                else list(p.token_ids) + extra)
    return p


def read_sat(t, text):
    text = sm.norm(t["pre"] + text)
    a = sm.parse_final(text, t["inst"].n_vars)
    strict = parse_assignment(text, t["inst"].n_vars, require_marker=True)
    return (a.status, classify_use(a, t["inst"].clauses, t["supplied"]),
            classify_use(strict, t["inst"].clauses, t["supplied"]))


def generate(llm, batch):
    from vllm import SamplingParams
    tok = llm.get_tokenizer()
    prompts = [render(tok, t) for t in batch]
    t0 = time.time()
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=batch[0]["budget"]))
    recs, ntok = [], 0
    for t, p, o in zip(batch, prompts, outs):
        seq = o.outputs[0]
        n = len(getattr(seq, "token_ids", ()) or ())
        ntok += n
        common = dict(arm=t["arm"], module=t["module"], n_out_tokens=n, budget=t["budget"],
                      at_cap=n >= t["budget"], finish=seq.finish_reason, prompt_text=str(p))
        if t["study"] == "Q":
            recs.append(s2._row(gcu.complete_trial(t["plan"], seq.text), common))
        else:
            status, label, strict = read_sat(t, seq.text)
            recs.append(dict(common, model=TAG, item=t["item"], candidate_id=t["candidate_id"],
                             v=t["v"], hamming=t["hamming"], raw=seq.text, prefill=t["pre"],
                             status=status, label=label, label_strict=strict))
    dt = time.time() - t0
    print(f"[gen] {batch[0]['arm']} {batch[0]['module']} {len(batch)} in {dt:.0f}s "
          f"{ntok / max(dt, 1e-6):.0f} tok/s", flush=True)
    return recs


def trials():
    ts = {**verdict_trials(), **science_trials()}
    if LIMIT:
        ts = {k: v[::max(1, len(v) // LIMIT)][:LIMIT] for k, v in ts.items()}
    return ts


def manifest(stage, n):
    import torch
    import transformers
    import vllm
    OUT.mkdir(parents=True, exist_ok=True)
    h = {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in SOURCES}
    m = dict(stage=stage, model=MODEL, tp=TP, tag=TAG, trials=n, sources=h, max_len=MAX_LEN,
             start=time.strftime("%Y-%m-%dT%H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
             node=os.environ.get("SLURMD_NODENAME"), torch=torch.__version__, vllm=vllm.__version__,
             transformers=transformers.__version__,
             gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    (OUT / f"run-manifest-{stage}-{m['slurm_job'] or 'solo'}.json").write_text(json.dumps(m, indent=1))


def gate(llm, ts):
    f = OUT / "gate.json"
    if f.exists():
        return
    rep = {}
    for (arm, mod), tt in ts.items():
        recs = generate(llm, tt[::max(1, len(tt) // GATE_N)][:GATE_N]) if tt else []
        done = [r for r in recs if r["finish"] != "length"]
        rep[f"{arm}/{mod}"] = dict(
            n=len(recs), capped=len(recs) - len(done),
            unread=round(sum(r["status"] != "parsed" for r in done) / max(1, len(done)), 3))
    worst = max((v["unread"] for k, v in rep.items()), default=0)
    print("[gate] " + json.dumps(rep), flush=True)
    (OUT / "gate-report.json").write_text(json.dumps(rep, indent=1))
    if worst > GATE_FAIL:
        # logged, and only the arm concerned is marked: no arm is dropped silently
        print(f"[gate] WARNING an arm leaves {worst:.0%} of finished replies unread", flush=True)
    f.write_text(json.dumps(rep, indent=1))


CHUNK = 3000                 # trials per file, so that a short allocation still finishes files


def cutting():
    """How this model's trials are cut into files. Fixed by the first run that writes any, because a restart skips files
    by name: models begun before the change of 24 December keep four files per arm."""
    f = OUT / "cutting.json"
    if not f.exists():
        old = any(OUT.glob("*-[0-9].parquet"))
        f.write_text(json.dumps({"cut": "four" if old else f"size{CHUNK}"}))
    return json.loads(f.read_text())["cut"]


_LOCK = None


def hold():
    """The two GPUs of one job share a job id, so the lane's claim does not separate them. This lock does, and it is
    released when the process ends."""
    global _LOCK
    _LOCK = open(f"/tmp/qv-{os.getuid()}-{TAG}.lock", "w")
    try:
        fcntl.flock(_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def stage_run():
    import polars as pl
    from vllm import LLM

    from engine_prompts import wrap_llm
    if not MODEL:
        raise SystemExit("EI_MODEL is required")
    if not hold():
        print(f"[busy] {TAG} is running on the other GPU of this job", flush=True)
        return
    ts = {k: v for k, v in trials().items() if not ARMS or k[0] in ARMS}
    assert ts, ARMS
    manifest("run", {"/".join(k): len(v) for k, v in ts.items()})
    todo, cut = [], cutting()
    for (arm, mod), tt in ts.items():
        k = (1 if len(tt) <= 600 else 4) if cut == "four" else -(-len(tt) // CHUNK)
        size = -(-len(tt) // k) if tt else 0
        for ci in range(k):
            f = OUT / f"{arm}-{mod}-{ci}.parquet"
            part = tt[ci * size:(ci + 1) * size]
            if part and not f.exists():
                todo.append((f, part))
    if os.environ.get("EI_QUESTION_REVERSE"):        # a second job sharing this folder works from the last file towards the first
        todo.reverse()
    print(f"[plan] {sum(map(len, ts.values()))} trials, {len(todo)} chunks to do", flush=True)
    if todo:
        llm = wrap_llm(LLM(model=MODEL, dtype="bfloat16", max_model_len=MAX_LEN,
                           gpu_memory_utilization=0.9, tensor_parallel_size=TP))
        gate(llm, ts)
        for f, part in todo:
            if f.exists():                  # written by another job since the plan was made
                continue
            recs = generate(llm, part)
            if f.exists():                  # the other job finished this file first: the first one written is kept
                continue
            tmp = f.with_suffix(f".tmp{os.getpid()}")
            pl.DataFrame(recs, infer_schema_length=None).write_parquet(tmp)
            tmp.rename(f)
            print(f"[{f.stem}] {len(recs)} {dict(Counter(r['label'] for r in recs))}", flush=True)
    (OUT / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    print("[done]", flush=True)


def stage_preflight():
    """Tokenizer only: every prompt of every arm through the guards."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    rep = {}
    for (arm, mod), tt in trials().items():
        lens = [len(tok(str(render(tok, t)), add_special_tokens=False)["input_ids"]) for t in tt]
        rep[f"{arm}/{mod}"] = (len(tt), max(lens, default=0))
        assert max(lens, default=0) + (tt[0]["budget"] if tt else 0) <= MAX_LEN, (arm, mod, max(lens))
    print("[preflight ok]", TAG, json.dumps(rep), flush=True)


if __name__ == "__main__":
    {"run": stage_run, "preflight": stage_preflight}[sys.argv[1]]()
