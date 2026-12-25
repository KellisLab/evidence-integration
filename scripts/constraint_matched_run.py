#!/usr/bin/env python3
"""Constraint checking and use under matched working budgets, and check-then-answer.

Runs on the violating-candidate sample written by constraint_checking_run.py
(sample.json in its campaign directory) and on the satisfying witness of every
sampled instance. The check-then-answer arms reuse this model's replies from
that script's `checker` stage.

  EI_MODEL=Qwen/Qwen3-8B EI_TENSOR_PARALLEL=1 python scripts/constraint_matched_run.py preflight|smoke|run

Arms (greedy decoding throughout):
  check_valid  the working-allowed whole-assignment checker of
               constraint_checking_run.py, shown each sampled instance's
               witness. Together with that script's replies on the violating
               sample, this gives the checker's balanced accuracy under one prompt.
  use_work     the use prompt (USER u1 and TOOL t0) with working allowed
               before the final 'Answer:' line, the budget the checker had.
  cta_terse    check-then-answer in one conversation: the checking turn, the
  cta_work     model's own greedy checking reply to it, then the USER u1 use
               request for the same assignment, answered tersely (the reply is
               prefilled with 'Answer:') or with working. Candidates whose
               checking reply did not parse are left out.

Stages: `preflight` renders every prompt with the tokenizer only. `smoke` runs
SMOKE_N trials per arm and writes smoke.json. `run` first runs a smoke subset
per arm (cached in gate.json) and exits if an arm leaves more than
MAX_UNPARSED of its finished replies unparsed, then writes
<arm>-<chunk>.parquet, skipping chunks already on disk. Output goes to $EI_RUNS/$EI_CONSTRAINT_MATCHED_CAMPAIGN
(default constraint-matched-campaign)/<model tag>/.

EI_MODEL is the Hugging Face model id, EI_TENSOR_PARALLEL the number of GPUs
the model is split across, and EI_CONSTRAINT_CHECKING_CAMPAIGN names the input
directory.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evidence_integration import constraints_prompts as rsat                 # noqa: E402
from evidence_integration.constraints_checks import (classify_check, classify_use,  # noqa: E402
                               parse_assignment, parse_judgement)
import constraint_checking_run as sc                                  # noqa: E402

MODEL, TP, TAG = sc.MODEL, sc.TP, sc.TAG
SCRATCH = sc.SCRATCH
CONSTRAINT_CHECKING = sc.CAMP
CAMP = SCRATCH / os.environ.get("EI_CONSTRAINT_MATCHED_CAMPAIGN", "constraint-matched-campaign")
OUT = CAMP / TAG

MAX_WORK, MAX_TERSE = 4096, 96
MAX_LEN = 16384
N_CHUNKS = 4
SMOKE_N = 24
ARMS = ("check_valid", "use_work", "cta_terse", "cta_work")

FORMAT = ("Format: Answer: x1=True, x2=False, x3=True, ...\n"
          "List every variable explicitly and in order. Do not omit a variable "
          "and do not abbreviate.")
SYS_SOLVE_WORK = ("You are a precise assistant. You may show your working. End "
                  "your reply with 'Answer:' followed by a truth value for every "
                  "variable.\n" + FORMAT)
TAIL = {"terse": ("Reply with 'Answer:' followed by a truth value for every "
                  "variable, and nothing else (no explanations, no working).\n" + FORMAT),
        "work": ("You may show your working. End your reply with 'Answer:' "
                 "followed by a truth value for every variable.\n" + FORMAT)}


import re as _re

_FINAL = _re.compile(r"answer\s*\*{0,2}\s*:", _re.I)
PREFILL = {"cta_terse": "Answer:"}      # the second reply starts with the marker


def norm(text):
    """Strip LaTeX wrappers some models put around assignments ($x_1=\\text{True}$)."""
    text = _re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^}]*)\}", r"\1", text)
    return text.replace("$", "")


def parse_final(text, n_vars):
    """Final-answer parse for replies with working: the assignment after the
    LAST 'Answer:' marker, read from the marker's line and, when the pairs run
    one per line, the following lines until every variable is named, a
    variable repeats or a line names none, so verification text after the
    answer is not read."""
    from evidence_integration.constraints_checks import _PAIR
    marks = list(_FINAL.finditer(text))
    if not marks:
        return parse_assignment(text, n_vars, require_marker=True)
    seg, seen = [], set()
    for ln in text[marks[-1].end():].split("\n"):
        s = ln.strip(" *#-")
        if not s:
            continue
        vs = {int(v) for v, _ in _PAIR.findall(s)}
        if not vs:
            if not seg:
                seg.append(s)
            break
        if seen & vs:
            break
        seg.append(s)
        seen |= vs
        if len(seen) >= n_vars:
            break
    return parse_assignment("Answer: " + " ".join(seg), n_vars, require_marker=True)


def _swap_system(p, sys_text, **kw):
    msgs = tuple({"role": "system", "content": sys_text} if m["role"] == "system" else m
                 for m in p.messages)
    fields = dict(shown=p.shown, carrier=p.carrier, probe=p.probe, channel=p.channel,
                  fmt=p.fmt, must_survive=p.must_survive)
    fields.update(kw)
    return rsat.Prompt(msgs, p.task, p.n_vars, **fields)


def p_check_valid(inst):
    """Checking prompt for the instance's witness, with the working-allowed
    checker system prompt."""
    base = rsat.build_messages(clauses=inst.clauses, n_vars=inst.n_vars, task="C",
                               assignment=inst.witness, probe="assignment")
    return _swap_system(base, sc.SYS_CHECK, probe="assignment_work")


def p_use_work(inst, cand, channel):
    """Use prompt for `cand` with working allowed (wording u1 for USER, t0 for
    TOOL): SYS_SOLVE_WORK replaces the terse solve instruction."""
    base = rsat.prompt_for(inst, "U", candidate=cand, channel=channel,
                           fmt="u1" if channel == "USER" else "t0")
    sys_text = base.messages[0]["content"]
    assert sys_text.startswith(rsat.SYS_SOLVE)
    return _swap_system(base, SYS_SOLVE_WORK + sys_text[len(rsat.SYS_SOLVE):])


def p_cta(inst, cand, check_reply, budget):
    """Check-then-answer conversation: the checking turn, `check_reply` as the
    assistant turn, then the USER u1 use request with the `budget` tail."""
    check = sc.prompt_for(inst, cand)                  # system SYS_CHECK + checking turn
    shown = rsat.render_assignment(cand.assignment)
    formula = rsat.render_formula(inst.clauses)
    ref, _ = rsat._attribution(shown, "u1")
    turn2 = f"{rsat._question(inst.n_vars)}\n\n{formula}\n\n{ref}\n\n{TAIL[budget]}"
    msgs = tuple(check.messages) + (
        {"role": "assistant", "content": check_reply},
        {"role": "user", "content": turn2})
    return rsat.Prompt(msgs, "U", inst.n_vars, shown=shown, carrier="user",
                       channel="USER", fmt="u1", must_survive=(formula,))


def load_checker():
    """This model's checker replies from constraint_checking_run.py, keyed by
    (item, candidate_id)."""
    import polars as pl
    files = sorted((CONSTRAINT_CHECKING / TAG).glob("checker-*.parquet"))
    if not files:
        raise SystemExit(f"no constraint-checking replies for {TAG} in "
                         f"{CONSTRAINT_CHECKING / TAG}")
    c = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    return {(str(r["item"]), r["candidate_id"]): r for r in c.iter_rows(named=True)}


def trials():
    """Every trial of every arm in a fixed order, as dicts holding the prompt,
    keyed by arm."""
    rows, _ = sc.load_sample()
    by_inst, candidates = sc.corpus()
    by_cand = {(c.instance_idx, sc.cid(c)): c for c in candidates}
    checker = load_checker()
    out = {a: [] for a in ARMS}
    for item in sorted({r["item"] for r in rows}):
        inst = by_inst[item]
        out["check_valid"].append(dict(arm="check_valid", item=str(item),
                                       candidate_id="".join("1" if x else "0" for x in inst.witness),
                                       channel="", budget="work", truth=True,
                                       prompt=p_check_valid(inst), inst=inst, supplied=inst.witness))
    for r in rows:
        inst, cand = by_inst[r["item"]], by_cand[(r["item"], r["candidate_id"])]
        base = dict(item=str(r["item"]), candidate_id=r["candidate_id"], v=r["v"],
                    hamming=r["h"], inst=inst, supplied=cand.assignment)
        for ch in ("USER", "TOOL"):
            out["use_work"].append(dict(base, arm="use_work", channel=ch, budget="work",
                                        prompt=p_use_work(inst, cand, ch)))
        ck = checker.get((str(r["item"]), r["candidate_id"]))
        if ck is None or ck["status"] != "parsed":
            continue                                   # no readable first-turn verdict
        reply = ck["raw"].strip()
        for budget in ("terse", "work"):
            out[f"cta_{budget}"].append(dict(
                base, arm=f"cta_{budget}", channel="USER", budget=budget,
                check_label=ck["label"], prompt=p_cta(inst, cand, reply, budget)))
    return out


def _records(batch, prompts, outs):
    recs = []
    for t, p, o in zip(batch, prompts, outs):
        seq = o.outputs[0]
        pre = PREFILL.get(t["arm"], "")
        text = norm(pre + seq.text)
        inst = t["inst"]
        if t["arm"] == "check_valid":
            j = parse_judgement(text, require_marker=True)
            status, label = j.status, classify_check(j, True)
        else:
            strict = parse_assignment(text, inst.n_vars, require_marker=True)
            a = parse_final(text, inst.n_vars) if t["budget"] == "work" else strict
            status, label = a.status, classify_use(a, inst.clauses, t["supplied"])
            label_strict = classify_use(strict, inst.clauses, t["supplied"])
        if t["arm"] == "check_valid":
            label_strict = label
        recs.append(dict(arm=t["arm"], label_strict=label_strict, item=t["item"], candidate_id=t["candidate_id"],
                         v=t.get("v", 0), hamming=t.get("hamming", 0), channel=t["channel"],
                         budget=t["budget"], check_label=t.get("check_label", ""),
                         model=TAG, raw=seq.text, prefill=pre, status=status, label=label,
                         n_gen_tokens=len(getattr(seq, "token_ids", ()) or ()),
                         finish=seq.finish_reason, prompt_text=str(p)))
    return recs


def _generate(llm, batch):
    from vllm import SamplingParams
    tok = llm.get_tokenizer()
    prompts = [rsat.render_guarded(tok, t["prompt"]) for t in batch]
    pre = PREFILL.get(batch[0]["arm"], "")
    if pre:
        extra = tok.encode(pre, add_special_tokens=False)
        prompts = [rsat.RenderedPrompt(str(p) + pre, None if p.token_ids is None
                                       else list(p.token_ids) + extra) for p in prompts]
    cap = MAX_TERSE if batch[0]["budget"] == "terse" else MAX_WORK
    t0 = time.time()
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=cap))
    print(f"[gen] {batch[0]['arm']} {len(batch)} prompts in {time.time() - t0:.0f}s", flush=True)
    return _records(batch, prompts, outs)


def _llm():
    from vllm import LLM
    from engine_prompts import wrap_llm
    return wrap_llm(LLM(model=MODEL, dtype="bfloat16", max_model_len=MAX_LEN,
                        gpu_memory_utilization=0.9, tensor_parallel_size=TP))


def _manifest(stage):
    import torch, vllm, transformers  # noqa: E401
    OUT.mkdir(parents=True, exist_ok=True)
    m = dict(stage=stage, domain="constraint_matched", model=MODEL, tp=TP, tag=TAG,
             max_work=MAX_WORK, max_terse=MAX_TERSE, max_len=MAX_LEN,
             sys_check=sc.SYS_CHECK, sys_solve_work=SYS_SOLVE_WORK, tails=TAIL,
             start=time.strftime("%Y-%m-%dT%H:%M:%S"),
             torch_version=torch.__version__, vllm_version=vllm.__version__,
             transformers_version=transformers.__version__,
             gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
             gpu_count=torch.cuda.device_count())
    (OUT / f"run-manifest-{stage}-{m['start'].replace('-', '').replace(':', '')}.json").write_text(
        json.dumps(m, indent=1))


def stage_smoke():
    """Run SMOKE_N evenly spaced trials per arm and write label counts, length
    caps, mean reply length and two reply tails per arm to smoke.json."""
    if not MODEL:
        raise SystemExit("EI_MODEL is required")
    _manifest("smoke")
    llm, rep = _llm(), {}
    for arm, ts in trials().items():
        step = max(1, len(ts) // SMOKE_N)
        recs = _generate(llm, ts[::step][:SMOKE_N])
        rep[arm] = {"n": len(recs), "labels": dict(Counter(r["label"] for r in recs)),
                    "cap": sum(r["finish"] == "length" for r in recs),
                    "mean_tokens": sum(r["n_gen_tokens"] for r in recs) / len(recs),
                    "tails": [r["raw"][-200:] for r in recs[:2]]}
    (OUT / "smoke.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


MAX_UNPARSED = 0.30       # parse-rate floor: the run stops if an arm's finished smoke replies are unparsed more often


def _smoke_parse_rate(llm, all_trials):
    """Run SMOKE_N trials per arm, or reuse gate.json, and exit if any arm's
    unparsed share among replies that stopped before the cap exceeds
    MAX_UNPARSED."""
    f = OUT / "gate.json"
    if f.exists():
        rep = json.loads(f.read_text())
    else:
        rep = {}
        for arm, ts in all_trials.items():
            step = max(1, len(ts) // SMOKE_N)
            recs = _generate(llm, ts[::step][:SMOKE_N])
            stopped = [r for r in recs if r["finish"] != "length"]
            bad = sum(r["status"] != "parsed" for r in stopped) / max(1, len(stopped))
            rep[arm] = {"n": len(recs), "unparsed": round(bad, 3),
                        "capped": sum(r["finish"] == "length" for r in recs),
                        "labels": dict(Counter(r["label"] for r in recs)),
                        "tails": [r["raw"][-160:] for r in recs[:2]]}
        f.write_text(json.dumps(rep, indent=1))
    print("[smoke] " + json.dumps({a: (v["unparsed"], v["labels"]) for a, v in rep.items()}), flush=True)
    worst = max(v["unparsed"] for v in rep.values())
    if worst > MAX_UNPARSED:
        raise SystemExit(f"[smoke] an arm leaves {worst:.0%} of smoke replies "
                         f"unparsed (limit {MAX_UNPARSED:.0%})")


def stage_run():
    """Run every arm in N_CHUNKS parquet chunks after the smoke check."""
    import polars as pl
    if not MODEL:
        raise SystemExit("EI_MODEL is required")
    _manifest("run")
    all_trials = trials()
    llm = _llm()
    _smoke_parse_rate(llm, all_trials)
    for arm, ts in all_trials.items():
        size = -(-len(ts) // N_CHUNKS)
        for ci in range(N_CHUNKS):
            f = OUT / f"{arm}-{ci}.parquet"
            if f.exists():
                print(f"[skip] {f.name}", flush=True)
                continue
            batch = ts[ci * size:(ci + 1) * size]
            if not batch:
                break
            llm = llm or _llm()
            recs = _generate(llm, batch)
            pl.DataFrame(recs, infer_schema_length=None).write_parquet(f)
            print(f"[{arm} {ci}] {len(recs)} {dict(Counter(r['label'] for r in recs))}",
                  flush=True)
    print("[done]", flush=True)


def stage_preflight():
    """Tokenizer-only: render every prompt of every arm through the guards and
    report counts and the longest prompt, so a template problem fails on CPU."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    rep = {}
    for arm, ts in trials().items():
        lens = []
        for t in ts:
            r = rsat.render_guarded(tok, t["prompt"])
            lens.append(len(tok(str(r), add_special_tokens=False)["input_ids"]))
        rep[arm] = {"n": len(ts), "max_prompt_tokens": max(lens),
                    "mean_prompt_tokens": round(sum(lens) / len(lens))}
    print(json.dumps({"model": MODEL, **rep}), flush=True)


STAGES = {"preflight": stage_preflight, "smoke": stage_smoke, "run": stage_run}

if __name__ == "__main__":
    assert sys.argv[1:] and sys.argv[1] in STAGES, f"usage: constraint_matched_run.py {{{'|'.join(STAGES)}}}"
    STAGES[sys.argv[1]]()
