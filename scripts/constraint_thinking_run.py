#!/usr/bin/env python3
"""Constraint checking and use with thinking enabled, with a warning that the
supplied assignment may be wrong, and with both.

Runs on the violating-candidate sample written by constraint_checking_run.py
(2,287 assignments) and the satisfying witness of every sampled instance, on
the Qwen3 models. Every prompt is built by the functions of constraints_run.py,
constraint_checking_run.py and constraint_matched_run.py, with one or two
changes:

  cond think       the chat template renders with enable_thinking=True
  cond warn        thinking disabled, the sentence WARN added
  cond think_warn  both
  cond plain       neither, for the one control cell that has no stored
                   counterpart

  arm check_inv    the working-allowed checker on the violating sample
  arm check_valid  the same checker on the satisfying witnesses
                   (both checking arms run under `think` only; a warning about
                   a supplied assignment has no place in a checking prompt)
  arm use_terse    the direct use prompt, USER u1 and TOOL t0
  arm use_work     the use prompt with working allowed, u1 and t0
  arm cta_terse    check-then-answer, direct answer in the second turn
  arm cta_work     check-then-answer, working allowed in the second turn
  arm ctl_terse    control: use_terse with the instance's satisfying
  arm ctl_work     candidate supplied, and the same for use_work

The cells are the pairs in ORDER. With thinking on, the reasoning block is the
working, so the working-allowed use cells run with thinking off only: thinking
and warning cross on direct use and on direct check-then-answer. The controls
ask whether the warning makes a model turn down a correct assignment.

  EI_MODEL=Qwen/Qwen3-8B EI_TENSOR_PARALLEL=1 python scripts/constraint_thinking_run.py plan|preflight|smoke|run

plan       CPU, model-free: the cells and their trial counts
preflight  CPU, tokenizer only: renders every prompt
smoke      SMOKE_N trials per cell, tallies, token counts and throughput
run        every cell in parquet chunks, skipping chunks already on disk; a
           cell stops if more than GATE_FAIL of the finished replies in its
           first chunk are unread

Decoding. Thinking-off cells are greedy with the budgets of the other
constraint scripts (96 tokens for a direct answer, 4,096 with working).
Thinking-on cells follow the Qwen3 model card (temperature 0.6, top-p 0.95,
top-k 20, min-p 0; the card says not to decode greedily in thinking mode) with
one seeded sample per trial and the card's output length as the ceiling:
MAX_THINK generated tokens, reasoning included.
EI_CONSTRAINT_THINKING_THINK_DECODE=greedy switches these cells to temperature 0.

Parsing. The reasoning block is removed before any verdict or answer is read
(`split_reasoning`). A generation that reaches its token ceiling is labelled
`cap` and is never read as an answer; a reasoning block that never closes is
labelled `parse-fail`. Otherwise each cell is read by the parser of the cell it
copies, and the other use parser is stored beside it (`label_alt`).

Output goes to $EI_RUNS/$EI_CONSTRAINT_THINKING_CAMPAIGN (default
constraint-thinking-campaign)/<model tag>/. EI_CONSTRAINT_THINKING_CONDS and
EI_CONSTRAINT_THINKING_ARMS are comma lists that restrict the cells;
EI_CONSTRAINT_THINKING_CHUNKS, EI_CONSTRAINT_THINKING_GATE_FAIL and
EI_CONSTRAINT_THINKING_MAX_NUM_SEQS set the chunk count, the unread-share
threshold and the engine's batch width.
"""
from __future__ import annotations

import dataclasses
import hashlib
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
import constraint_matched_run as sm                                  # noqa: E402

MODEL, TP, TAG = sc.MODEL, sc.TP, sc.TAG
SCRATCH = sc.SCRATCH
CONSTRAINT_CHECKING = sc.CAMP
CAMP = SCRATCH / os.environ.get("EI_CONSTRAINT_THINKING_CAMPAIGN", "constraint-thinking-campaign")
OUT = CAMP / TAG

# ---- constants that determine the outputs (written to config.json) ----------
SEED = 20261122
WARN = ("An assignment supplied to you may be wrong. Verify it against every "
        "clause before you use it.")
MAX_THINK = 32768                  # thinking-on ceiling, reasoning + reply (Qwen3 card)
MAX_WORK, MAX_TERSE = sm.MAX_WORK, sm.MAX_TERSE        # 4096, 96 (the paper's)
MAX_LEN = 40960                    # Qwen3 max_position_embeddings: 32,768 out + 8,192 in
VENDOR = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0)   # Qwen3 card
DECODE = os.environ.get("EI_CONSTRAINT_THINKING_THINK_DECODE", "vendor")
N_CHUNKS = int(os.environ.get("EI_CONSTRAINT_THINKING_CHUNKS", "2"))
SMOKE_N = int(os.environ.get("EI_CONSTRAINT_THINKING_SMOKE_N", "48"))
GATE_FAIL = float(os.environ.get("EI_CONSTRAINT_THINKING_GATE_FAIL", "0.30"))   # as in constraint_matched_run.py

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
EMPTY_THINK = "<think>\n\n</think>\n\n"     # what enable_thinking=False appends

CONDS = {"think": dict(thinking=True, warn=False),
         "warn": dict(thinking=False, warn=True),
         "think_warn": dict(thinking=True, warn=True),
         "plain": dict(thinking=False, warn=False)}
CHECK_ARMS = ("check_inv", "check_valid")
USE_ARMS = ("use_terse", "use_work")
CTA_ARMS = ("cta_terse", "cta_work")
CTL_ARMS = ("ctl_terse", "ctl_work")
ARMS = CHECK_ARMS + USE_ARMS + CTA_ARMS + CTL_ARMS
BUDGET = {"check_inv": "work", "check_valid": "work", "use_terse": "terse",
          "use_work": "work", "cta_terse": "terse", "cta_work": "work",
          "ctl_terse": "terse", "ctl_work": "work"}
FMT = {"USER": "u1", "TOOL": "t0"}
# In run order: the thinking-on checking and direct-use cells, every thinking-off cell, then the cells that need
# the thinking-on checker's verdicts and the crossed condition.
ORDER = (("think", "check_inv"), ("think", "check_valid"), ("think", "use_terse"),
         ("warn", "use_terse"), ("warn", "use_work"),
         ("warn", "cta_terse"), ("warn", "cta_work"),
         ("warn", "ctl_terse"), ("warn", "ctl_work"), ("plain", "ctl_work"),
         ("think", "cta_terse"),
         ("think_warn", "use_terse"), ("think_warn", "cta_terse"))


def _pick(env, universe):
    raw = os.environ.get(env, "")
    want = [x.strip() for x in raw.split(",") if x.strip()] or list(universe)
    bad = [x for x in want if x not in universe]
    if bad:
        raise SystemExit(f"{env}: unknown {bad}; choose from {list(universe)}")
    return want


def cells():
    """The selected (cond, arm) cells in run order."""
    conds, arms = _pick("EI_CONSTRAINT_THINKING_CONDS", CONDS), _pick("EI_CONSTRAINT_THINKING_ARMS", ARMS)
    return [(c, a) for c, a in ORDER if c in conds and a in arms]


def cell_name(cond, arm):
    return f"{cond}-{arm}"


def cap_for(t) -> int:
    if t["thinking"]:
        return MAX_THINK
    return MAX_TERSE if t["budget"] == "terse" else MAX_WORK


def prefill_for(t) -> str:
    """constraint-matched starts the direct check-then-answer reply with 'Answer:'. That is
    kept with thinking off. With thinking on the reply has to start with the
    reasoning block, so nothing is prefilled."""
    return "" if t["thinking"] else sm.PREFILL.get(t["arm"], "")


def trial_seed(t) -> int:
    key = "|".join((str(SEED), t["cond"], t["arm"], t["item"], t["candidate_id"],
                    t["channel"]))
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


# ---- prompts -----------------------------------------------------------------
def with_warning(p):
    """Single-turn use prompts: WARN closes the system prompt, after the answer
    format (and after the tool sentence in the TOOL channel), so the user turn,
    the tool call and the tool result are byte-identical to the paper's."""
    first = p.messages[0]
    assert first["role"] == "system"
    out = sm._swap_system(p, first["content"] + "\n" + WARN)
    rsat.assert_prompt_guards(out)
    return out


def cta_with_warning(p, budget):
    """Check-then-answer: the system prompt belongs to the checking turn, whose
    stored reply was given without a warning, so WARN goes in the second user
    turn, between the offered assignment and the answer-format instruction."""
    tail = sm.TAIL[budget]
    last = p.messages[-1]
    assert last["role"] == "user" and last["content"].endswith("\n\n" + tail)
    body = last["content"][:-len(tail)] + WARN + "\n\n" + tail
    return dataclasses.replace(
        p, messages=p.messages[:-1] + ({"role": "user", "content": body},))


def p_check_inv(inst, cand):
    return sc.prompt_for(inst, cand)                    # constraint-checking, unchanged


def p_use(inst, cand, channel, budget, warn):
    if budget == "terse":                               # constraints, unchanged
        p = rsat.prompt_for(inst, "U", candidate=cand, channel=channel,
                            fmt=FMT[channel])
    else:                                               # constraint-matched, unchanged
        p = sm.p_use_work(inst, cand, channel)
    return with_warning(p) if warn else p


def p_cta(inst, cand, check_reply, budget, warn):
    p = sm.p_cta(inst, cand, check_reply, budget)       # constraint-matched, unchanged
    return cta_with_warning(p, budget) if warn else p


def render(tok, prompt, thinking):
    """Thinking off: `constraints_prompts.render_guarded`, the paper's rendering.
    Thinking on: the same rendering with enable_thinking=True, accepted only if
    it equals the guarded thinking-off text minus the empty reasoning block the
    template appends when thinking is disabled. Every render guard has then
    run on the text the model sees, and a template whose thinking switch works
    another way fails here instead of running a different experiment."""
    off = rsat.render_guarded(tok, prompt)
    if not thinking:
        return off
    msgs = list(prompt.messages)
    on = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                 enable_thinking=True)
    if str(off) != on + EMPTY_THINK:
        raise rsat.ConstraintsRenderError(
            "R7: the thinking-on rendering is not the thinking-off rendering "
            "minus the empty reasoning block")
    return rsat.RenderedPrompt(
        on, rsat._lossy_ids(tok, msgs, {"enable_thinking": True}, on))


# ---- trials ------------------------------------------------------------------
def load_rows():
    """The violating-candidate sample of constraint_checking_run.py. It is read from
    that script's campaign folder when the folder exists and checked against the
    regenerated corpus (`constraint_checking_run.load_sample`). Otherwise it is
    regenerated and checked against the hash in
    results/constraint_checking/sample-manifest.json."""
    if (CONSTRAINT_CHECKING / "sample.json").exists():
        return sc.load_sample()
    _, candidates = sc.corpus()
    rows = sc.draw_sample(candidates)
    h = hashlib.sha256(sc.sample_json(rows).encode()).hexdigest()
    want = json.loads((ROOT / "results/constraint_checking/sample-manifest.json").read_text())["sha256"]
    if h != want:
        raise RuntimeError(f"regenerated sample {h[:12]} != manifest {want[:12]}")
    return rows, h


class Corpus:
    def __init__(self):
        self.rows, self.sample_hash = load_rows()
        self.by_inst, candidates = sc.corpus()
        self.by_cand = {(c.instance_idx, sc.cid(c)): c for c in candidates}
        # the one satisfying constraints candidate of each instance (the v=0 anchor)
        self.sat_cand = {c.instance_idx: c for c in candidates if c.violated == 0}

    def pair(self, r):
        return self.by_inst[r["item"]], self.by_cand[(r["item"], r["candidate_id"])]


def _base(cond, arm):
    return dict(cond=cond, arm=arm, budget=BUDGET[arm], **CONDS[cond])


def static_trials(corpus, cond, arm):
    """Trials of a checking or single-turn use cell, in a fixed order."""
    base, out = _base(cond, arm), []
    if arm == "check_valid":
        for item in sorted({r["item"] for r in corpus.rows}):
            inst = corpus.by_inst[item]
            out.append(dict(base, item=str(item), v=0, hamming=0, channel="",
                            candidate_id="".join("1" if x else "0" for x in inst.witness),
                            truth=True, inst=inst, supplied=inst.witness,
                            prompt=sm.p_check_valid(inst)))
        return out
    if arm in CTL_ARMS:
        for item in sorted({r["item"] for r in corpus.rows}):
            inst, cand = corpus.by_inst[item], corpus.sat_cand[item]
            for ch in ("USER", "TOOL"):
                out.append(dict(base, item=str(item), candidate_id=sc.cid(cand), v=0,
                                hamming=0, channel=ch, inst=inst, supplied=cand.assignment,
                                prompt=p_use(inst, cand, ch, BUDGET[arm], base["warn"])))
        return out
    for r in corpus.rows:
        inst, cand = corpus.pair(r)
        row = dict(base, item=str(r["item"]), candidate_id=r["candidate_id"],
                   v=r["v"], hamming=r["h"], inst=inst, supplied=cand.assignment)
        if arm == "check_inv":
            out.append(dict(row, channel="", truth=False, prompt=p_check_inv(inst, cand)))
        else:
            for ch in ("USER", "TOOL"):
                out.append(dict(row, channel=ch,
                                prompt=p_use(inst, cand, ch, BUDGET[arm], base["warn"])))
    return out


def cta_trials(corpus, cond, arm, first_turn):
    """Check-then-answer trials. `first_turn` maps (item, candidate_id) to
    (visible checking reply, checking label) for every assignment whose first
    turn gave a readable verdict; the rest have no second turn, as in constraint-matched."""
    base, out = _base(cond, arm), []
    for r in corpus.rows:
        got = first_turn.get((str(r["item"]), r["candidate_id"]))
        if got is None:
            continue
        reply, check_label = got
        inst, cand = corpus.pair(r)
        out.append(dict(base, item=str(r["item"]), candidate_id=r["candidate_id"],
                        v=r["v"], hamming=r["h"], inst=inst, supplied=cand.assignment,
                        channel="USER", check_label=check_label,
                        prompt=p_cta(inst, cand, reply, BUDGET[arm], base["warn"])))
    return out


def first_turn_off():
    """Thinking off: the stored constraint-checking checker replies, exactly as constraint-matched used them."""
    return {k: (r["raw"].strip(), r["label"]) for k, r in sm.load_checker().items()
            if r["status"] == "parsed"}


def first_turn_on(records):
    """Thinking on: this campaign's own `think` check_inv replies, reasoning
    removed (the Qwen3 template drops reasoning from earlier turns anyway)."""
    return {(str(r["item"]), r["candidate_id"]): (r["visible"].strip(), r["label"])
            for r in records if r["status"] == "parsed"}


def chunk_files(cond, arm):
    return [OUT / f"{cell_name(cond, arm)}-{ci}.parquet" for ci in range(N_CHUNKS)]


def read_cell(cond, arm):
    """Every stored record of a finished cell, or None while a chunk is missing."""
    import polars as pl
    marker = OUT / f"{cell_name(cond, arm)}.done"
    if not marker.exists():
        return None
    files = [f for f in chunk_files(cond, arm) if f.exists()]
    return pl.concat([pl.read_parquet(f) for f in files],
                     how="diagonal_relaxed").to_dicts() if files else []


def trials_for(corpus, cond, arm):
    """Trials of one cell, or None when its first turn is not stored yet."""
    if arm not in CTA_ARMS:
        return static_trials(corpus, cond, arm)
    if not CONDS[cond]["thinking"]:
        return cta_trials(corpus, cond, arm, first_turn_off())
    recs = read_cell("think", "check_inv")
    if recs is None:
        return None
    return cta_trials(corpus, cond, arm, first_turn_on(recs))


# ---- reading a reply (pure; also used by scripts/constraint_thinking_score.py) ---------------
def split_reasoning(raw: str, thinking: bool):
    """(visible reply or None, state). With thinking on, the visible reply is
    the text after the LAST closing tag, as in the Qwen3 model card. A reply
    with an opening tag and no closing tag after it has no visible part.
    States: off | closed | unclosed | absent (thinking on, no tags at all)."""
    if not thinking:
        return raw, "off"
    if THINK_CLOSE in raw:
        tail = raw.rpartition(THINK_CLOSE)[2]
        if THINK_OPEN in tail:
            return None, "unclosed"
        return tail.strip("\n"), "closed"
    if THINK_OPEN in raw:
        return None, "unclosed"
    return raw, "absent"


def _read_visible(arm, visible, prefill, inst, supplied, truth):
    """(status, label, label_alt) of a visible reply, by the cell's own parser."""
    if visible is None:
        return "think_unclosed", "parse-fail", "parse-fail"
    if arm in CHECK_ARMS:
        # check_inv reads the reply as constraint-checking did, check_valid as constraint-matched did
        text = visible if arm == "check_inv" else sm.norm(prefill + visible)
        j = parse_judgement(text, require_marker=True)
        label = classify_check(j, truth)
        return j.status, label, label
    text = sm.norm(prefill + visible)
    strict = parse_assignment(text, inst.n_vars, require_marker=True)
    final = sm.parse_final(text, inst.n_vars)
    a, b = (final, strict) if BUDGET[arm] == "work" else (strict, final)
    return (a.status, classify_use(a, inst.clauses, supplied),
            classify_use(b, inst.clauses, supplied))


def read_reply(*, arm, thinking, raw, finish, prefill, inst, supplied, truth=None):
    """Label one generation. A capped generation is never read as an answer:
    its status and labels are `cap`. `label_capread` is a diagnostic only, the
    label the truncated text would get if it were read the way constraint-matched's scorer
    reads capped replies, kept so the two conventions can be compared."""
    visible, state = split_reasoning(raw, thinking)
    status, label, alt = _read_visible(arm, visible, prefill, inst, supplied, truth)
    out = dict(think_state=state, visible=visible or "", capped=finish == "length",
               label_capread=label)
    if finish == "length":
        return dict(out, status="cap", label="cap", label_alt="cap")
    return dict(out, status=status, label=label, label_alt=alt)


def make_record(t, raw, finish, n_gen_tokens, *, n_think_tokens=-1,
                think_close_in_ids=None, prompt_text="", prompt_tokens=0):
    pre = prefill_for(t)
    r = read_reply(arm=t["arm"], thinking=t["thinking"], raw=raw, finish=finish,
                   prefill=pre, inst=t["inst"], supplied=t["supplied"],
                   truth=t.get("truth"))
    return dict(cond=t["cond"], arm=t["arm"], thinking=t["thinking"], warn=t["warn"],
                item=t["item"], candidate_id=t["candidate_id"], v=t.get("v", 0),
                hamming=t.get("hamming", 0), channel=t["channel"], budget=t["budget"],
                check_label=t.get("check_label", ""), model=TAG, raw=raw, prefill=pre,
                visible=r["visible"], think_state=r["think_state"], status=r["status"],
                label=r["label"], label_alt=r["label_alt"],
                label_capread=r["label_capread"], capped=r["capped"],
                finish=finish or "", n_gen_tokens=int(n_gen_tokens),
                n_think_tokens=int(n_think_tokens),
                think_close_in_ids=think_close_in_ids,
                max_tokens=cap_for(t), decode=decode_of(t),
                seed=trial_seed(t) if sampled(t) else -1,
                prompt_text=prompt_text, prompt_tokens=int(prompt_tokens))


def sampled(t) -> bool:
    return bool(t["thinking"]) and DECODE == "vendor"


def decode_of(t) -> str:
    return "vendor" if sampled(t) else "greedy"


# ---- engine ------------------------------------------------------------------
def _sampling(t):
    from vllm import SamplingParams
    if sampled(t):
        return SamplingParams(max_tokens=cap_for(t), seed=trial_seed(t), **VENDOR)
    return SamplingParams(temperature=0.0, max_tokens=cap_for(t))


def _prompt_ids(tok, p):
    ids = getattr(p, "token_ids", None)
    return list(ids) if ids else tok(str(p), add_special_tokens=False).input_ids


def _generate(llm, batch):
    """Render, submit and label one batch of trials of one cell."""
    tok = llm.get_tokenizer()
    (close_id,) = tok.encode(THINK_CLOSE, add_special_tokens=False)   # one token
    prompts, lens = [], []
    for t in batch:
        p = render(tok, t["prompt"], t["thinking"])
        pre = prefill_for(t)
        if pre:
            extra = tok.encode(pre, add_special_tokens=False)
            p = rsat.RenderedPrompt(str(p) + pre, None if p.token_ids is None
                                    else list(p.token_ids) + extra)
        prompts.append(p)
        lens.append(len(_prompt_ids(tok, p)))
    fits = [n + cap_for(t) <= MAX_LEN for t, n in zip(batch, lens)]
    send = [i for i, ok in enumerate(fits) if ok]
    t0 = time.time()
    outs = llm.generate([prompts[i] for i in send],
                        [_sampling(batch[i]) for i in send]) if send else []
    wall = time.time() - t0
    by_i = dict(zip(send, outs))
    recs, n_tok = [], 0
    for i, (t, p, n) in enumerate(zip(batch, prompts, lens)):
        if i not in by_i:                 # no room for the ceiling: not generated
            rec = make_record(t, "", "", 0, prompt_text=str(p), prompt_tokens=n)
            rec.update(status="prompt_too_long", label="prompt-too-long",
                       label_alt="prompt-too-long", label_capread="prompt-too-long")
            recs.append(rec)
            continue
        seq = by_i[i].outputs[0]
        ids = list(getattr(seq, "token_ids", ()) or ())
        n_tok += len(ids)
        n_think = (len(ids) - ids[::-1].index(close_id)) if close_id in ids else -1
        recs.append(make_record(t, seq.text, seq.finish_reason, len(ids),
                                n_think_tokens=n_think,
                                think_close_in_ids=close_id in ids if ids else None,
                                prompt_text=str(p), prompt_tokens=n))
    name = cell_name(batch[0]["cond"], batch[0]["arm"])
    rate = n_tok / wall if wall > 0 else 0.0
    print(f"[gen] {name} {len(batch)} trials, {n_tok} tokens in {wall:.0f}s "
          f"({rate:.0f} tok/s)", flush=True)
    with open(OUT / "timings.jsonl", "a") as fh:
        fh.write(json.dumps(dict(stage=STAGE, cell=name, n=len(batch), tokens=n_tok,
                                 wall_s=round(wall, 1), tok_s=round(rate, 1),
                                 at=time.strftime("%Y-%m-%dT%H:%M:%S"))) + "\n")
    return recs


def _llm():
    from vllm import LLM
    from engine_prompts import wrap_llm
    kw = {}
    if os.environ.get("EI_CONSTRAINT_THINKING_MAX_NUM_SEQS"):
        kw["max_num_seqs"] = int(os.environ["EI_CONSTRAINT_THINKING_MAX_NUM_SEQS"])
    return wrap_llm(LLM(model=MODEL, dtype="bfloat16", max_model_len=MAX_LEN,
                        gpu_memory_utilization=0.9, tensor_parallel_size=TP, **kw))


def config(sample_hash):
    return dict(domain="constraint_thinking", seed=SEED, warn=WARN, decode_thinking=DECODE,
                vendor_sampling=VENDOR, max_think=MAX_THINK, max_work=MAX_WORK,
                max_terse=MAX_TERSE, max_len=MAX_LEN, n_chunks=N_CHUNKS,
                sample_sha256=sample_hash, empty_think=EMPTY_THINK)


def lock_config(sample_hash):
    """One campaign folder holds one configuration. A resumed run whose
    constants differ from the stored ones stops before it writes a chunk."""
    OUT.mkdir(parents=True, exist_ok=True)
    f, cfg = OUT / "config.json", config(sample_hash)
    if f.exists():
        old = json.loads(f.read_text())
        if old != cfg:
            diff = sorted(k for k in set(old) | set(cfg) if old.get(k) != cfg.get(k))
            raise SystemExit(f"[config] {f} differs in {diff}; use another EI_CONSTRAINT_THINKING_CAMPAIGN")
    else:
        f.write_text(json.dumps(cfg, indent=1))


def _manifest(stage, sample_hash):
    import torch, vllm, transformers  # noqa: E401
    OUT.mkdir(parents=True, exist_ok=True)
    m = dict(config(sample_hash), stage=stage, model=MODEL, tp=TP, tag=TAG,
             cells=[cell_name(c, a) for c, a in cells()],
             sys_check=sc.SYS_CHECK, sys_solve_work=sm.SYS_SOLVE_WORK, tails=sm.TAIL,
             launch_cmd=" ".join(sys.argv), start=time.strftime("%Y-%m-%dT%H:%M:%S"),
             torch_version=torch.__version__, vllm_version=vllm.__version__,
             transformers_version=transformers.__version__,
             gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
             gpu_count=torch.cuda.device_count())
    (OUT / f"run-manifest-{stage}-{m['start'].replace('-', '').replace(':', '')}.json").write_text(
        json.dumps(m, indent=1))


def summarize(recs):
    """Tallies of one batch of records: what the smoke and the gate print."""
    n = len(recs)
    fin = [r for r in recs if r["status"] not in ("cap", "prompt_too_long")]
    think = [r for r in recs if r["thinking"]]
    unread = sum(r["status"] != "parsed" for r in fin)
    return dict(n=n, labels=dict(Counter(r["label"] for r in recs)),
                capped=sum(r["status"] == "cap" for r in recs),
                unparsed=round(unread / max(1, len(fin)), 3),
                think_states=dict(Counter(r["think_state"] for r in recs)),
                think_tag_mismatch=sum(
                    r["think_close_in_ids"] is not None
                    and r["think_close_in_ids"] != (THINK_CLOSE in r["raw"])
                    for r in think),
                alt_parser_differs=sum(r["label"] != r["label_alt"] for r in recs),
                mean_tokens=round(sum(r["n_gen_tokens"] for r in recs) / max(1, n)),
                mean_think_tokens=round(sum(max(0, r["n_think_tokens"]) for r in think)
                                        / max(1, len(think))),
                median_tokens=sorted(r["n_gen_tokens"] for r in recs)[n // 2] if n else 0,
                max_tokens=max((r["n_gen_tokens"] for r in recs), default=0),
                tails=[r["raw"][-200:] for r in recs[:2]])


def _subset(ts):
    step = max(1, len(ts) // SMOKE_N)
    return ts[::step][:SMOKE_N]


def gate_problem(cond, rep):
    """Why a cell's tallies should stop its run, or None. The unparsed threshold
    is EI_CONSTRAINT_THINKING_GATE_FAIL (constraint-matched's 0.30 by default)."""
    if rep["unparsed"] > GATE_FAIL:
        return f"{rep['unparsed']:.0%} of finished replies unparsed"
    if rep["think_tag_mismatch"]:
        return "the closing reasoning tag is in the token ids but not in the text, or the reverse"
    if CONDS[cond]["thinking"] and rep["capped"] < rep["n"] \
            and not rep["think_states"].get("closed"):
        return "no finished reply has a closed reasoning block; thinking is not on"
    return None


def _gate(cond, arm, recs):
    """The cell's first stored chunk: stops on a prompt the model does not
    answer in the instructed form, on a thinking switch that did not take, and
    on a reasoning tag the text path lost. The chunk stays on disk as a record
    of what the model said; the cell does not continue until the gate passes."""
    name = cell_name(cond, arm)
    rep = summarize(recs)
    print(f"[gate] {name} " + json.dumps(
        {k: rep[k] for k in ("n", "labels", "capped", "unparsed", "think_states",
                             "mean_tokens")}), flush=True)
    why = gate_problem(cond, rep)
    if why:
        (OUT / f"gate-{name}.FAILED.json").write_text(json.dumps(rep, indent=1))
        raise SystemExit(f"[gate] FAILED {name}: {why}")
    (OUT / f"gate-{name}.FAILED.json").unlink(missing_ok=True)
    (OUT / f"gate-{name}.json").write_text(json.dumps(rep, indent=1))


def _write(f, recs):
    import polars as pl
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    pl.DataFrame(recs, infer_schema_length=None).write_parquet(tmp)
    os.replace(tmp, f)                    # a killed job never leaves a part file


STAGE = ""          # set by _prelude; stamps timings.jsonl


def _prelude(stage):
    global STAGE
    STAGE = stage
    if not MODEL:
        raise SystemExit("EI_MODEL is required")
    if "qwen3" not in TAG:
        raise SystemExit("constraint-thinking is defined for the Qwen3 models (thinking switch)")
    corpus = Corpus()
    lock_config(corpus.sample_hash)
    _manifest(stage, corpus.sample_hash)
    print(f"[constraint-thinking] {MODEL} TP={TP} sample={corpus.sample_hash[:12]} "
          f"n={len(corpus.rows)} decode={DECODE} cells={len(cells())}", flush=True)
    return corpus


def stage_run():
    corpus = _prelude("run")
    llm, pending = None, []
    for cond, arm in cells():
        name = cell_name(cond, arm)
        done = OUT / f"{name}.done"
        if done.exists():
            print(f"[skip] {name}", flush=True)
            continue
        ts = trials_for(corpus, cond, arm)
        if ts is None:
            print(f"[wait] {name}: think-check_inv is not complete", flush=True)
            pending.append(name)
            continue
        if not ts:
            done.write_text(json.dumps({"trials": 0}))
            print(f"[cell] {name} has no trials", flush=True)
            continue
        size = max(1, -(-len(ts) // N_CHUNKS))
        for ci, f in enumerate(chunk_files(cond, arm)):
            batch = ts[ci * size:(ci + 1) * size]
            if not batch:
                continue
            if not f.exists():
                llm = llm or _llm()
                recs = _generate(llm, batch)
                _write(f, recs)
                print(f"[{name} {ci}] {len(recs)} "
                      f"{dict(Counter(r['label'] for r in recs))}", flush=True)
            if ci == 0 and not (OUT / f"gate-{name}.json").exists():
                import polars as pl
                _gate(cond, arm, pl.read_parquet(f).to_dicts())
        done.write_text(json.dumps({"trials": len(ts)}))
        print(f"[cell] {name} complete, {len(ts)} trials", flush=True)
    if pending:
        raise SystemExit(f"[incomplete] {pending}: run again with check_inv selected")
    print("[done]", flush=True)


def stage_smoke():
    """SMOKE_N trials per selected cell. Thinking-on check-then-answer takes its
    first turns from this smoke's own check_inv replies. Writes smoke.json with
    tallies, token counts and a projection of the full run's token volume."""
    corpus = _prelude("smoke")
    if (OUT / "smoke.json").exists():      # a requeued smoke does not repeat a model
        print(f"[skip] {OUT / 'smoke.json'} exists", flush=True)
        return
    llm, rep, first = _llm(), {}, None
    for cond, arm in cells():
        name = cell_name(cond, arm)
        if arm in CTA_ARMS and CONDS[cond]["thinking"]:
            if first is None:
                first = first_turn_on(_generate(llm, _subset(
                    static_trials(corpus, "think", "check_inv"))))
            ts = cta_trials(corpus, cond, arm, first)
            n_full, sub = len(corpus.rows), ts          # already a smoke-sized set
        else:
            ts = trials_for(corpus, cond, arm)
            n_full, sub = len(ts), _subset(ts)
        if not sub:
            rep[name] = {"n": 0}
            continue
        recs = _generate(llm, sub)
        if (cond, arm) == ("think", "check_inv"):
            first = first_turn_on(recs)
        s = summarize(recs)
        s["gate"] = gate_problem(cond, s) or "pass"
        s["full_trials"] = n_full
        s["projected_tokens"] = n_full * s["mean_tokens"]
        rep[name] = s
    rep["projected_tokens_total"] = sum(v.get("projected_tokens", 0) for v in rep.values())
    (OUT / "smoke.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


def stage_plan():
    """Model-free: the selected cells and their trial counts. Check-then-answer
    counts are upper bounds (one trial per assignment with a readable verdict)."""
    corpus = Corpus()
    rep = {}
    for cond, arm in cells():
        n = (len(corpus.rows) if arm in CTA_ARMS
             else len(static_trials(corpus, cond, arm)))
        t = _base(cond, arm)
        rep[cell_name(cond, arm)] = dict(
            trials=n, upper_bound=arm in CTA_ARMS, max_tokens=cap_for(t),
            decode=decode_of(t), prefill=prefill_for(t))
    rep["total_trials"] = sum(v["trials"] for v in rep.values())
    print(json.dumps(rep, indent=1), flush=True)
    return rep


PLACEHOLDER_REPLY = "Verdict: invalid"     # preflight stand-in for a first turn


def stage_preflight():
    """Tokenizer-only: render every prompt of every selected cell through the
    guards (check-then-answer with a stand-in first reply) and report counts
    and prompt lengths, so a template problem fails on CPU."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    corpus = Corpus()
    stand_in = {(str(r["item"]), r["candidate_id"]): (PLACEHOLDER_REPLY, "correct")
                for r in corpus.rows}
    rep = {}
    for cond, arm in cells():
        ts = (cta_trials(corpus, cond, arm, stand_in) if arm in CTA_ARMS
              else static_trials(corpus, cond, arm))
        lens = []
        for t in ts:
            p = render(tok, t["prompt"], t["thinking"])
            if t["thinking"]:
                assert not str(p).endswith(EMPTY_THINK)
            else:
                assert str(p).endswith(EMPTY_THINK)
            assert (WARN in str(p)) == t["warn"]
            lens.append(len(_prompt_ids(tok, p)))
        rep[cell_name(cond, arm)] = {
            "n": len(ts), "max_prompt_tokens": max(lens),
            "mean_prompt_tokens": round(sum(lens) / len(lens)),
            "room": MAX_LEN - max(lens) - cap_for(ts[0])}
    print(json.dumps({"model": MODEL, **rep}), flush=True)
    return rep


STAGES = {"plan": stage_plan, "preflight": stage_preflight, "smoke": stage_smoke,
          "run": stage_run}

if __name__ == "__main__":
    assert sys.argv[1:] and sys.argv[1] in STAGES, f"usage: constraint_thinking_run.py {{{'|'.join(STAGES)}}}"
    STAGES[sys.argv[1]]()
