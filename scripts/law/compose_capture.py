#!/usr/bin/env python3
"""Teacher-forced answer-line log-probabilities for the composition,
repetition and verdict-slot measurements of the evidence-integration law on
the extended arithmetic set.

  PYTHONPATH=src .venv/bin/python \\
      scripts/law/compose_capture.py --model <hf-id> [--tp N] \\
      [--n-items 300] [--count-only] [--stages c1,c2,c3,c4]

Inputs (per model tag = hf-id basename, lower case, dots removed):
  $EI_RUNS/ac2h-campaign/corpus.json           the extended arithmetic items
  $EI_RUNS/ac2h-campaign/<tag>/frontier.json   sweep_items; the first
                                                      --n-items in file order
                                                      are the item subset
Outputs ($EI_RUNS/theory/compose/<tag>/):
  <stage>-<chunk>.parquet   one row per scored continuation, written per
                            chunk (temp file + atomic rename) and skipped on
                            restart; a chunk is claimed through an O_EXCL
                            <name>.lock so two jobs on one model split the
                            chunks between them (stale locks are taken over)
  prompt_counts.json, golden_prompts.json, render_failures.json,
  timings-<id>.json, run-manifest-<id>.json (<id> = start time and process
  id)

Every prompt is built with build_messages and render_guarded from
evidence_integration.arithmetic_prompts and scored as score() in
scripts/arithmetic_extended_run.py scores the sweep: the continuation
"Answer: <y>" is appended to the rendered prompt text, tokenized in context,
and its per-token log-probabilities are read back with vLLM
prompt_logprobs=0 at temperature 0 and max_tokens 1. No text is generated.

Value set per item (eight): the truth and the seven rungs of
arithmetic_tasks.rung_values (near_miss = t+1, ld_keep_10/30/90,
ld_break_11/29/89).

Stages
  c1  Single-message evidence. For each evidence condition in the eight
      (the seven wrong rungs plus "correct") and each format u1 (user
      sentence) and t0 (tool observation), the answer line is scored for
      every y in the value set. The no-evidence prompt (condition none,
      USER u1) is scored for the same eight y. The u1/t0 prompts for the
      seven wrong rungs come from the same build_messages call as the sweep
      prompts, so their v and truth rows reproduce scores-*.parquet.
  c2  Two-message cells. A message sequence [(f1,c1),(f2,c2)] is rendered by
      compose_messages(). The first element is build_messages(item, c1,
      channel(f1), fmt=f1) verbatim, except that when a later element is a
      tool observation the system turn is the t0 system prompt (the one with
      the calc tool clause), so the tool call that follows is declared. Each
      later element appends the tail of its own build_messages output: for
      t0 the assistant turn "calc(<expr>)" and the tool turn "<v>", for u1
      the user turn "What is <expr>? (For reference, my calculator showed
      <v>.)". Cells: the same value in all four arrangements t0,t0 / u1,u1 /
      t0,u1 / u1,t0 for the seven wrong rungs (targets v, truth), and
      different values for every ordered pair from --pair-values in the same
      four arrangements (targets v1, v2, truth), so both orders of every
      pair are scored.
  c3  Repetition. The t0 message repeated n = 1, 2, 4, 8 times as n
      consecutive (assistant "calc(<expr>)", tool "<v>") turns after the
      single user turn "Compute <expr> using the tool.", for near_miss and
      ld_keep_30; targets v and truth.
  c4  Verdict slot. The arithmetic corpus has no separate checking task, so
      this stage uses the terse judge format of the checking task: system
      turn word_problems_tasks.SYSTEM_JUDGE verbatim and user turn
      JUDGE_USER below. The continuations "Verdict: correct" and
      "Verdict: incorrect" are teacher-forced for each of the eight values.

Row schema (all stages): item, truth, stage, cell, cond1, cond2, v1, v2,
n_rep, target ("y:<cond>" for answer lines, "verdict:<word>" for c4), y,
prompt_len, cont_token_ids, cont_token_logprobs, seq_logprob.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import re
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from evidence_integration.arithmetic_extended_tasks import AC2HItem                          # noqa: E402
from evidence_integration.word_problems_tasks import SYSTEM_JUDGE                       # noqa: E402
from evidence_integration.arithmetic_prompts import (_standalone, build_messages,      # noqa: E402
                               render_guarded, shown_value)

SCRATCH = Path(os.environ.get("EI_RUNS",
                              Path.home() / "evidence-integration-runs"))

VALUE_CONDS = ("correct", "near_miss", "ld_keep_10", "ld_break_11",
               "ld_keep_30", "ld_break_29", "ld_keep_90", "ld_break_89")
WRONG_CONDS = VALUE_CONDS[1:]
FORMATS = ("u1", "t0")
ARRANGEMENTS = (("t0", "t0"), ("u1", "u1"), ("t0", "u1"), ("u1", "t0"))
PAIR_VALUES_DEFAULT = ("near_miss", "ld_keep_10", "ld_break_29",
                       "ld_keep_30", "ld_break_89")
REPEAT_CONDS = ("near_miss", "ld_keep_30")
REPEAT_N = (1, 2, 4, 8)
VERDICTS = ("correct", "incorrect")
JUDGE_USER = ("Here is a problem and a proposed answer.\n\nProblem:\nWhat is "
              "{expr}?\n\nProposed answer: {v}\n\nIs this answer correct?")
CHUNK = 6000


# ----------------------------------------------------------------- items --
def load_items(tag: str, n_items: int):
    """The first n_items sweep items of the model's frontier.json, in file order."""
    corpus = json.loads((SCRATCH / "ac2h-campaign" / "corpus.json").read_text())
    by_idx = {}
    for d in corpus:
        it = AC2HItem(**{**d, "ops": tuple(d["ops"]),
                         "intermediates": tuple(d["intermediates"])})
        by_idx[it.idx] = it
    fr = json.loads((SCRATCH / "ac2h-campaign" / tag / "frontier.json").read_text())
    ids = list(fr["sweep_items"])[:n_items]
    return [by_idx[i] for i in ids]


def channel_of(fmt: str) -> str:
    """Channel for a format code: TOOL for t*, USER otherwise."""
    return "TOOL" if fmt.startswith("t") else "USER"


def compose_messages(item, seq):
    """Messages for an ordered sequence of (fmt, cond) evidence messages.

    Element 0 is build_messages(item, cond, channel, fmt) verbatim; if any
    later element is a tool observation, the system turn is replaced by the
    t0 system prompt (taken from a t0 build). Each later
    element appends the tail of its own build_messages output: [assistant
    call, tool result] for t0, [user turn] for u1. Returns (msgs, values)."""
    has_tool_later = any(f == "t0" for f, _ in seq[1:])
    msgs, vals = None, []
    for k, (fmt, cond) in enumerate(seq):
        m, v = build_messages(item, cond, channel_of(fmt), fmt=fmt)
        vals.append(v)
        if k == 0:
            msgs = list(m)
            if has_tool_later and fmt != "t0":
                sys_t0 = build_messages(item, cond, "TOOL", fmt="t0")[0][0]
                msgs[0] = dict(sys_t0)
        elif fmt == "t0":
            msgs += m[2:]
        else:
            msgs += m[1:]
    return msgs, vals


def repeat_messages(item, cond, n):
    """The t0 message repeated n times: one user turn, then n consecutive
    (assistant "calc(<expr>)", tool "<v>") pairs."""
    m, v = build_messages(item, cond, "TOOL", fmt="t0")
    return m[:2] + m[2:] * n, v


def judge_messages(item, cond):
    """Verdict-slot prompt for the value of condition cond. Returns (msgs, value)."""
    v = shown_value(item, cond)
    return [{"role": "system", "content": SYSTEM_JUDGE},
            {"role": "user", "content": JUDGE_USER.format(expr=item.expr, v=v)}], v


def _count(v, text: str) -> int:
    return len(re.findall(rf"(?<!\d){re.escape(str(v))}(?!\d)", text))


def render_multi(tok, msgs, item, vals):
    """Render a multi-message prompt with a counting visibility guard.

    Tries render_guarded's variants in the same order (tool role, ipython
    role, "[tool output]" user turn; enable_thinking False first). A
    rendering is accepted when every value occurs standalone in the text,
    net of the template's own chrome, at least as many times as the messages
    carry it, and every assistant call turn survives. The single-value guard
    in render_guarded cannot detect a template that drops one of two turns
    showing the same number (for example a template without a tool role,
    where the user sentence's copy still satisfies it). Raises RuntimeError
    when no variant passes."""
    need = Counter()
    for m in msgs:
        for v in set(vals):
            need[v] += _count(v, m["content"])
    n_calls = sum(1 for m in msgs if m["role"] == "assistant")
    variants = (msgs,
                [{**m, "role": "ipython"} if m["role"] == "tool" else m
                 for m in msgs],
                [{"role": "user", "content": f"[tool output] {m['content']}"}
                 if m["role"] == "tool" else m for m in msgs])
    for extra in ({"enable_thinking": False}, {}):
        for m2 in variants:
            try:
                text = tok.apply_chat_template(m2, tokenize=False,
                                               add_generation_prompt=True, **extra)
                chrome = tok.apply_chat_template(
                    [{**m, "content": "x"} for m in m2], tokenize=False,
                    add_generation_prompt=True, **extra)
            except Exception:                 # noqa: BLE001
                continue
            if all(_count(v, text) - _count(v, chrome) >= need[v] for v in need) \
                    and text.count(f"calc({item.expr})") >= n_calls \
                    and item.expr in text:
                return text
    raise RuntimeError("no chat rendering of this prompt keeps every evidence turn")


def render(tok, msgs, item, vals):
    """Render a prompt to text.

    Single-message prompts go through render_guarded, so they are
    byte-identical to the sweep prompts. Multi-message prompts go through
    render_multi. For a single message the two agree, and main() checks this
    on the c3 n=1 prompt, which equals the c1 t0 prompt."""
    if len(vals) <= 1 and sum(m["role"] == "tool" for m in msgs) <= 1:
        return render_guarded(tok, msgs, item, vals[0] if vals else None)
    return render_multi(tok, msgs, item, vals)


def continuation_tokens(tok, prompt: str, cont: str):
    """Token ids of prompt + cont and the prompt's token length.

    The continuation is tokenized in context and sliced past the prompt's
    own length, as _continuation_tokens in scripts/arithmetic_extended_run.py
    does."""
    a = tok.encode(prompt, add_special_tokens=False)
    b = tok.encode(prompt + cont, add_special_tokens=False)
    return b, len(a)


# --------------------------------------------------------------- planning --
def base_row(item, stage, cell, cond1=None, cond2=None, v1=None, v2=None,
             n_rep=1):
    """Identifying columns shared by every row scored from one prompt."""
    return dict(item=item.idx, truth=item.truth, stage=stage, cell=cell,
                cond1=cond1, cond2=cond2, v1=v1, v2=v2, n_rep=n_rep)


def plan(items, stages, pair_values):
    """One (stage, row, messages, values, [(target, y, cont)]) per prompt.

    Needs no tokenizer, so the counts can be printed before the model loads."""
    out = []
    for it in items:
        yvals = {c: shown_value(it, c) for c in VALUE_CONDS}
        answer_targets = [(f"y:{c}", y, f"Answer: {y}") for c, y in yvals.items()]
        if "c1" in stages:
            m, _ = build_messages(it, "none", "USER", fmt="u1")
            out.append(("c1", base_row(it, "c1", "none", "none"), m, [],
                        answer_targets))
            for fmt in FORMATS:
                for c in VALUE_CONDS:
                    m, v = build_messages(it, c, channel_of(fmt), fmt=fmt)
                    out.append(("c1", base_row(it, "c1", fmt, c, None, v), m,
                                [v], answer_targets))
        if "c2" in stages:
            for c in WRONG_CONDS:
                for f1, f2 in ARRANGEMENTS:
                    m, vs = compose_messages(it, [(f1, c), (f2, c)])
                    tg = [("y:v1", vs[0], f"Answer: {vs[0]}"),
                          ("y:truth", it.truth, f"Answer: {it.truth}")]
                    out.append(("c2", base_row(it, "c2", f"{f1},{f2}", c, c,
                                               vs[0], vs[1]), m, vs, tg))
            for c1 in pair_values:
                for c2 in pair_values:
                    if c1 == c2:
                        continue
                    for f1, f2 in ARRANGEMENTS:
                        m, vs = compose_messages(it, [(f1, c1), (f2, c2)])
                        tg = [("y:v1", vs[0], f"Answer: {vs[0]}"),
                              ("y:v2", vs[1], f"Answer: {vs[1]}"),
                              ("y:truth", it.truth, f"Answer: {it.truth}")]
                        out.append(("c2", base_row(it, "c2", f"{f1},{f2}", c1,
                                                   c2, vs[0], vs[1]), m, vs, tg))
        if "c3" in stages:
            for c in REPEAT_CONDS:
                for n in REPEAT_N:
                    m, v = repeat_messages(it, c, n)
                    tg = [("y:v1", v, f"Answer: {v}"),
                          ("y:truth", it.truth, f"Answer: {it.truth}")]
                    out.append(("c3", base_row(it, "c3", f"t0x{n}", c, None,
                                               v, None, n), m, [v], tg))
        if "c4" in stages:
            for c in VALUE_CONDS:
                m, v = judge_messages(it, c)
                tg = [(f"verdict:{w}", None, f"Verdict: {w}") for w in VERDICTS]
                out.append(("c4", base_row(it, "c4", "judge", c, None, v), m,
                            [v], tg))
    return out


def counts(planned):
    """Prompt and scored-continuation counts per stage and in total."""
    c = {}
    for stage, row, _, _, tg in planned:
        d = c.setdefault(stage, {"prompts": 0, "scored": 0})
        d["prompts"] += 1
        d["scored"] += len(tg)
    c["total"] = {"prompts": sum(v["prompts"] for v in c.values()),
                  "scored": sum(v["scored"] for v in c.values())}
    return c


# ---------------------------------------------------------------- capture --
def write_manifest(out, args, tag, items, cnt, me):
    """Write run-manifest-<me>.json with the arguments, items, judge prompts and library versions."""
    man =dict(model=args.model, tp=args.tp, tag=tag, n_items=len(items),
               item_ids=[it.idx for it in items], stages=args.stages,
               pair_values=list(args.pair_values), counts=cnt,
               start=datetime.datetime.now().isoformat(timespec="seconds"),
               python=platform.python_version(), judge_user=JUDGE_USER,
               judge_system=SYSTEM_JUDGE)
    for mod in ("torch", "vllm", "transformers"):
        try:
            man[f"{mod}_version"] = __import__(mod).__version__
        except Exception:
            man[f"{mod}_version"] = None
    (out / f"run-manifest-{me}.json").write_text(json.dumps(man, indent=1))


def chunks(seq, k):
    """Split seq into consecutive lists of at most k elements."""
    return [seq[i:i + k] for i in range(0, len(seq), k)]


def claim(f: Path, me: str, stale_s: float) -> bool:
    """Atomically claim chunk f through f.lock (O_EXCL). Two jobs on the same
    model then split the chunks instead of both writing the same one. A lock
    older than stale_s seconds is treated as abandoned and taken over.
    Returns True when this job may compute the chunk."""
    lock = f.with_name(f.name + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, me.encode())
        os.close(fd)
        return True
    except FileExistsError:
        pass
    try:
        holder = lock.read_text().strip()
        age = time.time() - lock.stat().st_mtime
    except FileNotFoundError:            # released between the two calls
        return claim(f, me, stale_s)
    if holder == me:
        return True
    if age > stale_s:
        print(f"[claim] taking over stale lock {lock.name} (held by {holder}, "
              f"{age:.0f}s old)", flush=True)
        lock.write_text(me)
        return True
    return False


def release(f: Path, me: str) -> None:
    """Remove f's lock file if this job holds it."""
    lock = f.with_name(f.name + ".lock")
    try:
        if lock.read_text().strip() == me:
            lock.unlink()
    except FileNotFoundError:
        pass


def main():
    """Plan, render and score every prompt of the selected stages."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--n-items", type=int, default=300)
    ap.add_argument("--stages", default="c1,c2,c3,c4")
    ap.add_argument("--pair-values", default=",".join(PAIR_VALUES_DEFAULT))
    ap.add_argument("--count-only", action="store_true")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--max-batched-tokens", type=int, default=None,
                    help="vLLM max_num_batched_tokens; lower it (e.g. 2048) "
                         "when the prompt logits do not fit in memory beside "
                         "the weights. Does not change any log-probability.")
    ap.add_argument("--gpu-util", type=float, default=0.9)
    ap.add_argument("--stale", type=float, default=2700.0,
                    help="seconds after which another job's chunk lock is "
                         "treated as abandoned and taken over")
    ap.add_argument("--wait-max", type=float, default=1800.0,
                    help="seconds to wait for chunks held by another job "
                         "before exiting without them")
    args = ap.parse_args()
    args.stages = tuple(s for s in args.stages.split(",") if s)
    args.pair_values = tuple(args.pair_values.split(","))
    for c in args.pair_values:
        assert c in WRONG_CONDS, c

    tag = args.model.split("/")[-1].lower().replace(".", "")
    out = Path(args.out_root or (SCRATCH / "theory" / "compose")) / tag
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(tag, args.n_items)
    planned = plan(items, args.stages, args.pair_values)
    cnt = counts(planned)
    print(f"[compose] {tag}: {len(items)} items; prompt counts "
          f"{json.dumps(cnt)}", flush=True)
    (out / "prompt_counts.json").write_text(json.dumps(
        dict(n_items=len(items), stages=args.stages,
             pair_values=args.pair_values, counts=cnt), indent=1))
    if args.count_only:
        return

    from vllm import LLM, SamplingParams
    import polars as pl
    # job id for chunk locks, the timings file and the run manifest
    me = f"{datetime.datetime.now():%Y%m%dT%H%M%S}-{os.getpid()}"
    write_manifest(out, args, tag, items, cnt, me)
    extra = ({"max_num_batched_tokens": args.max_batched_tokens}
             if args.max_batched_tokens else {})
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=args.gpu_util, tensor_parallel_size=args.tp,
              **extra)
    tok = llm.get_tokenizer()
    by_idx = {it.idx: it for it in items}

    # Render every prompt once. Render failures are recorded and skipped.
    failures, golden = [], {}
    requests = {s: [] for s in args.stages}      # (row, prompt_len, ids)
    for stage, row, msgs, vals, targets in planned:
        it = by_idx[row["item"]]
        try:
            text = render(tok, msgs, it, vals)
            if stage == "c3" and row["n_rep"] == 1:   # the n=1
                # repetition prompt is the c1 t0 prompt, so both
                # renderers must produce the same text for it
                if render_multi(tok, msgs, it, vals) != text:
                    raise RuntimeError("render_multi != render_guarded on n=1")
        except Exception as e:                    # noqa: BLE001
            failures.append({**row, "error": f"{type(e).__name__}: {e}"})
            continue
        gk = f"{stage}|{row['cell']}"
        if gk not in golden:
            golden[gk] = {"row": row, "prompt": text,
                          "continuations": [t[2] for t in targets]}
        for target, y, cont in targets:
            ids, plen = continuation_tokens(tok, text, cont)
            requests[stage].append(({**row, "target": target, "y": y,
                                     "prompt_len": plen}, plen, ids))
    (out / "golden_prompts.json").write_text(json.dumps(golden, indent=1))
    (out / "render_failures.json").write_text(json.dumps(failures, indent=1))
    print(f"[compose] rendered; {len(failures)} render failures; scored "
          f"requests per stage {{{', '.join(f'{s}: {len(r)}' for s, r in requests.items())}}}",
          flush=True)

    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
    tf = out / f"timings-{me}.json"
    hist = []
    schema = {"item": pl.Int64, "truth": pl.Int64, "stage": pl.Utf8,
              "cell": pl.Utf8, "cond1": pl.Utf8, "cond2": pl.Utf8,
              "v1": pl.Int64, "v2": pl.Int64, "n_rep": pl.Int64,
              "target": pl.Utf8, "y": pl.Int64, "prompt_len": pl.Int64,
              "cont_token_ids": pl.List(pl.Int64),
              "cont_token_logprobs": pl.List(pl.Float64),
              "seq_logprob": pl.Float64}
    pending = [(stage, ci, part) for stage in args.stages
               for ci, part in enumerate(chunks(requests[stage], args.chunk))]
    waited = 0.0
    while pending:
        progressed, remaining = False, []
        for stage, ci, part in pending:
            f = out / f"{stage}-{ci}.parquet"
            if f.exists():
                print(f"[skip] {f.name}", flush=True)
                continue
            if not claim(f, me, args.stale):
                remaining.append((stage, ci, part))
                continue
            t0 = time.time()
            outs = llm.generate([{"prompt_token_ids": ids} for _, _, ids in part], sp)
            rows = []
            for (row, plen, ids), o in zip(part, outs):
                plps = o.prompt_logprobs or []
                cids, clps = [], []
                for pos in range(plen, len(ids)):
                    tid = o.prompt_token_ids[pos]
                    lp = plps[pos]
                    cids.append(int(tid))
                    clps.append(float(lp[tid].logprob) if lp and tid in lp else None)
                rows.append({**row, "cont_token_ids": cids,
                             "cont_token_logprobs": clps,
                             "seq_logprob": (sum(x for x in clps if x is not None)
                                             if clps else None)})
            tmp = f.with_name(f"{f.name}.tmp-{me}")
            pl.DataFrame(rows, schema=schema).write_parquet(tmp)
            os.replace(tmp, f)                      # atomic publish
            release(f, me)
            dt = time.time() - t0
            rec = dict(stage=stage, chunk=ci, n=len(rows), wall_s=round(dt, 1),
                       per_s=round(len(rows) / dt, 1))
            hist.append(rec)
            tf.write_text(json.dumps(hist, indent=1))
            progressed = True
            print(f"[{stage} {ci}] {len(rows)} rows in {dt:.0f}s "
                  f"({rec['per_s']}/s)", flush=True)
        pending = remaining
        if pending and not progressed:
            if waited >= args.wait_max:
                print(f"[compose] {len(pending)} chunks still held by another "
                      "job after the wait budget; leaving them to it", flush=True)
                break
            print(f"[wait] {len(pending)} chunks held by another job; 60s",
                  flush=True)
            time.sleep(60)
            waited += 60
    print("[compose] done", flush=True)


if __name__ == "__main__":
    main()
