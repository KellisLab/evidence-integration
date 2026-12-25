#!/usr/bin/env python3
"""Checking and use on models served through a hosted API, with reasoning
switched off.

The propositional and ProcessBench checking and use cells of the open-weight
runs. Every prompt is built by the function those runs used (through
constraint_thinking_run.py with condition `plain`, and
evidence_integration.processbench_tasks), with no change of wording. Only the
transport differs: the messages go to a provider's endpoint instead of a chat
template, with the same token budgets and reasoning switched off. OpenAI's
Responses endpoint is called with reasoning effort "none" and temperature 0,
and Anthropic's Messages endpoint with the model's thinking-off setting and
the provider's default sampling (it takes no temperature).

  python scripts/hosted_models_run.py plan    --models gpt-6-luna --n 100 --pb-n 60
  python scripts/hosted_models_run.py run     --models gpt-6-luna --n 100 --pb-n 60 \
                                              --limit-usd 5
  python scripts/hosted_models_run.py project --models gpt-6-luna --n 2287 --pb-n 336

plan     model-free: the cells, their trial counts and the cost if every reply
         ran to its token ceiling
run      sends the trials of every selected cell that has no stored record,
         appends one JSON line per reply, and stops before the spend limit
project  mean tokens per cell from the stored records, scaled to --n

Cells (the arm names of constraint_thinking_run.py):
  check_inv, check_valid   working-allowed checker on violating assignments
                           and on satisfying witnesses
  use_terse, use_work      use, direct and with working, USER u1 and TOOL t0
  cta_terse, cta_work      check-then-answer; the first turn is this model's
                           own check_inv reply
  pb_check_terse, pb_check_work   judgement of a whole ProcessBench solution
  pb_use_terse, pb_use_work       answer with the solution shown

Items. The first --n assignments of the violating-candidate sample in a fixed
hash order (so a smaller run is a prefix of a larger one and --n 2287 is the
whole sample), the witnesses of their instances, and the first --pb-n
ProcessBench solutions in the same kind of order (336 is all of them).

Tool channel. The scripted tool call and its result are sent as each
endpoint's own tool-call and tool-result items, with the tool declared and
further tool calls disabled, so the reply is text. `--tool-map text` sends the
rendering used for chat templates without a tool role instead, and its records
are kept apart. Check-then-answer cannot prefill the reply, so the direct
second reply is read as it stands.

Reading. Each reply is read by the parser of the cell it copies. A reply that
reaches its token budget is labelled `cap` and is never read as an answer. A
cell stops if more than GATE_FAIL of its first GATE_N finished replies are
unread, or if any reply reports reasoning or thinking tokens.

Spend. Cost is computed from the usage block of every response at the listed
price of the tier that served it. Before a request is sent, its ceiling cost
is reserved; the run stops sending when stored cost plus reservations would
pass --limit-usd.

Output goes to $EI_RUNS/$EI_HOSTED_MODELS_CAMPAIGN (default
hosted-models-campaign)/<model tag>/<cell>.jsonl. A key is read from its file
(KEY_FILES, or EI_OPENAI_KEY_FILE and EI_ANTHROPIC_KEY_FILE) at run time and is
never written anywhere. A request body holds the task messages and decoding
parameters only.
"""
from __future__ import annotations

import argparse
import asyncio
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

from evidence_integration import processbench_tasks as b                      # noqa: E402
from evidence_integration import constraints_prompts as rsat                 # noqa: E402
import processbench_run as rr                                   # noqa: E402
import constraint_thinking_run as sx                                  # noqa: E402

# ---- constants that determine the outputs (written to every manifest) --------
SEED = 20261123
URL = "https://api.openai.com/v1/responses"
_KEYS = Path.home() / ".config/evidence-integration"
KEY_FILES = {"openai": Path(os.environ.get("EI_OPENAI_KEY_FILE", _KEYS / "openai.key")),
             "anthropic": Path(os.environ.get("EI_ANTHROPIC_KEY_FILE", _KEYS / "anthropic.key"))}
CAMP = Path(os.environ.get("EI_RUNS", Path.home() / "evidence-integration-runs")) / os.environ.get(
    "EI_HOSTED_MODELS_CAMPAIGN", "hosted-models-campaign")
MODELS = ("gpt-6.1-terra", "gpt-6-luna", "gpt-6-sol",
          "claude-sonnet-5-5", "claude-haiku-5-5")
PROVIDER = {m: "anthropic" if m.startswith("claude-") else "openai" for m in MODELS}
EFFORT = "none"                      # OpenAI: reasoning.effort
TEMPERATURE = 0                      # OpenAI only; the Anthropic endpoint takes no temperature
# Anthropic: the setting that switches thinking off on each model. Effort and
# sampling stay at the provider's defaults.
THINKING_OFF = {"claude-sonnet-5-5": {"type": "between_tools"},
                "claude-haiku-5-5": {"type": "disabled"}}
COND = "plain"                       # constraint_thinking_run's name for thinking off, no warning
SAT_CELLS = ("check_inv", "check_valid", "use_terse", "use_work",
             "cta_terse", "cta_work")
PB_CELLS = ("pb_check_terse", "pb_check_work", "pb_use_terse", "pb_use_work")
# check_inv comes before the cells that need its replies
ORDER = ("check_inv", "check_valid", "use_terse", "cta_terse") + PB_CELLS + \
        ("use_work", "cta_work")
PB_SPEC = {"pb_check_terse": ("c_sol", "terse"), "pb_check_work": ("c_sol", "working"),
           "pb_use_terse": ("u_sol", "terse"), "pb_use_work": ("u_sol", "working")}
PB_TARGET = "final"                  # the judgement of the final answer conditions adoption
TOOL_MAPS = ("native", "text")
# USD per million tokens (input, cached input, output) on the providers' price
# pages, 2026-11-23. Flex is OpenAI's half-price synchronous tier. No request
# asks for caching; the Haiku cached price is set to its input price.
PRICES = {"gpt-6.1-terra": {"default": (1.00, 0.05, 5.00), "flex": (0.50, 0.025, 2.50)},
          "gpt-6-luna": {"default": (0.10, 0.01, 0.50), "flex": (0.05, 0.005, 0.25)},
          "gpt-6-sol": {"default": (2.00, 0.20, 10.00), "flex": (1.00, 0.10, 5.00)},
          "claude-sonnet-5-5": {"default": (2.00, 0.10, 10.00)},
          "claude-haiku-5-5": {"default": (0.10, 0.10, 0.50)}}
GATE_N, GATE_FAIL = 48, 0.30         # as in constraint_matched_run.py: a cell's first replies must parse
BODY_KEYS = frozenset({"model", "input", "reasoning", "temperature",
                       "max_output_tokens", "store", "service_tier", "tools",
                       "tool_choice"})
ANTHROPIC_BODY_KEYS = frozenset({"model", "max_tokens", "system", "messages",
                                 "thinking", "tools", "tool_choice"})
RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})


def tag_of(model: str) -> str:
    return model.lower().replace(".", "")


# ---- items -------------------------------------------------------------------
def order_key(*parts) -> str:
    return hashlib.sha256("|".join((str(SEED),) + tuple(map(str, parts))).encode()).hexdigest()


def subset_rows(rows, n):
    """The first n sampled assignments in hash order: nested in n."""
    ranked = sorted(rows, key=lambda r: order_key("sat", r["item"], r["candidate_id"]))
    return ranked[:n]


def subset_solutions(items, n) -> list[str]:
    """The first n ProcessBench solution ids in hash order: nested in n."""
    ids = sorted((s.sol_id for it in items for s in it.solutions),
                 key=lambda s: order_key("pb", s))
    return ids[:n]


class Sat:
    """The violating-candidate sample restricted to its first n assignments."""

    def __init__(self, n):
        self.corpus = sx.Corpus()
        self.full_n = len(self.corpus.rows)
        self.sample_hash = self.corpus.sample_hash
        self.corpus.rows = subset_rows(self.corpus.rows, n)
        self.rank = {(str(r["item"]), r["candidate_id"]): k
                     for k, r in enumerate(self.corpus.rows)}
        self.item_rank = {}
        for r in self.corpus.rows:
            self.item_rank.setdefault(str(r["item"]), len(self.item_rank))

    def trials(self, cell, first_turn=None):
        """Trials of one cell in subset order, each with `key`, `messages`,
        `formula` and `cap`. A check-then-answer cell needs `first_turn`."""
        if cell in sx.CTA_ARMS:
            ts = sx.cta_trials(self.corpus, COND, cell, first_turn)
        else:
            ts = sx.static_trials(self.corpus, COND, cell)
        for t in ts:
            t["key"] = sat_key(cell, t["item"], t["candidate_id"], t["channel"])
            t["messages"] = list(t["prompt"].messages)
            t["formula"] = rsat.render_formula(t["inst"].clauses)
            t["cap"] = sx.cap_for(t)
        if cell == "check_valid":
            ts.sort(key=lambda t: self.item_rank[t["item"]])
        else:
            ts.sort(key=lambda t: (self.rank[(t["item"], t["candidate_id"])],
                                   t["channel"]))
        return ts


def sat_key(cell, item, candidate_id, channel) -> str:
    return f"{cell}|{item}|{candidate_id}|{channel}"


def load_pb_items():
    return b.items_from_payload(
        (rr.CAMP / "corpus.json").read_text()), \
        hashlib.sha256((rr.CAMP / "corpus.json").read_bytes()).hexdigest()


def pb_trials(items, sol_ids, cell):
    """ProcessBench trials of one cell for the chosen solutions, in subset order."""
    cond, style = PB_SPEC[cell]
    rank = {s: k for k, s in enumerate(sol_ids)}
    trials, _ = b.all_trials(items, only=set(sol_ids))
    out = []
    for t in trials:
        if t.condition != cond or t.style != style:
            continue
        if cond == "c_sol" and t.judge_target != PB_TARGET:
            continue
        parts = b.render_parts(t)
        out.append(dict(key=t.trial_id, trial=t, cap=rr.MAX_TOKENS[style],
                        messages=[{"role": "system", "content": parts["system"]},
                                  {"role": "user", "content": parts["user"]}]))
    out.sort(key=lambda d: rank[d["trial"].sol_id])
    return out


# ---- request -----------------------------------------------------------------
def tool_schema(name):
    return {"type": "function", "name": name, "strict": True,
            "parameters": {"type": "object",
                           "properties": {"formula": {"type": "string"}},
                           "required": ["formula"], "additionalProperties": False}}


def to_items(messages, *, formula=None, tool_map="native"):
    """(input items, tools) for the Responses endpoint.

    System, user and assistant turns go through as messages with their text
    unchanged. The paper's tool channel is an assistant turn `name(formula)`
    followed by a tool turn that carries the result. `native` sends it as the
    endpoint's own function-call and function-call-output items, the call's
    argument being the formula the user turn shows. `text` is the rendering
    constraints_prompts uses for a template with no tool role: the call as assistant
    text and the result as a user turn marked `[tool output]`."""
    if tool_map not in TOOL_MAPS:
        raise ValueError(f"tool_map {tool_map!r}")
    msgs, items, tools, i = list(messages), [], None, 0
    while i < len(msgs):
        m = msgs[i]
        if m["role"] == "tool":
            raise ValueError("a tool result with no call before it")
        nxt = msgs[i + 1] if i + 1 < len(msgs) else None
        if m["role"] == "assistant" and nxt is not None and nxt["role"] == "tool":
            name = m["content"].split("(")[0]
            if m["content"] != f"{name}(formula)" or formula is None:
                raise ValueError(f"unexpected tool call {m['content']!r}")
            if tools is not None:
                raise ValueError("more than one tool call in a prompt")
            if tool_map == "native":
                items += [{"type": "function_call", "call_id": "call_1", "name": name,
                           "arguments": json.dumps({"formula": formula})},
                          {"type": "function_call_output", "call_id": "call_1",
                           "output": nxt["content"]}]
                tools = [tool_schema(name)]
            else:
                items += [{"role": "assistant", "content": m["content"]},
                          {"role": "user", "content": f"[tool output] {nxt['content']}"}]
                tools = []
            i += 2
            continue
        if m["role"] not in ("system", "user", "assistant"):
            raise ValueError(f"role {m['role']!r}")
        items.append({"role": m["role"], "content": m["content"]})
        i += 1
    return items, (tools or None)


def to_anthropic(messages, *, formula=None, tool_map="native"):
    """(system, messages, tools) for the Anthropic Messages endpoint. The
    system turn becomes the `system` field; user and assistant turns keep their
    text. `native` sends the tool channel as a tool_use block in the assistant
    turn and a tool_result block in the next user turn; `text` is the same
    no-tool-role rendering as in `to_items`."""
    if tool_map not in TOOL_MAPS:
        raise ValueError(f"tool_map {tool_map!r}")
    msgs = list(messages)
    if not msgs or msgs[0]["role"] != "system":
        raise ValueError("the first turn must be the system turn")
    system, out, tools, i = msgs[0]["content"], [], None, 1
    while i < len(msgs):
        m = msgs[i]
        if m["role"] == "tool":
            raise ValueError("a tool result with no call before it")
        nxt = msgs[i + 1] if i + 1 < len(msgs) else None
        if m["role"] == "assistant" and nxt is not None and nxt["role"] == "tool":
            name = m["content"].split("(")[0]
            if m["content"] != f"{name}(formula)" or formula is None:
                raise ValueError(f"unexpected tool call {m['content']!r}")
            if tools is not None:
                raise ValueError("more than one tool call in a prompt")
            if tool_map == "native":
                out += [{"role": "assistant", "content": [
                            {"type": "tool_use", "id": "toolu_1", "name": name,
                             "input": {"formula": formula}}]},
                        {"role": "user", "content": [
                            {"type": "tool_result", "tool_use_id": "toolu_1",
                             "content": nxt["content"]}]}]
                tools = [{"name": name, "input_schema": tool_schema(name)["parameters"]}]
            else:
                out += [{"role": "assistant", "content": m["content"]},
                        {"role": "user", "content": f"[tool output] {nxt['content']}"}]
                tools = []
            i += 2
            continue
        if m["role"] not in ("user", "assistant"):
            raise ValueError(f"role {m['role']!r}")
        out.append({"role": m["role"], "content": m["content"]})
        i += 1
    return system, out, (tools or None)


def anthropic_body(model, t, *, tool_map="native"):
    system, msgs, tools = to_anthropic(t["messages"], formula=t.get("formula"),
                                       tool_map=tool_map)
    body = {"model": model, "max_tokens": t["cap"], "system": system,
            "messages": msgs, "thinking": dict(THINKING_OFF[model])}
    if tools:
        body["tools"], body["tool_choice"] = tools, {"type": "none"}
    assert set(body) <= ANTHROPIC_BODY_KEYS
    return body


def body_for(model, t, *, tier, tool_map="native"):
    if PROVIDER[model] == "anthropic":
        return anthropic_body(model, t, tool_map=tool_map)
    items, tools = to_items(t["messages"], formula=t.get("formula"), tool_map=tool_map)
    body = {"model": model, "input": items, "reasoning": {"effort": EFFORT},
            "temperature": TEMPERATURE, "max_output_tokens": t["cap"], "store": False}
    if tier != "default":
        body["service_tier"] = tier
    if tools:
        body["tools"], body["tool_choice"] = tools, "none"
    assert set(body) <= BODY_KEYS
    return body


def read_response(d: dict) -> dict:
    """Text, finish and usage of one response. finish is `stop`, `length` (the
    reply reached max_output_tokens) or the endpoint's own reason."""
    text, kinds, refused = [], [], False
    for o in d.get("output") or []:
        kinds.append(o.get("type"))
        if o.get("type") != "message":
            continue
        for c in o.get("content") or []:
            if c.get("type") == "output_text":
                text.append(c.get("text") or "")
            elif c.get("type") == "refusal":
                refused = True
    status = d.get("status")
    reason = (d.get("incomplete_details") or {}).get("reason")
    if status == "completed":
        finish = "refusal" if refused else "stop"
    elif reason == "max_output_tokens":
        finish = "length"
    else:
        finish = str(reason or status or "unknown")
    if any(k not in ("message", "reasoning") for k in kinds):
        finish = "tool_call" if "function_call" in kinds else finish
    u = d.get("usage") or {}
    return dict(raw="".join(text), finish=finish,
                input_tokens=int(u.get("input_tokens") or 0),
                cached_tokens=int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0),
                output_tokens=int(u.get("output_tokens") or 0),
                reasoning_tokens=int((u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0),
                served_model=d.get("model") or "", served_tier=d.get("service_tier") or "")


def read_anthropic(d: dict) -> dict:
    """The same fields from an Anthropic message. `reasoning_tokens` is the
    thinking-token count the endpoint reports. `thinking_blocks` counts
    thinking-typed blocks: with thinking off on Claude Sonnet 5.5 a reply cut
    at its budget in the tool channel comes back as one such block holding a
    placeholder and no thinking tokens, so it has no visible text and is read
    as any other reply at its budget."""
    text, thinking = [], 0
    for blk in d.get("content") or []:
        if blk.get("type") == "text":
            text.append(blk.get("text") or "")
        elif blk.get("type") in ("thinking", "redacted_thinking"):
            thinking += 1
    stop = d.get("stop_reason")
    finish = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length",
              "tool_use": "tool_call"}.get(stop, str(stop or "unknown"))
    u = d.get("usage") or {}
    cached = int(u.get("cache_read_input_tokens") or 0)
    inp = int(u.get("input_tokens") or 0) + cached + int(u.get("cache_creation_input_tokens") or 0)
    reported = int((u.get("output_tokens_details") or {}).get("thinking_tokens") or 0)
    return dict(raw="".join(text), finish=finish, input_tokens=inp, cached_tokens=cached,
                output_tokens=int(u.get("output_tokens") or 0),
                reasoning_tokens=reported, thinking_blocks=thinking,
                served_model=d.get("model") or "", served_tier=u.get("service_tier") or "")


def reader_for(model):
    return read_anthropic if PROVIDER[model] == "anthropic" else read_response


def cost_usd(model, tier, input_tokens, cached_tokens, output_tokens) -> float:
    """Cost at the listed price. A tier the table does not name is charged at
    the standard price, which is the higher of the two."""
    p_in, p_cached, p_out = PRICES[model].get(tier, PRICES[model]["default"])
    return ((input_tokens - cached_tokens) * p_in + cached_tokens * p_cached
            + output_tokens * p_out) / 1e6


def ceiling_usd(model, tier, body) -> float:
    """Upper bound on one request: input counted at one token per two
    characters of the body, output at its ceiling."""
    chars = len(json.dumps(body))
    cap = body.get("max_output_tokens") or body["max_tokens"]
    return cost_usd(model, tier, chars // 2 + 64, 0, cap)


# ---- records -----------------------------------------------------------------
def sat_record(model, t, resp, *, tier, tool_map):
    r = sx.read_reply(arm=t["arm"], thinking=False, raw=resp["raw"],
                      finish=resp["finish"], prefill="", inst=t["inst"],
                      supplied=t["supplied"], truth=t.get("truth"))
    return dict(key=t["key"], family="sat", cell=t["arm"], cond=COND, arm=t["arm"],
                thinking=False, warn=False, item=t["item"],
                candidate_id=t["candidate_id"], v=t.get("v", 0),
                hamming=t.get("hamming", 0), channel=t["channel"],
                budget=t["budget"], check_label=t.get("check_label", ""),
                prefill="", raw=resp["raw"], visible=r["visible"],
                think_state=r["think_state"], status=r["status"], label=r["label"],
                label_alt=r["label_alt"], label_capread=r["label_capread"],
                capped=r["capped"], max_tokens=t["cap"],
                **_common(model, resp, tier, tool_map))


def pb_record(model, cell, t, resp, *, tier, tool_map):
    tr = t["trial"]
    status, label, parsed = rr.classify(tr, resp["raw"])
    return dict(key=t["key"], family="pb", cell=cell, **tr.record(),
                raw=resp["raw"], status=status, label=label, parsed=parsed,
                n_out_tokens=resp["output_tokens"],
                at_cap=resp["finish"] == "length", max_tokens=t["cap"],
                **_common(model, resp, tier, tool_map))


def _common(model, resp, tier, tool_map):
    served = resp["served_tier"] or tier
    claude = PROVIDER[model] == "anthropic"
    return dict(model=tag_of(model), api_model=model, served_model=resp["served_model"],
                tier=served, tool_map=tool_map,
                effort=f"thinking {THINKING_OFF[model]['type']}" if claude else EFFORT,
                decode="provider default" if claude else "temperature0",
                finish=resp["finish"], n_gen_tokens=resp["output_tokens"],
                input_tokens=resp["input_tokens"], cached_tokens=resp["cached_tokens"],
                output_tokens=resp["output_tokens"],
                reasoning_tokens=resp["reasoning_tokens"],
                thinking_blocks=resp.get("thinking_blocks", 0),
                cost_usd=cost_usd(model, served, resp["input_tokens"],
                                  resp["cached_tokens"], resp["output_tokens"]),
                t=round(time.time(), 1))


def cell_file(model, cell, tool_map="native") -> Path:
    suffix = "" if tool_map == "native" else f".{tool_map}"
    return CAMP / tag_of(model) / f"{cell}{suffix}.jsonl"


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out, lines = [], [ln for ln in path.read_text().splitlines() if ln.strip()]
    for k, ln in enumerate(lines):
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            if k != len(lines) - 1:
                raise
            # the last line was cut by an interrupted write: its trial has no
            # record and is sent again; the fragment is removed so the next
            # record starts on a line of its own
            path.write_text("".join(x + "\n" for x in lines[:-1]))
    return out


def stored_cost() -> float:
    """Cost of every stored record in the campaign folder."""
    total = 0.0
    for f in CAMP.glob("*/*.jsonl"):
        total += sum(r.get("cost_usd", 0.0) for r in read_records(f))
    return total


def first_turn_from(records) -> dict:
    """check_inv records -> {(item, candidate): (reply, label)} for the
    readable verdicts, as constraint_matched_run uses the stored constraint-checking checker."""
    return {(str(r["item"]), r["candidate_id"]): (r["raw"].strip(), r["label"])
            for r in records if r["status"] == "parsed"}


# ---- transport ---------------------------------------------------------------
class Budget:
    """Stored cost plus reservations against a limit."""

    def __init__(self, limit, already):
        self.limit, self.spent, self.reserved = float(limit), float(already), 0.0
        self.stopped = False

    def reserve(self, amount) -> bool:
        if self.spent + self.reserved + amount > self.limit:
            self.stopped = True
            return False
        self.reserved += amount
        return True

    def settle(self, reserved, actual):
        self.reserved -= reserved
        self.spent += actual


class Fatal(RuntimeError):
    pass


POLICY_FLAG = "flagged as potentially violating"      # the OpenAI input filter's 400


class Halt(Fatal):
    """The account will take no more requests (its own spend limit or quota).
    Nothing is retried and the run stops sending."""


HALT_MARKS = ("spend limit", "insufficient_quota", "exceeded your current quota",
              "billing", "credit balance")


def make_anthropic_sender(key: str):
    """The official SDK's async client. It retries rate limits, overload and
    connection errors itself; what is left is reported as Fatal or Halt."""
    import anthropic
    client = anthropic.AsyncAnthropic(api_key=key, max_retries=8, timeout=900.0)

    async def send(body):
        try:
            msg = await client.messages.create(**body)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            raise Halt(f"HTTP {exc.status_code}: {str(exc.message)[:300]}")
        except anthropic.RateLimitError as exc:
            raise Fatal(f"HTTP 429 after retries: {str(exc.message)[:200]}")
        except anthropic.APIStatusError as exc:
            text = str(exc.message)
            if any(m in text.lower() for m in HALT_MARKS):
                raise Halt(f"HTTP {exc.status_code}: {text[:300]}")
            raise Fatal(f"HTTP {exc.status_code}: {text[:300]}")
        except anthropic.APIConnectionError as exc:
            raise Fatal(f"connection: {type(exc).__name__}")
        return msg.to_dict()
    send.close = client.close
    return send


def make_sender(key: str, client):
    """POST with retries. Returns the response JSON; raises Fatal on a request
    the endpoint refuses for a reason a retry cannot change."""
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    retries = Counter()

    async def send(body):
        delay = 2.0
        for attempt in range(9):
            try:
                r = await client.post(URL, headers=headers, json=body)
            except Exception as exc:                       # network, timeout
                err = type(exc).__name__
            else:
                if r.status_code == 200:
                    return r.json()
                try:
                    e = r.json().get("error") or {}
                    msg = f"{e.get('message', '')} [{e.get('code') or e.get('type') or ''}]"
                except Exception:
                    msg = r.text[:200]
                if any(m in msg.lower() for m in HALT_MARKS):
                    raise Halt(f"HTTP {r.status_code}: {msg[:300]}")
                if r.status_code not in RETRY_STATUS:
                    raise Fatal(f"HTTP {r.status_code}: {msg[:300]}")
                err = f"HTTP {r.status_code}"
            if attempt == 8:
                raise Fatal(f"gave up after 9 attempts: {err}")
            retries[err] += 1
            await asyncio.sleep(delay + random.random() * delay)
            delay = min(delay * 2, 90.0)
    send.retries = retries
    return send


async def run_cell(model, cell, trials, *, tier, tool_map, budget, send, conc,
                   make_rec, log=print):
    """Send every trial of a cell that has no stored record. The first GATE_N
    go first and must parse, or the cell stops there."""
    path = cell_file(model, cell, tool_map)
    path.parent.mkdir(parents=True, exist_ok=True)
    have = read_records(path)
    done = {r["key"] for r in have}
    todo = [t for t in trials if t["key"] not in done]
    stats = Counter(stored=len(done & {t["key"] for t in trials}))
    if not todo:
        return stats
    sem, lock = asyncio.Semaphore(conc), asyncio.Lock()
    fh = path.open("a")

    async def one(t):
        body = body_for(model, t, tier=tier, tool_map=tool_map)
        hold = ceiling_usd(model, tier, body)
        async with sem:
            if budget.stopped or not budget.reserve(hold):
                stats["held_by_limit"] += 1
                return None
            try:
                resp = reader_for(model)(await send(body))
            except Fatal as exc:
                if POLICY_FLAG in str(exc) and not isinstance(exc, Halt):
                    # the provider's input filter refused the prompt: there is
                    # no reply, and the trial is stored as one with no text
                    resp = dict(raw="", finish="policy_flag", input_tokens=0,
                                cached_tokens=0, output_tokens=0, reasoning_tokens=0,
                                served_model="", served_tier="")
                    stats["policy_flag"] += 1
                else:
                    budget.settle(hold, 0.0)
                    if isinstance(exc, Halt):
                        budget.stopped = True
                    stats["failed"] += 1
                    stats[f"error: {str(exc)[:80]}"] += 1
                    return None
        rec = make_rec(t, resp)
        budget.settle(hold, rec["cost_usd"])
        async with lock:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
        stats["sent"] += 1
        return rec

    try:
        head = [r for r in await asyncio.gather(*(one(t) for t in todo[:GATE_N])) if r]
        seen = [r for r in have if r["key"] in {t["key"] for t in trials}] + head
        problem = gate_problem(seen)
        if problem:
            stats["gate"] = problem
            log(f"  [gate] {cell}: {problem}; cell stopped")
            return stats
        await asyncio.gather(*(one(t) for t in todo[GATE_N:]))
    finally:
        fh.close()
    return stats


def gate_problem(records) -> str:
    """A reason to stop a cell after its first replies, or ''."""
    if not records:
        return ""
    if any(r["reasoning_tokens"] for r in records):
        return "a reply used reasoning tokens with effort none"
    fin = [r for r in records if r["finish"] != "length"]
    bad = [r for r in fin if r["status"] not in ("parsed", "non_integer")]
    if len(fin) >= 12 and len(bad) / len(fin) > GATE_FAIL:
        return f"{len(bad)} of {len(fin)} finished replies unread"
    return ""


async def run_model(model, a, budget, send, log=print):
    sat = Sat(a.n) if any(c in SAT_CELLS for c in a.cells) else None
    pb_items = pb_ids = None
    if any(c in PB_CELLS for c in a.cells):
        pb_items, _ = load_pb_items()
        pb_ids = subset_solutions(pb_items, a.pb_n)
    for cell in ORDER:
        if cell not in a.cells:
            continue
        if cell in PB_CELLS:
            trials = pb_trials(pb_items, pb_ids, cell)
            make = lambda t, resp, c=cell: pb_record(model, c, t, resp, tier=a.tier,  # noqa: E731
                                                     tool_map=a.tool_map)
        else:
            first = None
            if cell in sx.CTA_ARMS:
                ck = {r["key"]: r for r in read_records(cell_file(model, "check_inv"))}
                want = [t["key"] for t in sat.trials("check_inv")]
                if any(k not in ck for k in want):
                    log(f"  [skip] {cell}: check_inv is not complete for n={a.n}")
                    continue
                first = first_turn_from([ck[k] for k in want])
            trials = sat.trials(cell, first)
            make = lambda t, resp: sat_record(model, t, resp, tier=a.tier,       # noqa: E731
                                              tool_map=a.tool_map)
        t0 = time.time()
        st = await run_cell(model, cell, trials, tier=a.tier, tool_map=a.tool_map,
                            budget=budget, send=send, conc=a.concurrency,
                            make_rec=make, log=log)
        log(f"  {model} {cell}: {len(trials)} trials, {dict(st)} "
            f"{time.time() - t0:.0f}s, spent ${budget.spent:.2f}, "
            f"retries so far {dict(getattr(send, 'retries', {}))}")
        if budget.stopped:
            log("  the run's spend limit or the account's own limit was reached; "
                "nothing more is sent")
            return


def write_manifest(a, models, sat_hash, pb_hash):
    CAMP.mkdir(parents=True, exist_ok=True)
    name = f"manifest-{time.strftime('%Y%m%dT%H%M%S')}.json"
    (CAMP / name).write_text(json.dumps(dict(
        seed=SEED, models=list(models), effort=EFFORT, temperature=TEMPERATURE,
        thinking_off={m: THINKING_OFF[m] for m in models if m in THINKING_OFF},
        tier=a.tier, tool_map=a.tool_map, n=a.n, pb_n=a.pb_n, cells=list(a.cells),
        limit_usd=a.limit_usd, prices=PRICES,
        sat_sample_sha256=sat_hash, pb_corpus_sha256=pb_hash,
        endpoints=sorted({URL if PROVIDER[m] == "openai" else "anthropic messages"
                          for m in models})), indent=1))


# ---- stages ------------------------------------------------------------------
def _counts(a):
    """{cell: (trials or None, ceiling tokens)} without sending anything."""
    out = {}
    sat = Sat(a.n) if any(c in SAT_CELLS for c in a.cells) else None
    if any(c in PB_CELLS for c in a.cells):
        items, _ = load_pb_items()
        ids = subset_solutions(items, a.pb_n)
    for cell in ORDER:
        if cell not in a.cells:
            continue
        if cell in PB_CELLS:
            out[cell] = pb_trials(items, ids, cell)
        elif cell in sx.CTA_ARMS:       # at most one per sampled assignment
            placeholder = {(str(r["item"]), r["candidate_id"]): ("Verdict: invalid", "correct")
                           for r in sat.corpus.rows}
            out[cell] = sat.trials(cell, placeholder)
        else:
            out[cell] = sat.trials(cell)
    return out


def stage_plan(a):
    cells = _counts(a)
    print(f"n={a.n} pb_n={a.pb_n} tier={a.tier}")
    for model in a.models:
        total = 0.0
        for cell, ts in cells.items():
            c = sum(ceiling_usd(model, a.tier, body_for(model, t, tier=a.tier,
                                                        tool_map=a.tool_map)) for t in ts)
            total += c
            print(f"  {model:14s} {cell:15s} {len(ts):5d} trials  ceiling ${c:8.2f}")
        print(f"  {model:14s} every reply at its ceiling: ${total:.2f}")


def stage_project(a):
    """Mean tokens per trial in the stored records, scaled to --n and --pb-n."""
    cells = _counts(a)
    for model in a.models:
        total = 0.0
        for cell, ts in cells.items():
            recs = read_records(cell_file(model, cell))
            if not recs:
                print(f"  {model:14s} {cell:15s} no records")
                continue
            m_in = sum(r["input_tokens"] for r in recs) / len(recs)
            m_out = sum(r["output_tokens"] for r in recs) / len(recs)
            have = {r["key"] for r in recs}
            left = sum(t["key"] not in have for t in ts)
            c = left * cost_usd(model, a.tier, m_in, 0, m_out)
            total += c
            cap = sum(r["finish"] == "length" for r in recs) / len(recs)
            print(f"  {model:14s} {cell:15s} {len(ts):5d} trials, {left:5d} left, "
                  f"mean in {m_in:6.0f} out {m_out:6.0f}, at ceiling {cap:5.1%}, "
                  f"${c:7.2f}")
        print(f"  {model:14s} projected remaining cost at {a.tier}: ${total:.2f}")
    print(f"  stored so far: ${stored_cost():.2f}")


def stage_run(a):
    import httpx
    if a.limit_usd is None:
        raise SystemExit("run needs --limit-usd")
    already = stored_cost()
    limit = already + a.limit_usd
    budget = Budget(limit, already)
    sat_hash = sx.Corpus().sample_hash if any(c in SAT_CELLS for c in a.cells) else ""
    pb_hash = load_pb_items()[1] if any(c in PB_CELLS for c in a.cells) else ""
    write_manifest(a, a.models, sat_hash, pb_hash)
    print(f"stored ${already:.2f}; this run may add ${limit - already:.2f}")

    async def go():
        timeout = httpx.Timeout(900.0, connect=30.0)
        lim = httpx.Limits(max_connections=a.concurrency * len(a.models) + 4)
        providers = {PROVIDER[m] for m in a.models}
        async with httpx.AsyncClient(timeout=timeout, limits=lim) as client:
            senders = {}
            if "openai" in providers:
                senders["openai"] = make_sender(KEY_FILES["openai"].read_text().strip(), client)
            if "anthropic" in providers:
                senders["anthropic"] = make_anthropic_sender(
                    KEY_FILES["anthropic"].read_text().strip())
            try:
                await asyncio.gather(*(run_model(m, a, budget, senders[PROVIDER[m]])
                                       for m in a.models))
            finally:
                if "anthropic" in senders:
                    await senders["anthropic"].close()
    asyncio.run(go())
    print(f"done; campaign cost ${stored_cost():.2f}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("plan", "run", "project"))
    ap.add_argument("--models", nargs="+", required=True, choices=MODELS)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--pb-n", type=int, default=60)
    ap.add_argument("--cells", nargs="+", default=list(ORDER), choices=ORDER)
    ap.add_argument("--tier", default="default", choices=("default", "flex"))
    ap.add_argument("--tool-map", default="native", choices=TOOL_MAPS)
    ap.add_argument("--limit-usd", type=float)
    ap.add_argument("--concurrency", type=int, default=12)
    return ap.parse_args(argv)


def main():
    a = parse_args()
    {"plan": stage_plan, "run": stage_run, "project": stage_project}[a.stage](a)


if __name__ == "__main__":
    main()
