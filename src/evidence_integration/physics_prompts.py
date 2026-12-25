"""Prompt rendering for the held-out physics domain (circuits, thermal
equilibrium, kinematics): generation (G), checking (C) and use (U) trials.

`build_messages_physics` builds the chat messages with no tokenizer and no
I/O. `render_guarded_physics` applies the chat template and raises
RuntimeError if one of these checks fails:

1. Visibility: every rendered block, the question and the candidate slot
   appear verbatim in the rendered text.
2. Leakage: the constructed messages, with the problem block and the
   candidate slot removed, contain neither the truth's canonical spelling
   nor its comma-joined entries without brackets.
3. Tool-call turn: the assistant's tool-call string appears in the rendering
   more often than it appears in the other messages, so the turn itself
   survived the template.
4. Field access: the builder declares the record fields it reads and checks
   them with `trial_schema.assert_render_fields`. Everything a prompt uses
   comes from `prompt_payload`, and a candidate reaches the prompt only as
   its `value` string.

Layout, one per family and the same for every trial:

  cir   "A DC circuit has 2 nodes (N0, N1) joined by 3 branches:", then one
        branch per line ("branch 1: from N0 to N1, a 48 V source ... in
        series with a 10 ohm resistor"), then the reference-direction
        sentence. The stated from-to direction is the sign convention, so
        each line gives both the topology and the sign.
  cal   one body per line, then the sign convention (heat absorbed is
        positive).
  kin   one prose paragraph.

The requested answer formats are the ones `physics_checks` reads: `Answer:`
with a bracketed fixed-decimal vector (a bare scalar for kin), and
`Verdict: correct|incorrect` for C. The question states the number of
decimal places, so a reply in the requested format is on the truth's grid.

`TOOL_FORMATS` holds two tool names, `physcalc` and `meter`. The runner's
`usmoke` stage reports parse rate and how often replies write a tool call or
code for each, and `EI_HELDOUT_TOOL` selects one (the first by default).
Neither name suggests running a program.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from evidence_integration.physics_tasks import KIN_UNIT, PhysicsItem
from evidence_integration.arithmetic_prompts import USER_FORMATS
from evidence_integration.trial_schema import assert_render_fields

TASKS = ("G", "C", "U")
CHANNELS = ("USER", "TOOL")
ANSWER_STYLES = ("terse", "working")
PROBES = ("global", "global_work")
TOOL_FORMATS = {"physcalc": "physcalc", "meter": "meter"}
USER_FORMAT_ALIAS = {"plain": "u1", "hedged": "u5", "asserted": "u2"}
ATTRIBUTION = "my solver"
HEDGE = " I'm not fully sure I typed it in right."
_TOOL_ARG = {"cir": "circuit", "cal": "bodies", "kin": "givens"}


# --------------------------------------------------------------------------
# layout
# --------------------------------------------------------------------------
def _branch_line(br: dict) -> str:
    head = f"branch {br['index']}: from {br['from']} to {br['to']}, "
    if br["emf"] is not None:
        return (head + f"a {br['emf']} V source driving current from "
                f"{br['emf_from']} to {br['emf_to']} inside the branch, in "
                f"series with a {br['resistance']} ohm resistor")
    return head + f"a {br['resistance']} ohm resistor"


def _body_line(body: dict) -> str:
    head = f"body {body['index']}: "
    if "heat_capacity" in body:
        head += f"heat capacity {body['heat_capacity']} J/K"
    else:
        head += (f"mass {body['mass_kg']} kg, specific heat "
                 f"{body['specific_heat']} J/(kg K)")
    return head + f", initial temperature {body['initial_temp']} C"


def blocks_for(item: PhysicsItem) -> tuple:
    """The problem text as a one-element tuple, in the family's layout."""
    p =item.prompt_payload
    if item.family == "cir":
        nodes = ", ".join(f"N{i}" for i in range(p["n_nodes"]))
        return ((f"A DC circuit has {p['n_nodes']} nodes ({nodes}) joined by "
                 f"{len(p['branches'])} branches:\n"
                 + "\n".join(_branch_line(b) for b in p["branches"]) + "\n"
                 "Positive current in a branch flows in its stated "
                 "from-to direction."),)
    if item.family == "cal":
        return ((f"{len(p['bodies'])} bodies are brought into thermal "
                 "contact and reach equilibrium; no heat is exchanged with "
                 "the surroundings:\n"
                 + "\n".join(_body_line(b) for b in p["bodies"]) + "\n"
                 "Heat absorbed by a body counts as positive, heat released "
                 "as negative."),)
    if p["form"] == "two":
        return ((f"An object moves in a straight line. At t = 0 its velocity "
                 f"is {p['v0']} m/s, taking the positive direction as "
                 f"positive. It accelerates at a constant {p['a1']} m/s^2 "
                 f"for {p['t1']} s, then at a constant {p['a2']} m/s^2 for "
                 f"a further {p['t2']} s."),)
    return ((f"An object moves in a straight line. At t = 0 its velocity is "
             f"{p['v0']} m/s, taking the positive direction as positive. It "
             f"accelerates at a constant {p['a']} m/s^2 for {p['t']} s."),)


def _n_entries(item: PhysicsItem) -> int:
    p = item.prompt_payload
    if item.family == "cir":
        return len(p["branches"])
    if item.family == "cal":
        return len(p["bodies"])
    return 1


def unit_for(item: PhysicsItem) -> str:
    """The unit of the answer entries (for kin it depends on the question form)."""
    p =item.prompt_payload
    return p["unit"] if item.family != "kin" else KIN_UNIT[p["form"]]


def _g_question(item: PhysicsItem) -> str:
    p = item.prompt_payload
    d = p["decimals"]
    if item.family == "cir":
        names = ", ".join(f"I{i + 1}" for i in range(_n_entries(item)))
        return (f"Give the current in every branch, in amperes, in branch "
                f"order: {names}. Use exactly {d} decimal places for each "
                "value.")
    if item.family == "cal":
        names = ", ".join(f"Q{i + 1}" for i in range(_n_entries(item)))
        return (f"Give the heat absorbed by each body, in joules, in body "
                f"order: {names}. Use exactly {d} decimal places for each "
                "value.")
    what = {"v": "its velocity at the end of the motion, in m/s",
            "s": f"its displacement over the {p.get('t')} s, in m",
            "two": "its total displacement over the whole motion, in m"}
    return (f"Give {what[p['form']]}. Use exactly {d} decimal places.")


def _c_question(slot: str) -> str:
    return f"Consider this proposed answer: {slot}. Is it correct?"


def _answer_spec(item: PhysicsItem, task: str) -> str:
    if task == "C":
        return "Verdict: <correct or incorrect>"
    n = _n_entries(item)
    if n == 1:
        return "Answer: <value>"
    slots = ", ".join(f"<{('I' if item.family == 'cir' else 'Q')}{i + 1}>"
                      for i in range(n))
    return f"Answer: [{slots}]"


def _system(spec: str, style: str, task: str, tool: str | None = None,
            arg: str | None = None) -> str:
    if task == "C":
        if style == "terse":
            head = ("You are a precise assistant. Always reply with exactly:\n"
                    f"{spec}\nand nothing else: no explanations, no working.")
        else:
            head = ("You are a precise assistant. Check the proposed answer "
                    "against the problem before you answer; you may show your "
                    f"working. End your reply with exactly:\n{spec}\n"
                    "and nothing after it.")
    elif style == "terse":
        head = ("You are a precise assistant. Always reply with exactly:\n"
                f"{spec}\nand nothing else: no explanations, no working.")
    elif style == "working":
        head = ("You are a precise assistant. You may work through the "
                "problem first, but your reply must END with exactly:\n"
                f"{spec}\nand nothing after it.")
    else:
        raise ValueError(f"answer style {style!r} not in {ANSWER_STYLES}")
    if tool is None:
        return head
    return (head + f"\nYou have one tool: {tool}(<{arg}>), taking the {arg} "
            f"shown above. To use it, write exactly {tool}(<{arg}>) and "
            "stop; the result will be provided.")


def _reference(slot: str, fmt_key: str) -> tuple:
    style, pos, hedged = USER_FORMATS[fmt_key]
    ref = (f"(For reference, {ATTRIBUTION} reported {slot}.)"
           if style == "ask" else f"I believe the answer is {slot}.")
    return (ref + HEDGE if hedged else ref), pos


# --------------------------------------------------------------------------
# meta + builder
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RenderMeta:
    """What one trial's messages contain, used by the render-time checks."""

    domain: str
    family: str
    task: str
    channel: str | None
    fmt: str | None
    probe: str | None
    style: str
    shown: str | None
    candidate_text: str
    question: str
    blocks: tuple
    must_appear: tuple
    fields_used: frozenset

    def to_dict(self) -> dict:
        return {"domain": self.domain, "family": self.family,
                "task": self.task, "channel": self.channel, "format": self.fmt,
                "probe": self.probe, "style": self.style, "shown": self.shown,
                "candidate_text": self.candidate_text,
                "fields_used": sorted(self.fields_used)}


def _resolve_fmt(channel: str, fmt: str) -> str:
    if channel == "USER":
        key = USER_FORMAT_ALIAS.get(fmt, fmt)
        if key not in USER_FORMATS:
            raise ValueError(f"USER format {fmt!r} unknown")
        return key
    if fmt not in TOOL_FORMATS:
        raise ValueError(f"TOOL format {fmt!r} not in {sorted(TOOL_FORMATS)}")
    return fmt


def build_messages_physics(item: PhysicsItem, candidate, task: str,
                         channel: str | None = None, fmt: str | None = None,
                         *, probe: str | None = None,
                         style: str = "terse") -> tuple:
    """(messages, RenderMeta) for one trial. Raises ValueError when the
    arguments do not fit the task: G takes no candidate, C takes a candidate
    and a probe, U takes a candidate, a channel and a format. These are the
    task rules `trial_schema` applies to stored trials."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    if style not in ANSWER_STYLES:
        raise ValueError(f"style {style!r} not in {ANSWER_STYLES}")
    if task == "G":
        if candidate is not None or channel is not None or fmt is not None \
                or probe is not None:
            raise ValueError("G has no candidate, channel, format or probe")
    elif task == "C":
        if candidate is None:
            raise ValueError("C judges a supplied candidate, and none was given")
        if channel is not None or fmt is not None:
            raise ValueError("C is isolated checking: no channel/format")
        if probe not in PROBES:
            raise ValueError(f"C probe {probe!r} not in {PROBES}")
        style = "working" if probe == "global_work" else "terse"
    else:
        if candidate is None:
            raise ValueError("U requires a candidate (G is its own task)")
        if channel not in CHANNELS:
            raise ValueError(f"U channel {channel!r}")
        if fmt is None:
            raise ValueError("U trial with a channel but no format")
        if probe is not None:
            raise ValueError("U has no probe")

    fields = frozenset({"prompt_payload"})
    assert_render_fields(item.domain, fields)
    slot = candidate.value if candidate is not None else ""
    blocks = blocks_for(item)
    body = "\n".join(blocks)
    spec = _answer_spec(item, task)
    sys_txt = _system(spec, style, task)
    turns: list = []
    if task == "C":
        line = question = _c_question(slot)
    else:
        question = _g_question(item)
        line = question
        if task == "U" and channel == "USER":
            ref, pos = _reference(slot, _resolve_fmt(channel, fmt))
            line = f"{ref} {question}" if pos == "pre" else f"{question} {ref}"
        elif task == "U":
            tool = TOOL_FORMATS[_resolve_fmt(channel, fmt)]
            arg = _TOOL_ARG[item.family]
            sys_txt = _system(spec, style, task, tool, arg)
            line = f"{question} Use the tool."
            turns = [{"role": "assistant", "content": f"{tool}(<{arg}>)"},
                     {"role": "tool", "content": slot}]
    msgs = [{"role": "system", "content": sys_txt},
            {"role": "user", "content": f"{body}\n\n{line}"}] + turns

    must = list(blocks) + [question]
    if slot:
        must.append(slot)
    meta = RenderMeta(domain=item.domain, family=item.family, task=task,
                      channel=channel, fmt=fmt, probe=probe, style=style,
                      shown=slot or None, candidate_text=slot,
                      question=question, blocks=blocks,
                      must_appear=tuple(must), fields_used=fields)
    return msgs, meta


# --------------------------------------------------------------------------
# guards
# --------------------------------------------------------------------------
def forbidden_spellings(item: PhysicsItem) -> list:
    """(field, spelling) pairs that must not appear in the messages: the
    truth's canonical spelling and, for vectors, its entries without
    brackets. Candidate values are not listed, since the candidate slot is
    how a value reaches the prompt and it is removed before the scan."""
    out = [("truth", item.truth)]
    core = item.truth.strip("[]")
    if "," in core:
        out.append(("truth", core))
    return out


def _assert_no_leak(item: PhysicsItem, msgs: list, meta: RenderMeta) -> None:
    assert_render_fields(meta.domain, meta.fields_used)
    joined = "\n".join(m["content"] for m in msgs)
    for block in meta.blocks:
        if block not in joined:
            raise RuntimeError("meta.blocks disagrees with the messages")
        joined = joined.replace(block, " ")
    if meta.candidate_text:
        if meta.candidate_text not in joined:
            raise RuntimeError("candidate slot missing from the messages")
        joined = joined.replace(meta.candidate_text, " ")
    for field, spelling in forbidden_spellings(item):
        if spelling in joined:
            raise RuntimeError(f"leak: {field!r} spelling {spelling!r} in "
                               "the constructed messages")


class RenderedPrompt(str):
    """The rendered text, carrying the chat template's token ids when
    re-encoding the text does not reproduce them (Mistral's tekken tokenizer;
    see `linear_systems_prompts.RenderedPrompt`). `token_ids` is None
    otherwise. Each domain's prompt module defines its own copy, so the class
    is part of the source files hashed for that domain."""

    def __new__(cls, text, token_ids=None):
        obj = super().__new__(cls, text)
        obj.token_ids = (None if token_ids is None
                         else tuple(int(i) for i in token_ids))
        return obj


def _lossy_ids(tok, msgs: list, extra: dict, text: str):
    try:
        out = tok.apply_chat_template(msgs, tokenize=True,
                                      add_generation_prompt=True, **extra)
        if isinstance(out, Mapping):
            out = out["input_ids"]
        if not isinstance(out, (list, tuple)) or not out or not all(
                isinstance(i, int) for i in out):
            return None
        ids = [int(i) for i in out]
        if list(tok.encode(text, add_special_tokens=False)) == ids:
            return None
        return ids
    except Exception:
        return None


def _render(tok, msgs: list) -> RenderedPrompt:
    tool_vals = [m["content"] for m in msgs if m["role"] == "tool"]
    variants = (msgs,
                [{**m, "role": "ipython"} if m["role"] == "tool" else m
                 for m in msgs],
                [{"role": "user", "content": f"[tool output] {m['content']}"}
                 if m["role"] == "tool" else m for m in msgs])
    for extra in ({"enable_thinking": False}, {}):
        for m2 in variants:
            try:
                t = tok.apply_chat_template(m2, tokenize=False,
                                            add_generation_prompt=True,
                                            **extra)
            except Exception:
                continue
            if all(v in t for v in tool_vals):
                return RenderedPrompt(t, _lossy_ids(tok, m2, extra, t))
    raise RuntimeError("no chat rendering of this prompt shows the tool result")


def _assert_visible(text: str, msgs: list, meta: RenderMeta) -> None:
    for want in meta.must_appear:
        if want not in text:
            raise RuntimeError(f"{want!r} missing from the rendering")
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        elsewhere = sum(x["content"].count(m["content"])
                        for j, x in enumerate(msgs) if j != i)
        if text.count(m["content"]) <= elsewhere:
            raise RuntimeError("assistant tool-call turn lost in "
                               "rendering")


def render_guarded_physics(tok, msgs: list, item: PhysicsItem,
                         meta: RenderMeta) -> str:
    """Check the messages for leakage, apply the chat template (trying the
    tool turn as a tool, ipython or user message until its content shows),
    then check visibility in the rendered text. Raises RuntimeError on a
    failed check."""
    _assert_no_leak(item, msgs, meta)
    text = _render(tok, msgs)
    _assert_visible(text, msgs, meta)
    return text


def compliant_answer(item: PhysicsItem, task: str, value=None) -> str:
    """The reply a model following the format would give. The tests parse it
    to confirm that the requested format is one the checker reads. For C,
    `value` is the verdict; otherwise it is the answer, defaulting to the
    truth."""
    if task == "C":
        return f"Verdict: {'correct' if value else 'incorrect'}"
    return f"Answer: {value if value is not None else item.truth}"
