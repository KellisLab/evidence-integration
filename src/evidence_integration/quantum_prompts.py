"""Prompt construction for the quantum domain: generation (G), checking (C)
and use (U) trials.

`build_messages_quantum` builds the chat messages and a `RenderMeta` without
touching a tokenizer. `render_guarded_quantum` then checks them and renders
with the model's chat template: the record fields read are allowed for the
domain (`trial_schema.assert_render_fields`), the truth's spelling does not
appear once the problem blocks, the question and the candidate are stripped,
every block, the question and the candidate appear verbatim in the rendered
text, and an assistant tool-call turn survives rendering.

Layouts (one per family, the same for every trial):
  stab   one generator per line, sign then operators, qubits 1..n:
             + X1 X3
             - Z2 Z4
         X-type rows first, then Z-type rows. The only other integers are
         the qubit count, qubit indices and the requested number of strings.
  pt     the diagonal energies in increasing order, the rows of V numbered
         from 1, and the target level.
Answer formats are the ones `quantum_checks` reads: 'Answer: +0101, -0110,
...' and 'Answer: -7/6'. The TOOL channel uses two tool names, `qcalc` and
`specsolve`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from evidence_integration.quantum_tasks import QuantumItem
from evidence_integration.arithmetic_prompts import USER_FORMATS
from evidence_integration.trial_schema import assert_render_fields

TASKS = ("G", "C", "U")
CHANNELS = ("USER", "TOOL")
ANSWER_STYLES = ("terse", "working")
PROBES = ("global", "global_work")
TOOL_FORMATS = {"qcalc": "qcalc", "specsolve": "specsolve"}
USER_FORMAT_ALIAS = {"plain": "u1", "hedged": "u5", "asserted": "u2"}
ATTRIBUTION = "my solver"
HEDGE = " I'm not fully sure I typed it in right."
_TOOL_ARG = {"stab": "generators", "pt": "system"}


def blocks_for(item: QuantumItem) -> tuple:
    """The problem text blocks of an item, rendered from its prompt payload."""
    p = item.prompt_payload
    if item.family == "stab":
        return ((f"An {p['n']}-qubit stabilizer state is fixed by the following "
                 f"{p['n']} signed Pauli generators, one per line (qubits are "
                 f"numbered 1 to {p['n']}):\n" + "\n".join(p["generators"])),)
    energies = ", ".join(f"E{i + 1} = {e}" for i, e in enumerate(p["energies"]))
    rows = "\n".join(f"row {i + 1}: [{', '.join(str(x) for x in row)}]"
                     for i, row in enumerate(p["rows"]))
    return ((f"H0 is diagonal with energies {energies} (increasing order).\n"
             f"V is symmetric with zero diagonal (rows numbered from 1):\n"
             f"{rows}"),)


def _g_question(item: QuantumItem) -> str:
    p = item.prompt_payload
    if item.family == "stab":
        return (f"Give the {p['n_strings']} signed computational-basis strings "
                f"in the state's support, each as a sign followed by {p['n']} "
                "bits (qubit 1 leftmost), in increasing binary order, with "
                "the overall phase chosen so that the first listed sign is +.")
    return (f"Give the second-order energy correction E_n^(2) for level "
            f"n = {p['level']}, in the same units, as an exact reduced "
            "fraction.")


def _c_question(slot: str) -> str:
    return f"Consider this proposed answer: {slot}. Is it correct?"


def _answer_spec(item: QuantumItem, task: str) -> str:
    if task == "C":
        return "Verdict: <correct or incorrect>"
    if item.family == "stab":
        return "Answer: <+bits, -bits, ...>"
    # The placeholder describes the value in words, since a symbolic '<p/q>'
    # can be copied verbatim as the answer.
    return "Answer: <exact reduced fraction>"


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


@dataclass(frozen=True)
class RenderMeta:
    """What a trial's messages contain, for the render-time checks and the
    stored trial record."""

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


def build_messages_quantum(item: QuantumItem, candidate, task: str,
                       channel: str | None = None, fmt: str | None = None,
                       *, probe: str | None = None,
                       style: str = "terse") -> tuple:
    """Return (messages, RenderMeta) for one trial.

    G takes no candidate, channel, format or probe. C takes a candidate and a
    probe ('global' renders the terse style, 'global_work' the working style).
    U takes a candidate, a channel and a format: USER puts the candidate in a
    reference sentence (aliases 'plain', 'hedged', 'asserted' map to the
    arithmetic user formats); TOOL adds an assistant tool call and a tool turn
    whose content is the candidate.
    """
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


def forbidden_spellings(item: QuantumItem) -> list:
    """(field, spelling) pairs that must not appear in the messages."""
    out =[("truth", item.truth)]
    return out


def _assert_no_leak(item: QuantumItem, msgs: list, meta: RenderMeta) -> None:
    assert_render_fields(meta.domain, meta.fields_used)
    joined = "\n".join(m["content"] for m in msgs)
    for block in meta.blocks:
        if block not in joined:
            raise RuntimeError("meta.blocks disagrees with the messages")
        joined = joined.replace(block, " ")
    if meta.candidate_text and meta.candidate_text not in joined:
        raise RuntimeError("candidate slot missing from the messages")
    # The question is a fixed template that carries digits (the level index,
    # the superscript in E_n^(2), and in C the candidate). It is stripped like
    # the blocks so a short integer truth is not mistaken for a leak, and then
    # the candidate is stripped wherever else it stands.
    if meta.question not in joined:
        raise RuntimeError("meta.question disagrees with the messages")
    joined = joined.replace(meta.question, " ")
    if meta.candidate_text:
        joined = joined.replace(meta.candidate_text, " ")
    for field, spelling in forbidden_spellings(item):
        if spelling in joined:
            raise RuntimeError(f"leak: {field!r} spelling {spelling!r} in "
                               "the constructed messages")


class RenderedPrompt(str):
    """The rendered text, carrying the chat template's token ids when
    re-encoding the text does not reproduce them (see
    `linear_systems_prompts.RenderedPrompt`). `token_ids` is None otherwise."""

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
    """Render with the chat template, trying the `tool` role, the `ipython`
    role and the result folded into a user turn, with and without
    `enable_thinking=False`. The first rendering that shows every tool result
    is used."""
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


def render_guarded_quantum(tok, msgs: list, item: QuantumItem,
                       meta: RenderMeta) -> str:
    """Check the messages for leaks, render them and check visibility;
    returns the rendered prompt."""
    _assert_no_leak(item, msgs, meta)
    text = _render(tok, msgs)
    _assert_visible(text, msgs, meta)
    return text


def compliant_answer(item: QuantumItem, task: str, value=None) -> str:
    """A reply in the required format: a verdict for C (`value` truthy means
    correct), otherwise an answer line with `value` or the truth."""
    if task == "C":
        return f"Verdict: {'correct' if value else 'incorrect'}"
    return f"Answer: {value if value is not None else item.truth}"
