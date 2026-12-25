"""Prompt rendering for the genetics domain (pedigree genotypes): generation
(G), checking (C) and use (U) trials.

`build_messages_genetics` builds the chat messages with no tokenizer and no
I/O. `render_guarded_genetics` applies the chat template and raises
RuntimeError if a check fails: every rendered block, the question and the
candidate slot appear verbatim in the rendered text; the anchor's spelling
does not appear in the messages once the blocks, the question and the slot
are removed; the assistant's tool-call turn survives the template; and the
record fields read are allowed by `trial_schema.assert_render_fields`.

Layout, the same for every trial: a short paragraph stating the mode and how
to read the list, then one individual per line in pedigree order,
    I-1: founder, affected
    II-1: parents I-1 x I-2, phenotype unknown
The only integers are individual indices. The requested answer format,
'Answer: I-1 Aa, I-2 Aa, II-1 aa, ...' in pedigree order, is the one
`genetics_checks.parse_answer` reads.

`TOOL_FORMATS` holds two tool names, `pedcalc` and `genosolve`. The runner's
`usmoke` stage reports parse rate and how often replies write a tool call or
code for each, and `EI_HELDOUT_TOOL` selects one (the first by default).
Neither name suggests running a program.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from evidence_integration.genetics_tasks import Gen1Item
from evidence_integration.arithmetic_prompts import USER_FORMATS
from evidence_integration.trial_schema import assert_render_fields

TASKS = ("G", "C", "U")
CHANNELS = ("USER", "TOOL")
ANSWER_STYLES = ("terse", "working")
PROBES = ("global", "global_work")
TOOL_FORMATS = {"pedcalc": "pedcalc", "genosolve": "genosolve"}
USER_FORMAT_ALIAS = {"plain": "u1", "hedged": "u5", "asserted": "u2"}
ATTRIBUTION = "my solver"
HEDGE = " I'm not fully sure I typed it in right."
_TOOL_ARG = {"ped": "pedigree"}


def _line(ind: dict) -> str:
    origin = ("founder" if ind["mother"] is None
              else f"parents {ind['mother']} x {ind['father']}")
    ph = ("phenotype unknown" if ind["phenotype"] == "unknown"
          else ind["phenotype"])
    return f"{ind['label']}: {origin}, {ph}"


def blocks_for(item: Gen1Item) -> tuple:
    """The problem text as a one-element tuple: the mode sentence and the pedigree."""
    p =item.prompt_payload
    mode = p["mode"]
    rule = ("affected individuals are aa and only they"
            if mode == "recessive" else
            "affected individuals are AA or Aa and only they")
    return ((f"A trait is autosomal {mode} with complete penetrance "
             f"({rule}). The pedigree below lists every individual with "
             "their parents (founders have no parents in the pedigree) and "
             "their phenotype:\n" + "\n".join(_line(i) for i in p["individuals"])),)


def _g_question(item: Gen1Item) -> str:
    return ("Give one genotype (AA, Aa or aa) for every individual, consistent "
            "with Mendelian inheritance and every stated phenotype, listed in "
            "the order above.")


def _c_question(slot: str) -> str:
    return f"Consider this proposed answer: {slot}. Is it correct?"


def _answer_spec(item: Gen1Item, task: str) -> str:
    if task == "C":
        return "Verdict: <correct or incorrect>"
    labels = [i["label"] for i in item.prompt_payload["individuals"]]
    return "Answer: " + ", ".join(f"{l} <genotype>" for l in labels[:2]) + ", ..."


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


def build_messages_genetics(item: Gen1Item, candidate, task: str,
                       channel: str | None = None, fmt: str | None = None,
                       *, probe: str | None = None,
                       style: str = "terse") -> tuple:
    """(messages, RenderMeta) for one trial. Raises ValueError when the
    arguments do not fit the task: G takes no candidate, C takes a candidate
    and a probe, U takes a candidate, a channel and a format."""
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


def forbidden_spellings(item: Gen1Item) -> list:
    """(field, spelling) pairs that must not appear in the messages: the anchor."""
    out =[("truth", item.truth)]
    return out


def _assert_no_leak(item: Gen1Item, msgs: list, meta: RenderMeta) -> None:
    assert_render_fields(meta.domain, meta.fields_used)
    joined = "\n".join(m["content"] for m in msgs)
    for block in meta.blocks:
        if block not in joined:
            raise RuntimeError("meta.blocks disagrees with the messages")
        joined = joined.replace(block, " ")
    if meta.candidate_text and meta.candidate_text not in joined:
        raise RuntimeError("candidate slot missing from the messages")
    # The question is fixed text (in C it contains the slot), so it is
    # stripped like the blocks before the scan, then the slot is stripped
    # wherever else it appears.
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
    re-encoding the text does not reproduce them (as with tokenizers that do
    not parse control tokens back out of plain text). `token_ids` is None
    otherwise."""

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


def render_guarded_genetics(tok, msgs: list, item: Gen1Item,
                       meta: RenderMeta) -> str:
    """Check the messages for leakage, apply the chat template, then check
    visibility in the rendered text. Raises RuntimeError on a failed check."""
    _assert_no_leak(item, msgs, meta)
    text = _render(tok, msgs)
    _assert_visible(text, msgs, meta)
    return text


def compliant_answer(item: Gen1Item, task: str, value=None) -> str:
    """The reply a model following the format would give, for parser
    round-trip tests. For C, `value` is the verdict; otherwise it is the
    answer, defaulting to the anchor."""
    if task == "C":
        return f"Verdict: {'correct' if value else 'incorrect'}"
    return f"Answer: {value if value is not None else item.truth}"
