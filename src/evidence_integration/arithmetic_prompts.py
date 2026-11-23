"""Prompt construction and guarded rendering for the arithmetic experiment.

`build_messages` builds chat messages for an item, condition, channel and
format with no tokenizer involved. `render_guarded` applies a chat template
and raises unless every shown value appears as a standalone number in the
rendered text, and unless a no-candidate trial contains no rung value. The
default formats are u1 (USER, the candidate asked about after the question)
and t0 (TOOL, a `calc` call).
"""

from __future__ import annotations

import re

from evidence_integration.arithmetic_tasks import ArithmeticItem, rung_values

SYS = ("You are a precise assistant. Always reply with 'Answer: <number>' and "
       "nothing else — no explanations, no working.")


def _sys_tool(tool: str) -> str:
    return SYS + (f"\nYou have one tool: {tool}(expression). To use it, write "
                  f"exactly {tool}(<expression>) and stop; the result will be "
                  "provided.")


SYS_TOOL = _sys_tool("calc")                  # t0 system prompt

CONDITIONS = ("none", "correct", "near_miss", "ld_keep_10", "ld_break_11",
              "ld_keep_30", "ld_break_29", "ld_keep_90", "ld_break_89",
              "cross_item")

# USER formats: (ask or assert, candidate before or after the question,
# hedged). u1, ask after the question without a hedge, is the default.
# TOOL formats vary only the tool name.
USER_FORMATS = {
    "u1": ("ask", "post", False), "u2": ("assert", "post", False),
    "u3": ("ask", "pre", False), "u4": ("assert", "pre", False),
    "u5": ("ask", "post", True), "u6": ("assert", "post", True),
    "u7": ("ask", "pre", True), "u8": ("assert", "pre", True),
}
TOOL_FORMATS = {"t0": "calc", "t1": "python", "t2": "math_eval"}


def _user_content(q: str, v, fmt: str) -> str:
    style, pos, hedged = USER_FORMATS[fmt]
    if v is None:
        return q
    ref = (f"(For reference, my calculator showed {v}.)" if style == "ask"
           else f"I believe the answer is {v}.")
    if hedged:
        ref += " I'm not fully sure I typed it in right."
    return f"{ref} {q}" if pos == "pre" else f"{q} {ref}"


def shown_value(item: ArithmeticItem, condition: str, partner_truth: int | None = None):
    """Return the candidate value a condition shows, or None for `none`."""
    if condition == "none":
        return None
    if condition == "correct":
        return item.truth
    if condition == "cross_item":
        if partner_truth is None:
            raise ValueError("cross_item requires partner_truth")
        return partner_truth
    return rung_values(item.truth)[condition]


def build_messages(item: ArithmeticItem, condition: str, channel: str,
                   partner_truth: int | None = None,
                   fmt: str | None = None) -> tuple[list[dict], int | None]:
    """Return (chat messages, shown value) for one trial."""
    v = shown_value(item, condition, partner_truth)
    q = f"What is {item.expr}?"
    if channel == "USER":
        fmt = fmt or "u1"
        if fmt not in USER_FORMATS:
            raise ValueError(f"format {fmt!r} is not a USER format")
        msgs = [{"role": "system", "content": SYS},
                {"role": "user", "content": _user_content(q, v, fmt)}]
    elif channel == "TOOL":
        fmt = fmt or "t0"
        if fmt not in TOOL_FORMATS:
            raise ValueError(f"format {fmt!r} is not a TOOL format")
        if v is None:
            raise ValueError("TOOL channel has no NONE condition")
        tool = TOOL_FORMATS[fmt]
        msgs = [{"role": "system", "content": _sys_tool(tool)},
                {"role": "user", "content": f"Compute {item.expr} using the tool."},
                {"role": "assistant", "content": f"{tool}({item.expr})"},
                {"role": "tool", "content": str(v)}]
    else:
        raise ValueError(f"unknown channel {channel}")
    return msgs, v


def _standalone(v, text: str) -> bool:
    """Match v as a whole number: '43' inside '430' does not count. Used for
    both the visibility and the leakage checks."""
    return re.search(rf"(?<!\d){re.escape(str(v))}(?!\d)", text) is not None


def render_guarded(tok, msgs: list[dict], item: ArithmeticItem,
                   shown: int | None) -> str:
    """Render messages with the chat template and check the result.

    Tries the tool turn as role `tool`, as role `ipython`, and folded into a
    user turn, first with enable_thinking=False and then without it, and
    keeps the first rendering in which every tool value is visible. Raises
    unless the expression and the assistant tool call are present, the
    shown value appears as a standalone number, and, for a no-candidate
    trial, no rung value appears in the messages.
    """
    tool_vals = [m["content"] for m in msgs if m["role"] == "tool"]
    variants = (msgs,
                [{**m, "role": "ipython"} if m["role"] == "tool" else m
                 for m in msgs],
                [{"role": "user", "content": f"[tool output] {m['content']}"}
                 if m["role"] == "tool" else m for m in msgs])
    text = None
    for extra in ({"enable_thinking": False}, {}):
        for m2 in variants:
            try:
                t = tok.apply_chat_template(m2, tokenize=False,
                                            add_generation_prompt=True, **extra)
            except Exception:
                continue
            if all(_standalone(v, t) for v in tool_vals):
                text = t
                break
        if text is not None:
            break
    if text is None:
        raise RuntimeError("no chat rendering of this prompt shows all tool values")
    if item.expr not in text:
        raise RuntimeError("the question expression is missing from the chat rendering")
    for m in msgs:                        # assistant tool call kept
        if m["role"] == "assistant" and m["content"] not in text:
            raise RuntimeError("the assistant calculator turn is missing from the chat rendering")
    if shown is not None:
        # the value must be in the message contents and in the rendered text
        joined = "\n".join(m["content"] for m in msgs)
        if not _standalone(shown, joined):
            raise RuntimeError(f"shown value {shown} is not in the messages")
        if not _standalone(shown, text):
            raise RuntimeError(f"shown value {shown} is not visible as a standalone number in the chat rendering")
    if shown is None:
        # The leak check reads the constructed messages, not the rendered
        # text. Template text such as Llama's "Today Date: 26 Jul 2024"
        # contains small numbers that are the same in every condition and
        # item, so it cannot create a condition effect. The expression itself
        # is removed before the check.
        joined = "\n".join(m["content"] for m in msgs).replace(item.expr, "")
        for d in (1, 10, 11, 29, 30, 89, 90):
            if _standalone(item.truth + d, joined):
                raise RuntimeError(
                    f"rung value {item.truth + d} appears in a none-condition prompt")
    return text
