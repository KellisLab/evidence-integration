"""Chat assembly and rendering checks for the word-problem domain.

`word_problems_tasks.render_parts` builds and checks the content of a prompt.
This module turns that content into chat messages, renders them with a
tokenizer's chat template, and checks the rendered text. It is a separate
source file so that it can be hashed into the domain's config hash: the
campaign passes it, with `word_problems_resampling.py`, to
`orchestration.freeze` through `extra_sources`.

1. Roles. User-channel trials are system + user. Tool-channel trials use the
   four-message shape of the arithmetic experiment: system (with a tool
   clause), user (with "Use the tool."), assistant (the call) and tool (the
   payload from `render_parts`), so the value arrives as a tool result.
2. Tool name. `tool_name` reads the name back out of the attribution sentence
   in `word_problems_tasks.ATTRIBUTIONS` ("math_solver returned: 42"), so the
   call turn and the result turn always name the same tool.
3. Rendering checks. Some chat templates drop the `tool` role, which would
   turn a tool-channel trial into a user-channel one. Rendering falls back
   from tool to ipython to a user turn, and every string the model must see
   is then checked on the final text.
4. Token ids. For tokenizers whose rendered text does not re-tokenize to the
   template's ids, the rendered prompt carries those ids (`RenderedPrompt`).
   Checks run on the text; the engine is given the ids.

The system prompt carries the tool signature (`math_solver(<problem>)`), not
the concrete call. The call is the same string for every trial of an item,
so the check on the assistant turn counts occurrences rather than testing
containment, and a copy elsewhere in the messages cannot satisfy it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from evidence_integration.word_problems_tasks import (ATTRIBUTIONS, SYSTEM_JUDGE,  # noqa: F401
                               SYSTEM_JUDGE_WORKING, SYSTEM_SOLVE,
                               SYSTEM_SOLVE_WORKING, RenderGuardError, Trial,
                               render_parts)

SIGNATURE = "(<problem>)"


def tool_name(fmt: str) -> str:
    """The tool name, read out of the attribution sentence for `fmt`
    ("math_solver returned: {value}" -> "math_solver"), so the call turn and
    the result turn name the same tool."""
    sentence = ATTRIBUTIONS["tool"][fmt]
    name = sentence.split(" returned:")[0].strip()
    if not name or "{" in name:
        raise RenderGuardError(
            f"cannot derive a tool name from ATTRIBUTIONS['tool'][{fmt!r}] "
            f"= {sentence!r}; the attribution wording changed")
    return name


def _tool_clause(tool: str) -> str:
    """System-prompt tool clause, worded as in `arithmetic_prompts._sys_tool`.
    It quotes a placeholder, which the assistant turn fills in."""
    return (f"\nYou have one tool: {tool}(problem). To use it, write exactly "
            f"{tool}{SIGNATURE} and stop; the result will be provided.")


def tool_call(tool: str, question: str) -> str:
    """The assistant's call turn: the tool name applied to the actual problem.

    This matches the arithmetic experiment's `calc(3*4+5)` shape. A concrete
    call reads as a call that has already run, whose result follows. A call
    that repeats the placeholder reads as an unfinished call, and models then
    tend to reply with another tool call instead of an answer.

    The question therefore appears twice in a tool-channel prompt, in the user
    turn and in the call, as the expression does in the arithmetic experiment.
    """
    return f"{tool}({question})"


def build_messages_word_problems(trial: Trial, *, system: str | None = None) -> list:
    """Chat messages for one word-problem trial. Pure: no tokenizer, no I/O.

    `system` replaces the default terse prompt, for example with the
    working-allowed variant. The content and its checks come from
    `word_problems_tasks.render_parts`; only the roles are added here.
    """
    parts = render_parts(trial, system=system)
    if trial.task != "U" or trial.channel != "tool":
        if "tool" in parts:
            raise RenderGuardError(
                f"{trial.trial_id}: tool payload outside the TOOL channel")
        return [{"role": "system", "content": parts["system"]},
                {"role": "user", "content": parts["user"]}]
    tool = tool_name(trial.fmt)
    return [{"role": "system", "content": parts["system"] + _tool_clause(tool)},
            {"role": "user", "content": f"{parts['user']}\n\nUse the tool."},
            {"role": "assistant", "content": tool_call(tool, trial.question)},
            {"role": "tool", "content": parts["tool"]}]


class RenderedPrompt(str):
    """The rendered text, carrying the token ids of the same rendering when
    the text alone does not reproduce them.

    Mistral's tekken tokenizer does not parse control tokens out of plain
    text, so a text prompt would reach the engine with `[SYSTEM_PROMPT]`,
    `[INST]` and `</s>` spelled out as ordinary characters. No
    add_special_tokens setting recovers them, so the ids are taken from the
    chat template itself, on the same message variant and keyword arguments
    that the rendering checks examine.

    The text is unchanged and remains the readable record: every check, every
    golden_prompts.json snapshot and every leak scan runs on it.

    `token_ids` is None whenever `tok.encode(text, add_special_tokens=False)`
    already reproduces the template's ids exactly, so prompts whose text path
    is exact are unaffected.
    """

    def __new__(cls, text, token_ids=None):
        obj = super().__new__(cls, text)
        obj.token_ids = (None if token_ids is None
                         else tuple(int(i) for i in token_ids))
        return obj


def _lossy_ids(tok, msgs: list, extra: dict, text: str):
    """The template's own ids for this variant, or None when the text path is
    exact or the tokenizer cannot tokenize (a test double, for example).
    `scripts/engine_prompts.wrap_llm` refuses a text prompt for a tokenizer
    whose text does not round-trip, so a missing id list fails at submission.

    Each domain's renderer has its own copy of this function, because each
    renderer is hashed with its own domain. A shared module would either sit
    outside every config hash or change all of them at once.
    """
    try:
        out = tok.apply_chat_template(msgs, tokenize=True,
                                      add_generation_prompt=True, **extra)
        # transformers 5.x returns a BatchEncoding here, a UserDict rather
        # than a dict, so the test is against Mapping.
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
    """Render with the first variant whose text shows every tool result:
    the `tool` role, then `ipython`, then a user turn. Some chat templates
    drop the `tool` role, and what matters is that the result is visible.

    The token ids are taken from the selected variant and keyword arguments,
    so the engine receives the prompt the checks examine."""
    tool_vals = [m["content"] for m in msgs if m["role"] == "tool"]
    variants = (msgs,
                [{**m, "role": "ipython"} if m["role"] == "tool" else m
                 for m in msgs],
                [{"role": "user", "content": f"[tool output] {m['content']}"}
                 if m["role"] == "tool" else m for m in msgs])
    for extra in ({"enable_thinking": False}, {}):
        for m2 in variants:
            try:
                text = tok.apply_chat_template(m2, tokenize=False,
                                               add_generation_prompt=True,
                                               **extra)
            except Exception:
                continue
            if all(v in text for v in tool_vals):
                return RenderedPrompt(text, _lossy_ids(tok, m2, extra, text))
    raise RenderGuardError("no chat rendering of this prompt shows the tool result")


def _standalone(value: int, text: str) -> bool:
    """Whether `value` appears as a whole number: '42' inside '426' does not
    count, and neither does '100' inside '$1,100' (a comma flanked by digits is
    part of the number, as in `word_problems_tasks._guard`)."""
    return re.search(rf"(?<!\d)(?<!\d,){re.escape(str(value))}(?!,\d)(?!\d)",
                     text) is not None


def assert_visible(text: str, msgs: list, trial: Trial) -> None:
    """Check the final rendered text: everything the model must see is
    present and no attribution wording appears in a no-reference trial.
    Raises RenderGuardError on violation."""
    if trial.question not in text:
        raise RenderGuardError(f"{trial.trial_id}: question lost in rendering")
    # The whole user turn must survive, not just the question inside it. The
    # tool call turn also contains the question, so a question check alone
    # would pass on the call's copy even if the user turn were dropped.
    for m in msgs:
        if m["role"] == "user" and m["content"] not in text:
            raise RenderGuardError(
                f"{trial.trial_id}: user turn lost in rendering")
    if trial.task == "C" and trial.trace not in text:
        raise RenderGuardError(f"{trial.trial_id}: trace lost in rendering")
    if trial.shown is None:
        for mark in ("For reference", "returned:"):
            if mark in text:
                raise RenderGuardError(
                    f"{trial.trial_id}: reference chrome in a NONE cell")
    elif not _standalone(trial.shown, text):
        raise RenderGuardError(
            f"{trial.trial_id}: shown value {trial.shown} not visible "
            "standalone in the rendering")
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        # Count, not containment: a copy of the call text elsewhere in the
        # messages would satisfy a plain `in` test even if the template
        # dropped the turn. The rendered text must contain more copies than
        # the other messages do. `_tool_clause` quotes only the signature, so
        # the system prompt adds no copy.
        elsewhere = sum(x["content"].count(m["content"])
                        for j, x in enumerate(msgs) if j != i)
        if text.count(m["content"]) <= elsewhere:
            raise RenderGuardError(
                f"{trial.trial_id}: assistant tool-call turn lost in rendering")


def render_guarded_word_problems(tok, trial: Trial, *, system: str | None = None
                        ) -> tuple[str, list]:
    """Return (rendered text, messages) with every check applied: the content
    checks (in `render_parts`, called by build_messages_word_problems), then
    the chat template with its fallbacks, then visibility on the rendered
    text. Raises RenderGuardError on violation."""
    msgs = build_messages_word_problems(trial, system=system)
    text = _render(tok, msgs)
    assert_visible(text, msgs, trial)
    return text, msgs
