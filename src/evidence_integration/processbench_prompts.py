"""Chat assembly and rendered-text guards for the ProcessBench experiment.

`processbench_tasks.render_parts` builds the message contents and checks
them; this module assigns the roles, renders through the chat template and
checks the final text. The tool channel and the template fallback are
imported from `word_problems_prompts` (the four-message tool shape, the tool
name read from the attribution sentence, the tool -> ipython -> user
fallback, token ids carried on `RenderedPrompt`), so a value-shown use trial
here renders exactly as the word-problem trial with the same value.
"""

from __future__ import annotations

from evidence_integration.word_problems_tasks import RenderGuardError
from evidence_integration.processbench_tasks import _CHROME, Trial, _digit_bounded, render_parts
from evidence_integration.word_problems_prompts import _render, _tool_clause, tool_call, tool_name


def build_messages(trial: Trial) -> list[dict]:
    """Chat messages for one trial: system and user, plus the assistant call
    and tool result for a tool-channel trial."""
    parts = render_parts(trial)
    if trial.channel != "tool":
        return [{"role": "system", "content": parts["system"]},
                {"role": "user", "content": parts["user"]}]
    tool = tool_name(trial.fmt)
    return [{"role": "system", "content": parts["system"] + _tool_clause(tool)},
            {"role": "user", "content": f"{parts['user']}\n\nUse the tool."},
            {"role": "assistant", "content": tool_call(tool, trial.question)},
            {"role": "tool", "content": parts["tool"]}]


def assert_visible(text: str, msgs: list[dict], trial: Trial) -> None:
    """Raise `RenderGuardError` unless the rendered text shows every system
    and user turn, the solution and the shown value whole, keeps reference
    wording out of solve and value-judge trials, and keeps the tool call."""
    tid = trial.trial_id
    if trial.question not in text:
        raise RenderGuardError(f"{tid}: question lost in rendering")
    for m in msgs:
        if m["role"] in ("system", "user") and m["content"] not in text:
            raise RenderGuardError(f"{tid}: {m['role']} turn lost in rendering")
    if trial.solution is not None and trial.solution not in text:
        raise RenderGuardError(f"{tid}: solution lost in rendering")
    if trial.condition in ("solve", "c_val") and any(m in text for m in _CHROME):
        raise RenderGuardError(f"{tid}: reference chrome in the rendering")
    if trial.shown is not None and not _digit_bounded(trial.shown, text):
        raise RenderGuardError(f"{tid}: shown value {trial.shown} not visible")
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        # Count, not containment: the call string must appear in the text more
        # often than its copies elsewhere in the messages, so a dropped call
        # turn is not hidden by the same string in another turn.
        elsewhere = sum(x["content"].count(m["content"])
                        for j, x in enumerate(msgs) if j != i)
        if text.count(m["content"]) <= elsewhere:
            raise RenderGuardError(f"{tid}: tool-call turn lost in rendering")


def render_guarded(tok, trial: Trial):
    """Return (rendered prompt, messages) with every guard applied. The prompt
    is a `RenderedPrompt`: the text, plus token ids where the text does not
    re-tokenize to the template's ids."""
    msgs = build_messages(trial)
    text = _render(tok, msgs)
    assert_visible(text, msgs, trial)
    return text, msgs


def render_reader(tok, msgs: list[dict]):
    """Render the answer-extraction reader's prompt through the same template
    fallback and check that every turn is visible."""
    text = _render(tok, msgs)
    for m in msgs:
        if m["content"] not in text:
            raise RenderGuardError(f"reader: {m['role']} turn lost in rendering")
    return text
