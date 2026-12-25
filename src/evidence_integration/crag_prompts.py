"""Chat assembly and rendered-text guards for the CRAG retrieval experiment.

`crag_tasks.render_parts` builds the message contents and checks them; this
module adds the roles, renders through the chat template and checks the
final text. Every prompt is a system turn and a user turn: the search result
sits in the user turn, where a retrieval pipeline puts it, so no tool turn is
assembled. Rendering reuses the word-problem template path
(`word_problems_prompts._render`), which disables thinking at template time
where the template supports it and carries token ids on the returned
`RenderedPrompt` when the text alone would not reproduce them.
"""

from __future__ import annotations

import re

from evidence_integration.word_problems_tasks import RenderGuardError
from evidence_integration.crag_tasks import _CHROME, JUDGE_EFFORT, Trial, find_in, render_parts
from evidence_integration.word_problems_prompts import _render


def build_messages(trial: Trial) -> list[dict]:
    """The trial's system and user messages."""
    parts = render_parts(trial)
    return [{"role": "system", "content": parts["system"]},
            {"role": "user", "content": parts["user"]}]


def assert_visible(text: str, msgs: list[dict], trial: Trial) -> None:
    """Raise RenderGuardError unless the rendered text keeps the question,
    both turns and the evidence whole, carries no search-result wording in
    the solve and value-checking conditions, and shows the shown value."""
    tid = trial.trial_id
    if trial.question not in text:
        raise RenderGuardError(f"{tid}: question lost in rendering")
    for m in msgs:
        if m["content"] not in text:
            raise RenderGuardError(f"{tid}: {m['role']} turn lost in rendering")
    if trial.evidence is not None and trial.evidence not in text:
        raise RenderGuardError(f"{tid}: evidence lost in rendering")
    if trial.condition in ("solve", "c_val") and any(m in text for m in _CHROME):
        raise RenderGuardError(f"{tid}: search chrome in the rendering")
    if trial.condition in ("c_val", "u_val") and trial.shown not in text:
        raise RenderGuardError(f"{tid}: shown value not visible")
    if trial.condition == "u_pass" and not find_in(trial.shown, text, trial.kind):
        raise RenderGuardError(f"{tid}: passage value not visible")


def render_guarded(tok, trial: Trial):
    """(rendered prompt, messages) with every guard applied. The prompt is a
    `word_problems_prompts.RenderedPrompt`: the text, plus token ids where
    the text does not round-trip through the tokenizer."""
    msgs = build_messages(trial)
    text = _render(tok, msgs)
    assert_visible(text, msgs, trial)
    return text, msgs


def render_reader(tok, msgs: list[dict]):
    """The reader's prompt, rendered the same way, with both turns checked."""
    text = _render(tok, msgs)
    for m in msgs:
        if m["content"] not in text:
            raise RenderGuardError(f"reader: {m['role']} turn lost in rendering")
    return text


def render_judge(tok, msgs: list[dict], date: str) -> str:
    """The judge's prompt through its own chat template (harmony for
    gpt-oss) at JUDGE_EFFORT. The template writes the current date into its
    system turn. That line is replaced with `date`, the day the question was
    asked, so the prompt does not depend on when the judge runs. Every turn
    must survive whole."""
    text = tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True,
                                   reasoning_effort=JUDGE_EFFORT)
    text = re.sub(r"Current date: \d{4}-\d{2}-\d{2}", f"Current date: {date}",
                  text, count=1)
    for m in msgs:
        if m["content"] not in text:
            raise RenderGuardError(f"judge: {m['role']} turn lost in rendering")
    return text


def prompt_tokens(tok, prompt) -> int:
    """Prompt length in the ids the engine will be handed."""
    ids = getattr(prompt, "token_ids", None)
    return len(ids) if ids else len(tok.encode(prompt, add_special_tokens=False))
