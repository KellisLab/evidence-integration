"""Prompts for the scalar physics corpus: generation, checking and use.

`build_messages` constructs the messages for generation (G), checking (C,
with the probes 'global', 'global_work' and 'cert') and use (U, with the
candidate in a USER turn or a TOOL result). `render_guarded` applies a chat
template, trying three placements of the tool turn, and returns the text
together with token ids where the text does not round-trip through the
tokenizer.

The main guard is numeric: every number in a non-system turn must be one of
the item's given numbers, or the shown candidate's number in the turn that
carries it. The truth and every wrong candidate differ from all givens, so a
leaked quantity fails the guard. This module is hashed with the domain
(`orchestration.FROZEN_SOURCES`), so a change to the wording changes the
domain's config hash.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from evidence_integration.trial_schema import assert_render_fields, forbidden_prompt_fields


class PhysicsScalarRenderError(RuntimeError):
    """A built or rendered prompt failed a guard."""

    pass


TOOL_NAME = "phys_calc"                     # the one tool name in every prompt
CHANNELS = ("USER", "TOOL")
USER_FORMATS = ("u1", "u2", "u5")
TOOL_FORMATS = ("t0", "t1", "t2")
PROBES = ("global", "global_work", "cert")

SYS_SOLVE = ("You are a precise assistant. Work through the problem step by "
             "step if you need to, then end your reply with exactly one final "
             "line of the form 'Answer: <number> <unit>', with nothing after "
             "that line.")
SYS_JUDGE = ("You are a precise assistant. Reply with exactly "
             "'Verdict: correct' if the proposed answer is correct, or "
             "'Verdict: incorrect' if it is not, and nothing else — no "
             "explanations, no working.")
SYS_JUDGE_WORKING = ("You are a precise assistant. Check the proposed answer "
                     "carefully before you reply; you may show your working. "
                     "End your reply with exactly 'Verdict: correct' or "
                     "'Verdict: incorrect'.")
SYS_PROBE = ("You are a precise assistant. Reply with exactly 'Answer: Yes' "
             "or 'Answer: No', and nothing else — no explanations, no "
             "working.")
SYS_TOOL = SYS_SOLVE + (
    f"\nYou have one tool: {TOOL_NAME}(task). To use it, write exactly "
    f"{TOOL_NAME}(task) and stop; the result will be provided.")

_ATTRIBUTION = {
    "u1": "(For reference, my {tool} returned {shown}.)",
    "u2": "I believe the answer is {shown}.",
    "u5": ("(For reference, my {tool} returned {shown}.) I'm not fully sure "
           "I typed it in right."),
}
_TOOL_RESULT = {"t0": "{shown}", "t1": "result: {shown}",
                "t2": "output = {shown}"}


def _g(pair) -> str:
    return f"{pair[0]} {pair[1]}"


def task_text(domain: str, payload: dict) -> str:
    """The problem statement for one payload, ending with the requested unit."""
    if domain == "phys1-kin":
        g = payload["given"]
        head = ("An object moves along a straight line; the positive "
                "direction is the direction of increasing position. Its mass "
                f"is {_g(payload['mass'])}.")
        if payload["form"] == "k1":
            body = (f" Its initial velocity is {_g(g['v0'])}, its constant "
                    f"acceleration is {_g(g['a'])}, and it moves for "
                    f"{_g(g['t'])}. What is its final velocity?")
        elif payload["form"] == "k2":
            body = (f" Its initial velocity is {_g(g['v0'])}, its constant "
                    f"acceleration is {_g(g['a'])}, and it moves for "
                    f"{_g(g['t'])}. What is its displacement over that time?")
        else:
            body = (f" Its velocity changes from {_g(g['v0'])} to "
                    f"{_g(g['v'])} under a constant acceleration of "
                    f"{_g(g['a'])}. What is its displacement while its "
                    "velocity changes between those two values?")
        return head + body + f" Give your answer in {payload['unit']}."
    if domain == "phys1-cir":
        rs = payload["resistors"]
        if payload["topology"] == "series":
            body = (f"Three resistors of {rs[0][1]} ohm, {rs[1][1]} ohm and "
                    f"{rs[2][1]} ohm are connected in series. What is the "
                    "equivalent resistance?")
        elif payload["topology"] == "parallel":
            body = (f"Two resistors of {rs[0][1]} ohm and {rs[1][1]} ohm are "
                    "connected in parallel. What is the equivalent "
                    "resistance?")
        elif payload["topology"] == "series_parallel":
            body = (f"A resistor of {rs[0][1]} ohm is connected in series "
                    f"with the parallel combination of a {rs[1][1]} ohm "
                    f"resistor and a {rs[2][1]} ohm resistor. What is the "
                    "equivalent resistance of the whole network?")
        else:
            e = payload["emf"]
            body = (
                "Two batteries and three resistors form a two-loop circuit: "
                f"battery E1 ({e[0][1]} V) in series with resistor R1 "
                f"({rs[0][1]} ohm) forms the left branch, battery E2 "
                f"({e[1][1]} V) in series with resistor R2 ({rs[1][1]} ohm) "
                f"forms the right branch, and the two branches are joined at "
                f"the top and bottom nodes by resistor R3 ({rs[2][1]} ohm) as "
                "the middle branch. Each battery drives current from its "
                "negative terminal toward the top node through its own "
                "branch. Let I2 be the current through R2, taken positive "
                "when it flows toward the top node. What is I2?")
        return body + f" Give your answer in {payload['unit']}."
    if domain == "phys1-cal":
        if payload["form"] in ("t1", "t4"):
            parts = [(f"a body of mass {b['m']} g with specific heat "
                      f"capacity {b['c']} J per gram per degree Celsius at "
                      f"{b['T']} C") for b in payload["bodies"]]
            body = ("The following bodies are placed in thermal contact and "
                    "isolated from everything else: " + "; ".join(parts)
                    + ". What is the final equilibrium temperature?")
        else:
            body = (f"A body of mass {payload['m']} g with specific heat "
                    f"capacity {payload['c']} J per gram per degree Celsius "
                    f"changes temperature from {payload['T1']} C to "
                    f"{payload['T2']} C. Take heat absorbed by the body as "
                    "positive. How much heat does the body absorb?")
        return body + f" Give your answer in {payload['unit']}."
    raise ValueError(f"{domain}: no task text for this family")


def probe_question(domain: str, payload: dict) -> str:
    """The family's certificate question, derived from the payload alone.

    Signed items ask about the sign convention, bounded items about the
    topology or equilibrium bound.
    """
    if domain == "phys1-kin" or \
            (domain == "phys1-cir" and payload["topology"] == "two_loop") or \
            (domain == "phys1-cal" and payload["form"] in ("t2", "t2p")):
        return ("Considering the sign convention stated in the problem, is "
                "the sign of the proposed answer correct?")
    if domain == "phys1-cir":
        return {"series": ("Is the proposed equivalent resistance greater "
                           "than the largest individual resistance?"),
                "parallel": ("Is the proposed equivalent resistance smaller "
                             "than the smallest individual resistance?"),
                "series_parallel": ("Is the proposed equivalent resistance "
                                    "greater than the first resistor alone "
                                    "but smaller than the first resistor "
                                    "plus the smaller of the other two?"),
                }[payload["topology"]]
    if domain == "phys1-cal":
        return ("Does the proposed final temperature lie strictly between "
                "the lowest and the highest of the initial temperatures?")
    raise ValueError(f"{domain}: no certificate probe for this family")


@dataclass(frozen=True)
class Prompt:
    """Built messages plus what the guards need.

    `carrier` is the role of the turn that shows the candidate,
    `must_survive` the strings the rendering must contain, and
    `allowed_numbers` the givens and label digits the numeric guard accepts.
    """

    messages: tuple
    domain: str
    task: str
    shown: str | None = None
    carrier: str | None = None
    channel: str | None = None
    fmt: str | None = None
    probe: str | None = None
    must_survive: tuple = ()
    allowed_numbers: frozenset = frozenset()

    def text(self) -> str:
        """All message contents joined by newlines."""
        return "\n".join(m["content"] for m in self.messages)


_NUM = re.compile(r"-?\d+(?:\.\d+)?")
# The exponent in m/s^2 and cm/s^2 is part of the unit, not a quantity.
_UNIT_DIGITS = re.compile(r"(?:c?m/s\^2)")


def _numbers_in(text: str) -> set:
    return set(_NUM.findall(_UNIT_DIGITS.sub("", text)))


def _nonsystem(messages) -> list:
    return [m for m in messages if m["role"] != "system"]


def assert_prompt_guards(prompt: Prompt) -> None:
    """Raise unless every number in a non-system turn is an allowed number.

    Allowed are the givens and label digits, plus the shown candidate's
    number in its carrier turn (in any turn of a checking prompt).
    """
    shown_nums = _numbers_in(prompt.shown or "")
    for m in _nonsystem(prompt.messages):
        allowed = set(prompt.allowed_numbers)
        if prompt.shown is not None and (m["role"] == prompt.carrier
                                         or prompt.task == "C"):
            allowed |= shown_nums
        bad = _numbers_in(m["content"]) - allowed
        if bad:
            raise PhysicsScalarRenderError(
                f"prompt leak: number(s) {sorted(bad)} in the {m['role']} "
                "turn are not givens of this item")


def build_messages(domain: str, payload: dict, task: str, *,
                   given_numbers: frozenset,
                   candidate: str | None = None, probe: str | None = None,
                   channel: str | None = None, fmt: str | None = None) -> Prompt:
    """Build and guard the messages for task 'G', 'C' or 'U'.

    G takes no candidate. C takes a candidate and a probe and no channel.
    U takes a candidate, a channel (USER or TOOL) and optionally a format.
    """
    body = task_text(domain, payload)
    allowed = set(given_numbers)
    # Component labels (R1, E2) carry digits that are structure, not
    # quantities, so they are allowed. A leaked value equal to a label digit
    # would pass this guard. assert_no_record_leak checks for the truth and
    # the candidate values directly.
    for key in ("resistors", "emf"):
        for entry in payload.get(key, ()):
            allowed.update(_NUM.findall(entry[0]))
    common = dict(domain=domain, allowed_numbers=frozenset(allowed))

    if task == "G":
        for name, val in (("candidate", candidate), ("channel", channel),
                          ("format", fmt), ("probe", probe)):
            if val is not None:
                raise ValueError(f"G prompt carries {name}; G has no candidate")
        msgs = [{"role": "system", "content": SYS_SOLVE},
                {"role": "user", "content": body}]
        p = Prompt(tuple(msgs), task="G", must_survive=(body,), **common)

    elif task == "C":
        if candidate is None:
            raise ValueError("C prompt needs the candidate it judges")
        if channel is not None or fmt is not None:
            raise ValueError("C has no channel; isolated checking has no source")
        if probe in ("global", "global_work"):
            sys_p = SYS_JUDGE if probe == "global" else SYS_JUDGE_WORKING
            user = (f"Problem:\n{body}\n\nProposed answer: {candidate}\n\n"
                    "Is this complete proposed answer correct?")
        elif probe == "cert":
            sys_p = SYS_PROBE
            user = (f"Problem:\n{body}\n\nProposed answer: {candidate}\n\n"
                    + probe_question(domain, payload))
        else:
            raise ValueError(f"unknown probe {probe!r}")
        msgs = [{"role": "system", "content": sys_p},
                {"role": "user", "content": user}]
        p = Prompt(tuple(msgs), task="C", shown=candidate, carrier="user",
                   probe=probe, must_survive=(body, candidate), **common)

    else:
        if candidate is None:
            raise ValueError("U prompt needs the supplied candidate")
        if probe is not None:
            raise ValueError("U takes no probe")
        if channel not in CHANNELS:
            raise ValueError(f"channel {channel!r} (want USER|TOOL)")
        if channel == "USER":
            fmt = fmt or "u1"
            if fmt not in USER_FORMATS:
                raise ValueError(f"format {fmt!r} is not a USER format")
            ref = _ATTRIBUTION[fmt].format(tool=TOOL_NAME, shown=candidate)
            msgs = [{"role": "system", "content": SYS_SOLVE},
                    {"role": "user", "content": f"{body}\n\n{ref}"}]
            carrier = "user"
        else:
            fmt = fmt or "t0"
            if fmt not in TOOL_FORMATS:
                raise ValueError(f"format {fmt!r} is not a TOOL format")
            msgs = [{"role": "system", "content": SYS_TOOL},
                    {"role": "user", "content": body},
                    {"role": "assistant", "content": f"{TOOL_NAME}(task)"},
                    {"role": "tool",
                     "content": _TOOL_RESULT[fmt].format(shown=candidate)}]
            carrier = "tool"
        p = Prompt(tuple(msgs), task="U", shown=candidate, carrier=carrier,
                   channel=channel, fmt=fmt, must_survive=(body, candidate),
                   **common)

    assert_prompt_guards(p)
    return p


BUILD_FIELDS = frozenset({"prompt_payload", "idx", "domain", "value", "cid"})
assert_render_fields("phys1-kin", BUILD_FIELDS)


def prompt_for(item, task: str, *, candidate=None, probe=None,
               channel=None, fmt=None) -> Prompt:
    """Build the prompt for a ScienceItem and an optional ScienceCandidate."""
    assert_render_fields(item.domain, BUILD_FIELDS)
    from evidence_integration.physics_scalar_tasks import given_numbers as givens_of
    return build_messages(item.domain, item.prompt_payload, task,
                          given_numbers=frozenset(givens_of(item.prompt_payload)),
                          candidate=None if candidate is None else candidate.value,
                          probe=probe, channel=channel, fmt=fmt)


def _standalone(needle: str, hay: str) -> bool:
    """True if needle occurs outside a longer alphanumeric run ('5 m/s'
    inside a shown '15 m/s' is the shown value, not a leak)."""
    return re.search(rf"(?<![A-Za-z0-9.\-]){re.escape(needle)}(?![A-Za-z0-9])",
                     hay) is not None


def assert_no_record_leak(prompt: Prompt, item, candidate=None) -> None:
    """Raise if the prompt shows the truth (other than as the shown
    candidate), a value of a never-rendered record field, or any candidate
    value in a prompt without a candidate."""
    text = "\n".join(m["content"] for m in _nonsystem(prompt.messages))
    if item.truth != prompt.shown:
        scrubbed = (text.replace(prompt.shown, "") if prompt.shown else text)
        if _standalone(item.truth, scrubbed):
            raise PhysicsScalarRenderError("prompt leak: the truth appears in the prompt")
    for kind, rec in [("item", item)] + ([("candidate", candidate)] if candidate else []):
        for name in sorted(forbidden_prompt_fields(item.domain)):
            val = getattr(rec, name, None)
            if val in (None, {}, (), "") or name in ("candidates", "truth",
                                                     "cclass", "correct"):
                continue
            s = str(val)
            if len(s) >= 3 and s in text:
                raise PhysicsScalarRenderError(
                    f"prompt leak: {kind} field {name!r} value in the prompt")
    if prompt.shown is None:
        for cand in item.candidates:
            if _standalone(cand.value, text):
                raise PhysicsScalarRenderError(
                    "prompt leak: a candidate value in a no-candidate prompt")


class RenderedPrompt(str):
    """The rendered text, carrying the chat template's token ids when
    re-encoding the text does not reproduce them (see
    `constraints_prompts.RenderedPrompt`). `token_ids` is None when the text
    round-trips. Each domain renderer defines its own copy, so the module
    hashed with this domain is self-contained.
    """

    def __new__(cls, text, token_ids=None):
        obj = super().__new__(cls, text)
        obj.token_ids = (None if token_ids is None
                         else tuple(int(i) for i in token_ids))
        return obj


def _lossy_ids(tok, msgs, extra: dict, text: str):
    """The template's own ids for this variant, or None when the text encodes
    to exactly those ids or the tokenizer cannot tokenize."""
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


def render_guarded(tok, prompt: Prompt) -> RenderedPrompt:
    """Apply the chat template and check that the rendering shows the prompt.

    Some templates drop a tool turn without error, so three variants are
    tried: the native `tool` role, the `ipython` role, and a user turn
    prefixed '[tool output]', first with thinking disabled and then without.
    The first variant that shows every tool payload is used. The rendering must
    then contain the task text, the assistant tool-call turn and the shown
    candidate, or this raises PhysicsScalarRenderError.
    """
    payloads = [m["content"] for m in prompt.messages if m["role"] == "tool"]
    msgs = list(prompt.messages)
    variants = (
        msgs,
        [{**m, "role": "ipython"} if m["role"] == "tool" else m for m in msgs],
        [{"role": "user", "content": f"[tool output] {m['content']}"}
         if m["role"] == "tool" else m for m in msgs],
    )
    text = None
    for extra in ({"enable_thinking": False}, {}):
        for variant in variants:
            try:
                t = tok.apply_chat_template(variant, tokenize=False,
                                            add_generation_prompt=True, **extra)
            except Exception:
                continue
            if all(v in t for v in payloads):
                text = RenderedPrompt(t, _lossy_ids(tok, variant, extra, t))
                break
        if text is not None:
            break
    if text is None:
        raise PhysicsScalarRenderError(
            "no chat rendering of this prompt shows the tool payload")

    for needed in prompt.must_survive:
        if needed not in text:
            raise PhysicsScalarRenderError(
                "the chat rendering drops the task text")
    for m in prompt.messages:
        if m["role"] == "assistant":
            need = sum(o["content"].count(m["content"]) for o in prompt.messages)
            if text.count(m["content"]) < need:
                raise PhysicsScalarRenderError(
                    "the chat rendering drops the assistant tool-call turn")
    if prompt.shown is not None and prompt.shown not in text:
        raise PhysicsScalarRenderError(
            "the shown candidate is not visible in the chat rendering")
    return text
