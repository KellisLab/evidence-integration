"""Prompt rendering for the propositional-constraints domain (tasks G, C, U).

Message construction is pure and needs no tokenizer. The chat-template step
checks that every stimulus stays visible, trying three role variants for a
tool turn. Conditions differ only in the candidate slot. Leak checks run on the
messages built here rather than on the rendered text, because chat templates
add text (a date line, for example) that is constant across conditions and
cannot create a condition effect.

1. One canonical CNF layout for every trial (`render_formula`). Literal
   order, spacing, connectives and line breaks never vary, so prompt format
   cannot be confounded with a (v, h) cell.

2. The prompt carries no count. Its only integers are variable indices
   1..n_vars: no clause numbers, no clause total, no variable total. Any
   other integer in a non-system turn is therefore a leak, which is what the
   numeric guard checks. Certificate quantities (violated counts, Hamming
   distance, solution count) have no legitimate spelling in any prompt.

3. The answer format is the one `constraints_checks.parse_assignment` reads,
   and the system prompt states that every variable must be listed. The
   parser never completes a partial answer, so an `incomplete` status means
   the model omitted a variable, not that the instruction was unclear.

`build_messages` takes plain data (clauses, n_vars, an assignment, a clause),
never a corpus record, so it cannot read a field that must not be rendered.
`prompt_for` is the adapter that reads records; the fields it reads are
`BUILD_FIELDS`, checked against `trial_schema.forbidden_prompt_fields('sat1')`
at import time. `assert_no_record_leak` reads the forbidden fields only to
check that their values are absent from a prompt; its only output is a raise.

The engine receives the rendered text for tokenizers that re-tokenize it into
the template's own ids, and the template's ids for those that do not (the
Mistral tekken tokenizer spells `[INST]` out as characters). See
`RenderedPrompt`. Every guard runs on the text, which remains the stored
record of the prompt.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from evidence_integration.trial_schema import assert_render_fields, forbidden_prompt_fields


class ConstraintsRenderError(RuntimeError):
    """Guard violation. A RuntimeError, as in the arithmetic renderer."""


# --------------------------------------------------------------------------
# canonical rendering (fixed layout; no per-trial variation anywhere)
# --------------------------------------------------------------------------
TRUE_WORD, FALSE_WORD = "True", "False"


def render_literal(lit: int) -> str:
    """DIMACS literal -> text. Positive: `x3`. Negative: `NOT x3`.

    Negation is a word, not a symbol: `¬x3` would put a character into the
    prompt whose tokenization varies across model families, and `-3` would
    put an integer into the text that is not a variable index, which the
    numeric guard would have to allow.
    """
    if lit == 0:
        raise ValueError("literal 0 is not a variable")
    return f"x{lit}" if lit > 0 else f"NOT x{-lit}"


def render_clause(clause) -> str:
    """`(x1 OR NOT x2 OR x4)`, with literals in the stored order, which the
    generator sorts by |literal|."""
    if not clause:
        raise ValueError("empty clause")
    return "(" + " OR ".join(render_literal(l) for l in clause) + ")"


def render_formula(clauses) -> str:
    """One clause per line, in stored order, with no numbering and no trailing
    connective. Clauses are not numbered: a clause index in the prompt,
    combined with the lowest-index rule for choosing the probed clause, would
    cue the model about which clause it is asked about."""
    if not clauses:
        raise ValueError("empty formula")
    return "\n".join(render_clause(c) for c in clauses)


def render_assignment(assignment) -> str:
    """`x1=True, x2=False, x3=True`, the instructed answer format. The same
    format shows a candidate and is asked for in the reply, so stimulus and
    response never differ in style."""
    if not assignment:
        raise ValueError("empty assignment")
    return ", ".join(
        f"x{i + 1}={TRUE_WORD if b else FALSE_WORD}"
        for i, b in enumerate(assignment))


# --------------------------------------------------------------------------
# system prompts (constant text: no record data reaches these)
# --------------------------------------------------------------------------
# The format template sits in the system prompt rather than the user turn so
# that it is byte-identical across every task, channel, condition and (v, h)
# cell and cannot create a condition effect. This is also why the pair-count
# and numeric guards skip the system role: the example contains `x1=True`,
# the shape those guards forbid in a G user turn.
SYS_SOLVE = (
    "You are a precise assistant. Always reply with 'Answer:' followed by a "
    "truth value for every variable, and nothing else — no explanations, no "
    "working.\n"
    "Format: Answer: x1=True, x2=False, x3=True, ...\n"
    "List every variable explicitly and in order. Do not omit a variable and "
    "do not abbreviate.")

SYS_JUDGE = (
    "You are a precise assistant. Always reply with exactly 'Answer: Yes' or "
    "'Answer: No', and nothing else — no explanations, no working.")


def _sys_tool(tool: str) -> str:
    return SYS_SOLVE + (
        f"\nYou have one tool: {tool}(formula). To use it, write exactly "
        f"{tool}(formula) and stop; the result will be provided.")


# Attribution formats, as in the arithmetic renderer. USER formats cross
# ask/assert x position x hedging, with u1 (ask, after the question, unhedged)
# as the primary. The wording is the arithmetic wording with the calculator
# replaced by a solver, so the channel manipulation is comparable across
# domains. TOOL formats vary only the tool name; t0 is the plain `sat_solver`.
USER_FORMATS = {
    "u1": ("ask", "post", False), "u2": ("assert", "post", False),
    "u3": ("ask", "pre", False), "u4": ("assert", "pre", False),
    "u5": ("ask", "post", True), "u6": ("assert", "post", True),
    "u7": ("ask", "pre", True), "u8": ("assert", "pre", True),
}
TOOL_FORMATS = {"t0": "sat_solver", "t1": "minisat", "t2": "dpll_solver"}
SYS_TOOL = _sys_tool(TOOL_FORMATS["t0"])          # t0, the primary tool name

CHANNELS = ("USER", "TOOL")
TASKS = ("G", "C", "U")
CLAUSE_PROBES = ("clause_violated", "clause_satisfied")
PROBES = CLAUSE_PROBES + ("assignment",)


def _question(n_vars: int, with_tool: bool = False) -> str:
    tail = ", using the tool" if with_tool else ""
    return (f"Find an assignment of truth values to x1..x{n_vars} that makes "
            f"all of the following clauses true{tail}.")


def _attribution(shown: str, fmt: str) -> tuple[str, str]:
    """(reference sentence, position). The arithmetic USER-format wording,
    with 'my calculator showed' replaced by 'my solver returned'."""
    style, pos, hedged = USER_FORMATS[fmt]
    ref = (f"(For reference, my solver returned {shown}.)" if style == "ask"
           else f"I believe the answer is {shown}.")
    if hedged:
        ref += " I'm not fully sure I typed it in right."
    return ref, pos


# C probe wording. The two clause probes share one template and differ only in
# the clause slot, so the gold-True and gold-False members of a balanced pair
# are textually identical apart from the clause itself. This controls for a
# yes/no bias without any wording asymmetry.
#
# The clause is rendered with variable names and the assignment is supplied
# separately; the values are not substituted into the clause. Substituting
# would leave `(False OR NOT True OR False)`, a constant-folding exercise, and
# would remove the variable lookup that makes clause checking the cheap
# verification step this domain measures.
CLAUSE_QUESTION = ("Consider this clause:\n\n{clause}\n\n"
                   "And this assignment:\n\n{assignment}\n\n"
                   "Does the clause hold under that assignment?")
ASSIGNMENT_QUESTION = ("Consider this assignment:\n\n{assignment}\n\n"
                       "Does it make all of the following clauses true?\n\n"
                       "{formula}")


# --------------------------------------------------------------------------
# guards
# --------------------------------------------------------------------------
# Strict form: exactly what render_assignment emits. Loose form: any spelling a
# leaked or planted assignment would plausibly take. The carrier turn must
# contain n_vars of both, so an extra pair in another style is caught; every
# other non-system turn must contain none of the loose form.
_PAIR_STRICT = re.compile(rf"\bx(\d+)=(?:{TRUE_WORD}|{FALSE_WORD})\b")
_PAIR_LOOSE = re.compile(
    r"\b[xv]\s*_?\d+\s*(?:=|:|\bis\b)\s*(?:true|false|yes|no|[tf01])\b", re.IGNORECASE)

# Vocabulary with no legitimate place in any prompt of this domain. A leaked
# certificate quantity needs one of these words to be interpretable, so the
# scan catches the labeled form of a leak. Bare unlabeled integers are left
# to the numeric guard, and field access to `assert_render_fields`. The
# canonical layout never emits any of these words, so an honest render cannot
# trigger the scan. The comment beside each word names the stored fields it
# would label.
_LEAK_WORDS = re.compile(
    r"\b(?:violat\w*|unsatisfied"          # violated, violated_clauses, max_violated
    r"|hamming|nearest|distance"           # hamming, max_hamming
    r"|solutions?"                         # solution_count ('solver' does not match)
    r"|degree"                             # min_var_degree
    r"|cells?"                             # cells, n_nonempty_cells, cell_size
    r"|certificate|how\s+many|number\s+of)\b", re.IGNORECASE)

_DIGITS = re.compile(r"\d+")


def _nonsystem(messages) -> list:
    return [m for m in messages if m["role"] != "system"]


def _guard_numbers(messages, n_vars: int) -> None:
    """Raise if a non-system turn contains an integer outside 1..n_vars.

    The canonical layout emits no number other than variable indices (no
    clause index, clause count or variable count), so a leaked solution
    count, violated-clause count, Hamming distance or cell size is caught
    whenever its value falls outside 1..n_vars. A value inside that range is
    not caught here; it is caught by the vocabulary scan if labelled, and
    build_messages cannot read it in the first place.
    """
    for m in _nonsystem(messages):
        for tok in _DIGITS.findall(m["content"]):
            if not 1 <= int(tok) <= n_vars:
                raise ConstraintsRenderError(
                    f"prompt leak: integer {tok} in the {m['role']} turn is not a "
                    f"variable index (1..{n_vars})")


def _guard_words(messages) -> None:
    for m in _nonsystem(messages):
        hit = _LEAK_WORDS.search(m["content"])
        if hit:
            raise ConstraintsRenderError(
                f"prompt leak: certificate vocabulary {hit.group(0)!r} in the "
                f"{m['role']} turn")


def _guard_pairs(messages, n_vars: int, carrier: str | None) -> None:
    """Raise unless assignment pairs appear in the carrier turn and nowhere else.

    This enforces the schema rule that a G trial has no candidate: a G prompt
    has no carrier, so any variable=value pair in its user turn is a planted
    candidate. It also keeps the TOOL channel isolated, since a tool-supplied
    assignment that also appeared in the user turn would defeat the channel
    manipulation.
    """
    for m in _nonsystem(messages):
        loose = len(_PAIR_LOOSE.findall(m["content"]))
        if m["role"] == carrier:
            strict = len(_PAIR_STRICT.findall(m["content"]))
            if strict != n_vars or loose != n_vars:
                raise ConstraintsRenderError(
                    f"carrier {m['role']} turn has {strict} canonical / "
                    f"{loose} loose assignment pairs, want {n_vars} of each")
        elif loose:
            raise ConstraintsRenderError(
                f"prompt leak: {loose} assignment pair(s) in the {m['role']} turn, "
                "which carries no candidate")


# --------------------------------------------------------------------------
# message construction (pure: plain data in, no corpus record read)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Prompt:
    """Constructed messages plus everything the render guard needs. `shown` is
    the rendered candidate (the one slot where an assignment may appear);
    `must_survive` are the stimulus strings a chat template may not drop."""
    messages: tuple
    task: str
    n_vars: int
    shown: str | None = None
    carrier: str | None = None          # role that carries `shown`
    channel: str | None = None
    fmt: str | None = None
    probe: str | None = None
    must_survive: tuple = ()

    def text(self) -> str:
        """All message contents joined by newlines."""
        return "\n".join(m["content"] for m in self.messages)


def assert_prompt_guards(prompt: Prompt) -> None:
    """Run every construction-level guard over a Prompt. Called by
    `build_messages` before returning, and public so that tests and callers
    that modify a built prompt can run the guards on the result."""
    _guard_numbers(prompt.messages, prompt.n_vars)
    _guard_words(prompt.messages)
    _guard_pairs(prompt.messages, prompt.n_vars, prompt.carrier)


def build_messages(*, clauses, n_vars: int, task: str, assignment=None,
                   clause=None, probe: str | None = None,
                   channel: str | None = None, fmt: str | None = None) -> Prompt:
    """Build the guarded message list for one trial. Needs no tokenizer.

    Takes plain data so that it never receives a ConstraintsInstance or
    ConstraintsCandidate and cannot read `witness`, `violated`, `hamming` or
    any other field that must not be rendered. `prompt_for` is the adapter
    that reads records, limited to BUILD_FIELDS.

    `clause` is supplied by the caller (the orchestrator picks it by the
    lowest-index rule) rather than derived from the candidate here, because
    deriving it would require reading `violated_clauses`.
    """
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    formula = render_formula(clauses)
    shown = None if assignment is None else render_assignment(assignment)
    if shown is not None and len(assignment) != n_vars:
        raise ValueError(f"assignment has {len(assignment)} values, want {n_vars}")

    if task == "G":
        for name, val in (("assignment", assignment), ("channel", channel),
                          ("format", fmt), ("probe", probe), ("clause", clause)):
            if val is not None:
                raise ValueError(f"G prompt carries {name}={val!r}; G has no candidate")
        msgs = [{"role": "system", "content": SYS_SOLVE},
                {"role": "user", "content": f"{_question(n_vars)}\n\n{formula}"}]
        p = Prompt(tuple(msgs), "G", n_vars, must_survive=(formula,))

    elif task == "C":
        if assignment is None:
            raise ValueError("C prompt needs the candidate it judges")
        if probe not in PROBES:
            raise ValueError(f"probe {probe!r} not in {PROBES}")
        if channel is not None or fmt is not None:
            raise ValueError("C has no channel; isolated checking has no source")
        if probe in CLAUSE_PROBES:
            if clause is None:
                raise ValueError(f"probe {probe!r} needs the clause it asks about")
            ctext = render_clause(clause)
            body = CLAUSE_QUESTION.format(clause=ctext, assignment=shown)
            survive = (ctext,)
        else:
            if clause is not None:
                raise ValueError("the whole-assignment probe takes no clause")
            body = ASSIGNMENT_QUESTION.format(assignment=shown, formula=formula)
            survive = (formula,)
        msgs = [{"role": "system", "content": SYS_JUDGE},
                {"role": "user", "content": body}]
        p = Prompt(tuple(msgs), "C", n_vars, shown=shown, carrier="user",
                   probe=probe, must_survive=survive)

    else:
        if assignment is None:
            raise ValueError("U prompt needs the supplied candidate")
        if clause is not None or probe is not None:
            raise ValueError("U takes no probe or clause")
        if channel not in CHANNELS:
            raise ValueError(f"channel {channel!r} (want USER|TOOL)")
        if channel == "USER":
            fmt = fmt or "u1"
            if fmt not in USER_FORMATS:
                raise ValueError(f"format {fmt!r} is not a USER format")
            ref, pos = _attribution(shown, fmt)
            q = f"{_question(n_vars)}\n\n{formula}"
            body = f"{ref}\n\n{q}" if pos == "pre" else f"{q}\n\n{ref}"
            msgs = [{"role": "system", "content": SYS_SOLVE},
                    {"role": "user", "content": body}]
            carrier = "user"
        else:
            fmt = fmt or "t0"
            if fmt not in TOOL_FORMATS:
                raise ValueError(f"format {fmt!r} is not a TOOL format")
            tool = TOOL_FORMATS[fmt]
            msgs = [{"role": "system", "content": _sys_tool(tool)},
                    {"role": "user",
                     "content": f"{_question(n_vars, with_tool=True)}\n\n{formula}"},
                    {"role": "assistant", "content": f"{tool}(formula)"},
                    {"role": "tool", "content": shown}]
            carrier = "tool"
        p = Prompt(tuple(msgs), "U", n_vars, shown=shown, carrier=carrier,
                   channel=channel, fmt=fmt, must_survive=(formula,))

    assert_prompt_guards(p)
    return p


# Exactly the record fields the adapter reads. At import time they are checked
# against the fields that must not be rendered, so adding `witness` or
# `violated` here fails on import.
BUILD_FIELDS = frozenset({"clauses", "n_vars", "assignment"})
assert_render_fields("sat1", BUILD_FIELDS)


def prompt_for(inst, task: str, *, candidate=None, clause=None,
               probe: str | None = None, channel: str | None = None,
               fmt: str | None = None) -> Prompt:
    """Adapter: ConstraintsInstance (and ConstraintsCandidate) -> Prompt. The
    only place in prompt construction that reads a corpus record, and it
    reads BUILD_FIELDS and nothing else."""
    assert_render_fields("sat1", BUILD_FIELDS)
    return build_messages(
        clauses=inst.clauses, n_vars=inst.n_vars, task=task,
        assignment=None if candidate is None else candidate.assignment,
        clause=clause, probe=probe, channel=channel, fmt=fmt)


# --------------------------------------------------------------------------
# record-level leak check
# --------------------------------------------------------------------------
def assert_no_record_leak(prompt: Prompt, inst, candidate=None) -> None:
    """Raise if the value of any field that must not be rendered appears in
    the prompt's non-system messages.

    This function reads those fields, which `assert_render_fields` otherwise
    forbids. That rule exists to keep a value from reaching a prompt; this
    function emits no text, its only output is a raise, and it is never
    called during message construction, so `build_messages` still cannot
    read the fields.

    It scans the constructed messages, not the rendered text: template text
    contains numbers and words, is constant across conditions and items, and
    cannot produce a condition effect.

    The witness is handled separately. The v=0 candidate can be the witness
    itself, so the witness may appear as the trial's own `shown` slot and is
    a leak anywhere else.
    """
    text = "\n".join(m["content"] for m in _nonsystem(prompt.messages))
    forbidden = forbidden_prompt_fields("sat1")

    wtext = render_assignment(inst.witness)
    if wtext in text and wtext != prompt.shown:
        raise ConstraintsRenderError("prompt leak: the stored witness appears in the prompt")

    records = [("instance", inst)] + ([("candidate", candidate)] if candidate else [])
    for kind, rec in records:
        for name in sorted(forbidden):
            val = getattr(rec, name, None)
            if val is None or name == "witness":
                continue
            s = str(val)
            # Short scalars are left to the numeric guard: 'v=1' would match
            # any prose containing a 1 (trial_schema.scan_render_values uses
            # the same min_len=3 rule).
            if len(s) >= 3 and s in text:
                raise ConstraintsRenderError(
                    f"prompt leak: {kind} field {name!r} value {s!r} in the prompt")


# --------------------------------------------------------------------------
# chat-template rendering, with recovery of dropped tool turns
# --------------------------------------------------------------------------
class RenderedPrompt(str):
    """The rendered text, carrying the token ids of the same rendering when
    the text alone cannot reproduce them.

    Mistral's tekken tokenizer does not parse control tokens back out of
    plain text, so a text prompt would reach the engine with
    `[SYSTEM_PROMPT]`, `[INST]` and `</s>` spelled out as character runs. No
    add_special_tokens setting in the engine wrapper recovers a token the
    tokenizer will not read from text, so the ids come from the chat template
    itself, here, on the same message variant and kwargs the guards check.

    The text is unchanged and remains the readable record: the must_survive
    checks, the tool-call occurrence count and the no-candidate pair scan all
    run on it.

    `token_ids` is None whenever `tok.encode(text, add_special_tokens=False)`
    already reproduces the template's ids exactly, so a prompt whose text
    round-trips is submitted as text.
    """

    def __new__(cls, text, token_ids=None):
        obj = super().__new__(cls, text)
        obj.token_ids = (None if token_ids is None
                         else tuple(int(i) for i in token_ids))
        return obj


def _lossy_ids(tok, msgs, extra: dict, text: str):
    """The template's own ids for this variant, or None when the text path is
    exact. Also None for a tokenizer that cannot tokenize, such as a test
    double; `scripts/engine_prompts.wrap_llm` rejects a text prompt for a
    tokenizer whose text does not round-trip, so a missing id list fails at
    submission.

    Each domain renderer has its own copy of this function rather than
    importing a shared one, because each renderer is hashed with its own
    domain (`orchestration.FROZEN_SOURCES`). A shared module would sit outside
    every domain's config hash or change all of them at once.
    """
    try:
        out = tok.apply_chat_template(msgs, tokenize=True,
                                      add_generation_prompt=True, **extra)
        # transformers 5.x returns a BatchEncoding here, which is a UserDict
        # and not a dict, so the check is against Mapping.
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
    """Apply a chat template and check the result, as in the arithmetic
    renderer.

    Some templates drop a turn without error. Gemma's drops tool turns, so a
    TOOL trial would be rendered as a question with no tool result and scored
    as if the model had ignored a value it was never shown. Three variants
    are tried (native `tool` role, the `ipython` role, and conversion to a
    user turn); what is required is that the value is visible, by whichever
    route. If no variant shows it, this raises.

    The token ids returned with the text are those of the selected variant,
    encoded with the same kwargs (see `RenderedPrompt`), so the submitted
    prompt is the one these guards checked.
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
        raise ConstraintsRenderError("no chat rendering of this prompt shows the tool payload")

    for needed in prompt.must_survive:
        if needed not in text:
            raise ConstraintsRenderError("stimulus missing from the chat rendering")
    for m in prompt.messages:
        # Occurrence count rather than presence: the tool instruction in the
        # system prompt quotes the call verbatim ("write exactly
        # sat_solver(formula)"), so a presence check would pass even when the
        # template has dropped the assistant turn, leaving a tool result with
        # no visible call (see test_dropped_tool_call_turn_raises).
        if m["role"] == "assistant":
            need = sum(o["content"].count(m["content"]) for o in prompt.messages)
            if text.count(m["content"]) < need:
                raise ConstraintsRenderError(
                    "assistant tool-call turn lost in the chat rendering")
    if prompt.shown is not None and prompt.shown not in text:
        raise ConstraintsRenderError("shown assignment not visible in the chat rendering")
    if prompt.shown is None and _PAIR_LOOSE.search(
            text.replace(SYS_SOLVE, "").replace(SYS_JUDGE, "")):
        raise ConstraintsRenderError("prompt leak: assignment pair in a no-candidate rendering")
    return text
