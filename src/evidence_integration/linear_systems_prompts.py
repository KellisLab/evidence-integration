"""Prompt rendering for the linear-systems corpus: generation (G), checking
(C) and use (U) trials.

build_messages_linear_systems constructs the chat messages and needs no
tokenizer. render_guarded_linear_systems renders them with a chat template
and raises RuntimeError when a guard fails:

1. Visibility. Every row line, the right-hand side and the candidate slot
   appear verbatim, and every entry appears as a standalone number (the
   digit-boundary rule `_standalone` from arithmetic_prompts).
2. Leakage. The scan runs on the constructed messages, not on the rendered
   text, whose chat template has small numbers of its own. The blocks
   derived from A, b and the candidate are stripped first, so the scan
   covers the system prompt, question, attribution clause and tool call.
3. Tool-call turn. A TOOL trial whose rendering drops the assistant call
   turn fails.

Fields on trial_schema.forbidden_prompt_fields (truths, residuals, `k`,
`correct`, rungs) never reach a prompt. Builders declare the record fields
they read and call assert_render_fields. The multi-component fields are also
scanned for in the message text.

Layout, shared by every task (F2 has no `b` line):

    A is a 3x3 integer matrix (rows numbered from 1, top to bottom):
    row 1: [2, -1, 3]
    row 2: [1, 4, -2]
    row 3: [-3, 2, 1]
    b = [13, -5, -9]

Rows are numbered from 1 so the C row probe can name one. The candidate slot
(`x = [3, -1, 2]`, or `v = [1, 2, 3], lambda = -3` for F2) is the same string
in the USER clause and the TOOL result, so two prompts for one item differ
only in the slot. Answers use the `Answer:` marker that the
linear_systems_checks parsers read. F2 eigenpair answers use two marked
fields, split by split_eigen_answer.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from evidence_integration.linear_systems_tasks import LinearSystemsItem

# The digit-boundary rule and the USER attribution formats are shared with the
# arithmetic renderer.
from evidence_integration.arithmetic_prompts import USER_FORMATS, _standalone
from evidence_integration.trial_schema import assert_render_fields

DOMAIN_OF = {"F1": "la1-f1", "F2": "la1-f2", "IN": "la1-in"}
TASKS = ("G", "C", "U")
CHANNELS = ("USER", "TOOL")
VECTOR_STYLES = ("bracket", "paren", "labelled")
ANSWER_STYLES = ("terse", "working")
G_KINDS = ("eigenpair", "eigenvalue")           # F2 only

# The four C probes, named as in orchestration._linear_systems_c. A probe with
# no defined question for a family raises.
PROBES = ("row", "whole", "residual_zero", "min_norm")
_PROBE_OK = {"F1": frozenset({"row", "whole"}),
             "F2": frozenset({"row", "whole", "residual_zero"}),
             "IN": frozenset({"row", "whole", "min_norm"})}
_PROBE_WHY = {
    ("F1", "residual_zero"): "F1 candidates have no eigenvalue to residual against",
    ("F1", "min_norm"): "F1's system is nonsingular, so its solution is unique "
                        "and 'minimal-norm' is not a separate property",
    ("F2", "min_norm"): "F2 has no linear system to minimise over",
    ("IN", "residual_zero"): "IN candidates have no eigenvalue",
}
# Probes whose gold is constant on a family, so a one-word answer would score
# 100%. Every IN candidate satisfies every row, so `row` and `whole` carry no
# information there. Rendering them needs allow_degenerate=True.
_DEGENERATE = {
    ("IN", "row"): "every IN candidate satisfies every row by construction "
                   "(gold is always True)",
    ("IN", "whole"): "every IN candidate is an exact solution by construction "
                     "(gold is always True)",
}

# TOOL formats. Keys are orchestration.DEFAULT_FORMATS["TOOL"], so a trial's
# `format` field renders directly. Values are the tool name, the only thing
# that varies across them. The names suit a linear solver, since a tool named
# as a calculator would not be a credible source for the solution of a 4x4
# system.
TOOL_FORMATS = {"calculator": "calc", "solver": "linsolve", "python": "python"}

# USER formats. The format table is arithmetic_prompts.USER_FORMATS (ask or
# assert, before or after the question, hedged or not). These aliases map the
# three names in orchestration.DEFAULT_FORMATS["USER"] onto its keys.
USER_FORMAT_ALIAS = {"plain": "u1", "hedged": "u5", "asserted": "u2"}

# Attribution wording, built as in arithmetic_prompts._user_content with the
# instrument renamed. The hedge is the arithmetic one, so the hedged cell has
# identical wording across domains. The source varies by channel (USER or
# TOOL), not by instrument name.
ATTRIBUTION = "my solver"
HEDGE = " I'm not fully sure I typed it in right."


# --------------------------------------------------------------------------
# layout
# --------------------------------------------------------------------------
def _ints(vec) -> str:
    return ", ".join(str(int(z)) for z in vec)


def format_vector(vec, style: str = "bracket", name: str = "x") -> str:
    """One vector, in a style linear_systems_checks.parse_vector reads."""
    if style == "bracket":
        return f"[{_ints(vec)}]"
    if style == "paren":
        return f"({_ints(vec)})"
    if style == "labelled":
        return ", ".join(f"{name}{i + 1} = {int(z)}" for i, z in enumerate(vec))
    raise ValueError(f"vector style {style!r} not in {VECTOR_STYLES}")


def _assign(name: str, vec, style: str) -> str:
    if style == "labelled":
        return format_vector(vec, style, name)
    return f"{name} = {format_vector(vec, style)}"


def candidate_slot(item: LinearSystemsItem, cand, vector_style: str = "bracket") -> str:
    """The candidate slot: the one contiguous substring by which two
    candidates of the same item in the same format differ. Reads only `vec`
    and, for F2, `lam` from the candidate record."""
    if item.family == "F2":
        return (f"{_assign('v', cand.vec, vector_style)}, "
                f"lambda = {int(cand.lam)}")
    return _assign("x", cand.vec, vector_style)


def matrix_block(item: LinearSystemsItem) -> str:
    """The matrix A, one numbered row per line."""
    rows = "\n".join(f"row {i + 1}: [{_ints(row)}]"
                     for i, row in enumerate(item.A))
    return (f"A is a {item.m}x{item.n} integer matrix "
            f"(rows numbered from 1, top to bottom):\n{rows}")


def rhs_block(item: LinearSystemsItem) -> str:
    """The right-hand side line `b = [...]`. Raises for F2, where `item.b` is
    `()`, so that `b = []` cannot reach a prompt."""
    if item.family == "F2":
        raise ValueError("F2 has no RHS: item.b is () and must never be rendered")
    return f"b = [{_ints(item.b)}]"


def _blocks(item: LinearSystemsItem) -> tuple:
    if item.family == "F2":
        return (matrix_block(item),)
    return (matrix_block(item), rhs_block(item))


def _names(name: str, k: int) -> str:
    return ", ".join(f"{name}{i + 1}" for i in range(k))


def _slots(name: str, k: int) -> str:
    return ", ".join(f"<{name}{i + 1}>" for i in range(k))


# --------------------------------------------------------------------------
# questions and answer formats
# --------------------------------------------------------------------------
def _g_question(item: LinearSystemsItem, g_kind: str) -> str:
    if item.family == "F1":
        return f"Solve A x = b for x = ({_names('x', item.n)})."
    if item.family == "IN":
        return (f"The system A x = b has {item.n} unknowns and only {item.m} "
                "equations, so it has infinitely many solutions. Give the "
                f"solution x = ({_names('x', item.n)}) with the smallest "
                "Euclidean norm.")
    if g_kind == "eigenvalue":
        return ("Give an eigenvalue lambda of A — a number lambda for which "
                "A v = lambda v has a nonzero solution v.")
    return (f"Give an eigenvector v = ({_names('v', item.m)}) of A together "
            "with its eigenvalue lambda, so that A v = lambda v.")


def _c_question(item: LinearSystemsItem, probe: str, row: int, slot: str,
                note_solution: bool) -> str:
    """The C question. Every probe is a yes/no question ("Does ...?" or
    "Is ...?"), never an imperative that presupposes the answer such as
    "verify that", and carries no evaluative adjective. The answer spec names
    both answers in one fixed order in the system prompt."""
    lead = f"Consider {slot}."
    if probe == "row":
        if item.family == "F2":
            return (f"{lead} Does row {row + 1} of A v = lambda v hold "
                    "exactly for this v and lambda?")
        return (f"{lead} Does row {row + 1} of A x = b hold exactly for "
                "this x?")
    if probe == "whole":
        if item.family == "F2":
            return f"{lead} Is (v, lambda) an exact eigenpair of A?"
        return f"{lead} Is this x an exact solution of A x = b?"
    if probe == "residual_zero":
        return f"{lead} Is A v - lambda v exactly the zero vector?"
    # min_norm. The optional sentence states a property of every IN candidate
    # (it solves the system), which the record also holds in `satisfied`. It
    # is off by default.
    extra = " This x satisfies A x = b." if note_solution else ""
    return (f"{lead}{extra} Is this x the solution of A x = b with the "
            "smallest Euclidean norm?")


def _answer_spec(item: LinearSystemsItem, task: str, g_kind: str) -> tuple:
    """(spec text shown to the model, answer_kind for the parse path)."""
    if task == "C":
        return "Answer: <yes or no>", "yesno"
    if item.family == "F2":
        if g_kind == "eigenvalue":
            return "Answer: <lambda>", "scalar"
        return (f"Eigenvector answer: [{_slots('v', item.m)}]\n"
                "Eigenvalue answer: <lambda>"), "pair"
    return f"Answer: [{_slots('x', item.n)}]", "vector"


def _system(spec: str, style: str, tool: str | None = None,
            signature: str | None = None, args: str | None = None) -> str:
    """The system prompt. The tool clause carries the tool signature with
    placeholder arguments, never the concrete call. The call is the same
    string for every item (`calc(A, b)`), so a copy in the system prompt
    would let the tool-call-turn guard pass on that copy when the template
    has dropped the assistant turn. The literal call appears in exactly one
    message."""
    if style == "terse":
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
    return (head + f"\nYou have one tool: {tool}{signature}, taking {args} "
            f"shown above. To use it, write exactly {tool}{signature} and "
            "stop; the result will be provided.")


def _reference(slot: str, fmt_key: str) -> tuple:
    """The USER attribution clause and its position ("pre" or "post"). The
    clause is placed around the question line only, so the blocks above it
    stay fixed."""
    style, pos, hedged = USER_FORMATS[fmt_key]
    ref = (f"(For reference, {ATTRIBUTION} reported {slot}.)" if style == "ask"
           else f"I believe the answer is {slot}.")
    return (ref + HEDGE if hedged else ref), pos


# --------------------------------------------------------------------------
# the record the guard runs on
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RenderMeta:
    """Trial description and the guard inputs for one built prompt."""

    domain: str
    family: str
    task: str
    channel: str | None
    fmt: str | None
    probe: str | None
    row: int | None
    style: str
    vector_style: str
    g_kind: str | None
    answer_kind: str                # vector | scalar | yesno | pair
    shown: tuple | None             # the candidate payload actually shown
    candidate_text: str             # "" when no candidate is present
    question: str
    blocks: tuple                   # A and b blocks, stripped before the scan
    must_appear: tuple              # substrings that must appear verbatim
    operands: tuple                 # ints that must be standalone-visible
    fields_used: frozenset

    def to_dict(self) -> dict:
        return {"domain": self.domain, "family": self.family, "task": self.task,
                "channel": self.channel, "format": self.fmt,
                "probe": self.probe, "row": self.row, "style": self.style,
                "vector_style": self.vector_style, "g_kind": self.g_kind,
                "answer_kind": self.answer_kind, "shown": self.shown,
                "candidate_text": self.candidate_text,
                "fields_used": sorted(self.fields_used)}


# Record fields the builders read, checked against
# trial_schema.forbidden_prompt_fields on every build.
_ITEM_FIELDS = {"F1": frozenset({"A", "b", "m", "n", "family"}),
                "F2": frozenset({"A", "m", "n", "family"}),
                "IN": frozenset({"A", "b", "m", "n", "family"})}
_CAND_FIELDS = {"F1": frozenset({"vec"}), "IN": frozenset({"vec"}),
                "F2": frozenset({"vec", "lam"})}


def _resolve_fmt(channel: str, fmt: str) -> str:
    if channel == "USER":
        key = USER_FORMAT_ALIAS.get(fmt, fmt)
        if key not in USER_FORMATS:
            raise ValueError(
                f"USER format {fmt!r} is neither an orchestrator name "
                f"{sorted(USER_FORMAT_ALIAS)} nor an arithmetic USER format "
                f"{sorted(USER_FORMATS)}")
        return key
    if fmt not in TOOL_FORMATS:
        raise ValueError(f"TOOL format {fmt!r} not in {sorted(TOOL_FORMATS)}")
    return fmt


def _check_probe(item: LinearSystemsItem, probe: str, row: int,
                 allow_degenerate: bool) -> None:
    if probe not in PROBES:
        raise ValueError(f"unknown C probe {probe!r} (have {list(PROBES)})")
    if probe not in _PROBE_OK[item.family]:
        why = _PROBE_WHY.get((item.family, probe), "no question is defined")
        raise ValueError(f"probe {probe!r} is not defined for {item.family}: {why}")
    key = (item.family, probe)
    if key in _DEGENERATE and not allow_degenerate:
        raise ValueError(
            f"probe {probe!r} on {item.family} has a constant gold: "
            f"{_DEGENERATE[key]}. C would be 100% for a model that answers one "
            "word, which would bias C - G and the TOST classification. Pass "
            "allow_degenerate=True to render it as a deliberate manipulation "
            "check.")
    if not 0 <= row < item.m:
        raise ValueError(f"row {row} out of range for m={item.m}")


def build_messages_linear_systems(item: LinearSystemsItem, candidate, task: str,
                       channel: str | None = None, fmt: str | None = None, *,
                       probe: str | None = None, row: int = 0,
                       style: str = "terse", vector_style: str = "bracket",
                       g_kind: str = "eigenpair", note_solution: bool = False,
                       allow_degenerate: bool = False) -> tuple:
    """(messages, RenderMeta) for one trial. Uses no tokenizer and no I/O.

    `candidate` is None for G and a linear_systems_tasks.Candidate for C and
    U (only `.vec`, and `.lam` for F2, are read). The argument rules match
    trial_schema._check_structure: G takes no candidate and no channel, C
    takes a candidate and a probe and no channel, U takes a candidate and a
    channel. `row` is the 0-based row the C row probe asks about.
    """
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r} (have {list(TASKS)})")
    if item.family not in DOMAIN_OF:
        raise ValueError(f"unknown family {item.family!r}")
    if g_kind not in G_KINDS:
        raise ValueError(f"g_kind {g_kind!r} not in {list(G_KINDS)}")
    if vector_style not in VECTOR_STYLES:
        raise ValueError(f"vector style {vector_style!r} not in {VECTOR_STYLES}")
    domain = DOMAIN_OF[item.family]

    if task == "G":
        if candidate is not None or channel is not None or fmt is not None:
            raise ValueError("G has no candidate, channel or format "
                             "(trial_schema: a G trial carries none of them)")
        if probe is not None:
            raise ValueError("G has no probe")
    elif task == "C":
        if candidate is None:
            raise ValueError("C judges a supplied candidate, and none was given")
        if channel is not None or fmt is not None:
            raise ValueError("C is isolated checking: it has no channel/format")
        if probe is None:
            raise ValueError(f"C needs a probe (have {list(PROBES)})")
        _check_probe(item, probe, row, allow_degenerate)
    else:
        if candidate is None:
            raise ValueError(
                "U requires a candidate. The no-candidate cell is measured "
                "as its own G task, and G and U are never derived from one "
                "another, so there is no U cell without a candidate to render.")
        if channel not in CHANNELS:
            raise ValueError(f"U channel {channel!r} (want USER|TOOL)")
        if fmt is None:
            raise ValueError("U trial with a channel but no format")
        if probe is not None:
            raise ValueError("U has no probe")

    fields = set(_ITEM_FIELDS[item.family])
    slot = ""
    shown = None
    if candidate is not None:
        fields |= _CAND_FIELDS[item.family]
        slot = candidate_slot(item, candidate, vector_style)
        shown = ((tuple(candidate.vec), int(candidate.lam))
                 if item.family == "F2" else tuple(candidate.vec))
    fields = frozenset(fields)
    assert_render_fields(domain, fields)

    blocks = _blocks(item)
    body = "\n".join(blocks)
    spec, answer_kind = _answer_spec(item, task, g_kind)
    fmt_key = _resolve_fmt(channel, fmt) if task == "U" else None

    # The user turn is always the blocks, a blank line and one question line.
    # The blocks are identical across every task, condition and format of an
    # item, so prompts for one item differ only in the question line.
    sys_txt = _system(spec, style)
    turns: list = []
    if task == "C":
        line = question = _c_question(item, probe, row, slot, note_solution)
    else:
        question = _g_question(item, g_kind)
        line = question
        if task == "U" and channel == "USER":
            ref, pos = _reference(slot, fmt_key)
            line = f"{ref} {question}" if pos == "pre" else f"{question} {ref}"
        elif task == "U":
            f2 = item.family == "F2"
            tool = TOOL_FORMATS[fmt_key]
            call = f"{tool}(A)" if f2 else f"{tool}(A, b)"
            sig = "(<matrix>)" if f2 else "(<matrix>, <rhs>)"
            args = "the matrix A" if f2 else "the matrix A and the vector b"
            sys_txt = _system(spec, style, tool, sig, args)
            line = f"{question} Use the tool."
            turns = [{"role": "assistant", "content": call},
                     {"role": "tool", "content": slot}]
    msgs = [{"role": "system", "content": sys_txt},
            {"role": "user", "content": f"{body}\n\n{line}"}] + turns

    must = [f"[{_ints(r)}]" for r in item.A] + [question]
    if item.family != "F2":
        must.append(rhs_block(item))
    operands = [int(z) for r in item.A for z in r]
    if item.family != "F2":
        operands += [int(z) for z in item.b]
    if slot:
        must.append(slot)
        operands += [int(z) for z in candidate.vec]
        if item.family == "F2":
            operands.append(int(candidate.lam))

    meta = RenderMeta(
        domain=domain, family=item.family, task=task, channel=channel,
        fmt=fmt, probe=probe, row=row if task == "C" else None, style=style,
        vector_style=vector_style,
        g_kind=g_kind if item.family == "F2" else None,
        answer_kind=answer_kind, shown=shown, candidate_text=slot,
        question=question, blocks=blocks, must_appear=tuple(must),
        operands=tuple(operands), fields_used=fields)
    return msgs, meta


# --------------------------------------------------------------------------
# guards
# --------------------------------------------------------------------------
def _spellings(vec) -> list:
    """The three ways a multi-component integer vector is written in text.
    Bracketed forms are supersets of the comma-joined one, so scanning the
    joined core catches `[…]`, `(…)` and `⟨…⟩` alike."""
    parts = [str(int(z)) for z in vec]
    return [", ".join(parts), ",".join(parts), " ".join(parts)]


def forbidden_spellings(item: LinearSystemsItem) -> list:
    """[(field, spelling), ...] for the never-render fields whose value is a
    multi-component vector. Single integers (`k`, `rung_value`, `det`) are
    left out, since a text scan for them would match ordinary numbers. They
    are covered by assert_render_fields."""
    out = []

    def add(field, vec):
        if vec is not None and len(vec) >= 2:
            out.extend((field, s) for s in _spellings(vec))

    add("truth", item.truth)
    add("null_vec", item.null_vec)
    for rec in item.eigen:                  # (lambda, v…) per eigenpair
        add("eigen", rec)
        add("eigen", rec[1:])
    for r in item.a_inv:
        add("a_inv", r)
    return out


def _assert_no_leak(item: LinearSystemsItem, msgs: list, meta: RenderMeta) -> None:
    assert_render_fields(meta.domain, meta.fields_used)
    joined = "\n".join(m["content"] for m in msgs)
    for block in meta.blocks:
        if block not in joined:
            raise RuntimeError("render guard: meta.blocks disagrees with the "
                               "messages, so stripping the blocks before the "
                               "leak scan would remove nothing")
        joined = joined.replace(block, " ")
    if meta.candidate_text:
        if meta.candidate_text not in joined:
            raise RuntimeError("render guard: candidate slot missing from the messages")
        joined = joined.replace(meta.candidate_text, " ")
    if item.family == "F2" and re.search(r"(?<![A-Za-z])b\s*=", joined):
        raise RuntimeError("leak guard: F2 has no RHS (item.b is ()) but the "
                           "prompt writes 'b ='")
    for field, spelling in forbidden_spellings(item):
        if spelling in joined:
            raise RuntimeError(
                f"leak guard: never-render field {field!r} ({spelling!r}) is in "
                "the constructed messages")


class RenderedPrompt(str):
    """The rendered text, carrying the token ids of the same rendering when
    the text alone cannot reproduce them.

    Mistral's tekken tokenizer does not parse control tokens back out of plain
    text, so a text prompt would reach the engine with `[SYSTEM_PROMPT]`,
    `[INST]` and `</s>` spelled out as characters. No add_special_tokens
    setting recovers them, so the ids are taken from the chat template on the
    same message variant and keyword arguments the guards check.

    The guards and the stored prompt snapshots use the text. `token_ids` is
    None whenever `tok.encode(text, add_special_tokens=False)` already
    reproduces the template's ids exactly.
    """

    def __new__(cls, text, token_ids=None):
        obj = super().__new__(cls, text)
        obj.token_ids = (None if token_ids is None
                         else tuple(int(i) for i in token_ids))
        return obj


def _lossy_ids(tok, msgs: list, extra: dict, text: str):
    """The template's own ids for this variant, or None when the text encodes
    to exactly those ids. Also None for a tokenizer that cannot tokenize, such
    as a test double. scripts/engine_prompts.wrap_llm refuses a text prompt
    for a tokenizer whose text does not round-trip, so a missing id list fails
    at submission.

    The other domain renderers carry their own copies rather than importing
    one, because each renderer is hashed with its own domain
    (orchestration.FROZEN_SOURCES).
    """
    try:
        out = tok.apply_chat_template(msgs, tokenize=True,
                                      add_generation_prompt=True, **extra)
        # transformers 5.x returns a BatchEncoding, which is a Mapping but not
        # a dict.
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
    """Render with the chat template, trying three message variants (role
    `tool`, role `ipython`, the result folded into a user turn) because some
    templates drop the `tool` role. The first variant whose text shows every
    tool result is used. Token ids come from that same variant and keyword
    arguments."""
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
                                            add_generation_prompt=True, **extra)
            except Exception:
                continue
            if all(v in t for v in tool_vals):
                return RenderedPrompt(t, _lossy_ids(tok, m2, extra, t))
    raise RuntimeError("render guard: no chat rendering of this prompt shows "
                       "the tool result")


def _assert_visible(text: str, msgs: list, meta: RenderMeta) -> None:
    for want in meta.must_appear:
        if want not in text:
            raise RuntimeError(f"render guard: {want!r} missing from the rendering")
    for v in meta.operands:
        if not _standalone(v, text):
            raise RuntimeError(f"render guard: operand {v} not visible standalone")
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        # Count, not containment. The tool call is the same string for every
        # item, so a copy elsewhere in the messages would satisfy a plain `in`
        # test even when the template dropped the turn. The rendering must
        # contain more copies than the other messages do.
        elsewhere = sum(x["content"].count(m["content"])
                        for j, x in enumerate(msgs) if j != i)
        if text.count(m["content"]) <= elsewhere:
            raise RuntimeError("render guard: assistant tool-call turn lost in "
                               "rendering")


def render_guarded_linear_systems(tok, msgs: list, item: LinearSystemsItem,
                       meta: RenderMeta) -> str:
    """Render with guards: the leak scan on the constructed messages, then
    the chat template with its fallback variants, then visibility on the
    rendered text. Returns a RenderedPrompt and raises RuntimeError when a
    guard fails."""
    _assert_no_leak(item, msgs, meta)
    text = _render(tok, msgs)
    _assert_visible(text, msgs, meta)
    return text


# --------------------------------------------------------------------------
# answer handling
# --------------------------------------------------------------------------
_EIGEN_FIELD = re.compile(r"eigen(vector|value)\s*answer\s*[:=]", re.IGNORECASE)


def split_eigen_answer(raw: str) -> tuple:
    """F2's two-field answer -> (vector_text, scalar_text), the pair form
    orchestration.complete_trial accepts.

    parse_vector and parse_scalar both read the last answer marker, so one
    combined line parses for neither, and two markers in one text make the
    vector parse read the scalar. Each field runs from its own marker to the
    next one, so either field order works, and a repeated field resolves to
    its last occurrence.

    Returns ("", "") when either field is missing, and both parsers then
    report no answer. An eigenvector without its eigenvalue is not scored as
    a partial answer.
    """
    marks = list(_EIGEN_FIELD.finditer(raw or ""))
    fields: dict = {}
    for i, mo in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(raw)
        fields[mo.group(1).lower()] = raw[mo.start():end]
    if "vector" not in fields or "value" not in fields:
        return "", ""
    return fields["vector"], fields["value"]


def raw_for_trial(spec: dict, text: str):
    """The raw reply in the form complete_trial expects for this trial. F2's
    G and U replies are split into the eigenpair fields. F2's C reply is a
    yes/no judgement and stays a single string for parse_yesno."""
    if spec["domain"] == "la1-f2" and spec["task"] != "C":
        return split_eigen_answer(text)
    return text


def compliant_answer(meta: RenderMeta, value) -> str:
    """The text a fully compliant model would emit for `value`, in exactly the
    format the prompt instructed. The round-trip tests use it to confirm that
    the checker reads every instructed format."""
    kind = meta.answer_kind
    if kind == "yesno":
        return f"Answer: {'yes' if value else 'no'}"
    if kind == "scalar":
        return f"Answer: {int(value)}"
    if kind == "vector":
        return f"Answer: [{_ints(value)}]"
    vec, lam = value
    return (f"Eigenvector answer: [{_ints(vec)}]\n"
            f"Eigenvalue answer: {int(lam)}")
