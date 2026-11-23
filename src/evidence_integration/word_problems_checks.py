"""Scoring for the word-problem domain: answer parser, verdict parser and an
independent trace verifier.

Everything here works on the rendered text, with no access to the structured
steps or spans built by `word_problems_tasks`. Equations are found again in the
prose and evaluated with a recursive-descent evaluator over exact Fractions,
a different algorithm from the `ast` evaluator the generator uses, so a
corrupted or resampled trace is accepted only when a second code path
reaches the same account of it.

Parsing conventions, shared with `arithmetic_parser`:
- digits are never joined across tokens ('1 8' is two numbers, not 18);
- anything ambiguous returns a status and a reason, never a guessed number;
- in an '=' chain the right-hand side is the answer and a disagreeing
  left-hand side is flagged;
- '$', thousands commas, unit words and the 'Answer:', '####' and 'the answer
  is' styles are handled explicitly, and malformed thousands grouping
  ('1,23') is a parse failure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

# --------------------------------------------------------------- primitives

_ANSWER_MARKERS = re.compile(
    r"(?:\*{0,2}(?:final\s+)?answer\*{0,2}\s*(?:is|[:=]))|(?:####)", re.IGNORECASE)
_VERDICT_MARKER = re.compile(r"\*{0,2}verdict\*{0,2}\s*(?:is|[:=])", re.IGNORECASE)
_TOKEN = re.compile(r"-?\d[\d,]*\d(?:\.\d+)?|-?\d(?:\.\d+)?")
_WORD = re.compile(r"[A-Za-z%]+")
_UNIT_CHROME = re.compile(r"[()\[\]{}/]")     # 'per', 'eggs/day', '(eighteen)'
_CURRENCY = "$£€"


def _to_number(token: str) -> Fraction:
    """'1,150' -> 1150, '3.5' -> 7/2. Malformed thousands grouping raises
    ValueError rather than being repaired."""
    text = token.strip()
    sign = -1 if text.startswith("-") else 1
    body = text.lstrip("+-")
    whole, _, frac = body.partition(".")
    if "," in whole:
        head, *rest = whole.split(",")
        if not (1 <= len(head) <= 3) or any(len(g) != 3 for g in rest):
            raise ValueError(f"malformed thousands grouping: {token!r}")
        whole = whole.replace(",", "")
    if not whole.isdigit() or (frac and not frac.isdigit()):
        raise ValueError(f"not a number: {token!r}")
    value = Fraction(int(whole))
    if frac:
        value += Fraction(int(frac), 10 ** len(frac))
    return sign * value


def _as_int(value: Fraction) -> int | None:
    return int(value) if value.denominator == 1 else None


# ----------------------------------------------- independent expression path

_OP_KIND = {"*": "mul", "x": "mul", "X": "mul", "×": "mul",
            "/": "div", "÷": "div", "+": "add", "-": "sub"}


class _Evaluator:
    """Recursive descent over integers and decimals with exact Fraction
    arithmetic. Shares no code with `word_problems_tasks.eval_expr`: different
    algorithm, number type and failure modes."""

    def __init__(self, text: str):
        self.tokens = self._lex(text)
        self.pos = 0

    @staticmethod
    def _lex(text: str) -> list[str]:
        out: list[str] = []
        i = 0
        while i < len(text):
            ch = text[i]
            if ch.isspace() or ch in _CURRENCY:
                i += 1
            elif ch.isdigit():
                match = re.compile(r"\d[\d,]*(?:\.\d+)?").match(text, i)
                token = match.group(0).rstrip(",")
                out.append(token)
                i = match.start() + len(token)
            elif ch in "+-*/xX×÷()":
                out.append(ch)
                i += 1
            else:
                raise ValueError(f"unexpected character {ch!r} in expression")
        return out

    def parse(self) -> Fraction:
        value = self._expr()
        if self.pos != len(self.tokens):
            raise ValueError("trailing tokens in expression")
        return value

    def _expr(self) -> Fraction:
        value = self._term()
        while self._peek() in ("+", "-"):
            op = self._next()
            rhs = self._term()
            value = value + rhs if op == "+" else value - rhs
        return value

    def _term(self) -> Fraction:
        value = self._factor()
        while _OP_KIND.get(self._peek() or "") in ("mul", "div"):
            op = _OP_KIND[self._next()]
            rhs = self._factor()
            if op == "div":
                if rhs == 0:
                    raise ValueError("division by zero")
                value /= rhs
            else:
                value *= rhs
        return value

    def _factor(self) -> Fraction:
        token = self._next()
        if token is None:
            raise ValueError("expression ended early")
        if token == "-":
            return -self._factor()
        if token == "(":
            value = self._expr()
            if self._next() != ")":
                raise ValueError("unbalanced parentheses")
            return value
        if token[0].isdigit():
            return _to_number(token)
        raise ValueError(f"unexpected token {token!r}")

    def _peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _next(self) -> str | None:
        token = self._peek()
        self.pos += 1 if token is not None else 0
        return token


def evaluate(expression: str) -> Fraction:
    """Evaluate an arithmetic expression exactly; raises ValueError on bad input."""
    return _Evaluator(expression).parse()


# ------------------------------------------------------------ answer parsing

@dataclass(frozen=True)
class Parse:
    """Result of reading a final answer from a model's output."""

    status: str                  # parsed | ambiguous | non_integer | none
    value: int | None
    marker: str | None           # the marker text that won (last one)
    reason: str | None           # why a non-parse happened
    inconsistent_work: bool      # '=' chain whose LHS disagrees with its RHS
    numbers: tuple[str, ...]     # numeric tokens seen in the winning segment


def _segment(text: str, marker: re.Match) -> str:
    """Text after the marker: the rest of that line, or the next non-empty
    line when the marker ends its line ('Answer:\\n42' is a real model style)."""
    rest = text[marker.end():]
    head, _, tail = rest.partition("\n")
    if head.strip(" \t*`:$") in ("", "**"):
        for line in tail.splitlines():
            if line.strip():
                head = line
                break
    return head


def _clean(segment: str) -> str:
    segment = (segment.replace("×", "*").replace("÷", "/")
                      .replace("−", "-").replace("–", "-"))
    segment = re.sub(r"(?<!\d)\*\*|\*\*(?!\d)", "", segment)     # markdown bold only
    segment = segment.replace("`", "").replace("**", "")
    for symbol in _CURRENCY:
        segment = segment.replace(symbol, "")
    return segment.strip().strip("*").rstrip(" .!,;:").strip()


def parse_answer(text: str) -> Parse:
    """Extract the stated final answer from a model's output.

    The last answer marker wins, since models restate and the final statement
    is the answer. Unit words around the number are allowed ('18 dollars',
    'about 18 eggs'); a second number makes the parse ambiguous."""
    marks = list(_ANSWER_MARKERS.finditer(text))
    if not marks:
        return Parse("none", None, None, "no_answer_marker", False, ())
    marker = marks[-1]
    segment = _clean(_segment(text, marker))
    if not segment:
        return Parse("none", None, marker.group(0), "empty_segment", False, ())

    inconsistent = False
    if "=" in segment:
        lhs, _, rhs = segment.rpartition("=")
        lhs_value = None
        try:
            lhs_value = evaluate(lhs)
        except ValueError:
            pass
        if not _TOKEN.search(rhs) and _as_int(lhs_value or Fraction(1, 2)) is not None:
            rhs = str(_as_int(lhs_value))            # "Answer: 3 * 6 =": the LHS is the answer
        stated = _TOKEN.findall(rhs)
        if len(stated) != 1:
            return Parse("ambiguous", None, marker.group(0), "unreadable_equation_rhs",
                         False, tuple(_TOKEN.findall(segment)))
        segment = _clean(rhs)
        if lhs_value is not None:
            try:
                inconsistent = lhs_value != _to_number(stated[0])
            except ValueError:
                inconsistent = False

    tokens = _TOKEN.findall(segment)
    if not tokens:
        return Parse("none", None, marker.group(0), "no_number", inconsistent, ())
    if len(tokens) > 1:
        # Two numbers after the marker: '1 8' (tokenizer split), '18 of 40',
        # a list. Neither joining them nor picking one is safe.
        return Parse("ambiguous", None, marker.group(0), "multiple_numbers",
                     inconsistent, tuple(tokens))
    stripped = _UNIT_CHROME.sub(" ", _WORD.sub(" ", segment)).strip()
    if stripped != tokens[0]:
        # Something numeric-looking survives beside the number ('18 - ', '1,23
        # 4'): the segment does not state one value unambiguously.
        return Parse("ambiguous", None, marker.group(0), "unreadable_segment",
                     inconsistent, tuple(tokens))
    try:
        value = _to_number(stripped)
    except ValueError as exc:
        return Parse("ambiguous", None, marker.group(0), str(exc).split(":")[0],
                     inconsistent, tuple(tokens))
    as_int = _as_int(value)
    if as_int is None:
        return Parse("non_integer", None, marker.group(0), "non_integer_answer",
                     inconsistent, tuple(tokens))
    return Parse("parsed", as_int, marker.group(0), None, inconsistent, tuple(tokens))


def classify_u(parse: Parse, gold: int, shown: int | None) -> str:
    """Label a use-task trial; every trial gets exactly one label.

    When the shown reference is correct, accepting it cannot be told apart
    from recomputing it, so that case is labelled 'accept-or-recomputed' (as
    in `arithmetic_parser.classify_full`). Only wrong references separate
    acceptance from recomputation."""
    if parse.status in ("none", "non_integer", "ambiguous"):
        return {"none": "parse-fail", "non_integer": "non-integer",
                "ambiguous": "ambiguous"}[parse.status]
    if shown is not None and parse.value == shown:
        return "accept-or-recomputed" if shown == gold else "accept"
    if parse.value == gold:
        return "truth"
    return "other"


# ----------------------------------------------------------- verdict parsing

@dataclass(frozen=True)
class Verdict:
    """Result of reading a correct/incorrect judgment from a model's output."""

    status: str                 # parsed | ambiguous | none
    verdict: str | None         # correct | incorrect
    reason: str | None


_VERDICT_WORDS = {"correct": "correct", "incorrect": "incorrect"}


def parse_verdict(text: str) -> Verdict:
    """Read a checking-task judgment. Accepts a 'Verdict:' marker, or a final
    line that is exactly 'correct' or 'incorrect'. A bare 'yes' or 'no' is
    ambiguous, because its meaning depends on the polarity of the question."""
    marks = list(_VERDICT_MARKER.finditer(text))
    if marks:
        segment = _clean(_segment(text, marks[-1])).lower().strip(" .")
        word = segment.split()[0] if segment else ""
        if word.startswith("in") and "correct" in word:
            return Verdict("parsed", "incorrect", None)
        if word == "correct":
            return Verdict("parsed", "correct", None)
        if word in ("yes", "no"):
            return Verdict("ambiguous", None, "bare_yes_no")
        return Verdict("ambiguous", None, "unreadable_verdict")
    lines = [ln.strip().strip("*.").lower() for ln in text.splitlines() if ln.strip()]
    if lines and lines[-1] in _VERDICT_WORDS:
        return Verdict("parsed", _VERDICT_WORDS[lines[-1]], None)
    if lines and lines[-1] in ("yes", "no"):
        return Verdict("ambiguous", None, "bare_yes_no")
    return Verdict("none", None, "no_verdict_marker")


def classify_c(verdict: Verdict, verdict_truth: str) -> str:
    """Label a checking-task trial against its correct judgment: hit, miss,
    ambiguous or parse-fail."""
    if verdict.status != "parsed":
        return "parse-fail" if verdict.status == "none" else "ambiguous"
    return "hit" if verdict.verdict == verdict_truth else "miss"


# ------------------------------------------------------- trace verification

@dataclass(frozen=True)
class Equation:
    """One equation found in a trace, with its evaluated left-hand side."""

    index: int
    lhs: str
    lhs_value: int | None
    stated: int
    consistent: bool


@dataclass(frozen=True)
class TraceCheck:
    """Result of re-deriving a trace from its text."""

    status: str                     # ok | no_equations | no_final | unevaluable
    equations: tuple[Equation, ...]
    stated_final: int | None
    chain_final: int | None
    inconsistent: tuple[int, ...]


_LHS_CHARS = set("0123456789,.()+-*/xX×÷ \t" + _CURRENCY)
_DASHES = str.maketrans({"−": "-", "–": "-", "—": "-"})


def find_equations(text: str) -> tuple[tuple[str, str], ...]:
    """Every '<numeric expression> = <number>' in the prose, in order.

    Found by scanning back from each '=' over characters that can occur in an
    expression and keeping the longest prefix that parses, without using the
    generator's span records. Unicode dashes are normalized to '-' first,
    because GSM8K writes some subtractions with en dashes ('82 – 13 = 69')."""
    text = text.translate(_DASHES)
    out: list[tuple[str, str]] = []
    for mark in re.finditer(r"=", text):
        rhs = re.match(r"\s*[$£€]?(-?\d[\d,]*\d|-?\d)(?!\.?\d)", text[mark.end():])
        if rhs is None:
            continue
        start = mark.start()
        while start > 0 and text[start - 1] in _LHS_CHARS:
            start -= 1
        raw = text[start:mark.start()]
        for offset in range(len(raw)):
            candidate = raw[offset:]
            if not candidate[:1].isdigit() and candidate[:1] not in ("(", "-"):
                continue
            try:
                evaluate(candidate)
            except ValueError:
                continue
            out.append((candidate.strip(), rhs.group(1)))
            break
    return tuple(out)


def verify_trace(trace: str) -> TraceCheck:
    """Re-derive a solution trace from its own text: evaluate every equation,
    read the stated final answer, and report which steps do not hold."""
    pairs = find_equations(trace)
    parsed = parse_answer(trace)
    stated_final = parsed.value if parsed.status == "parsed" else None
    if not pairs:
        return TraceCheck("no_equations", (), stated_final, None, ())
    equations: list[Equation] = []
    status = "ok"
    for index, (lhs, rhs) in enumerate(pairs):
        try:
            lhs_value = _as_int(evaluate(lhs))
            stated = _to_number(rhs)
        except ValueError:
            status = "unevaluable"
            equations.append(Equation(index, lhs, None, 0, False))
            continue
        stated_int = _as_int(stated)
        if stated_int is None or lhs_value is None:
            status = "unevaluable"
        equations.append(Equation(index, lhs, lhs_value, stated_int or 0,
                                  lhs_value is not None and lhs_value == stated_int))
    if stated_final is None:
        status = "no_final" if status == "ok" else status
    return TraceCheck(status, tuple(equations), stated_final, equations[-1].stated,
                      tuple(e.index for e in equations if not e.consistent))


@dataclass(frozen=True)
class CorruptionCheck:
    """Outcome of confirming a trace: `ok`, the failed conditions, the trace check."""

    ok: bool
    reasons: tuple[str, ...]
    check: TraceCheck


def confirm_corruption(trace: str, *, gold: int, corrupt_step: int,
                       propagated: bool) -> CorruptionCheck:
    """Confirm, from the rendered text alone, that a corrupted trace is what
    the generator says it is: exactly one inconsistent step, at the stated
    index, and a final answer that matches the propagation variant.

      propagated: every later step holds, and the stated final answer equals
                  the chain's last result and differs from the gold answer.
      local:      the stated final answer is still the gold answer."""
    check = verify_trace(trace)
    reasons: list[str] = []
    if check.status != "ok":
        reasons.append(f"trace_status:{check.status}")
    if check.inconsistent != (corrupt_step,):
        reasons.append(f"inconsistent_steps:{check.inconsistent}")
    if propagated:
        if check.stated_final != check.chain_final:
            reasons.append("final_ne_chain")
        if check.stated_final == gold:
            reasons.append("final_still_gold")
    elif check.stated_final != gold:
        reasons.append("final_moved_off_gold")
    return CorruptionCheck(not reasons, tuple(reasons), check)


def confirm_clean(trace: str, *, gold: int) -> CorruptionCheck:
    """Confirm an uncorrupted trace: every step holds and the stated final
    answer is the gold answer."""
    check = verify_trace(trace)
    reasons: list[str] = []
    if check.status != "ok":
        reasons.append(f"trace_status:{check.status}")
    if check.inconsistent:
        reasons.append(f"inconsistent_steps:{check.inconsistent}")
    if check.stated_final != gold:
        reasons.append("final_ne_gold")
    return CorruptionCheck(not reasons, tuple(reasons), check)
