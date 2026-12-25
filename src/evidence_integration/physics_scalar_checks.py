"""Scoring for the scalar physics corpus: parsers and classifiers.

The module imports no other domain's checker. It is hashed with its own
domain (`orchestration.FROZEN_SOURCES`), and a shared parser would sit
outside that hash or change every domain's hash at once. Values are compared
exactly through Fraction. The unit must be the requested token. A parseable
answer in a different unit is its own outcome class ('wrong-unit'): it is
never converted and never counted as a parse failure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

UNITS = ("m", "km", "cm", "m/s", "cm/s", "m/s^2", "cm/s^2", "s", "ms",
         "ohm", "kohm", "A", "mA", "V", "J", "kJ", "C", "g", "kg",
         "kPa", "Pa", "L", "K")

_ANSWER = re.compile(r"\*{0,2}(?:final\s+)?answer\*{0,2}\s*(?:is|[:=])", re.IGNORECASE)
_VERDICT = re.compile(r"\*{0,2}verdict\*{0,2}\s*(?:is|[:=])", re.IGNORECASE)
# The task's own nouns, for the fallback in parse_answer. Longest alternatives
# first so "final velocity" wins over "velocity".
_TASK_NOUN = re.compile(
    r"(?:final\s+velocity|equivalent\s+resistance|total\s+resistance|"
    r"equilibrium\s+temperature|final\s+temperature|final\s+position|"
    r"total\s+distance|velocity|displacement|distance|position|resistance|"
    r"current|voltage|temperature|heat|energy|pressure|volume|result)"
    r"[^:\n]{0,40}?(?:\s+(?:is|are|equals|=)\s*:?|\s*[:=])",
    re.IGNORECASE)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?")
# LaTeX unit commands and the wrappers, spacing and control sequences around
# them, removed before the value and unit are extracted, so a typeset answer
# such as `\text{Answer: } 38\ \Omega` reads as `38 ohm`.
_LATEX_UNITS = {r"\Omega": "ohm", r"\omega": "ohm", r"\ohm": "ohm",
                r"^\circ C": "C", r"\degree C": "C", r"\circ C": "C"}
_LATEX_WRAP = re.compile(r"\\(?:boxed|text|mathrm|mathbf|textbf|textit|mbox|"
                         r"displaystyle)\s*\{")
_LATEX_SPACE = re.compile(r"\\[,;:!]|\\quad|\\qquad|\\ ")
_LATEX_CMD = re.compile(r"\\[A-Za-z]+")

# Spellings that mean a listed unit, normalized before matching. Greek omega
# and the degree sign are accepted on input. The canonical token set is ASCII.
_UNIT_ALIASES = {"Ω": "ohm", "ω": "ohm", "ohms": "ohm", "Ohm": "ohm",
                 "Ohms": "ohm", "°C": "C", "degC": "C", "deg C": "C",
                 "amp": "A", "amps": "A", "A.": "A",
                 "meters": "m", "meter": "m", "seconds": "s", "second": "s",
                 "joules": "J", "joule": "J", "liters": "L", "liter": "L",
                 "m/s2": "m/s^2", "m/s²": "m/s^2", "cm/s2": "cm/s^2",
                 "cm/s²": "cm/s^2", "kilojoules": "kJ", "grams": "g",
                 "gram": "g"}


@dataclass(frozen=True)
class Parse:
    """Result of reading a number-and-unit answer from a reply."""

    status: str             # parsed | none | ambiguous
    value: str | None        # canonical number string
    unit: str | None         # canonical unit token, or None when absent
    reason: str | None


@dataclass(frozen=True)
class Verdict:
    """Result of reading a correct/incorrect or yes/no verdict from a reply."""

    status: str             # parsed | none | ambiguous
    verdict: str | None      # correct | incorrect | yes | no
    reason: str | None


# Lines that are typesetting rather than content: display-math delimiters,
# horizontal rules, bare heading marks. When the marker line is otherwise
# empty they are skipped, so `### Final Answer:\n$$\n\boxed{96 \, \text{m}}\n$$`
# reads the boxed line.
_DELIMITER_ONLY = re.compile(r"^(?:\$+|\\\[|\\\]|-{2,}|={2,}|\*{2,}|#+)$")


def _segment(text: str, marker: re.Match) -> str:
    rest = text[marker.end():]
    head, _, tail = rest.partition("\n")
    if head.strip(" \t*`:") == "":
        for line in tail.splitlines():
            stripped = line.strip()
            if not stripped or _DELIMITER_ONLY.match(stripped):
                continue
            head = line
            break
    return head.strip().strip("*`").strip()


def _last_segment(text: str, pattern: re.Pattern) -> str | None:
    marks = list(pattern.finditer(text))
    if not marks:
        return None
    return _segment(text, marks[-1])


def canon_num(token: str) -> str | None:
    """Exact canonical decimal from an integer, decimal or p/q token.

    Returns None for anything else, including a fraction whose decimal
    expansion does not terminate.
    """
    token = token.strip()
    try:
        if "/" in token:
            num, _, den = token.partition("/")
            f = Fraction(int(num.strip()), int(den.strip()))
        else:
            sign = -1 if token.startswith("-") else 1
            body = token.lstrip("+-")
            whole, _, frac = body.partition(".")
            if not whole.isdigit() or (frac and not frac.isdigit()):
                return None
            f = sign * (Fraction(int(whole))
                        + (Fraction(int(frac), 10 ** len(frac)) if frac else 0))
    except (ValueError, ZeroDivisionError):
        return None
    sign = "-" if f < 0 else ""
    f = abs(f)
    if f.denominator == 1:
        return f"{sign}{f.numerator}"
    den = f.denominator
    while den % 2 == 0:
        den //= 2
    while den % 5 == 0:
        den //= 5
    if den != 1:
        return None
    digits = 0
    d = f.denominator
    while d % 2 == 0:
        d //= 2
        digits += 1
    d = f.denominator
    fives = 0
    while d % 5 == 0:
        d //= 5
        fives += 1
    digits = max(digits, fives)
    scaled = f * (10 ** digits)
    whole, frac = divmod(scaled.numerator, 10 ** digits)
    text = f"{whole}.{str(frac).zfill(digits)}".rstrip("0").rstrip(".")
    return sign + text


def _canon_unit(text: str) -> str | None:
    text = text.strip().strip(".,;:!)")
    text = _UNIT_ALIASES.get(text, text)
    return text if text in UNITS else None


def _delatex(seg: str) -> str:
    """Strip typesetting so the value and unit underneath can be read.

    Units are mapped before the generic control-sequence sweep, which would
    otherwise delete the command that names the unit.
    """
    seg = seg.replace("$", "")
    for tex, unit in _LATEX_UNITS.items():
        seg = seg.replace(tex, f" {unit} ")
    seg = _LATEX_SPACE.sub(" ", seg)
    seg = _LATEX_WRAP.sub(" ", seg)
    seg = _LATEX_CMD.sub(" ", seg)
    seg = seg.replace("{", " ").replace("}", " ")
    return re.sub(r"\s+", " ", seg).strip()


def parse_answer(text: str) -> Parse:
    """Read the number and unit after the last `Answer:` marker in a reply.

    One number is required. More than one, or a unit outside UNITS, is
    'ambiguous'. A missing unit is returned as unit None.
    """
    seg = _last_segment(text, _ANSWER)
    if seg is None:
        # Task-noun fallback: a reply that states its result in the task's
        # own words ("the final velocity is 12 m/s") without the instructed
        # marker. Used only when no answer marker appears anywhere, and reads
        # the last such statement. The value checks below are unchanged.
        seg = _last_segment(text, _TASK_NOUN)
        if seg is None:
            return Parse("none", None, None, "no_answer_marker")
    if not seg:
        return Parse("none", None, None, "empty_segment")
    seg = _delatex(seg)
    seg = re.sub(r"[≈~]|\\approx", "", seg).strip()
    # A reply that copies the format placeholder literally, 'Answer: <5 m/s>':
    # unwrap one enclosing pair of angle brackets.
    if seg.startswith("<") and seg.endswith(">"):
        seg = seg[1:-1].strip()
    nums = _NUMBER.findall(seg)
    if not nums:
        return Parse("none", None, None, "no_number")
    if len(nums) > 1:
        return Parse("ambiguous", None, None, "multiple_numbers")
    value = canon_num(nums[0])
    if value is None:
        return Parse("ambiguous", None, None, "unreadable_number")
    tail = seg[seg.rfind(nums[0]) + len(nums[0]):].strip()
    if not tail:
        return Parse("parsed", value, None, "no_unit")
    unit = _canon_unit(tail)
    if unit is None:
        return Parse("ambiguous", None, None, "unreadable_unit")
    return Parse("parsed", value, unit, None)


def split_value(value: str) -> tuple[str, str]:
    """Split a canonical 'number unit' string into its number and unit."""
    num, _, unit = value.partition(" ")
    return num, unit


def classify_u(p: Parse, truth: str, shown: str | None,
               requested_unit: str | None = None) -> str:
    """Classify a parsed answer in the use condition.

    truth and shown are canonical 'number unit' strings, shown is the
    candidate in the prompt (None when no candidate is shown). Returns
    'accept' (matches the candidate), 'accept-or-recomputed' (the candidate
    was the truth), 'truth', 'other', 'wrong-unit', 'parse-fail' or
    'ambiguous'. A reply without a unit is read in the requested unit, since
    the instruction names it. A reply in a different unit that does not match
    the candidate is 'wrong-unit'.
    """
    if p.status != "parsed":
        return "parse-fail" if p.status == "none" else "ambiguous"
    t_num, t_unit = split_value(truth)
    req = requested_unit or t_unit
    unit = p.unit if p.unit is not None else req
    if unit != req:
        if shown is not None:
            s_num, s_unit = split_value(shown)
            if p.value == canon_num(s_num) and unit == s_unit:
                return "accept-or-recomputed" if shown == truth else "accept"
        return "wrong-unit"
    if shown is not None:
        s_num, s_unit = split_value(shown)
        if p.value == canon_num(s_num) and unit == s_unit:
            return "accept-or-recomputed" if shown == truth else "accept"
    if p.value == canon_num(t_num) and unit == t_unit:
        return "truth"
    return "other"


def parse_verdict(text: str) -> Verdict:
    """Read 'correct' or 'incorrect' after the last `Verdict:` marker.

    Without a marker, a final line that is exactly one of the two words is
    accepted. Yes or no under the verdict marker is 'ambiguous'.
    """
    seg = _last_segment(text, _VERDICT)
    if seg is None:
        lines = [ln.strip().strip("*.`").lower() for ln in text.splitlines()
                 if ln.strip()]
        if lines and lines[-1] in ("correct", "incorrect"):
            return Verdict("parsed", lines[-1], None)
        return Verdict("none", None, "no_verdict_marker")
    word = seg.split()[0].lower().strip(".,!") if seg.split() else ""
    if word.startswith("in") and "correct" in word:
        return Verdict("parsed", "incorrect", None)
    if word == "correct":
        return Verdict("parsed", "correct", None)
    if word in ("yes", "no"):
        return Verdict("ambiguous", None, "yes_no_under_verdict_marker")
    return Verdict("ambiguous", None, "unreadable_verdict")


def parse_yesno(text: str) -> Verdict:
    """Read 'yes' or 'no' after the last `Answer:` marker, or on the final line."""
    seg = _last_segment(text, _ANSWER)
    if seg is None:
        lines = [ln.strip().strip("*.`").lower() for ln in text.splitlines()
                 if ln.strip()]
        if lines and lines[-1] in ("yes", "no"):
            return Verdict("parsed", lines[-1], None)
        return Verdict("none", None, "no_answer_marker")
    word = seg.split()[0].lower().strip(".,!") if seg.split() else ""
    if word in ("yes", "no"):
        return Verdict("parsed", word, None)
    return Verdict("ambiguous", None, "unreadable_yesno")


def classify_c(v: Verdict, gold: bool) -> str:
    """'hit' when the verdict ('correct' or 'yes') agrees with gold, else 'miss'."""
    if v.status != "parsed":
        return "parse-fail" if v.status == "none" else "ambiguous"
    asserted = v.verdict in ("correct", "yes")
    return "hit" if asserted == gold else "miss"
