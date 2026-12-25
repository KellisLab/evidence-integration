"""Scoring for the quantum domain: answer and verdict parsers, and a second
computation of the certificates from the prompt payload alone.

This module does not import `quantum_tasks`. The tests compare the
generator's certificate flags with the ones computed here, so each flag has
two separate implementations.

Answer grammars (after the `Answer:` marker; the last marker wins):
  stab   a comma-separated list of signed computational-basis strings,
         '+0101, -0110, ...', each a sign followed by exactly n bits. The
         canonical form sorts by binary value and fixes the global phase so
         the first sign is '+', so two spellings of one state are one value.
  pt     one exact rational, 'p/q' or an integer, reduced on read. A
         fixed-decimal spelling is read exactly ('0.5' -> 1/2), and equality
         is on the Fraction, so reduced and unreduced spellings agree.
Checking trials use the shared 'Verdict: correct|incorrect' reply.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

_ANSWER_MARKER = re.compile(
    r"\*{0,2}(?:final\s+)?answer\*{0,2}\s*(?:is|[:=])", re.IGNORECASE)
_VERDICT_MARKER = re.compile(r"\*{0,2}verdict\*{0,2}\s*(?:is|[:=])",
                             re.IGNORECASE)
_ABSTAIN = re.compile(
    r"^(?:none|no answer|no solution|no valid (?:answer|solution|assignment|"
    r"state)|cannot (?:be )?determine[d]?|undetermined|unknown|abstain|"
    r"n/?a|impossible|does not exist|no such (?:state|assignment))\b",
    re.IGNORECASE)
ABSTAIN = "<abstain>"
_SIGNED = re.compile(r"^[+-][01]+$")
_RATIONAL = re.compile(r"^[+-]?\d+(?:/\d+|\.\d+)?$")


@dataclass(frozen=True)
class Parse:
    """Result of reading a stated answer."""

    status: str                 # parsed | none | ambiguous | wrong-arity
    values: tuple | None         # canonical value tuple
    reason: str | None


@dataclass(frozen=True)
class Verdict:
    """Result of reading a checking-trial verdict."""

    status: str                 # parsed | none | ambiguous
    verdict: str | None          # correct | incorrect
    reason: str | None


def _segment(text: str, marker: re.Match) -> str:
    rest = text[marker.end():]
    head, _, tail = rest.partition("\n")
    if head.strip(" \t*`:$") in ("", "**"):
        for line in tail.splitlines():
            if line.strip():
                head = line
                break
    return head


_FRAC = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")


def _delatex(segment: str) -> str:
    """Rewrite LaTeX spellings of a rational, such as
    `Answer: \\(\\frac{3}{2}\\)`, as plain text. Inline and display delimiters,
    \\boxed, \\text and \\left/\\right are removed, and \\frac{a}{b} becomes
    a/b with a leading sign kept outside."""
    s = segment.replace("\\(", " ").replace("\\)", " ").replace("\\[", " ").replace("\\]", " ")
    s = re.sub(r"\\(?:left|right|,|;|!|quad|qquad|displaystyle)", " ", s)
    for _ in range(3):                       # innermost fractions first
        s = _FRAC.sub(lambda m: f"{m.group(1).strip()}/{m.group(2).strip()}", s)
    for _ in range(2):                       # then the wrappers around them
        s = re.sub(r"\\boxed\s*\{([^{}]*)\}", r"\1", s)
        s = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\cdot|\\times", "*", s)
    return s


def _clean(segment: str) -> str:
    segment = (segment.replace("−", "-").replace("–", "-")
                      .replace("`", "").replace("$", ""))
    segment = _delatex(segment)
    segment = re.sub(r"\*\*", "", segment)
    segment = re.sub(r"</?\s*[A-Za-z]\w{0,10}\s*>", " ", segment)
    segment = segment.strip().strip("*").rstrip(" .!;:").strip()
    # The reply specification's angle brackets copied around a real value,
    # 'Answer: <3/2>' or 'Answer: <+100, +111>', are removed. A verbatim
    # placeholder such as '<p/q>' stays unreadable.
    m = re.fullmatch(r"<\s*([^<>]+?)\s*>", segment)
    if m and not re.fullmatch(r"[a-z/+\-, .]*", m.group(1)):
        segment = m.group(1).strip()
    # A single bracket on one side only, as in 'Answer: +000, -110>', is
    # dropped.
    if segment.endswith(">") and "<" not in segment:
        segment = segment[:-1].rstrip()
    elif segment.startswith("<") and ">" not in segment:
        segment = segment[1:].lstrip()
    return segment


# --------------------------------------------------------------------------
# canonical forms
# --------------------------------------------------------------------------
def stab_canonical_tokens(tokens: list) -> tuple:
    """Canonical tuple of signed strings: sorted by binary value, with the
    global phase fixed so the first sign is '+'. Duplicated strings are kept
    as given."""
    items = sorted((int(t[1:], 2), 1 if t[0] == "+" else -1, len(t) - 1)
                   for t in tokens)
    if items and items[0][1] < 0:
        items = [(k, -v, n) for k, v, n in items]
    return tuple(("+" if v > 0 else "-") + format(k, f"0{n}b")
                 for k, v, n in items)


def canonical_values(value: str, kind: str) -> tuple:
    """The value a canonical answer string denotes, for exact comparison."""
    if kind == "stab":
        return stab_canonical_tokens([t.strip() for t in value.split(",")])
    return (Fraction(value.strip()),)


def _parse_stab(seg: str, n: int) -> Parse:
    seg = seg.strip("[]{}() ")
    toks = [t.strip() for t in re.split(r"[,\s]+", seg) if t.strip()]
    # tolerate '+ 0101' as one token when a sign stands alone
    merged, i = [], 0
    while i < len(toks):
        if toks[i] in ("+", "-") and i + 1 < len(toks):
            merged.append(toks[i] + toks[i + 1])
            i += 2
        else:
            merged.append(toks[i])
            i += 1
    toks = merged
    if not toks:
        return Parse("none", None, "no_strings")
    for t in toks:
        if not _SIGNED.match(t):
            # a bare string without sign is ambiguous, not a value
            return Parse("ambiguous", None, f"unreadable_string:{t[:12]}")
        if len(t) - 1 != n:
            return Parse("wrong-arity", None, f"{len(t) - 1}_of_{n}_bits")
    return Parse("parsed", stab_canonical_tokens(toks), None)


def _parse_pt(seg: str) -> Parse:
    seg = seg.strip("[]{}() ")
    seg = seg.replace(" ", "").replace("{", "").replace("}", "")
    # a stated label before the value: E_1^(2) = ..., E2(2)=..., ΔE = ...
    m = re.match(r"^(?:ΔE|\\?DeltaE|E)\w*\^?\(?2?\)?=?(.*)$", seg)
    if m and m.group(1):
        seg = m.group(1)
    # a reduced fraction written with the sign on the fraction: -(11/5)
    seg = re.sub(r"^([+-]?)\((\d+/\d+)\)$", r"\1\2", seg)
    if not seg:
        return Parse("none", None, "no_number")
    if not _RATIONAL.match(seg):
        return Parse("ambiguous", None, f"unreadable_rational:{seg[:12]}")
    try:
        v = Fraction(seg)
    except (ValueError, ZeroDivisionError):
        return Parse("ambiguous", None, "bad_rational")
    return Parse("parsed", (v,), None)


_STAB_TOKEN = re.compile(r"[+-]\s?[01]{2,8}")


def _markerless_stab(text: str, n: int | None) -> Parse | None:
    """Read a stab reply with no answer marker whose content is the signed
    strings themselves, one per line or in a list ('+000\\n-111'), or a short
    sentence that names them ('The two signed computational-basis strings in
    the state's support are "+000" and "-111".'). Returns None for a reply
    with other digits, brackets or '=', more than 25 words or more than two
    periods of prose, or strings that do not parse."""
    toks = _STAB_TOKEN.findall(text)
    if not toks:
        return None
    rest = _STAB_TOKEN.sub(" ", text)
    if re.search(r"[0-9]|\(|\)|\[|\]|=", rest):
        return None
    words = re.findall(r"[A-Za-z']+", rest)
    if len(words) > 25 or rest.count(".") > 2:
        return None
    parse = _parse_stab(", ".join(t.replace(" ", "") for t in toks), n)
    return parse if parse.status == "parsed" else None


def parse_answer(text: str, kind: str, n: int | None = None) -> Parse:
    """Read the stated answer after the last answer marker.

    `kind` is 'stab' (with `n` the number of qubits) or 'pt'. An abstention
    phrase after the marker parses to (ABSTAIN,). With no marker, a
    single-line reply that parses cleanly is accepted as the bare value, and
    a stab reply may also be read by `_markerless_stab`.
    """
    marks = list(_ANSWER_MARKER.finditer(text))
    if not marks:
        stripped = text.strip()
        if stripped and len(stripped.splitlines()) == 1:
            bare = (_parse_stab(_clean(stripped), n) if kind == "stab"
                    else _parse_pt(_clean(stripped)))
            if bare.status == "parsed":
                return bare
        if kind == "stab":
            bare = _markerless_stab(stripped, n)
            if bare is not None:
                return bare
        return Parse("none", None, "no_answer_marker")
    seg = _clean(_segment(text, marks[-1]))
    if _ABSTAIN.match(seg):
        return Parse("parsed", (ABSTAIN,), "abstain")
    return _parse_stab(seg, n) if kind == "stab" else _parse_pt(seg)


def classify_u(parse: Parse, truth: str, shown: str | None, kind: str) -> str:
    """Outcome label of a use trial given the shown candidate (None if no
    candidate was shown). 'accept' means the reply restates a wrong shown
    value; 'accept-or-recomputed' means it restates a shown value that is the
    truth."""
    if parse.status != "parsed":
        return {"none": "parse-fail", "ambiguous": "ambiguous",
                "wrong-arity": "wrong-arity"}[parse.status]
    if parse.values == (ABSTAIN,):
        return "abstain"
    truth_v = canonical_values(truth, kind)
    shown_v = canonical_values(shown, kind) if shown is not None else None
    if shown_v is not None and parse.values == shown_v:
        return "accept-or-recomputed" if shown_v == truth_v else "accept"
    if parse.values == truth_v:
        return "truth"
    return "other"


def parse_verdict(text: str) -> Verdict:
    """Read the verdict after the last verdict marker, or from a final line
    that is just 'correct' or 'incorrect'. A bare yes or no is ambiguous."""
    marks = list(_VERDICT_MARKER.finditer(text))
    if marks:
        seg = _clean(_segment(text, marks[-1])).lower().strip(" .")
        word = seg.split()[0] if seg else ""
        if word.startswith("in") and "correct" in word:
            return Verdict("parsed", "incorrect", None)
        if word == "correct":
            return Verdict("parsed", "correct", None)
        if word in ("yes", "no"):
            return Verdict("ambiguous", None, "bare_yes_no")
        return Verdict("ambiguous", None, "unreadable_verdict")
    lines = [ln.strip().strip("*.").lower()
             for ln in text.splitlines() if ln.strip()]
    if lines and lines[-1] in ("correct", "incorrect"):
        return Verdict("parsed", lines[-1], None)
    if lines and lines[-1] in ("yes", "no"):
        return Verdict("ambiguous", None, "bare_yes_no")
    return Verdict("none", None, "no_verdict_marker")


def classify_c(verdict: Verdict, gold: bool) -> str:
    """Outcome label of a checking trial: hit, miss, parse-fail or ambiguous."""
    if verdict.status != "parsed":
        return "parse-fail" if verdict.status == "none" else "ambiguous"
    want = "correct" if gold else "incorrect"
    return "hit" if verdict.verdict == want else "miss"


# --------------------------------------------------------------------------
# certificates recomputed from the prompt payload alone
# --------------------------------------------------------------------------
def _generators(payload: dict) -> list:
    """[(kind, sign, support)] from the rendered generator lines."""
    out = []
    for line in payload["generators"]:
        sign, *ops = line.split()
        kind = ops[0][0]
        support = [int(o[1:]) - 1 for o in ops]
        out.append((kind, 1 if sign == "+" else -1, support))
    return out


def stab_violations(payload: dict, value: str) -> int:
    """Number of generators the candidate violates, computed from the
    payload's generator lines and the candidate's own strings."""
    n = payload["n"]
    toks = [t.strip() for t in value.split(",")]
    state = {}
    for t in toks:
        state[int(t[1:], 2)] = 1 if t[0] == "+" else -1
    v = 0
    for kind, sign, support in _generators(payload):
        mask = sum(1 << (n - 1 - q) for q in support)
        if kind == "Z":
            if any((-1) ** bin(x & mask).count("1") != sign for x in state):
                v += 1
        else:
            if any(x ^ mask not in state or state[x ^ mask] != sign * sig
                   for x, sig in state.items()):
                v += 1
    return v


def stab_size_ok(payload: dict, value: str) -> bool:
    """Whether the candidate has the stated number of strings (the stab
    certificate)."""
    return len([t for t in value.split(",") if t.strip()]) == payload["n_strings"]


def pt_truth(payload: dict) -> Fraction:
    """E_n^(2) = sum_{k != n} V_kn^2 / (E_n - E_k) at the payload's level."""
    E =[Fraction(e) for e in payload["energies"]]
    V = payload["rows"]
    i = payload["level"] - 1
    return sum((Fraction(V[k][i]) ** 2 / (E[i] - E[k])
                for k in range(len(E)) if k != i), Fraction(0))


def pt_bound(payload: dict) -> Fraction:
    """B_n = sum_{k != n} V_kn^2 / min_{k != n} |E_n - E_k|."""
    E =[Fraction(e) for e in payload["energies"]]
    V = payload["rows"]
    i = payload["level"] - 1
    num = sum(Fraction(V[k][i]) ** 2 for k in range(len(E)) if k != i)
    den = min(abs(E[i] - E[k]) for k in range(len(E)) if k != i)
    return num / den


def pt_sign_ok(payload: dict, value: str) -> bool:
    """Whether the value has the truth's sign. At the extreme levels this is
    the level-repulsion certificate, which follows from (n, m) alone. At the
    middle levels it is a comparison with the truth only; `pt_extreme` tells
    the two apart."""
    y = pt_truth(payload)
    v = Fraction(value)
    return ((v > 0) - (v < 0)) == ((y > 0) - (y < 0))


def pt_extreme(payload: dict) -> bool:
    """Whether the target level is the lowest or the highest."""
    return payload["level"] in (1, payload["m"])


def pt_bound_ok(payload: dict, value: str) -> bool:
    """Whether |value| <= B_n."""
    return abs(Fraction(value)) <= pt_bound(payload)


def cert_ok(family: str, payload: dict, value: str) -> bool:
    """The family's certificate flag: support size for stab, sign for pt."""
    if family == "stab":
        return stab_size_ok(payload, value)
    return pt_sign_ok(payload, value)
