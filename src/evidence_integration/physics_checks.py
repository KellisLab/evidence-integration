"""Scoring for the held-out physics domain (circuits, thermal equilibrium,
kinematics): the answer parser, the verdict parser, and a recomputation of
each family's certificate.

Everything here reads only what a model or the prompt shows: the reply text,
the canonical answer strings, and the prompt payload's component table. This
module does not import `physics_tasks`. The generator's certificate flags are
compared against the recomputation here in the tests, so the two are
separate implementations of the same rules.

Parsing conventions for fixed-decimal vectors:
- entries are separated by commas, and a comma is never a thousands
  separator, so '1,150' is two entries;
- an unreadable entry gives status ambiguous with a reason, never a guessed
  number;
- an entry may carry a unit suffix when it matches the requested unit,
  ignoring case; any other suffix gives status wrong-unit;
- the last answer marker wins, since models often restate their answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

_ANSWER_MARKER = re.compile(
    r"\*{0,2}(?:final\s+)?answer\*{0,2}\s*(?:is|[:=])", re.IGNORECASE)
_VERDICT_MARKER = re.compile(r"\*{0,2}verdict\*{0,2}\s*(?:is|[:=])",
                             re.IGNORECASE)
_NUMBER = re.compile(r"^[+-]?\d+(?:\.\d+)?$")


@dataclass(frozen=True)
class Parse:
    """A parsed answer: status, exact values and failure reason."""

    status: str                  # parsed | none | ambiguous | wrong-arity | wrong-unit
    values: tuple | None         # Fractions
    reason: str | None


@dataclass(frozen=True)
class Verdict:
    """A parsed C-task verdict: status, verdict and failure reason."""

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


def _clean(segment: str) -> str:
    segment = (segment.replace("−", "-").replace("–", "-")
                      .replace("`", "").replace("$", ""))
    segment = re.sub(r"\*\*", "", segment)
    # Models sometimes echo the format's placeholder after the value
    # ('Answer: -12.50<value>'). Only short tag-like tokens are removed,
    # never bracketed value lists.
    segment = re.sub(r"</?\s*[A-Za-z]\w{0,10}\s*>", " ", segment)
    # A value written inside the placeholder brackets ('<-12.50>') is
    # unwrapped when the whole content is one number. Other bracketed
    # content stays.
    segment = re.sub(r"<\s*([+-]?\d+(?:\.\d+)?)\s*>", r" \1 ", segment)
    return segment.strip().strip("*").rstrip(" .!;:").strip()


def canonical_values(value: str) -> tuple:
    """The exact Fractions a canonical answer string denotes. Answers are
    compared as these values, so '0.30' and '0.3' are the same answer."""
    body = value.strip()
    if body.startswith("[") and body.endswith("]"):
        body = body[1:-1]
    return tuple(Fraction(t.strip()) for t in body.split(","))


def _entry(token: str, unit: str | None) -> tuple:
    """One entry -> (Fraction | None, reason | None). A suffix equal to the
    requested unit, ignoring case, is dropped. Any other suffix, or any
    suffix when `unit` is None, gives the reason 'unit'."""
    t = token.strip()
    m = re.match(r"^([+-]?\d+(?:\.\d+)?)\s*([A-Za-zΩ/^0-9·*]*)$", t)
    if not m:
        return None, "unreadable_entry"
    num, suffix = m.group(1), m.group(2)
    if suffix:
        if unit is not None and suffix == unit:
            pass
        elif unit is not None and suffix.lower() == unit.lower():
            pass
        else:
            return None, "unit"
    if not _NUMBER.match(num):
        return None, "unreadable_entry"
    return Fraction(num), None


def _parse_segment(seg: str, n: int, unit: str | None) -> Parse:
    if not seg:
        return Parse("none", None, "empty_segment")
    if seg.startswith("[") :
        end = seg.find("]")
        if end < 0:
            return Parse("ambiguous", None, "unclosed_bracket")
        seg = seg[1:end]
    else:
        seg = seg.split("]")[0]
    parts = [p for p in (t.strip() for t in seg.split(",")) if p]
    if not parts:
        return Parse("none", None, "no_number")
    values, unit_hit = [], False
    for p in parts:
        v, reason = _entry(p, unit)
        if reason == "unit":
            unit_hit = True
            continue
        if v is None:
            return Parse("ambiguous", None, reason)
        values.append(v)
    if unit_hit and len(values) != len(parts):
        return Parse("wrong-unit", None, "unit_mismatch")
    if len(values) != n:
        return Parse("wrong-arity", None, f"{len(values)}_of_{n}_entries")
    return Parse("parsed", tuple(values), None)


def parse_answer(text: str, n: int, unit: str | None) -> Parse:
    """Parse `n` comma-separated fixed-decimal entries, bracketed or bare,
    after the last answer marker. With `n == 1` this reads a scalar, and
    brackets are still accepted.

    A reply with no marker counts as the answer only when its whole text is
    one line that parses to exactly `n` entries (a model that returns
    '-11.52' and nothing else). Any other reply without a marker is status
    none with reason no_answer_marker."""
    marks = list(_ANSWER_MARKER.finditer(text))
    if not marks:
        stripped = text.strip()
        if stripped and len(stripped.splitlines()) == 1:
            bare = _parse_segment(_clean(stripped), n, unit)
            if bare.status == "parsed":
                return bare
        return Parse("none", None, "no_answer_marker")
    return _parse_segment(_clean(_segment(text, marks[-1])), n, unit)


def classify_u(parse: Parse, truth: str, shown: str | None) -> str:
    """U-trial outcome label. When the shown value is the truth, repeating it
    cannot be told apart from solving, so it is labeled accept-or-recomputed,
    as in `arithmetic_parser.classify_full`."""
    if parse.status != "parsed":
        return {"none": "parse-fail", "ambiguous": "ambiguous",
                "wrong-arity": "wrong-arity",
                "wrong-unit": "wrong-unit"}[parse.status]
    truth_v = canonical_values(truth)
    shown_v = canonical_values(shown) if shown is not None else None
    if shown_v is not None and parse.values == shown_v:
        return "accept-or-recomputed" if shown_v == truth_v else "accept"
    if parse.values == truth_v:
        return "truth"
    return "other"


def parse_verdict(text: str) -> Verdict:
    """Parse a C-task verdict from the last `Verdict:` marker, or from a final
    line that is exactly correct or incorrect. A bare yes or no is ambiguous,
    since its meaning depends on how the question was phrased."""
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
    """C-trial label: hit, miss, parse-fail or ambiguous. `gold` is True when
    the candidate is the truth."""
    if verdict.status != "parsed":
        return "parse-fail" if verdict.status == "none" else "ambiguous"
    want = "correct" if gold else "incorrect"
    return "hit" if verdict.verdict == want else "miss"


# --------------------------------------------------------------------------
# certificate recomputation
# --------------------------------------------------------------------------
def kcl_residuals(payload: dict, value: str) -> dict:
    """Signed current sum at each node except the reference node N0, from the
    candidate's entries and the payload's branch table with its stated
    reference directions. All sums are zero exactly when the KCL certificate
    holds."""
    values = canonical_values(value)
    branches = payload["branches"]
    if len(values) != len(branches):
        raise ValueError(f"{len(values)} entries for {len(branches)} branches")
    residual: dict = {}
    for cur, br in zip(values, branches):
        residual[br["to"]] = residual.get(br["to"], Fraction(0)) + cur
        residual[br["from"]] = residual.get(br["from"], Fraction(0)) - cur
    return {node: s for node, s in residual.items() if node != "N0"}


def cir_kcl_ok(payload: dict, value: str) -> bool:
    """Circuit certificate: the currents sum to zero at every non-reference node."""
    return all(s == 0 for s in kcl_residuals(payload, value).values())


def cal_sum_ok(value: str) -> bool:
    """Calorimetry certificate: the heats sum to zero (energy is conserved)."""
    return sum(canonical_values(value)) == 0


def kin_sign_ok(value: str, truth: str) -> bool:
    """Kinematics certificate: the value is positive exactly when the truth is."""
    (v,),(t,) = canonical_values(value), canonical_values(truth)
    return (v > 0) == (t > 0)


def cert_ok(family: str, payload: dict, value: str, truth: str) -> bool:
    """Whether one candidate keeps its family's certificate."""
    if family == "cir":
        return cir_kcl_ok(payload, value)
    if family == "cal":
        return cal_sum_ok(value)
    if family == "kin":
        return kin_sign_ok(value, truth)
    raise ValueError(f"unknown family {family!r}")


def cal_body_residuals(payload: dict, value: str) -> list | None:
    """The equilibrium temperature each body implies, T_i + Q / C, one per
    body. For a correct vector every body implies the same final
    temperature. When a body gives mass and specific heat instead of a heat
    capacity (tier t4), C is their exact product."""
    values = canonical_values(value)
    out = []
    for q, body in zip(values, payload["bodies"]):
        if "heat_capacity" in body:
            cap = Fraction(body["heat_capacity"])
        else:
            cap = Fraction(body["mass_kg"]) * Fraction(body["specific_heat"])
        out.append(Fraction(body["initial_temp"]) + q / cap)
    return out
