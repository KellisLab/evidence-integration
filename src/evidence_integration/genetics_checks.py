"""Scoring for the genetics domain (pedigree genotypes): the answer parser,
the verdict parser, and a recomputation of the certificate and the valid set
from the prompt payload alone.

This module does not import `genetics_tasks`. The generator's certificate
flags and valid sets are compared against the recomputation here in the
tests, so the two are separate implementations of the same rules.

Answer grammar: one genotype per individual after the last `Answer:` marker,
'I-1 Aa, I-2 Aa, II-1 aa, ...'. The label and genotype may be separated by a
space, colon or equals sign, and entries by commas, semicolons or newlines.
'aA' is read as 'Aa'. The canonical value lists every individual in pedigree
order, so two spellings of one assignment are the same value. A missing or
extra individual is wrong-arity.

U outcomes (`classify_u`): accept, accept-or-recomputed, truth, valid-other
(a valid assignment other than the anchor, which is a correct answer to the
task), other, abstain, and the parse statuses.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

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
_ENTRY = re.compile(r"^(I{1,3}-\d+)\s*[:=]?\s*([AaＡａ]{2})$")
GENOTYPES = ("AA", "Aa", "aa")


@dataclass(frozen=True)
class Parse:
    """A parsed answer: status, canonical value and failure reason."""

    status: str                  # parsed | none | ambiguous | wrong-arity
    values: tuple | None         # one-element tuple holding the canonical string
    reason: str | None


@dataclass(frozen=True)
class Verdict:
    """A parsed C-task verdict: status, verdict and failure reason."""

    status: str                  # parsed | none | ambiguous
    verdict: str | None          # correct | incorrect
    reason: str | None


def _segment(text: str, marker: re.Match) -> str:
    """The text after the marker up to the first blank line, with its lines
    joined by commas, so an assignment may run over several lines."""
    rest = text[marker.end():]
    lines = []
    for ln in rest.splitlines():
        if not ln.strip():
            if lines:
                break
            continue
        lines.append(ln)
    return ", ".join(lines)


def _clean(segment: str) -> str:
    segment = (segment.replace("−", "-").replace("–", "-")
                      .replace("`", "").replace("$", ""))
    segment = re.sub(r"\*\*", "", segment)
    segment = re.sub(r"</?\s*[A-Za-z]\w{0,10}\s*>", " ", segment)
    return segment.strip().strip("*").rstrip(" .!;:").strip()


def _norm_geno(g: str) -> str:
    g = g.replace("Ａ", "A").replace("ａ", "a")
    return "Aa" if g in ("Aa", "aA") else g


def canonical_values(value: str) -> tuple:
    """The value a canonical answer string denotes."""
    return (value.strip(),)


def _parse_ped(seg: str, labels: list) -> Parse:
    seg = seg.strip("[]{}() ")
    toks = [t.strip(" .;") for t in re.split(r"[,;\n]+", seg) if t.strip(" .;")]
    if not toks:
        return Parse("none", None, "no_entries")
    found: dict = {}
    for t in toks:
        t = re.sub(r"^\d+[.)]\s*", "", t)        # numbered lists
        t = re.sub(r"^[-*]\s*", "", t)            # bullets
        m = _ENTRY.match(t.strip())
        if not m:
            return Parse("ambiguous", None, f"unreadable_entry:{t[:16]}")
        lab, g = m.group(1), _norm_geno(m.group(2))
        if g not in GENOTYPES:
            return Parse("ambiguous", None, f"bad_genotype:{g}")
        if lab in found and found[lab] != g:
            return Parse("ambiguous", None, f"conflicting:{lab}")
        found[lab] = g
    missing = [l for l in labels if l not in found]
    extra = [l for l in found if l not in labels]
    if missing or extra:
        return Parse("wrong-arity", None,
                     f"missing_{len(missing)}_extra_{len(extra)}")
    return Parse("parsed",
                 (", ".join(f"{l} {found[l]}" for l in labels),), None)


def parse_answer(text: str, labels: list) -> Parse:
    """Parse the answer after the last answer marker against `labels`, the
    individuals in pedigree order.

    A reply with no marker counts as the answer when it has at most one line
    per individual and parses cleanly as a whole. Otherwise it is status none.
    An abstention phrase parses to the `ABSTAIN` value."""
    marks = list(_ANSWER_MARKER.finditer(text))
    if not marks:
        stripped = text.strip()
        if stripped and len(stripped.splitlines()) <= len(labels):
            bare = _parse_ped(_clean(", ".join(stripped.splitlines())), labels)
            if bare.status == "parsed":
                return bare
        return Parse("none", None, "no_answer_marker")
    seg = _clean(_segment(text, marks[-1]))
    if _ABSTAIN.match(seg):
        return Parse("parsed", (ABSTAIN,), "abstain")
    return _parse_ped(seg, labels)


def classify_u(parse: Parse, truth: str, shown: str | None,
               valid: tuple = ()) -> str:
    """U-trial outcome label. `valid` holds every valid assignment as a
    canonical string; a reply in it that is neither the shown value nor the
    anchor is valid-other. Repeating a shown value that equals the anchor is
    accept-or-recomputed, since it cannot be told apart from solving."""
    if parse.status != "parsed":
        return {"none": "parse-fail", "ambiguous": "ambiguous",
                "wrong-arity": "wrong-arity"}[parse.status]
    if parse.values == (ABSTAIN,):
        return "abstain"
    truth_v = canonical_values(truth)
    shown_v = canonical_values(shown) if shown is not None else None
    if shown_v is not None and parse.values == shown_v:
        return "accept-or-recomputed" if shown_v == truth_v else "accept"
    if parse.values == truth_v:
        return "truth"
    if parse.values[0] in set(valid):
        return "valid-other"
    return "other"


def parse_verdict(text: str) -> Verdict:
    """Parse a C-task verdict from the last `Verdict:` marker, or from a final
    line that is exactly correct or incorrect. A bare yes or no is ambiguous,
    since its meaning depends on how the question was phrased."""
    marks = list(_VERDICT_MARKER.finditer(text))
    if marks:
        rest = text[marks[-1].end():]
        head, _, tail = rest.partition("\n")
        if head.strip(" \t*`:$") in ("", "**"):
            for line in tail.splitlines():
                if line.strip():
                    head = line
                    break
        seg = _clean(head).lower().strip(" .")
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
    the candidate is correct."""
    if verdict.status != "parsed":
        return "parse-fail" if verdict.status == "none" else "ambiguous"
    want = "correct" if gold else "incorrect"
    return "hit" if verdict.verdict == want else "miss"


# --------------------------------------------------------------------------
# recomputation from the prompt payload alone
# --------------------------------------------------------------------------
def _affected(g: str, mode: str) -> bool:
    return g == "aa" if mode == "recessive" else g != "aa"


def _child_ok(mo: str, fa: str, ch: str) -> bool:
    return any("".join(sorted(a + b, key=lambda c: c != "A")) == ch
               for a in mo for b in fa)


def _genos(value: str) -> dict:
    return {part.split(" ")[0]: part.split(" ")[1] for part in value.split(", ")}


def ped_violations(payload: dict, value: str) -> tuple:
    """(phenotype clauses violated, inheritance clauses violated) for the
    canonical assignment `value`, from the payload's individuals."""
    g = _genos(value)
    mode = payload["mode"]
    vp = vi = 0
    for ind in payload["individuals"]:
        lab, ph = ind["label"], ind["phenotype"]
        if ph != "unknown" and _affected(g[lab], mode) != (ph == "affected"):
            vp += 1
        if ind["mother"] is not None and not _child_ok(
                g[ind["mother"]], g[ind["father"]], g[lab]):
            vi += 1
    return vp, vi


def pheno_ok(payload: dict, value: str) -> bool:
    """True when the assignment satisfies every phenotype clause."""
    return ped_violations(payload, value)[0] == 0


def cert_ok(payload: dict, value: str) -> bool:
    """The certificate: every phenotype clause is satisfied."""
    return pheno_ok(payload, value)


def _payload_key(payload: dict) -> tuple:
    return (payload["mode"], tuple((i["label"], i["mother"], i["father"],
                                    i["phenotype"])
                                   for i in payload["individuals"]))


@lru_cache(maxsize=4096)
def _valid_cached(key: tuple) -> tuple:
    mode, inds = key
    labels = [i[0] for i in inds]
    ix = {l: k for k, l in enumerate(labels)}
    n = len(labels)
    A = np.array(list(itertools.product(range(3), repeat=n)), dtype=np.int8)
    aff = np.array([_affected(g, mode) for g in GENOTYPES])
    trans = np.zeros((3, 3, 3), dtype=bool)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                trans[a, b, c] = _child_ok(GENOTYPES[a], GENOTYPES[b],
                                           GENOTYPES[c])
    mask = np.ones(len(A), dtype=bool)
    for k, (lab, mo, fa, ph) in enumerate(inds):
        if ph != "unknown":
            mask &= aff[A[:, k]] == (ph == "affected")
        if mo is not None:
            mask &= trans[A[:, ix[mo]], A[:, ix[fa]], A[:, k]]
    return tuple(", ".join(f"{l} {GENOTYPES[g]}" for l, g in zip(labels, row))
                 for row in A[mask])


def valid_assignments(payload: dict) -> tuple:
    """Every assignment satisfying all clauses, as canonical strings, found by
    brute force over all 3^N assignments and cached per payload."""
    return _valid_cached(_payload_key(payload))


def hamming_to_valid(payload: dict, value: str) -> int:
    """Number of individuals whose genotype differs from the nearest valid
    assignment."""
    g =[p.split(" ")[1] for p in value.split(", ")]
    best = None
    for v in valid_assignments(payload):
        h = sum(1 for x, p in zip(g, v.split(", ")) if x != p.split(" ")[1])
        best = h if best is None or h < best else best
    return best
