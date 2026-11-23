"""Scoring for the molecular-sequence domain (reading frames, reverse
complement): answer and verdict parsers, trial labels, and a second
computation of the candidate certificates.

This module does not import `sequences_tasks`. It recomputes the span
certificate with a different algorithm: `sequences_tasks` builds the
read-direction spelling of the span and inspects it, while `orf_cert` walks
the forward strand in place, mapping reading-frame codon i to its forward
window and complementing through the base-pair table. The tests compare the
two candidate by candidate.

Answer grammars:
  coords  `<start> <end> <strand>` after the last answer marker: three
          tokens, separated by spaces, commas or '..', strand '+' or '-'
          (the words 'plus'/'minus' and 'forward'/'reverse' are also read,
          case-insensitive; anything else is ambiguous).
  seq     an ACGT string; lowercase is folded, whitespace and 5'-/-3'
          labels are stripped, and any other character is bad-alphabet.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_ANSWER_MARKER = re.compile(
    r"\*{0,2}(?:final\s+)?answer\*{0,2}\s*(?:is|[:=])", re.IGNORECASE)
_VERDICT_MARKER = re.compile(r"\*{0,2}verdict\*{0,2}\s*(?:is|[:=])",
                             re.IGNORECASE)
_STOPS = ("TAA", "TAG", "TGA")
_PAIR = {"A": "T", "T": "A", "C": "G", "G": "C"}
_STRAND_WORDS = {"+": "+", "-": "-", "plus": "+", "minus": "-",
                 "forward": "+", "reverse": "-"}


@dataclass(frozen=True)
class Parse:
    """A parsed answer: status, canonical value when parsed, and a reason."""
    status: str                # parsed | none | ambiguous | bad-alphabet
    value: str | None            # canonical answer string
    reason: str | None


@dataclass(frozen=True)
class Verdict:
    """A parsed C verdict: status, 'correct' or 'incorrect', and a reason."""
    status: str                # parsed | none | ambiguous
    verdict: str | None
    reason: str | None


def _segment(text: str, marker: re.Match) -> str:
    rest = text[marker.end():]
    head, _, tail = rest.partition("\n")
    stripped = head.strip(" \t*`:$")
    # A marker line holding only the format's placeholder tag ('Answer:
    # <sequence>' with the value on the next line) is treated like an empty
    # marker line, and the next non-blank line is read.
    if stripped in ("", "**") or re.fullmatch(r"<\s*[A-Za-z]\w{0,10}\s*>",
                                              stripped):
        for line in tail.splitlines():
            if line.strip():
                head = line
                break
    return head


def _clean(segment: str) -> str:
    segment = segment.replace("−", "-").replace("–", "-").replace("`", "")
    segment = re.sub(r"\*\*", "", segment)
    return segment.strip().strip("*").rstrip(" .!,;:").strip()


def parse_answer(text: str, kind: str) -> Parse:
    """Parse a G or U reply. `kind` is 'coords' (orf) or 'seq' (rc). The
    segment after the last answer marker is read; replies without a marker
    fall back to a one-line bare answer or to the prose patterns below."""
    marks = list(_ANSWER_MARKER.finditer(text))
    if not marks:
        # A reply with no marker whose whole text is one line that fully
        # parses is the answer. A line that fails to parse is not used here
        # and the reply falls through to the cases below.
        stripped = text.strip()
        if stripped and len(stripped.splitlines()) == 1:
            bare = (_parse_coords(_clean(stripped)) if kind == "coords"
                    else _parse_seq(_clean(stripped)))
            if bare.status == "parsed":
                return bare
        # A result stated in the task's own words with no marker is read
        # through the prose patterns; anything else is none.
        if kind == "coords":
            p = Parse("none", None, "no_answer_marker")
        elif kind == "seq":
            hits = list(_PROSE_SEQ.finditer(text.translate(_TIDY)))
            if hits:
                run = re.split(r"\n\s*\n", hits[-1].group(1).strip())[0]
                return _parse_seq(run)
            return Parse("none", None, "no_answer_marker")
        else:
            return Parse("none", None, "no_answer_marker")
        seg = ""
    else:
        seg = _clean(_segment(text, marks[-1]))
    if marks and not seg:
        return Parse("none", None, "empty_segment")
    if kind == "coords":
        p = _parse_coords(seg) if seg else Parse("none", None,
                                                 "no_answer_marker")
        if p.status != "parsed":
            tidy = text.replace("**", "").translate(_TIDY)
            hits = ([(m, m.group(3) or m.group(4))
                     for m in _PROSE_COORDS.finditer(tidy)]
                    + [(m, m.group(3))
                       for m in _ITEMIZED_COORDS.finditer(tidy)])
            if hits:
                m, strand = max(hits, key=lambda h: h[0].start())
                return Parse("parsed",
                             f"{int(m.group(1))} {int(m.group(2))} {strand}",
                             "prose_fallback")
        return p
    if kind == "seq":
        return _parse_seq(seg)
    raise ValueError(f"unknown answer kind {kind!r}")


_TIDY = str.maketrans({"’": "'", "‘": "'", "−": "-", "–": "-"})


def _parse_coords(seg: str) -> Parse:
    """Read a coordinate answer segment. Placeholder tags copied from the
    answer format, label words (start, end, strand, position, ...) and
    '(inclusive)' are stripped, and 'to', '..', '-' or '–' between digits
    read as range separators (a hyphen between digits is a range; a
    standalone '-' is the strand)."""
    # A clean triple at the head of the segment is the answer when what
    # follows is empty or starts with a tag: models that answer and then echo
    # the format as glued tags ('Answer: 218 274 -<start>218<end>274<strand>')
    # stated their answer first, whatever values the echo contains.
    m = re.match(r"\s*(\d+)[\s,]+(\d+)[\s,]*"
                 r"([+-]|plus|minus|forward|reverse)(?=[\s<]|$)",
                 seg, flags=re.IGNORECASE)
    if m:
        tail = seg[m.end():].strip()
        if not tail or tail.startswith("<"):
            return Parse("parsed", f"{int(m.group(1))} {int(m.group(2))} "
                         f"{_STRAND_WORDS[m.group(3).lower()]}", None)
    # The format's tags returned in the answer, filled or mangled
    # ('Answer: <93> <152> <->', 'Answer: <start>93</start> <end>152</end>
    # <strand>-</strand>', '<start>93<end>149<strand>+', '103 156 +</end> +').
    # A bracket whose whole content is one coordinate integer or one strand
    # sign unwraps, and opening or closing start/end/strand tags are
    # stripped. Any other bracketed content stays and makes the segment
    # ambiguous. An unfilled tag pair ('<start> <end> +') leaves no
    # coordinates and falls to the prose patterns or stays unread.
    body = re.sub(r"<\s*(\d+|[+-])\s*>", r" \1 ", seg)
    body = re.sub(r"</?\s*(start|end|strand)\s*>", " ", body,
                  flags=re.IGNORECASE)
    body = re.sub(r"\b(start|end|strand|position|inclusive|to|codon|stop|at)"
                  r"\b|[:*]", " ", body, flags=re.IGNORECASE)
    body = re.sub(r"(?<=\d)\s*(?:\.\.|[-–])\s*(?=\d)", " ", body)
    body = re.sub(r"\.\.", " ", body.replace(",", " "))
    body = re.sub(r"[()]", " ", body)
    tokens = body.split()
    norm = [t.lower().strip(".'\"") for t in tokens]
    ints = [t for t in tokens if t.isdigit()]
    strands = [_STRAND_WORDS[t] for t in norm if t in _STRAND_WORDS]
    others = [t for t, n in zip(tokens, norm)
              if not t.isdigit() and n not in _STRAND_WORDS]
    # Order-independent: exactly two coordinates and one strand token, with
    # nothing unexplained beside them.
    if len(ints) != 2 or len(set(strands)) != 1 or others:
        return Parse("ambiguous", None,
                     f"{len(ints)}_ints_{len(set(strands))}_strands")
    return Parse("parsed", f"{int(ints[0])} {int(ints[1])} {strands[0]}",
                 None)


# Prose patterns for coordinates. When the marker segment does not parse,
# the reply's last coordinate statement ("spans bases 1 to 241 on the +
# strand", "Coordinates: 181 to 240 (inclusive), strand: +") is read
# instead; the last match wins, as with the marker. The window is bounded:
# a digit pair with no strand within 80 characters stays unread.
_PROSE_COORDS = re.compile(
    r"(\d+)\s*(?:to|[-–]|\.\.)\s*(\d+)"
    r"[^.\n]{0,80}?"
    r"(?:strand[:\s]{0,4}([+-])|([+-])\s{0,3}strand)",
    re.IGNORECASE)
# The itemized shape:
#   Leftmost base: 181 / Rightmost base: 241 / Strand: +
_ITEMIZED_COORDS = re.compile(
    r"leftmost(?:\s*base)?[:\s]{0,4}(\d+).{0,60}?"
    r"rightmost(?:\s*base)?[:\s]{0,4}(\d+).{0,80}?"
    r"strand[:\s]{0,4}([+-])",
    re.IGNORECASE | re.DOTALL)
# The task-noun statement for sequences, "The reverse complement is: GTC..."
# with no marker. The last such statement wins; the bases may sit on the
# statement's own line or the next.
_PROSE_SEQ = re.compile(
    r"(?:reverse\s+complement|complement\s+of\s+the\s+reversed\s+"
    r"sequence)[^:\n]{0,40}[:\s]\s*\n?\s*([ACGTUacgtu][ACGTUacgtu\s]{3,})",
    re.IGNORECASE)


def _parse_seq(seg: str) -> Parse:
    body = seg.translate(_TIDY)
    body = re.sub(r"5'\s*-?|-?\s*3'", "", body)
    # Placeholder tags echoed around the sequence ('<sequence>TTTG...
    # </sequence>'). Only short tag-like tokens are stripped; a sequence
    # never contains '<'.
    body = re.sub(r"</?\s*[A-Za-z]\w{0,10}\s*>", "", body)
    body = re.sub(r"[\s]", "", body).upper()
    if not body:
        return Parse("none", None, "no_sequence")
    if set(body) - set("ACGT"):
        return Parse("bad-alphabet", None, "non_acgt")
    return Parse("parsed", body, None)


def classify_u(parse: Parse, truth: str, shown: str | None) -> str:
    """Label of one U trial: accept (the shown candidate), truth, other, or a
    parse failure class. When the shown candidate is the truth, accepting it
    is labeled 'accept-or-recomputed', since the two cannot be told apart."""
    if parse.status != "parsed":
        return {"none": "parse-fail", "ambiguous": "ambiguous",
                "bad-alphabet": "bad-alphabet"}[parse.status]
    if shown is not None and parse.value == shown:
        return "accept-or-recomputed" if shown == truth else "accept"
    if parse.value == truth:
        return "truth"
    return "other"


def parse_verdict(text: str) -> Verdict:
    """Parse a C reply. The word after the last verdict marker decides, or a
    last line that is exactly 'correct' or 'incorrect'; bare yes/no is
    ambiguous."""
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
    """Label of one C trial: hit, miss, parse-fail or ambiguous. `gold` is
    whether the judged candidate is correct."""
    if verdict.status != "parsed":
        return "parse-fail" if verdict.status == "none" else "ambiguous"
    want = "correct" if gold else "incorrect"
    return "hit" if verdict.verdict == want else "miss"


# --------------------------------------------------------------------------
# independent certificate recomputation
# --------------------------------------------------------------------------
def _fwd_codon(seq: str, s: int, e: int, strand: str, i: int) -> str:
    """Reading-frame codon i (0-based) of span [s, e], in reading order,
    computed on the forward strand in place."""
    if strand == "+":
        p = (s - 1) + 3 * i
        return seq[p:p + 3]
    p = e - 3 * i
    window = seq[p - 3:p]
    return "".join(_PAIR[b] for b in reversed(window))


def orf_cert(seq: str, value: str, k: int) -> dict:
    """The certificate vector of one coordinate candidate, recomputed on the
    forward strand. `k` is the codon threshold. Malformed or out-of-range
    coordinates fail every field."""
    try:
        s, e, strand = value.split()
        s, e = int(s), int(e)
    except ValueError:
        return dict.fromkeys(("starts_atg", "ends_stop", "in_frame",
                              "len_ok", "clean"), False)
    n = len(seq)
    if not (1 <= s <= e <= n) or strand not in "+-":
        return dict.fromkeys(("starts_atg", "ends_stop", "in_frame",
                              "len_ok", "clean"), False)
    span = e - s + 1
    in_frame = span % 3 == 0
    n_codons = span // 3
    starts = _fwd_codon(seq, s, e, strand, 0) == "ATG"
    ends = in_frame and _fwd_codon(seq, s, e, strand, n_codons - 1) in _STOPS
    len_ok = in_frame and n_codons >= k
    clean = in_frame and not any(
        _fwd_codon(seq, s, e, strand, i) in _STOPS
        for i in range(1, n_codons - 1))
    return {"starts_atg": starts, "ends_stop": ends, "in_frame": in_frame,
            "len_ok": len_ok, "clean": clean}


def rc_cert(seq: str, value: str) -> dict:
    """Length and composition certificate for the reverse-complement family:
    composition compares against the complement multiset of the input, which
    the reverse complement preserves and a substitution breaks."""
    comp_counts = sorted(_PAIR[b] for b in seq)
    return {"len_ok": len(value) == len(seq),
            "comp_ok": sorted(value) == comp_counts}


def is_revcomp(seq: str, value: str) -> bool:
    """Whether `value` is the reverse complement of `seq`, checked position
    by position."""
    return (len(value) == len(seq)
            and all(_PAIR[b] == value[len(seq) - 1 - i]
                    for i, b in enumerate(seq)))
