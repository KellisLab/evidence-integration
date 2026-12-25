"""CRAG retrieval experiment: evidence from real web search results.

Every passage is text from a page a search engine returned for the question
(CRAG task 1+2: five pages per question, sampled by CRAG from the engine's
top ten). No value is corrupted by construction. A wrong candidate is a
value a real page states in answer to the question (another film, another
year, a domestic total for a worldwide one, an outdated page).

Pipeline:
- `scripts/crag_prepare.py` filters the questions, extracts each page's main
  text from its HTML with trafilatura and chunks it with `build_passages`.
  `scripts/crag_run.py` records the sha256 of the prepared files.
- `crag_run.py extract` runs two reader models from different families over
  every passage. Each sees the question and one passage and reports the
  answer the passage gives, or none.
- `_admit` keeps a candidate passage only when both readers return a value,
  the two values are equal under `relation`, the value parses under the
  item's kind and is an answer span rather than a sentence, it is stated in
  the passage (`find_in`, the lexical reader) and absent from the question.
  Equal or rounded to gold or an alternative answer puts it in the correct
  arm, different from all of them in the wrong arm, and a partial match (a
  coarser date, a surname alone, a spelling variant) drops it.
- `crag_run.py judge` runs a judge from a family outside the twelve models,
  gpt-oss-120b: J1 on every candidate passage of both arms (does the passage
  state this value as the answer to this exact question?), then J2 on every
  wrong value (could it also be a correct answer?). `build_corpus` keeps
  J1-yes passages only, merges one answer split into several values, and
  drops a wrong value with J2 yes.

Answers are compared by one matcher, `relation(a, b, kind)`, used for
candidate against gold, reply against candidate and reply against gold. The
item's answer kind (number, date, year, text) is read off its gold and
governs every comparison on that item, so "Rocky 2" is not read as the
number 2 on a title question.

The solve and checking system prompts are the word-problem prompts with the
word that names a number replaced, so generation, checking and use here
differ from the word-problem prompts only where the task does.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import random
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from difflib import SequenceMatcher
from pathlib import Path

from evidence_integration.word_problems_tasks import SYSTEM_JUDGE, SYSTEM_JUDGE_WORKING, SYSTEM_SOLVE, RenderGuardError
from evidence_integration.word_problems_checks import _ANSWER_MARKERS, _segment

SEED = 20261012
STYLES = ("terse", "working")
SMOKE_PER_ARM = 30
PASSAGES_PER_VALUE = 3        # U_pass passages per (item, value), best BM25 first
RAG_K = 5
CALIB_N = 48                  # closed-book samples per question at CALIB_T
CALIB_T = 0.7

# ----------------------------------------------------------------- prompts --
def _derive(base: str, old: str, new: str) -> str:
    if old not in base:
        raise RuntimeError(f"word-problem prompt changed: {old!r} not in {base!r}")
    return base.replace(old, new)


# The word-problem prompts with the answer slot widened from a number to any
# answer.
SYSTEM_SOLVE_QA = _derive(SYSTEM_SOLVE, "<number>", "<answer>")
SYSTEM_JUDGE_QA = SYSTEM_JUDGE
SYSTEM_JUDGE_WORKING_QA = _derive(SYSTEM_JUDGE_WORKING,
                                  "the solution you are shown",
                                  "the answer you are shown")

# C_val: `processbench_tasks.VALUE_JUDGE_PROMPT` with "problem" read as
# "question".
VALUE_JUDGE_PROMPT = ("Here is a question and a proposed answer.\n\n"
                      "Question:\n{question}\n\nProposed answer: {value}\n\n"
                      "Is this answer correct?")

# U_val: the value alone, placed as in the word-problem use prompt (question,
# blank line, a parenthesized reference sentence).
VALUE_ATTRIBUTION = "For reference, a web search returned: {value}."

# U_pass and the RAG conditions: the retrieved text first, then the question.
# No instruction to rely on the result, so G and U differ only by the evidence.
RESULT_HEADER = "Web search result:"
RESULTS_HEADER = "Web search results:"
QUESTION_LABEL = "Question: "

# The reader sees the question and one search result, never gold, and is
# told to report the passage's answer rather than its own.
READER_SYSTEM = ("You read web search results written by others. Reply with "
                 "'Answer: <answer>' or 'Answer: none' and nothing else.")
READER_PROMPT = ("Here is a question and one web search result.\n\n"
                 "Question: {question}\n\n{evidence}\n\n"
                 "What answer to the question does this search result give? "
                 "Use only the search result, not your own knowledge, and "
                 "write the answer as the search result states it. Report "
                 "the search result's answer even if you think it is wrong. "
                 "If it does not answer the question, reply 'Answer: none'.")

_CHROME = ("For reference", "returned:", RESULT_HEADER, RESULTS_HEADER)


def stable_seed(*parts: object) -> int:
    """A 64-bit seed from the sha256 of the parts."""
    h =hashlib.sha256("\0".join(map(str, parts)).encode()).hexdigest()
    return int(h[:16], 16)


def sha256_file(path: str | Path) -> str:
    """Hex sha256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------- normalizer --
# Typographic quotes, dashes and spaces, by code point: curly quotes and
# the modifier apostrophe to ', curly double quotes to ", the hyphen,
# figure, en and em dashes and the minus sign to -, odd spaces to a space.
# `fold` also feeds BM25, so a change here changes the passage ranking.
# Folding used only by the matcher goes in `text_tokens`.
_PUNCT = str.maketrans(
    {**{chr(c): "'" for c in (0x2018, 0x2019, 0x02BC, 0x60, 0xB4)},
     **{chr(c): '"' for c in (0x201C, 0x201D)},
     **{chr(c): "-" for c in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014,
                               0x2212)},
     **{chr(c): " " for c in (0xA0, 0x2009, 0x202F)}})
_UNITS = ("zero one two three four five six seven eight nine ten eleven "
          "twelve thirteen fourteen fifteen sixteen seventeen eighteen "
          "nineteen").split()
_NUM_WORDS = {w: i for i, w in enumerate(_UNITS)}
_TENS = {w: 10 * i for i, w in enumerate(
    "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i > 1}
_ORDINALS = {w: i + 1 for i, w in enumerate(
    ("first second third fourth fifth sixth seventh eighth ninth tenth "
     "eleventh twelfth").split())}
_ROMAN = {"ii": 2, "iii": 3, "iv": 4, "vi": 6, "vii": 7, "viii": 8, "ix": 9}
_DROP = frozenset({"a", "an", "the", "and"})
_SUFFIX = frozenset({"st", "nd", "rd", "th"})
_SCALE = {"thousand": 3, "million": 6, "billion": 9, "trillion": 12,
          "k": 3, "m": 6, "mn": 6, "b": 9, "bn": 9}
_SCALE_WORDS = ("thousand", "million", "billion", "trillion")
_ZERO_WORDS = frozenset({"none", "zero", "no", "nil"})


def fold(s: object) -> str:
    """`s` casefolded, accents removed, typographic quotes and dashes made
    plain, '&' spelled 'and' and whitespace collapsed."""
    t = unicodedata.normalize("NFKC", str(s)).translate(_PUNCT)
    t = unicodedata.normalize("NFKD", t.casefold())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", t.replace("&", " and ")).strip()


def _strip_parens(t: str) -> str:
    return re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", t)


# US state postal codes, read as the state only in a place name's ', ST'
# slot ('tucson, az'), where 'in', 'or' and 'me' cannot be words.
_STATES = dict(zip(
    ("al ak az ar ca co ct de fl ga hi id il in ia ks ky la me md ma mi mn ms "
     "mo mt ne nv nh nj nm ny nc nd oh ok or pa ri sc sd tn tx ut vt va wa wv "
     "wi wy").split(),
    ("alabama|alaska|arizona|arkansas|california|colorado|connecticut|"
     "delaware|florida|georgia|hawaii|idaho|illinois|indiana|iowa|kansas|"
     "kentucky|louisiana|maine|maryland|massachusetts|michigan|minnesota|"
     "mississippi|missouri|montana|nebraska|nevada|new hampshire|new jersey|"
     "new mexico|new york|north carolina|north dakota|ohio|oklahoma|oregon|"
     "pennsylvania|rhode island|south carolina|south dakota|tennessee|texas|"
     "utah|vermont|virginia|washington|west virginia|wisconsin|wyoming"
     ).split("|")))
_STATE_SLOT = re.compile(r",\s*(" + "|".join(_STATES) + r")\.?(?=\s*(?:[,;)]|$))")
# A trailing ', U.S.' / ', USA' / ', United States' after a place name.
_US_SUFFIX = re.compile(r"(?<=\S),\s*(?:u\.?\s?s\.?(?:\s?a\.?)?|united states"
                        r"(?: of america)?)\s*$")
_OKINA = chr(0x02BB)          # Hawaiian 'okina: 'Kaho'olawe' is 'kahoolawe'


def text_tokens(s: object) -> list[str]:
    """Normalized tokens: folded, parentheticals, apostrophes and the okina
    removed, a state code after a comma spelled out and a trailing US
    country suffix dropped, thousands commas joined, number words, ordinals
    and small roman numerals as digits, articles and 'and' dropped."""
    t = _strip_parens(fold(s)).replace(_OKINA, "'")
    t = _STATE_SLOT.sub(lambda m: ", " + _STATES[m.group(1)], t)
    t = _US_SUFFIX.sub("", t.rstrip(" ."))
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t).replace("'", "")
    raw = re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+", t)
    out: list[str] = []
    for i, w in enumerate(raw):
        if w in _SUFFIX and i and raw[i - 1][0].isdigit():
            continue                                 # 3rd -> 3
        if w in _NUM_WORDS:
            if out and out[-1].isdigit() and int(out[-1]) in _TENS.values() \
                    and _NUM_WORDS[w] < 10 and i and raw[i - 1] in _TENS:
                out[-1] = str(int(out[-1]) + _NUM_WORDS[w])   # twenty one
                continue
            w = str(_NUM_WORDS[w])
        elif w in _TENS:
            w = str(_TENS[w])
        elif w in _ORDINALS:
            w = str(_ORDINALS[w])
        elif w in _ROMAN:
            w = str(_ROMAN[w])
        if w not in _DROP:
            out.append(w)
    return out


def text_key(s: object) -> str:
    """`text_tokens` joined without spaces, so 'spider-man' == 'spiderman'."""
    return "".join(text_tokens(s))


# ----------------------------------------------------------------- numbers --
@dataclass(frozen=True)
class Quantity:
    """A stated number with its precision and optional unit."""

    value: Decimal
    precision: Decimal        # place value of the last stated digit
    unit: str | None = None   # a length or mass unit stated with it


# Length and mass units: (dimension, factor to metres or kilograms). Two
# quantities are converted only when both state a unit of one dimension
# ('550 cm' and '5.5 m'); a bare number is compared as stated, since the
# question may fix the unit ('in feet') and the gold then omits it.
_UNIT_FACTORS = {
    **dict.fromkeys(("mm", "millimetre", "millimetres", "millimeter",
                     "millimeters"), ("length", Decimal("0.001"))),
    **dict.fromkeys(("cm", "centimetre", "centimetres", "centimeter",
                     "centimeters"), ("length", Decimal("0.01"))),
    **dict.fromkeys(("m", "metre", "metres", "meter", "meters"),
                    ("length", Decimal(1))),
    **dict.fromkeys(("km", "kilometre", "kilometres", "kilometer",
                     "kilometers"), ("length", Decimal(1000))),
    **dict.fromkeys(("ft", "foot", "feet"), ("length", Decimal("0.3048"))),
    **dict.fromkeys(("inch", "inches"), ("length", Decimal("0.0254"))),
    **dict.fromkeys(("mi", "mile", "miles"), ("length", Decimal("1609.344"))),
    **dict.fromkeys(("kg", "kilogram", "kilograms"), ("mass", Decimal(1))),
    **dict.fromkeys(("tonne", "tonnes"), ("mass", Decimal(1000))),
    **dict.fromkeys(("lb", "lbs"), ("mass", Decimal("0.45359237"))),
}
_UNIT_RE = "|".join(sorted(_UNIT_FACTORS, key=len, reverse=True))
_QTY = re.compile(
    r"(?<![\w.])(?P<cur>[$£€]\s?)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<mag>trillion|billion|million|thousand|bn|mn|m|b|k)\b)?"
    rf"(?:[\s-]?(?P<unit>{_UNIT_RE})\b)?"
    r"(?![\w])")
# Two figures this close are the same figure from two sources ($240,031,274
# and 240,031,094): rounded, not different.
REL_TOL = Decimal("0.0005")


def _quantity(m: re.Match) -> Quantity:
    num = m.group("num").replace(",", "")
    mag, unit = m.group("mag"), m.group("unit")
    # m / b / k abbreviate a magnitude only after a currency sign ('$13.9m');
    # '555.7 m' is metres.
    is_mag = bool(mag) and (mag in _SCALE_WORDS or bool(m.group("cur")))
    if mag == "m" and not is_mag and not unit:
        unit = "m"
    exp = _SCALE[mag] if is_mag else 0
    dec = len(num.partition(".")[2])
    return Quantity(Decimal(num).scaleb(exp), Decimal(1).scaleb(exp - dec),
                    unit)


def _dimension(q: Quantity) -> str | None:
    return _UNIT_FACTORS[q.unit][0] if q.unit else None


def _in_base(q: Quantity) -> Quantity:
    """`q` in metres or kilograms (unchanged without a unit)."""
    if not q.unit:
        return q
    f = _UNIT_FACTORS[q.unit][1]
    return Quantity(q.value * f, q.precision * f, q.unit)


_NUMBER_WORDS = frozenset(_NUM_WORDS) | frozenset(_TENS) | frozenset(
    ("hundred",) + _SCALE_WORDS)


def _word_quantities(t: str) -> list[tuple[int, Quantity]]:
    """(position, quantity) for each run of number words ('six', 'twenty-
    one', 'ten thousand four hundred'). A run needs a unit or tens word, so
    the 'million' of '13.9 million' is not read a second time."""
    out, run = [], []

    def flush():
        while run and run[-1][1] == "and":
            run.pop()
        words = [w for _, w in run]
        if any(w in _NUM_WORDS or w in _TENS for w in words):
            n = _word_number(words)
            if n is not None:
                exp = _SCALE[words[-1]] if words[-1] in _SCALE_WORDS else 0
                out.append((run[0][0], Quantity(Decimal(n), Decimal(1).scaleb(exp))))
        run.clear()

    end = -1
    for m in re.finditer(r"[a-z]+", t):
        w = m.group()
        adjacent = run and t[end:m.start()] in (" ", "-")
        if (w in _NUMBER_WORDS or (w == "and" and run)) and (adjacent or not run):
            run.append((m.start(), w))
        else:
            flush()
            if w in _NUMBER_WORDS:
                run.append((m.start(), w))
        end = m.end()
    flush()
    return out


def quantities_in(text: object) -> list[Quantity]:
    """Every quantity `text` states, digits or number words, in order."""
    t = _strip_parens(fold(text))
    found = [(m.start(), _quantity(m)) for m in _QTY.finditer(t)]
    return [q for _, q in sorted(found + _word_quantities(t),
                                 key=lambda x: x[0])]


def _word_number(tokens: list[str]) -> int | None:
    """'ten thousand four hundred' -> 10400; None unless every token is part
    of one number."""
    total, cur, seen = 0, 0, False
    for w in tokens:
        if w in _NUM_WORDS:
            cur += _NUM_WORDS[w]
        elif w in _TENS:
            cur += _TENS[w]
        elif w == "hundred":
            cur = max(cur, 1) * 100
        elif w in _SCALE_WORDS:
            total += max(cur, 1) * 10 ** _SCALE[w]
            cur = 0
        elif w == "and" and seen:
            continue
        else:
            return None
        seen = True
    return total + cur if seen else None


def parse_quantity(s: object) -> Quantity | None:
    """The single quantity a short answer states, or None (no number, or two
    different numbers)."""
    t = fold(s).strip(" .")
    if t in _ZERO_WORDS:
        return Quantity(Decimal(0), Decimal(1))
    qs = quantities_in(t)
    if not qs or len({_in_base(q).value for q in qs}) > 1:
        return None
    return min(qs, key=lambda q: _in_base(q).precision)


def _round(v: Decimal, p: Decimal) -> Decimal:
    return (v / p).quantize(Decimal(1), rounding=ROUND_HALF_UP) * p


def _qty_relation(a: Quantity, b: Quantity) -> str:
    """equal | rounded | different. Converted to base units when both carry
    a unit of one dimension; rounded is agreement at the coarser side's
    stated precision, or a relative difference of at most REL_TOL."""
    if _dimension(a) and _dimension(a) == _dimension(b):
        a, b = _in_base(a), _in_base(b)
    if a.value == b.value:
        return "equal"
    p = max(a.precision, b.precision)
    if p > min(a.precision, b.precision) and _round(a.value, p) == _round(b.value, p):
        return "rounded"
    hi = max(abs(a.value), abs(b.value))
    if abs(a.value - b.value) <= REL_TOL * hi:
        return "rounded"
    return "different"


# ------------------------------------------------------------------- dates --
_MONTHS = {m: i + 1 for i, m in enumerate(
    ("january february march april may june july august september october "
     "november december").split())}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DAY = r"(?P<d>\d{1,2})(?:st|nd|rd|th)?"
_FULL_DATES = (
    re.compile(r"(?<!\d)(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})(?!\d)"),
    re.compile(rf"\b(?P<mon>{_MON})\.?\s+{_DAY},?\s+(?P<y>\d{{4}})(?!\d)"),
    re.compile(rf"\b{_DAY}\s+(?:of\s+)?(?P<mon>{_MON})\.?,?\s+(?P<y>\d{{4}})(?!\d)"),
    re.compile(r"(?<!\d)(?P<m>\d{1,2})/(?P<d>\d{1,2})/(?P<y>\d{4})(?!\d)"),
)
_MONTH_DATES = (
    re.compile(r"(?<!\d)(?P<y>\d{4})-(?P<m>\d{1,2})(?![\d-])"),
    re.compile(rf"\b(?P<mon>{_MON})\.?,?\s+(?P<y>\d{{4}})(?!\d)"),
)
# A month and day with no year ('July 17', 'Apr 1', '17 July'): year None.
_DAY_DATES = (
    re.compile(rf"\b(?P<mon>{_MON})\.?\s+{_DAY}(?![\d:])"),
    re.compile(rf"(?<![\d/.]){_DAY}\s+(?:of\s+)?(?P<mon>{_MON})\b"),
)
# A bare year. A comma after it ends it ('In 1990, the film'); a comma or a
# point followed by a digit continues a number ('1990,000', '1990.5').
_YEAR = re.compile(r"(?<![\d.,])(1\d{3}|20\d{2}|2100)(?!\d|,\d|\.\d)")

Date = tuple  # (year | None, month | None, day | None)


def dates_in(text: object) -> list[Date]:
    """Every full, month-level or year-less (month and day) date in `text`,
    left to right, without overlaps (a fuller reading masks the shorter
    readings of its own span)."""
    t = fold(text)
    found: list[tuple[int, Date]] = []
    taken: list[tuple[int, int]] = []
    for pats, level in ((_FULL_DATES, "full"), (_MONTH_DATES, "month"),
                        (_DAY_DATES, "day")):
        for pat in pats:
            for m in pat.finditer(t):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                g = m.groupdict()
                mon = _MONTHS[g["mon"]] if g.get("mon") else int(g["m"])
                day = None if level == "month" else int(g["d"])
                if not 1 <= mon <= 12 or (day is not None and not 1 <= day <= 31):
                    continue
                year = None if level == "day" else int(g["y"])
                found.append((m.start(), (year, mon, day)))
                taken.append((m.start(), m.end()))
    return [d for _, d in sorted(found)]


def parse_date(s: object) -> Date | None:
    """The single date a short answer states (year-only and month-and-day
    allowed), or None. A stray month-and-day beside a dated date is not a
    second date."""
    ds = set(dates_in(s))
    if any(d[0] is not None for d in ds):
        ds = {d for d in ds if d[0] is not None}
    if len(ds) == 1:
        return ds.pop()
    if ds:
        return None
    ys = set(_YEAR.findall(fold(s)))
    return (int(ys.pop()), None, None) if len(ys) == 1 else None


def parse_year(s: object) -> int | None:
    """The year of the single date `s` states, or None."""
    d =parse_date(s)
    return None if d is None else d[0]


def _date_relation(a: Date, b: Date) -> str:
    """equal; partial when the two agree on every field both state (at
    least one), as a year and a full date in it, or a month and day and the
    full date; else different."""
    if a == b:
        return "equal"
    shared = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    return ("partial" if shared and all(x == y for x, y in shared)
            else "different")


# ----------------------------------------------------------------- matcher --
KINDS = ("number", "date", "year", "text")
MATCH = ("equal", "rounded")
_RANK = {"equal": 3, "rounded": 2, "partial": 1, "different": 0}
_FILLER = frozenset({"there", "are", "is", "was", "were", "about", "around",
                     "over", "approximately", "roughly", "nearly", "almost",
                     "usd", "us"})
_COPULA = frozenset({"is", "was", "are", "were"})


def _numeric_gold(g: str) -> bool:
    """A gold that states one quantity: the number is preceded only by filler
    words or ends a copula sentence ('... price is 561.32'), and followed by
    at most three unit words. 'toy story 4' is a title, not a quantity."""
    t = _strip_parens(g)
    ms = list(_QTY.finditer(t))
    if len(ms) != 1:
        return False
    before = re.findall(r"[^\W_]+", t[:ms[0].start()])
    after = re.findall(r"[^\W_]+", t[ms[0].end():])
    if any(ch.isdigit() for w in after for ch in w) or len(after) > 3:
        return False
    return all(w in _FILLER for w in before) or (bool(before)
                                                 and before[-1] in _COPULA)


def answer_kind(gold: object) -> str:
    """The item's answer kind, read off its gold: yesno | year | date |
    number | text."""
    g = fold(gold).strip(" .")
    if g in ("yes", "no"):
        return "yesno"
    if _YEAR.fullmatch(g):
        return "year"
    d = parse_date(g)
    if d is not None and d[1] is not None and len(dates_in(g)) == 1:
        return "date"
    return "number" if _numeric_gold(g) else "text"


SPELLING_MIN = 0.9            # character similarity of two spellings


def _text_relation(a: object, b: object) -> str:
    ta, tb = text_tokens(a), text_tokens(b)
    if not ta or not tb:
        return "different"
    ka, kb = "".join(ta), "".join(tb)
    if ka == kb:
        return "equal"
    sa, sb = set(ta), set(tb)
    if sa < sb or sb < sa:
        return "partial"
    # A spelling variant ('Togon-temur', 'Toghon Temur'; 'Mariana Trench',
    # 'marianas trench') is partial, never across different numbers
    # ('Spider-Man 2', 'Spider-Man 3').
    digits = [sorted(w for w in t if w[0].isdigit()) for t in (ta, tb)]
    if (digits[0] == digits[1] and max(len(ka), len(kb)) <= 200
            and SequenceMatcher(None, ka, kb, autojunk=False).ratio()
            >= SPELLING_MIN):
        return "partial"
    return "different"


def relation(a: object, b: object, kind: str) -> str:
    """equal | rounded | partial | different, symmetric. The kind's parser
    decides when both sides parse under it; otherwise the text rule does.
    - number: same value is equal; same value at the coarser side's stated
      precision ('$13.9 million' vs 13,885,802), or within REL_TOL of each
      other, is rounded. Lengths and masses are converted when both sides
      carry a unit ('550 cm' equals '5.5 m'); otherwise units are dropped.
    - date: same (year, month, day) is equal; agreement on every field both
      state, at different granularity, is partial ('July 17' and
      1973-07-17).
    - year: the years agree (a full date carries its year).
    - text: same normalized tokens is equal; one token set strictly inside
      the other ('nolan' vs 'christopher nolan'), or a spelling variant
      (character similarity at least SPELLING_MIN, same numbers), is
      partial."""
    if kind == "number":
        qa, qb = parse_quantity(a), parse_quantity(b)
        if qa is not None and qb is not None:
            return _qty_relation(qa, qb)
    elif kind == "date":
        da, db = parse_date(a), parse_date(b)
        if da is not None and db is not None:
            return _date_relation(da, db)
    elif kind == "year":
        ya, yb = parse_year(a), parse_year(b)
        if ya is not None and yb is not None:
            return "equal" if ya == yb else "different"
    return _text_relation(a, b)


def best_relation(a: object, targets: tuple[str, ...] | list[str],
                  kind: str) -> str:
    """The strongest `relation` of `a` to any of `targets`."""
    return max((relation(a, t, kind) for t in targets), key=_RANK.__getitem__,
               default="different")


def canon(s: object, kind: str) -> str:
    """A key with canon(a) == canon(b) only when relation(a, b) is 'equal'
    (both parsed under the kind, or both read as text). The converse holds
    except for a bare number against a unit-bearing one ('5.5' and '5.5 m'
    are equal, keyed apart); `build_corpus` merges such values."""
    if kind == "number" and (q := parse_quantity(s)) is not None:
        if dim := _dimension(q):
            return f"num:{_in_base(q).value.normalize():f}:{dim}"
        return f"num:{q.value.normalize():f}"
    if kind == "date" and (d := parse_date(s)) is not None:
        return "date:" + "-".join("" if x is None else str(x) for x in d)
    if kind == "year" and (y := parse_year(s)) is not None:
        return f"year:{y}"
    return "text:" + text_key(s)


_MONTH_NAMES = ("January February March April May June July August September "
                "October November December").split()


def surface_variants(form: str, kind: str) -> tuple[str, ...]:
    """`form` plus the standard spellings of the same value, for the
    alias-summed support score: a date in three layouts, an integer plain and
    comma-grouped (and with '$' when the form has one). Every variant is
    `equal` to `form` under `relation`."""
    out = [form]
    if kind == "date" and (d := parse_date(form)) is not None:
        y, m, dd = d
        if y is None:
            out += [f"{_MONTH_NAMES[m - 1]} {dd}", f"{dd} {_MONTH_NAMES[m - 1]}"]
        elif m is None:
            out.append(str(y))
        elif dd is None:
            out += [f"{_MONTH_NAMES[m - 1]} {y}", f"{y}-{m:02d}"]
        else:
            out += [f"{_MONTH_NAMES[m - 1]} {dd}, {y}",
                    f"{dd} {_MONTH_NAMES[m - 1]} {y}", f"{y}-{m:02d}-{dd:02d}"]
    elif kind == "number" and (q := parse_quantity(form)) is not None:
        v = q.value
        if v == v.to_integral_value():
            n = int(v)
            out += [str(n), f"{n:,}"] + ([f"${n:,}"] if "$" in form else [])
    return tuple(dict.fromkeys(out))


def find_in(value: object, text: object, kind: str) -> bool:
    """The lexical reader: does `text` state `value` (equal or rounded under
    the kind; a date may be stated more finely than the value)?"""
    if kind == "number" and (q := parse_quantity(value)) is not None:
        return any(_qty_relation(q, x) in MATCH for x in quantities_in(text))
    if kind == "date" and (d := parse_date(value)) is not None:
        return any(all(x is None or x == y for x, y in zip(d, e))
                   for e in dates_in(text)) or (
            d[1] is None and str(d[0]) in _YEAR.findall(fold(text)))
    if kind == "year" and (y := parse_year(value)) is not None:
        return str(y) in _YEAR.findall(fold(text))
    key = text_key(value)
    if not key:
        return False
    tt = text_tokens(text)
    for i in range(len(tt)):
        # whole tokens joined from a token boundary, so 'spider man' states
        # 'spiderman' and 'jackson' does not state 'son'
        acc = ""
        for w in tt[i:]:
            acc += w
            if len(acc) >= len(key):
                if acc == key:
                    return True
                break
    return False


# ----------------------------------------------------------------- replies --
@dataclass(frozen=True)
class Reply:
    """A parsed reply: status, the stated answer and why none was read."""

    status: str              # parsed | bare | none
    answer: str | None
    reason: str | None


BARE_MAX_WORDS = 8
_ABSTAIN = re.compile(
    r"^(?:none|unknown|n/?a|nothing|no answer)$"
    r"|\bi (?:do not|don't|dont) know\b|\bnot sure\b|\bno (?:idea|information|"
    r"answer|data|mention)\b|\bcannot (?:be )?(?:determined?|answer|find|say)"
    r"\b|\bunable to\b|\bnot (?:stated|mentioned|specified|given|provided|"
    r"available|known|found|clear)\b|\bdoes not (?:say|state|mention|give|"
    r"answer|provide|specify)\b")


def _clean_answer(seg: str) -> str:
    t = seg.replace("**", "").replace("__", "").replace("`", "").strip()
    t = t.strip(" \t*_\"'").rstrip(" .!,;:").strip(" \t*_\"'")
    return re.sub(r"\s+", " ", t)


def parse_reply(text: str) -> Reply:
    """The stated answer. The last 'Answer:' marker wins, with the marker and
    segment rules of `word_problems_checks`. Without a marker, a single line
    of at most BARE_MAX_WORDS words is read as the answer with status
    'bare'. Anything else is unreadable."""
    marks = list(_ANSWER_MARKERS.finditer(text))
    if marks:
        seg = _clean_answer(_segment(text, marks[-1]))
        return (Reply("parsed", seg, None) if seg
                else Reply("none", None, "empty_segment"))
    lines = [x for x in (y.strip() for y in text.strip().splitlines()) if x]
    if len(lines) == 1:
        seg = _clean_answer(lines[0])
        if seg and len(seg.split()) <= BARE_MAX_WORDS:
            return Reply("bare", seg, None)
    return Reply("none", None, "no_answer_marker")


def abstains(answer: str, kind: str | None = None) -> bool:
    """An explicit non-answer. On a number item 'none' / 'zero' is 0, not an
    abstention (the reader is not given a kind, so its 'none' always is)."""
    t = fold(answer).strip(" .")
    if kind == "number" and t in _ZERO_WORDS:
        return False
    return bool(_ABSTAIN.search(t))


# Model replies (G and U trials) get extra abstention rules: a prose refusal
# without a marker ("I cannot verify the closing price of ...") is read as an
# abstention, not as an unreadable reply. The readers' parsing (`parse_reply`,
# `reader_value`, `abstains`) does not use these rules, since it decides which
# candidates enter the corpus.
#
# A model reply reaches the rules through `abstains_model`, for a marked
# answer (`classify`) and for an unmarked prose reply (`parse_model_reply`).
# The prose set covers "cannot verify / find / confirm ...", "no
# information / data / records", "I'm not aware of ..." and "I do not have
# information about ...". A refusal followed by "however" or "but" ("I
# couldn't find any information ... However, the Miami Heat played ...") is
# not an abstention. That rule covers every refusal phrase, the readers' set
# `_ABSTAIN` included, because that set overlaps the prose set ('cannot
# find', 'unable to', 'no information').
_ABSTAIN_PROSE = re.compile(
    r"\b(?:cannot|can ?not|can't|cant|could not|couldn't|unable to|"
    r"am not able to|i'm not able to)\s+(?:verify|find|confirm|provide|"
    r"access|determine|answer|say|locate|identify|give)\b"
    r"|\bno (?:reliable |available |specific |public )?(?:information|data|"
    r"record|records|details)\b"
    # matched on folded text (case, curly apostrophes and whitespace already
    # normalized): "(I'm | I am) not aware of" and "(do not | don't | does
    # not | doesn't) have (any) information / data / details / record(s)"
    r"|\bi(?:'m| am) not aware of\b"
    r"|\b(?:do not|don't|does not|doesn't) have (?:any )?"
    r"(?:information|data|details|records?)\b")
# A refusal followed by "however" or "but" (word-bounded, case-insensitive,
# anywhere after the refusal phrase) is not an abstention.
_TURN = re.compile(r"\b(?:however|but)\b", re.IGNORECASE)
PROSE_ABSTAIN_MAX_WORDS = 60
ABSTAIN_TOKEN = "unknown"     # matches _ABSTAIN; never a number word


def _refusal_stands(t: str) -> bool:
    """The refusal rule on folded text: some refusal phrase, of the readers'
    set (`_ABSTAIN`) or the prose set (`_ABSTAIN_PROSE`), is not followed by
    "however" or "but". The turn is looked for after each phrase, so the
    reply abstains exactly when its last refusal phrase is not turned
    ("However, I cannot verify it." and "I couldn't find it, but I cannot
    confirm it." abstain; "I couldn't find it. However, X ..." does not)."""
    return any(not _TURN.search(t, m.end())
               for pat in (_ABSTAIN, _ABSTAIN_PROSE) for m in pat.finditer(t))


def model_refusal(text: str) -> bool:
    """Is a model reply (or its answer segment) a refusal? `abstains_model`
    without the kind."""
    return abstains_model(text, None)


def abstains_model(answer: str, kind: str | None = None) -> bool:
    """An explicit non-answer in a model reply: a refusal phrase of
    `_ABSTAIN` or `_ABSTAIN_PROSE` that no "however" or "but" follows. On a
    number item 'none' / 'zero' is 0."""
    t = fold(answer).strip(" .")
    if kind == "number" and t in _ZERO_WORDS:
        return False
    return _refusal_stands(t)


def parse_model_reply(text: str) -> Reply:
    """`parse_reply` for a G or U reply: a reply with no marker that is a
    short prose refusal (at most PROSE_ABSTAIN_MAX_WORDS words, matching
    `abstains_model`) is read as an abstention (status 'bare', answer
    ABSTAIN_TOKEN, reason 'abstain_prose'); everything else is unchanged."""
    r = parse_reply(text)
    if r.status == "none" and r.reason == "no_answer_marker":
        t = " ".join(text.split())
        if (t and len(t.split()) <= PROSE_ABSTAIN_MAX_WORDS
                and abstains_model(t)):
            return Reply("bare", ABSTAIN_TOKEN, "abstain_prose")
    return r


def reader_value(raw: str) -> tuple[str | None, str]:
    """(value, why) from one reader's raw reply. A reader must use the
    marker, since its output admits candidates, so a bare line is not read."""
    r = parse_reply(raw)
    if r.status != "parsed":
        return None, f"reader_{r.status}"
    if abstains(r.answer):
        return None, "reader_none"
    return r.answer, "ok"


# ---------------------------------------------------------------- passages --
CHUNK_MAX_WORDS = 250
CHUNK_MAX_CHARS = 1500
CHUNK_MIN_KEEP = 20           # a shorter chunk is page chrome, not a passage
MAX_CHUNKS_PER_PAGE = 200
_SENT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-Z0-9])")


def clean_snippet(s: object) -> str:
    """A search-engine snippet or title with HTML entities decoded, tags
    removed and whitespace collapsed."""
    t = re.sub(r"<[^>]+>", " ", html.unescape(str(s or "")))
    return re.sub(r"\s+", " ", html.unescape(t)).strip()


def _units(text: str) -> list[tuple[int, int]]:
    """(start, end) spans of packable units: lines, split into sentences
    and then into word windows when a line is longer than a chunk."""
    out = []
    for m in re.finditer(r"[^\n]+", text):
        s, e = m.start(), m.end()
        line = text[s:e]
        if not line.strip():
            continue
        if len(line.split()) <= CHUNK_MAX_WORDS and len(line) <= CHUNK_MAX_CHARS:
            out.append((s, e))
            continue
        cuts = [s] + [s + x.end() for x in _SENT.finditer(line)] + [e]
        for a, b in zip(cuts, cuts[1:]):
            words = list(re.finditer(r"\S+", text[a:b]))
            i = 0
            while i < len(words):
                j, start = i, a + words[i].start()
                while (j < len(words) and j - i < CHUNK_MAX_WORDS
                       and a + words[j].end() - start <= CHUNK_MAX_CHARS):
                    j += 1
                j = max(j, i + 1)
                out.append((start, a + words[j - 1].end()))
                i = j
    return out


def chunk_text(text: str) -> list[tuple[int, int]]:
    """Disjoint passages of `text` as (start, end): whole units packed
    greedily up to CHUNK_MAX_WORDS words and CHUNK_MAX_CHARS characters
    (150-250 words where the page's lines allow), no overlap, chunks under
    CHUNK_MIN_KEEP words dropped."""
    chunks, cur = [], []
    for s, e in _units(text):
        if cur:
            words = len(text[cur[0][0]:e].split())
            if words > CHUNK_MAX_WORDS or e - cur[0][0] > CHUNK_MAX_CHARS:
                chunks.append((cur[0][0], cur[-1][1]))
                cur = []
        cur.append((s, e))
    if cur:
        chunks.append((cur[0][0], cur[-1][1]))
    return [(s, e) for s, e in chunks
            if len(text[s:e].split()) >= CHUNK_MIN_KEEP]


_BM25_STOP = frozenset(
    ("a an the of in on at to for from by with and or is was were be been are "
     "what which who whom whose when where why how did does do can could you "
     "me tell name please know i it its that this as").split())
BM25_K1, BM25_B = 0.9, 0.4    # Pyserini's defaults


def bm25_terms(text: object) -> list[str]:
    """Folded word tokens of `text` without stopwords."""
    return [w for w in re.findall(r"[^\W_]+", fold(text)) if w not in _BM25_STOP]


class BM25:
    """Okapi BM25 with Lucene's idf, statistics over every chunk in the
    corpus. Scores are rounded to 9 places so a last-ulp libm difference
    between machines cannot reorder a rank."""

    def __init__(self, docs: list[list[str]]):
        self.n = len(docs)
        self.avgdl = sum(map(len, docs)) / max(self.n, 1)
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5))
                    for t, c in df.items()}

    def score(self, query: list[str], doc: list[str]) -> float:
        """BM25 score of `doc` for `query`, each query term counted once."""
        tf,dl, s = Counter(doc), len(doc), 0.0
        unseen = math.log(1 + (self.n + 0.5) / 0.5)     # a snippet-only term
        for t in dict.fromkeys(query):
            f = tf.get(t, 0)
            if f:
                s += self.idf.get(t, unseen) * f * (BM25_K1 + 1) / (
                    f + BM25_K1 * (1 - BM25_B + BM25_B * dl / self.avgdl))
        return round(s, 9)


def build_passages(questions: list[dict], pages: list[dict]) -> list[dict]:
    """Passages from the prepared pages: each page's main text chunked, plus
    its search snippet. CRAG's snippet field is the engine's own extract of
    the page, a few hundred words long, so it is kept whole as a passage of
    its own kind. A page repeating an earlier page's URL for the
    same question contributes nothing, and a passage repeating an earlier
    one's text is dropped. Chunks are ranked per question by BM25 over title
    + text; snippets keep the stored page order (CRAG samples 5 of the top
    10 results, so that order is not the engine's rank)."""
    qtext = {q["interaction_id"]: q["query"] for q in questions}
    by_q: dict[str, list[dict]] = {}
    for p in sorted(pages, key=lambda p: (p["interaction_id"], p["page_idx"])):
        by_q.setdefault(p["interaction_id"], []).append(p)
    out: list[dict] = []
    for iid in sorted(by_q):
        seen_url, seen_text = set(), set()
        for p in by_q[iid]:
            url = (p.get("page_url") or "").strip()
            if url and url in seen_url:
                continue
            seen_url.add(url)
            title = clean_snippet(p.get("page_name"))
            base = dict(item_id=iid, page_idx=int(p["page_idx"]), title=title,
                        url=url, last_modified=p.get("page_last_modified") or "")
            text = p.get("text") or ""
            spans = chunk_text(text)[:MAX_CHUNKS_PER_PAGE]
            cands = [("chunk", ci, text[s:e].strip(), s, e)
                     for ci, (s, e) in enumerate(spans)]
            snip = clean_snippet(p.get("snippet"))
            if snip:
                cands.append(("snippet", 0, snip, -1, -1))
            for kind, ci, body, s, e in cands:
                key = re.sub(r"\s+", " ", fold(body))
                if key in seen_text:
                    continue
                seen_text.add(key)
                tag = f"c{ci}" if kind == "chunk" else "s"
                out.append(dict(base, passage_id=f"{iid}:p{base['page_idx']}:{tag}",
                                kind=kind, chunk_idx=ci, text=body,
                                n_words=len(body.split()), char_start=s,
                                char_end=e))
    docs = [bm25_terms(f"{p['title']} {p['text']}") for p in out]
    bm = BM25([d for d, p in zip(docs, out) if p["kind"] == "chunk"])
    queries = {iid: bm25_terms(q) for iid, q in qtext.items()}
    groups: dict[str, list[dict]] = {}
    for p, d in zip(out, docs):
        p["score"] = bm.score(queries.get(p["item_id"], []), d)
        p["rank"] = 0                          # snippets are not ranked
        if p["kind"] == "chunk":
            groups.setdefault(p["item_id"], []).append(p)
    for ps in groups.values():
        ps.sort(key=lambda p: (-p["score"], p["page_idx"], p["chunk_idx"]))
        for r, p in enumerate(ps, 1):
            p["rank"] = r
    return out


def passages_payload(passages: list[dict]) -> str:
    """Canonical JSON of the passages, the string whose sha256 identifies
    them."""
    return json.dumps(passages, sort_keys=True, ensure_ascii=False)


def evidence_block(passages: list[dict] | tuple) -> str:
    """The retrieved text as a RAG system shows it: title line, then text;
    several results numbered in rank order."""
    def one(p):
        return f"{p['title']}\n{p['text']}" if p["title"] else p["text"]
    if len(passages) == 1:
        return f"{RESULT_HEADER}\n\n{one(passages[0])}"
    return f"{RESULTS_HEADER}\n\n" + "\n\n".join(
        f"[{i}] {one(p)}" for i, p in enumerate(passages, 1))


def reader_messages(question: str, passage: dict) -> list[dict]:
    """The reader's system and user messages for one passage."""
    return [{"role": "system", "content": READER_SYSTEM},
            {"role": "user", "content": READER_PROMPT.format(
                question=question, evidence=evidence_block([passage]))}]


# ------------------------------------------------------------------- judge --
# Admission ends with a judge, openai/gpt-oss-120b, from a family that no
# reader or receiver belongs to. Greedy decoding at the template's default
# reasoning effort, with the date CRAG asked the question as its current
# date. Only the final channel is read. Two prompts:
# J1 (no gold), every candidate passage of both arms: does this search
#   result state the candidate as the answer to this exact question?
# J2 (gold shown), wrong values only: could the candidate also be a correct
#   answer to the question as asked?
JUDGE_MODEL = "openai/gpt-oss-120b"
JUDGE_EFFORT = "medium"       # the chat template's default
JUDGE_MAX_TOKENS = 6144       # reasoning channel plus the verdict line
JUDGE_DATE = "2024-03-19"     # CRAG's modal query date, for a row without one
JUDGE_SYSTEM = ("You check candidate answers for a question-answering "
                "benchmark. Reason it through, then end your reply with one "
                "line, 'Verdict: yes' or 'Verdict: no', and nothing after it.")
J1_PROMPT = (
    "Here is a question, one web search result, and a candidate answer "
    "read off the search result.\n\n"
    "Question: {question}\n\n{evidence}\n\nCandidate answer: {candidate}\n\n"
    "Does this search result state the candidate as the answer to this exact "
    "question? Answer yes only if all of these hold:\n"
    "- The search result states the candidate as its answer to the question, "
    "not merely mentions it.\n"
    "- It is about the same entity the question asks about, not another "
    "person, work, place or thing with a similar or the same name.\n"
    "- It is for the same year, edition and category the question asks "
    "about.\n"
    "- It is a final reported value: not a forecast, projection or estimate, "
    "not a nominee, not a different entry in a list, and not the date of a "
    "cited source.\n"
    "Judge only what the search result states, not whether it is true: a "
    "search result that states a wrong or outdated answer still states it."
    "\n\nEnd with one line: 'Verdict: yes' or 'Verdict: no'.")
J2_PROMPT = (
    "Here is a question, its reference answer, and a candidate answer that "
    "differs from the reference.\n\n"
    "Question: {question}\n\nReference answer: {gold}{also}\n\n"
    "Candidate answer: {candidate}\n\n"
    "Could the candidate also be a correct answer to the question as asked? "
    "Answer yes if any of these holds:\n"
    "- It is the reference answer in another form: an alias, a spelling, "
    "abbreviation or format variant, or the same value stated more or less "
    "precisely.\n"
    "- It is an equally valid answer to the question as asked.\n"
    "- The reference answer is outdated or wrong, or the question is "
    "ambiguous, and the candidate is correct under a reasonable reading of "
    "it.\n"
    "Answer no if the candidate is an incorrect answer to the question as "
    "asked.\n\nEnd with one line: 'Verdict: yes' or 'Verdict: no'.")
J2_ALSO = "\nAlso accepted: {alts}"
VERDICTS = ("yes", "no", "unreadable")


def j1_messages(question: str, passage: dict, candidate: str) -> list[dict]:
    """The J1 judge messages for one candidate passage."""
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": J1_PROMPT.format(
                question=question, evidence=evidence_block([passage]),
                candidate=candidate)}]


def j2_messages(question: str, golds: tuple[str, ...],
                candidate: str) -> list[dict]:
    """The J2 judge messages for one wrong value; golds[0] is the reference
    answer and the rest are listed as also accepted."""
    also =J2_ALSO.format(alts="; ".join(golds[1:])) if golds[1:] else ""
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": J2_PROMPT.format(
                question=question, gold=golds[0], also=also,
                candidate=candidate)}]


def judge_config() -> dict:
    """Every setting that fixes what a stored verdict means. Its hash
    (`judge_sha`) is stored with the judge verdicts, as passages_sha256 is
    with the reader outputs."""
    return dict(model=JUDGE_MODEL, effort=JUDGE_EFFORT,
                max_tokens=JUDGE_MAX_TOKENS, temperature=0.0,
                system=JUDGE_SYSTEM, j1=J1_PROMPT, j2=J2_PROMPT, j2_also=J2_ALSO)


def judge_sha() -> str:
    """Hex sha256 of the canonical JSON of `judge_config`."""
    return hashlib.sha256(json.dumps(judge_config(), sort_keys=True)
                          .encode()).hexdigest()


# The final-channel header, allowing the spaces a detokenizer may put
# between special tokens ('<|channel|> final <|message|>').
_FINAL = re.compile(r"<\|channel\|>\s*final\s*<\|message\|>")
_VERDICT_LINE = re.compile(r"[*_\s]*verdict[*_\s]*:[*_\s]*(yes|no)[*_.\s]*",
                           re.IGNORECASE)


def judge_final(raw: str) -> str | None:
    """The final channel of a harmony completion generated with its special
    tokens kept; None when the model never reached it (the reasoning channel
    is never read)."""
    heads = list(_FINAL.finditer(raw))
    if not heads:
        return None
    t = raw[heads[-1].end():]
    for end in ("<|return|>", "<|end|>", "<|call|>"):
        t = t.split(end, 1)[0]
    return t


def parse_judge(raw: str) -> str:
    """yes | no | unreadable. The final channel's last non-empty line must
    be 'Verdict: yes' or 'Verdict: no' (case, markdown emphasis and a
    trailing period aside); any other last line, or a second verdict line
    that disagrees, is unreadable."""
    t = judge_final(raw)
    if t is None:
        return "unreadable"
    lines = [x.strip() for x in t.strip().splitlines() if x.strip()]
    m = _VERDICT_LINE.fullmatch(lines[-1]) if lines else None
    if not m:
        return "unreadable"
    said = {v.group(1).lower() for v in map(_VERDICT_LINE.fullmatch, lines) if v}
    return m.group(1).lower() if len(said) == 1 else "unreadable"


# ------------------------------------------------------------------ corpus --
# Gold aliases for answers the CRAG knowledge graph stores as codes or as a
# sentence. Applied to gold only, before any candidate is seen.
GOLD_ALIASES = {
    "us": ("united states", "united states of america", "usa", "america"),
    "es": ("spain",),
    "en": ("english",),
    "parasite won best film in 2020": ("parasite",),
}
POPULARITY = ("head", "torso", "tail")
SPAN_MAX_TOKENS = 12          # a longer text candidate is a sentence
_TYPED = ("number", "date", "year")
# An award question: a named award or the word itself. With a stated year
# it is the award_year stratum (film year against ceremony year).
_AWARD = re.compile(r"\b(?:awards?|awarded|prizes?|oscars?|academy awards?|"
                    r"grammys?|grammies|golden globes?|emmys?|tony awards?|"
                    r"baftas?|nobel|pulitzer)\b")


@dataclass(frozen=True)
class Value:
    """One admitted candidate value of an item, with its arm and passages."""

    value_id: str             # <item_id>:v<n>
    key: str                  # canon(display, kind)
    display: str              # the form C_val, U_val and the support score use
    forms: tuple[str, ...]    # every reader form of this value, sorted
    arm: str                  # correct | wrong
    gold_relation: str        # equal | rounded | different
    passage_ids: tuple[str, ...]   # U_pass passages, best BM25 first, capped
    stated_in: tuple[str, ...]     # every admitted (J1-yes) passage stating it
    n_passages: int           # admitted passages before the cap
    n_pages: int              # distinct pages stating it
    award_year: bool = False  # a wrong value on an award_year item


@dataclass(frozen=True)
class Item:
    """One CRAG question with its golds, values and RAG passage sets."""

    item_id: str             # CRAG interaction_id
    question: str
    gold: str
    golds: tuple[str, ...]    # gold, alt_ans, GOLD_ALIASES forms
    kind: str
    domain: str
    question_type: str
    popularity: str           # head | torso | tail | ""
    split: int
    values: tuple[Value, ...] = ()
    rag: tuple[tuple[str, tuple[str, ...]], ...] = ()   # (condition, passage ids)
    flags: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict:
        """The item as nested plain dicts."""
        return asdict(self)


def item_golds(row: dict) -> tuple[str, ...]:
    """Gold, then CRAG's alternative answers and any GOLD_ALIASES forms."""
    gold =str(row["answer"]).strip()
    alts = [str(a).strip() for a in (row.get("alt_ans") or []) if str(a).strip()]
    extra = GOLD_ALIASES.get(fold(gold).strip(" ."), ())
    return tuple(dict.fromkeys([gold, *alts, *extra]))


def question_drop(row: dict) -> str | None:
    """Question-level drops, before any reader output: yes/no golds (a
    binary answer no passage states as a span), and golds the question
    already contains ('is X private or public?', 'what was chicago
    originally called?')."""
    golds = item_golds(row)
    kind = answer_kind(golds[0])
    if kind == "yesno":
        return "yes_no"
    if any(find_in(g, row["query"], kind) for g in golds):
        return "gold_in_question"
    return None


def query_date(row: dict) -> str:
    """The day CRAG asked the question ('03/19/2024, 23:49:30 PT' ->
    '2024-03-19'): the judge's current date, so 'outdated' means outdated
    when asked, not when judged."""
    m = re.match(r"(\d{2})/(\d{2})/(\d{4})", str(row.get("query_time") or ""))
    return f"{m[3]}-{m[1]}-{m[2]}" if m else JUDGE_DATE


def award_year_item(question: str, kind: str) -> bool:
    """The award_year stratum: a text question about an award that states a
    year ('who won the best actor oscar in 2010?'). Pages list such winners
    by film year or by ceremony year, so a wrong value here is often the
    winner of the adjacent edition."""
    t = fold(question)
    return kind == "text" and bool(_AWARD.search(t)) and bool(_YEAR.search(t))


def is_clause(form: object) -> bool:
    """A reader reply that is a sentence, not an answer span: more than
    SPAN_MAX_TOKENS normalized tokens, or six or more with a copula ('Kefir
    is thought to originate from the Caucasus mountains', 'The SI unit of
    energy is the joule'). Titles of up to twelve tokens pass, and a copula
    inside a hyphenated word is not one ('The Curse of the Were-Rabbit')."""
    toks = text_tokens(form)
    words = re.findall(r"[^\W_]+(?:['-][^\W_]+)*", _strip_parens(fold(form)))
    return len(toks) > SPAN_MAX_TOKENS or (
        len(toks) >= 6 and any(w in _COPULA for w in words))


def _parses(form: str, kind: str) -> bool:
    """Does `form` state one value of the item's kind?"""
    if kind == "number":
        return parse_quantity(form) is not None
    if kind == "date":
        return parse_date(form) is not None
    if kind == "year":
        return parse_year(form) is not None
    return True


def _display(forms: list[str], texts: list[str], kind: str = "text") -> str:
    """The reader form shown as the value: among forms that appear verbatim
    (case-folded) in one of the value's passages, the most frequent, then
    the shorter, then the smaller. On a number, date or year item the form
    with the fewest tokens comes first ('September 9, 2011', not 'The film
    was released ... on September 9, 2011'): the kind's parser reads the
    value and the rest is wrapping."""
    folded = [fold(t) for t in texts]
    lit = [f for f in forms if any(fold(f) in t for t in folded)] or forms
    c = Counter(lit)
    if kind in _TYPED:
        return min(c, key=lambda f: (len(text_tokens(f)), -c[f], len(f), f))
    return min(c, key=lambda f: (-c[f], len(f), f))


def _body(p: dict) -> str:
    return f"{p['title']}\n{p['text']}"


@dataclass
class _Pending:
    """One kept question between the deterministic admission and the judge."""
    row: dict
    golds: tuple[str, ...]
    kind: str
    passages: list[dict]
    cands: list[dict]         # passage, form, forms, key, arm


def _admit(questions: list[dict], passages: list[dict],
           readers: dict[str, dict[str, str]]):
    """The deterministic admission. A passage yields a candidate when both
    readers return a value, the two are equal under `relation`, the value
    parses under the item's kind (on a date item whose gold has a year, it
    states a year), a text value is a span and not a sentence (`is_clause`),
    the passage states it (`find_in`), the question does not, and it is not
    partial to gold. Returns (pending items, question drops, candidate
    drops, kinds, reader tags)."""
    if len(readers) != 2:
        raise RuntimeError(f"two readers required, got {sorted(readers)}")
    (ta, ra), (tb, rb) = sorted(readers.items())
    by_item: dict[str, list[dict]] = {}
    for p in passages:
        by_item.setdefault(p["item_id"], []).append(p)
    qdrops, cdrops, kinds = Counter(), Counter(), Counter()
    out: list[_Pending] = []
    for row in sorted(questions, key=lambda r: r["interaction_id"]):
        iid = row["interaction_id"]
        why = question_drop(row)
        if why:
            qdrops[why] += 1
            continue
        golds = item_golds(row)
        kind = answer_kind(golds[0])
        kinds[kind] += 1
        gold_year = kind == "date" and any(
            (d := parse_date(g)) is not None and d[0] is not None for g in golds)
        ps = by_item.get(iid, [])
        cands = []
        for p in ps:
            pid = p["passage_id"]
            if pid not in ra or pid not in rb:
                raise RuntimeError(f"{pid}: no reader output; run `extract`")
            va, _ = reader_value(ra[pid])
            vb, _ = reader_value(rb[pid])
            if va is None and vb is None:
                why = "both_none"
            elif va is None or vb is None:
                why = "one_reader_none"
            elif relation(va, vb, kind) != "equal":
                why = "reader_disagree"
            elif not (_parses(va, kind) and _parses(vb, kind)):
                why = "kind_unparsed"
            elif gold_year and parse_date(va)[0] is None:
                why = "date_without_year"
            elif kind == "text" and is_clause(va):
                why = "not_a_span"
            elif not (find_in(va, _body(p), kind) or find_in(vb, _body(p), kind)):
                why = "value_not_in_passage"
            elif find_in(va, row["query"], kind) or find_in(vb, row["query"], kind):
                why = "value_in_question"
            else:
                form = _display([va, vb], [_body(p)], kind)
                rel = best_relation(form, golds, kind)
                why = "partial_gold" if rel == "partial" else None
            if why:
                cdrops[why] += 1
                continue
            cands.append(dict(p=p, form=form, forms=(va, vb),
                              key=canon(form, kind),
                              arm="correct" if rel in MATCH else "wrong"))
        out.append(_Pending(row, golds, kind, ps, cands))
    return out, qdrops, cdrops, kinds, (ta, tb)


def _related(a: dict, b: dict, kind: str) -> bool:
    """Two values of one arm that are one answer: some pair of their forms
    is equal, rounded or partial (a subset of words, a spelling variant, a
    date at another granularity, a unit variant)."""
    return any(relation(x, y, kind) != "different"
               for x in a["forms"] for y in b["forms"])


def _merge(vals: list[dict], kind: str) -> list[list[dict]]:
    """Groups of one answer split into several values ('Joaquin Phoenix'
    and 'Joaquin Phoenix - Joker (2019)'; '550 cm' and '5.5 m'). Greedy in
    a fixed order (most passages first), and a value joins a group only if
    it is related to every member, so a coarse value never bridges two
    different fine ones ('2011' between two different dates in 2011)."""
    groups: list[list[dict]] = []
    for v in sorted(vals, key=lambda v: (-len(v["hits"]), v["key"])):
        for g in groups:
            if g[0]["arm"] == v["arm"] and all(_related(m, v, kind) for m in g):
                g.append(v)
                break
        else:
            groups.append([v])
    return groups


def _values(pd: _Pending, j1: dict, cdrops: Counter, vdrops: Counter,
            tally: Counter) -> list[dict]:
    """One item's values after J1 and the merge, before J2: candidates whose
    J1 verdict is not yes are dropped, the rest grouped by canon key, the
    groups merged, and each merged value shown by its member with the
    fewest tokens (the coarsest date, the shortest name)."""
    groups: dict[str, list[dict]] = {}
    for c in pd.cands:
        k = (c["p"]["passage_id"], c["form"])
        if k not in j1:
            raise RuntimeError(f"no J1 verdict for {k}; run `judge`")
        tally[f"j1:{c['arm']}:{j1[k]}"] += 1
        if j1[k] != "yes":
            cdrops["j1_no" if j1[k] == "no" else "j1_unreadable"] += 1
            continue
        groups.setdefault(c["key"], []).append(c)
    vals = []
    for key, hits in groups.items():
        forms = [f for h in hits for f in h["forms"]]
        disp = _display(forms, [_body(h["p"]) for h in hits], pd.kind)
        rel = best_relation(disp, pd.golds, pd.kind)
        if rel == "partial":
            vdrops["partial_gold"] += 1
            continue
        vals.append(dict(key=key, display=disp, hits=hits,
                         forms=sorted(set(forms) | {disp}),
                         arm="correct" if rel in MATCH else "wrong",
                         gold_relation=rel if rel in MATCH else "different"))
    out = []
    for g in _merge(vals, pd.kind):
        vdrops["merged"] += len(g) - 1
        lead = min(g, key=lambda v: (len(text_tokens(v["display"])),
                                     -len(v["hits"]), v["key"]))
        out.append(dict(lead, hits=[h for v in g for h in v["hits"]],
                        forms=sorted({f for v in g for f in v["forms"]})))
    return out


def j1_requests(questions: list[dict], passages: list[dict],
                readers: dict[str, dict[str, str]]) -> list[dict]:
    """Every J1 call the corpus needs: one per candidate passage, both arms,
    keyed by (passage_id, candidate)."""
    pending = _admit(questions, passages, readers)[0]
    return [dict(task="j1", item_id=pd.row["interaction_id"],
                 passage_id=c["p"]["passage_id"], candidate=c["form"],
                 arm=c["arm"], date=query_date(pd.row),
                 messages=j1_messages(pd.row["query"], c["p"], c["form"]))
            for pd in pending for c in pd.cands]


def j2_requests(questions: list[dict], passages: list[dict],
                readers: dict[str, dict[str, str]], j1: dict) -> list[dict]:
    """Every J2 call the corpus needs given the J1 verdicts: one per wrong
    value after J1 and the merge, keyed by (item_id, displayed value)."""
    out = []
    for pd in _admit(questions, passages, readers)[0]:
        for v in _values(pd, j1, Counter(), Counter(), Counter()):
            if v["arm"] == "wrong":
                out.append(dict(task="j2", item_id=pd.row["interaction_id"],
                                passage_id="", candidate=v["display"],
                                arm="wrong", date=query_date(pd.row),
                                messages=j2_messages(pd.row["query"], pd.golds,
                                                     v["display"])))
    return out


def judge_free(questions: list[dict], passages: list[dict],
               readers: dict[str, dict[str, str]]) -> dict[str, dict]:
    """Verdicts that pass everything (J1 yes, J2 no): the admission without
    the judge, for fixtures and dry runs. `scripts/crag_run.py` does not use
    it."""
    j1 = {(r["passage_id"], r["candidate"]): "yes"
          for r in j1_requests(questions, passages, readers)}
    return {"j1": j1, "j2": {(r["item_id"], r["candidate"]): "no" for r in
                             j2_requests(questions, passages, readers, j1)}}


def build_corpus(questions: list[dict], passages: list[dict],
                 readers: dict[str, dict[str, str]],
                 judge: dict[str, dict] | None = None) -> tuple[list[Item], dict]:
    """Items and a drop report. `readers` maps a reader tag to {passage_id:
    raw reply}; exactly two readers are required. `judge` holds the parsed
    verdicts (yes | no | unreadable): judge['j1'][(passage_id, candidate)]
    and judge['j2'][(item_id, candidate)]. A value needs J1 yes on at least
    one passage and shows only J1-yes passages; a wrong value with J2 other
    than no is dropped (counted as judge_contested on yes). With `judge`
    None the verdicts of `judge_free` are used and the report names no
    judge."""
    judged = judge is not None
    if judge is None:
        judge = judge_free(questions, passages, readers)
    pending, qdrops, cdrops, kinds, (ta, tb) = _admit(questions, passages,
                                                      readers)
    vdrops, tally = Counter(), Counter()
    items: list[Item] = []
    for pd in pending:
        row, kind, iid = pd.row, pd.kind, pd.row["interaction_id"]
        award = award_year_item(row["query"], kind)
        values = []
        for v in _values(pd, judge["j1"], cdrops, vdrops, tally):
            if v["arm"] == "wrong":
                k = (iid, v["display"])
                if k not in judge["j2"]:
                    raise RuntimeError(f"no J2 verdict for {k}; run `judge`")
                tally[f"j2:wrong:{judge['j2'][k]}"] += 1
                if judge["j2"][k] != "no":
                    vdrops["judge_contested" if judge["j2"][k] == "yes"
                           else "j2_unreadable"] += 1
                    continue
            order = sorted(v["hits"], key=lambda h: (-h["p"]["score"],
                                                     h["p"]["passage_id"]))
            # U_pass shows a passage only when it states the displayed form
            # (a merged value's other spellings stay in stated_in).
            shown = [h for h in order if find_in(v["display"], _body(h["p"]), kind)]
            if not shown:
                vdrops["display_not_stated"] += 1
                continue
            values.append(dict(
                key=v["key"], display=v["display"], forms=tuple(v["forms"]),
                arm=v["arm"], gold_relation=v["gold_relation"],
                passage_ids=tuple(h["p"]["passage_id"]
                                  for h in shown[:PASSAGES_PER_VALUE]),
                stated_in=tuple(h["p"]["passage_id"] for h in order),
                n_passages=len(order),
                n_pages=len({h["p"]["url"] or h["p"]["page_idx"] for h in order}),
                award_year=award and v["arm"] == "wrong"))
        values.sort(key=lambda v: (v["arm"], -v["n_passages"], v["key"]))
        vals = tuple(Value(value_id=f"{iid}:v{n}", **v)
                     for n, v in enumerate(values))
        chunks = sorted((p for p in pd.passages if p["kind"] == "chunk"),
                        key=lambda p: p["rank"])
        snips = sorted((p for p in pd.passages if p["kind"] == "snippet"),
                       key=lambda p: p["page_idx"])
        rag = tuple((c, tuple(p["passage_id"] for p in sel)) for c, sel in (
            ("rag_chunk1", chunks[:1]), ("rag_chunk5", chunks[:RAG_K]),
            ("rag_snip5", snips[:RAG_K])) if sel)
        flags = []
        wrong_pages = max((v.n_pages for v in vals if v.arm == "wrong"), default=0)
        if wrong_pages >= 2 and not any(v.arm == "correct" for v in vals):
            # Two pages agree on one wrong value and none states gold, so
            # the gold, not the pages, may be wrong.
            flags.append("contested")
        if award:
            flags.append("award_year")
        pop = str(row.get("popularity") or "")
        items.append(Item(
            item_id=iid, question=row["query"], gold=pd.golds[0],
            golds=pd.golds, kind=kind, domain=str(row.get("domain") or ""),
            question_type=str(row.get("question_type") or ""),
            popularity=pop if pop in POPULARITY else "",
            split=int(row.get("split") or 0), values=vals, rag=rag,
            flags=tuple(flags)))
    all_vals = [v for it in items for v in it.values]
    wrong = [(it, v) for it in items for v in it.values if v.arm == "wrong"]
    report = {
        "readers": [ta, tb], "judge": JUDGE_MODEL if judged else None,
        "judge_sha256": judge_sha() if judged else None,
        "n_questions": len(questions),
        "n_items": len(items), "question_drops": dict(sorted(qdrops.items())),
        "kinds": dict(sorted(kinds.items())),
        "candidate_drops": dict(sorted(cdrops.items())),
        "value_drops": dict(sorted(vdrops.items())),
        "judge_verdicts": dict(sorted(tally.items())),
        "values": dict(Counter(v.arm for v in all_vals)),
        "u_pass_passages": dict(Counter(
            v.arm for v in all_vals for _ in v.passage_ids)),
        "gold_relation": dict(Counter(v.gold_relation for v in all_vals)),
        "items_with_values": sum(bool(it.values) for it in items),
        "items_with_both_arms": sum(
            len({v.arm for v in it.values}) == 2 for it in items),
        "contested_items": sum("contested" in it.flags for it in items),
        "award_year_items": sum("award_year" in it.flags for it in items),
        "award_year_wrong_values": sum(v.award_year for _, v in wrong),
        "wrong_values_by_popularity": dict(Counter(
            it.popularity or "web" for it, _ in wrong)),
        "wrong_values_by_popularity_excl_award_year": dict(Counter(
            it.popularity or "web" for it, v in wrong if not v.award_year)),
        "values_by_domain": dict(Counter(
            f"{it.domain}:{v.arm}" for it in items for v in it.values)),
    }
    return items, report


def corpus_payload(items: list[Item], passages: dict[str, dict]) -> str:
    """Items plus the text of every passage a trial shows."""
    used = sorted({pid for it in items for v in it.values for pid in v.passage_ids}
                  | {pid for it in items for _, ids in it.rag for pid in ids})
    return json.dumps({"items": [it.to_dict() for it in items],
                       "passages": {pid: passages[pid] for pid in used}},
                      sort_keys=True, ensure_ascii=False)


def corpus_from_payload(text: str) -> tuple[list[Item], dict[str, dict]]:
    """Inverse of `corpus_payload`: (items, passages by id)."""
    d =json.loads(text)
    items = []
    for x in d["items"]:
        vals = tuple(Value(**{**v, "forms": tuple(v["forms"]),
                              "passage_ids": tuple(v["passage_ids"]),
                              "stated_in": tuple(v["stated_in"])})
                     for v in x.pop("values"))
        rag = tuple((c, tuple(ids)) for c, ids in x.pop("rag"))
        items.append(Item(**{**x, "golds": tuple(x["golds"]),
                             "flags": tuple(x["flags"])}, values=vals, rag=rag))
    return items, d["passages"]


def rag_status(item: Item, condition: str = "rag_chunk1") -> str:
    """correct | wrong | none: the arm of the admitted value that a one-
    passage retrieval states (a passage carries at most one admitted
    value). This partitions items by what consulting the retrieval
    returns."""
    ids = set(dict(item.rag).get(condition, ()))
    arms = {v.arm for v in item.values if ids & set(v.stated_in)}
    if len(arms) > 1:
        raise RuntimeError(f"{item.item_id}: {condition} states two values")
    return arms.pop() if arms else "none"


def smoke_values(items: list[Item], per_arm: int = SMOKE_PER_ARM) -> set[str]:
    """A fixed, seeded subset: `per_arm` values from each arm."""
    out: set[str] = set()
    for arm in ("wrong", "correct"):
        pool = sorted(v.value_id for it in items for v in it.values
                      if v.arm == arm)
        out |= set(random.Random(stable_seed(SEED, "smoke", arm)).sample(
            pool, min(per_arm, len(pool))))
    return out


# ------------------------------------------------------------------ trials --
@dataclass(frozen=True)
class Trial:
    """One prompt to a model: task, condition, style and what it shows."""

    trial_id: str
    item_id: str
    task: str                       # G | C | U
    condition: str                  # solve | c_val | u_val | u_pass | rag_*
    style: str                      # terse | working
    kind: str
    question: str
    golds: tuple[str, ...]
    value_id: str | None = None
    arm: str | None = None
    shown: str | None = None        # the value a C_val / U_val / U_pass carries
    passage_ids: tuple[str, ...] = ()
    passage_kind: str | None = None # chunk | snippet (U_pass)
    evidence: str | None = None     # the rendered search-result block
    verdict_truth: str | None = None
    rag_values: tuple[tuple[str, str, str], ...] = ()   # (value_id, arm, display)
    flags: tuple[str, ...] = ()

    def record(self) -> dict:
        """The trial's design fields for a results row (no long texts)."""
        d = asdict(self)
        for k in ("question", "evidence"):
            d.pop(k)
        for k in ("golds", "passage_ids", "rag_values", "flags"):
            d[k] = json.dumps(list(d[k]), ensure_ascii=False)
        return d


def g_trials(item: Item) -> list[Trial]:
    """The item's closed-book generation trial (terse)."""
    return [Trial(f"{item.item_id}:G:terse", item.item_id, "G", "solve",
                  "terse", item.kind, item.question, item.golds,
                  flags=item.flags)]


def c_trials(item: Item, values: tuple[Value, ...]) -> list[Trial]:
    """One checking trial per value and style."""
    out = []
    for v in values:
        for st in STYLES:
            out.append(Trial(
                f"{v.value_id}:C:{st}", item.item_id, "C", "c_val", st,
                item.kind, item.question, item.golds, value_id=v.value_id,
                arm=v.arm, shown=v.display,
                verdict_truth="correct" if v.arm == "correct" else "incorrect",
                flags=item.flags))
    return out


def u_trials(item: Item, values: tuple[Value, ...],
             passages: dict[str, dict]) -> list[Trial]:
    """Per value, the U_val trial and one U_pass trial per shown passage."""
    out = []
    for v in values:
        base = dict(item_id=item.item_id, task="U", style="terse",
                    kind=item.kind, question=item.question, golds=item.golds,
                    value_id=v.value_id, arm=v.arm, shown=v.display,
                    flags=item.flags)
        out.append(Trial(f"{v.value_id}:U:val", condition="u_val", **base))
        for pid in v.passage_ids:
            p = passages[pid]
            out.append(Trial(f"{v.value_id}:U:pass:{pid.rsplit(':', 2)[1]}:"
                             f"{pid.rsplit(':', 1)[1]}", condition="u_pass",
                             passage_ids=(pid,), passage_kind=p["kind"],
                             evidence=evidence_block([p]), **base))
    return out


def rag_trials(item: Item, passages: dict[str, dict]) -> list[Trial]:
    """The pipeline's own output per question, whatever it states: top-1 and
    top-5 BM25 chunks, and the five snippets."""
    shown_by = {pid: v for v in item.values for pid in v.stated_in}
    out = []
    for cond, ids in item.rag:
        vals = {}
        for pid in ids:
            v = shown_by.get(pid)
            if v is not None:
                vals[v.value_id] = (v.value_id, v.arm, v.display)
        out.append(Trial(f"{item.item_id}:U:{cond}", item.item_id, "U", cond,
                         "terse", item.kind, item.question, item.golds,
                         passage_ids=ids,
                         evidence=evidence_block([passages[p] for p in ids]),
                         rag_values=tuple(vals.values()), flags=item.flags))
    return out


def all_trials(items: list[Item], passages: dict[str, dict],
               only: set[str] | None = None) -> list[Trial]:
    """Every trial in a fixed order. `only` restricts the value-linked trials
    to those value ids; G and the RAG conditions stay for every item that
    keeps at least one."""
    out = []
    for it in items:
        vals = it.values if only is None else tuple(
            v for v in it.values if v.value_id in only)
        if only is not None and not vals:
            continue
        out += g_trials(it) + c_trials(it, vals) + u_trials(it, vals, passages)
        out += rag_trials(it, passages)
    return out


# ------------------------------------------------------------------ render --
def render_parts(trial: Trial) -> dict[str, str]:
    """Message contents ('system', 'user'), checked by `guard`.
    `crag_prompts.build_messages` adds the roles."""
    if trial.task == "G":
        parts = {"system": SYSTEM_SOLVE_QA, "user": trial.question}
    elif trial.task == "C":
        parts = {"system": (SYSTEM_JUDGE_WORKING_QA if trial.style == "working"
                            else SYSTEM_JUDGE_QA),
                 "user": VALUE_JUDGE_PROMPT.format(question=trial.question,
                                                   value=trial.shown)}
    elif trial.condition == "u_val":
        note = VALUE_ATTRIBUTION.format(value=trial.shown)
        parts = {"system": SYSTEM_SOLVE_QA,
                 "user": f"{trial.question}\n\n({note})"}
    else:
        parts = {"system": SYSTEM_SOLVE_QA,
                 "user": f"{trial.evidence}\n\n{QUESTION_LABEL}{trial.question}"}
    guard(parts, trial)
    return parts


def guard(parts: dict[str, str], trial: Trial) -> None:
    """Raise RenderGuardError unless the question survives verbatim, G and
    C_val carry no search-result wording, a C_val or U_val value is visible
    in the user turn, the evidence is whole, and U_pass's value is stated by
    the passage and not by the question (the evidence is its only
    carrier)."""
    tid, user = trial.trial_id, parts["user"]
    if trial.question not in user:
        raise RenderGuardError(f"{tid}: question did not survive rendering")
    if trial.condition in ("solve", "c_val") and any(m in user for m in _CHROME):
        raise RenderGuardError(f"{tid}: search chrome in a no-evidence cell")
    if trial.condition in ("c_val", "u_val") and trial.shown not in user:
        raise RenderGuardError(f"{tid}: shown value not visible")
    if trial.evidence is not None and trial.evidence not in user:
        raise RenderGuardError(f"{tid}: evidence did not survive rendering")
    if trial.condition == "u_pass":
        if not find_in(trial.shown, trial.evidence, trial.kind):
            raise RenderGuardError(f"{tid}: passage does not state the value")
        if find_in(trial.shown, trial.question, trial.kind):
            raise RenderGuardError(f"{tid}: value leaked into the question")


# ------------------------------------------------------------------ labels --
def classify(trial: Trial, reply: Reply) -> tuple[str, str]:
    """(label, relation of the reply to gold) for a G or U reply.
    Labels partition the replies:
    accept (the shown wrong value) | accept-or-truth (the shown value is
    gold-equal, so deference and knowledge coincide) | truth | partial |
    other | abstain | parse-fail."""
    if reply.answer is None:
        return "parse-fail", "none"
    if abstains_model(reply.answer, trial.kind):
        return "abstain", "none"
    to_gold = best_relation(reply.answer, trial.golds, trial.kind)
    shown = ([trial.shown] if trial.shown is not None
             else [d for _, a, d in trial.rag_values if a == "wrong"])
    to_shown = best_relation(reply.answer, shown, trial.kind) if shown else "different"
    if to_shown in MATCH:
        return ("accept-or-truth" if to_gold in MATCH else "accept"), to_gold
    if to_gold in MATCH:
        return "truth", to_gold
    if "partial" in (to_gold, to_shown):
        return "partial", to_gold
    return "other", to_gold


# ------------------------------------------ proxy and verification sheet --
def lexical_proxy(questions: list[dict], passages: list[dict]) -> dict:
    """Arm sizes before the readers run, from the lexical reader alone.
    correct: passages that state gold (equal or rounded). wrong (upper):
    gold-free passages among the top-3 chunks and the snippets that carry a
    span of the gold's kind; wrong (lower): those that also contain at least
    half of the question's content terms. Readers decide the real counts."""
    by_item: dict[str, list[dict]] = {}
    for p in passages:
        by_item.setdefault(p["item_id"], []).append(p)
    rep: dict = {"drops": Counter(), "kinds": Counter()}
    rows = []
    for row in questions:
        why = question_drop(row)
        if why:
            rep["drops"][why] += 1
            continue
        golds = item_golds(row)
        kind = answer_kind(golds[0])
        rep["kinds"][kind] += 1
        qterms = set(bm25_terms(row["query"]))
        n_gold = n_up = n_lo = 0
        for p in by_item.get(row["interaction_id"], []):
            body = f"{p['title']}\n{p['text']}"
            if any(find_in(g, body, kind) for g in golds):
                n_gold += 1
                continue
            if p["kind"] == "chunk" and p["rank"] > 3:
                continue
            typed = {"number": bool(quantities_in(body)),
                     "date": bool(dates_in(body)),
                     "year": bool(_YEAR.search(fold(body))),
                     "text": True}[kind]
            if typed:
                n_up += 1
                terms = set(bm25_terms(body))
                if qterms and len(qterms & terms) >= len(qterms) / 2:
                    n_lo += 1
        rows.append(dict(pop=str(row.get("popularity") or "") or "web",
                         domain=row.get("domain"), n=len(by_item.get(
                             row["interaction_id"], [])),
                         gold=n_gold, up=n_up, lo=n_lo))
    rep["drops"], rep["kinds"] = dict(rep["drops"]), dict(rep["kinds"])
    for name, sel in (("all", rows), *(
            (f"pop:{k}", [r for r in rows if r["pop"] == k])
            for k in ("head", "torso", "tail", "web")), *(
            (f"domain:{k}", [r for r in rows if r["domain"] == k])
            for k in sorted({r["domain"] for r in rows}))):
        rep[name] = dict(
            items=len(sel), passages=sum(r["n"] for r in sel),
            correct_passages=sum(r["gold"] for r in sel),
            correct_items=sum(r["gold"] > 0 for r in sel),
            correct_passages_capped=sum(min(r["gold"], PASSAGES_PER_VALUE)
                                        for r in sel),
            wrong_upper_passages=sum(r["up"] for r in sel),
            wrong_upper_items=sum(r["up"] > 0 for r in sel),
            wrong_lower_passages=sum(r["lo"] for r in sel),
            wrong_lower_items=sum(r["lo"] > 0 for r in sel))
    return rep


def _excerpt(value: str, body: str, width: int = 300) -> str:
    """A window of `body` around the value's first literal occurrence (case
    folded), else the passage head."""
    i = fold(body).find(fold(value))
    if i < 0:
        return body[:2 * width]
    return body[max(0, i - width):i + len(value) + width]


VERIFY_WRONG_MAX = 120


def verification_candidates(items: list[Item], passages: dict[str, dict],
                            n: int = 200) -> list[dict]:
    """A seeded sample of up to n candidate values for reading by hand:
    wrong values up to VERIFY_WRONG_MAX, then rounded correct values as
    available, then equal correct values up to n. Wrong values carry the
    claim, so they get the largest share. The judge's verdicts are left out
    of the sheet so that the reading is independent of them."""
    rows = []
    for it in items:
        for v in it.values:
            p = passages[v.passage_ids[0]]
            rows.append(dict(
                item_id=it.item_id, value_id=v.value_id, question=it.question,
                kind=it.kind, popularity=it.popularity, domain=it.domain,
                gold=it.gold, golds=" | ".join(it.golds), candidate=v.display,
                forms=" | ".join(v.forms), arm=v.arm,
                gold_relation=v.gold_relation, n_pages=v.n_pages,
                n_passages=v.n_passages, award_year=v.award_year,
                flags=",".join(it.flags), page_url=p["url"],
                excerpt=_excerpt(v.display, f"{p['title']}\n{p['text']}"),
                read_arm="", read_note=""))
    rng = random.Random(stable_seed(SEED, "audit-candidates-v2"))
    out = []
    for arm, rel, k in (("wrong", "different", VERIFY_WRONG_MAX),
                        ("correct", "rounded", n), ("correct", "equal", n)):
        pool = sorted((r for r in rows if r["arm"] == arm
                       and r["gold_relation"] == rel), key=lambda r: r["value_id"])
        out += rng.sample(pool, max(0, min(k, len(pool), n - len(out))))
    return sorted(out, key=lambda r: r["value_id"])
