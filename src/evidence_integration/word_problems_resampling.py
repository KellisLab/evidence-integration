"""Number resampling for the word-problem domain.

GSM8K items may be in a model's training data, so on an original item a
correct answer can come from recall. Resampling the free numbers of an item
changes its gold answer, so a remembered answer is wrong on the variant. The
checking and use tasks built from a variant inherit this: a propagated
corruption cannot be spotted by comparison with a remembered answer, and
reference values are displacements from the new gold answer.

The question's wording, entities, story and solution structure are those of
the original item, so a model can still recognize the problem and its method.
Resampling changes the answer, not the method.

The module reuses the parsed step structure, span-edit helpers, `ast`
evaluator and rung availability of `word_problems_tasks`, and every emitted
variant is re-verified by `word_problems_checks.confirm_clean`, which uses a
separate recursive-descent evaluator. Candidates are rejected rather than
repaired whenever the text and the arithmetic could disagree, and every
rejection carries a reason.

Every drawn value is a pure function of (SEED, item id, attempt); sampling uses
the sha256-derived seed of `word_problems_tasks`, never hash().
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from evidence_integration.word_problems_tasks import (REF_RUNGS, TRACE_OK, WordProblemsItem, Rung, _apply_edits, _FINAL_LINE,
                               _format_like, _NUMBER, _num_value, _parse_steps, _replace_numbers,
                               _stable_seed, eval_expr, graded_values, render_trace)
from evidence_integration.word_problems_checks import confirm_clean

SEED = 20260811

# Bounded, deterministic retry: a rejected draw is re-drawn from the same rng
# stream, so the whole search is a pure function of (SEED, item_id). Items
# with a small draw pool repeat draws well before the budget runs out, so for
# them the search is close to exhaustive.
MAX_ATTEMPTS = 256


# --------------------------------------------------- leaf identification

LEAF_STATUSES = (
    "resamplable",              # free operand, one unambiguous numeral in the question
    "derived",                  # equals the result of an earlier step
    "not_in_question",          # free, but its literal is absent from the question
    "ambiguous_in_question",    # free, but its literal appears 2+ times in the question
    "non_positive",             # free and <= 0: no plausibility window exists
    "plural_boundary_one",      # free and == 1: any change crosses "1 egg"/"2 eggs"
    "bound_to_number_word",     # free, but a word in the text also states this value
    "uses_exceed_statements",   # free at 2+ operand positions, stated once in the question
)

ITEM_BLOCKS = (
    "trace_ineligible",             # no parsed step structure at all
    "duplicate_step_results",       # two steps share a result: derived-operand binding undecidable
    "ambiguous_operand_binding",    # an operand is both an earlier result and a question numeral
    "unaccounted_prose_numeral",    # the solution states a quantity its equations never derive
    "no_resamplable_leaf",          # nothing free is safely rewritable
)

# A value can be stated by a word as well as by a numeral, and a numeral-only
# rewrite cannot change the word. Example: "Bruce works 5 hours on Tuesday. On
# Wednesday he works twice the time ... On Thursday he works 2 hours less",
# solved as "2 * 5 = <<2*5=10>>10" and "10 - 2 = <<10-2=8>>8". The value 2
# fills two operand positions with different meanings (the multiplier from
# "twice" and the question's "2"), yet the question contains exactly one "2",
# so the uniqueness test passes. Resampling 2 -> 3 would leave the story
# saying "twice" while the arithmetic triples. A leaf whose value is also
# stated as a word is therefore not resampled.
_NUMBER_WORDS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
    "dozen": 12, "dozens": 12,
    # Multiplier and fraction words state a value just as literally.
    "once": 1, "twice": 2, "thrice": 3, "double": 2, "doubles": 2, "doubled": 2,
    "half": 2, "halves": 2, "halved": 2, "triple": 3, "triples": 3, "tripled": 3,
    "third": 3, "thirds": 3, "quadruple": 4, "quarter": 4, "quarters": 4,
    "fourth": 4, "fourths": 4, "quadrupled": 4,
}
_WORD_TOKEN = re.compile(r"[A-Za-z]+")


def spoken_values(*texts: str) -> frozenset[int]:
    """Values stated by a word anywhere in the given texts. A numeral-only
    rewrite cannot change these, so a leaf sharing a value with one of them is
    not resampled (see the example above _NUMBER_WORDS)."""
    return frozenset(_NUMBER_WORDS[m.group(0).lower()]
                     for text in texts for m in _WORD_TOKEN.finditer(text)
                     if m.group(0).lower() in _NUMBER_WORDS)


def unaccounted_prose_numerals(item: WordProblemsItem) -> tuple[int, ...]:
    """Numerals the solution states outside every step span and the '#### N'
    marker that are neither a question numeral nor a step result.

    Such a numeral is a quantity the equations never derive, usually the
    result of arithmetic done in prose without a <<...>> label. Example: "...has
    14 red squares, 4 more blue than red, 6 more green than blue", whose
    solution labels only "14+4=<<14+4=18>>18 blue squares" and then states
    "the comforter has 24 green squares" with no equation. 24 is a step
    operand, so the chain re-derives, but nothing ties 24 to 18 + 6, and
    resampling would hold 24 fixed while the blue count moves. The eligibility
    rule in `word_problems_tasks` counts '=' signs and does not see this.

    Question numerals and step results are exempt because their meaning is
    known: the first are rewritten with the question, the second are carried
    by the substitution map."""
    text = item.raw_answer.strip()
    marker = _FINAL_LINE.search(text)
    covered = [(marker.start(1), marker.end(1))]
    for step in item.steps:
        covered += [step.prose_span, step.ann_span, step.echo_span]
    results = {step.result for step in item.steps}
    out: set[int] = set()
    for match in _NUMBER.finditer(text):
        if any(start < match.end() and match.start() < end for start, end in covered):
            continue
        try:
            value = _num_value(match.group(0))
        except ValueError:
            continue
        if value not in results and not question_numeral_count(item.question, value):
            out.add(value)
    return tuple(sorted(out))


@dataclass(frozen=True)
class LeafSite:
    """One classified operand position. Positions are classified rather than
    values, because one value can fill positions with different meanings."""
    step: int
    position: int
    value: int
    status: str

    @property
    def resamplable(self) -> bool:
        return self.status == "resamplable"


@dataclass(frozen=True)
class LeafReport:
    """Operand classification for one item, and the reason it is blocked, if any."""

    item_id: str
    sites: tuple[LeafSite, ...]
    values: tuple[int, ...]                 # distinct resamplable leaf values, sorted
    block: str | None                       # ITEM_BLOCKS member, or None

    @property
    def usable(self) -> bool:
        return self.block is None

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for site in self.sites:
            counts[site.status] = counts.get(site.status, 0) + 1
        return counts


def question_numeral_count(question: str, value: int) -> int:
    """How many times `value` appears in the question as a whole numeral token.

    `word_problems_tasks._NUMBER` never matches a digit run inside a longer
    one, so '2' does not count an occurrence inside '20'."""
    count = 0
    for match in _NUMBER.finditer(question):
        try:
            if _num_value(match.group(0)) == value:
                count += 1
        except ValueError:                      # malformed grouping: not this value
            continue
    return count


def classify_operands(item: WordProblemsItem) -> LeafReport:
    """Classify every operand position of every step.

    An operand in step k is a leaf if it is not the result of any earlier
    step. A leaf is resamplable only if its literal appears exactly once in
    the question, so rewriting the question cannot change the wrong
    occurrence, and it passes the further tests listed in LEAF_STATUSES. An
    operand that is both an earlier result and a question numeral cannot be
    resolved, and the item is blocked.

    A free operand that happens to equal an earlier step's result is
    classified as derived. That keeps the arithmetic consistent but may
    misread the story. Duplicate step results, where this would matter most,
    block the item."""
    if not item.trace_eligible:
        return LeafReport(item.item_id, (), (), "trace_ineligible")
    results = [step.result for step in item.steps]
    if len(set(results)) != len(results):
        return LeafReport(item.item_id, (), (), "duplicate_step_results")

    spoken = spoken_values(item.question, item.raw_answer)
    free_uses = Counter(value for step in item.steps for value in step.operands
                        if value not in set(results[:step.index]))
    sites: list[LeafSite] = []
    ambiguous_binding = False
    for step in item.steps:
        earlier = set(results[:step.index])
        for position, value in enumerate(step.operands):
            occurrences = question_numeral_count(item.question, value)
            if value in earlier:
                status = "derived"
                if occurrences:
                    ambiguous_binding = True
            elif value <= 0:
                status = "non_positive"
            elif value == 1:
                status = "plural_boundary_one"
            elif value in spoken:
                status = "bound_to_number_word"
            elif occurrences == 0:
                status = "not_in_question"
            elif occurrences > 1:
                status = "ambiguous_in_question"
            elif free_uses[value] > 1:
                # The solution uses this value at more free positions than the
                # question states it, so at least one use refers to something
                # the question never wrote as a numeral, and which one cannot
                # be told. Example: "recharges 1 percentage-point per 3
                # minutes ... the phone is at 60% charged", solved as
                # "100-60=40", "40*3=120 minutes", "120/60=2 hours". The last
                # 60 is minutes per hour, which only coincides with "60%";
                # resampling both would turn 120/60 into 640/20 and the answer
                # would no longer be in hours. A single stated quantity reused
                # downstream looks the same, so it is not resampled either.
                status = "uses_exceed_statements"
            else:
                status = "resamplable"
            sites.append(LeafSite(step.index, position, value, status))

    values = tuple(sorted({s.value for s in sites if s.resamplable}))
    block = ("ambiguous_operand_binding" if ambiguous_binding
             else "unaccounted_prose_numeral" if unaccounted_prose_numerals(item)
             else None if values else "no_resamplable_leaf")
    return LeafReport(item.item_id, tuple(sites), values, block)


# --------------------------------------------------- plausibility window

# Window rule: a resampled leaf keeps its digit count, stays a positive
# integer, never becomes 1 and is never drawn from 1 (crossing the "1 egg" /
# "2 eggs" boundary needs a word change, and only numerals are rewritten),
# and, when PRESERVE_ROUNDNESS is on, keeps its trailing zeros.
#
# The digit count keeps the story's scale: a "$80,000 house" may become
# "$40,000" but not "$7". Trailing zeros keep round prices and counts round,
# so "$80,000" does not become "$43,917". Both rules shrink the draw pool, to
# at least 7 candidates for any leaf value of 2 or more.
PRESERVE_ROUNDNESS = True


def plausibility_window(value: int, *, preserve_roundness: bool = PRESERVE_ROUNDNESS
                        ) -> tuple[int, ...]:
    """Candidate replacements for one leaf, ascending. Empty when value <= 1
    (see the window rule above)."""
    if value <= 1:
        return ()
    digits = len(str(value))
    low = 2 if digits == 1 else 10 ** (digits - 1)
    high = 10 ** digits - 1
    stride = 1
    if preserve_roundness:
        trailing = len(str(value)) - len(str(value).rstrip("0"))
        stride = 10 ** trailing
    return tuple(v for v in range(low, high + 1) if v % stride == 0 and v != value)


# ---------------------------------------------------------- the resampler

REJECTIONS = (
    "non_integer_step_result",      # substituted chain leaves the integers
    "non_positive_step_result",     # ... or the positive integers
    "plural_boundary_crossed",      # a changed value crosses the 1 <-> many boundary
    "substitution_not_a_function",  # one old value would need two different new values
    "substitution_not_injective",   # two distinct quantities would collide on one numeral
    "rung_availability_lost",       # a reference rung available on the original would be lost
    "gold_unchanged",               # the original answer would still be right
    "unsafe_numeral_context",       # decimal / clock time / ordinal suffix at a rewrite site
    "not_numeral_only_diff",        # the rewrite would have to change a word
    "stale_question_reference",     # a changed value survives, unrewritten, in the question
    "new_value_collides_in_question",   # the drawn value already occurs in the question
    "reparse_failed",               # the rewritten answer no longer parses as a clean trace
    "independent_confirmation_failed",  # word_problems_checks rejects the rewritten trace
    "duplicate_variant",            # this substitution was already emitted for this item
)


class _Reject(RuntimeError):
    """Raised when a candidate fails a check. Carries the reason (a REJECTIONS
    member), from which the yield tables are counted."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Resampled:
    """One resampled variant, with its parent item and the substitution that
    produced it."""
    item: WordProblemsItem
    parent_id: str
    substitution: tuple[tuple[int, int], ...]       # leaf old -> new (the drawn values)
    derived_shift: tuple[tuple[int, int], ...]      # step result old -> new (their consequences)
    parent_gold: int
    rungs_before: tuple[str, ...]
    rungs_after: tuple[str, ...]
    prose_rewrites: int                             # numerals rewritten outside the step spans
    attempt: int
    resampled: bool = True

    @property
    def gold(self) -> int:
        return self.item.gold

    @property
    def rungs_gained(self) -> tuple[str, ...]:
        return tuple(r for r in self.rungs_after if r not in self.rungs_before)

    @property
    def rungs_lost(self) -> tuple[str, ...]:
        return tuple(r for r in self.rungs_before if r not in self.rungs_after)

    def to_record(self) -> dict:
        """jsonl record readable by `word_problems_tasks.load_items`, with the
        parent id, substitution and seed as extra keys the loader ignores."""
        return {
            "id": self.item.item_id, "source": self.item.source,
            "question": self.item.question, "answer": self.item.raw_answer,
            "resampled": True, "parent_id": self.parent_id, "parent_gold": self.parent_gold,
            "substitution": {str(old): new for old, new in self.substitution},
            "derived_shift": {str(old): new for old, new in self.derived_shift},
            "rungs_before": list(self.rungs_before), "rungs_after": list(self.rungs_after),
            "prose_rewrites": self.prose_rewrites, "seed": SEED, "attempt": self.attempt,
        }


@dataclass(frozen=True)
class ItemOutcome:
    """Per-item resampling record: what came out, and why the rest did not."""
    item_id: str
    leaves: LeafReport
    variants: tuple[Resampled, ...]
    rejections: tuple[str, ...]                     # one reason per failed attempt

    @property
    def resampled(self) -> bool:
        return bool(self.variants)


def resample_item(item: WordProblemsItem, *, seed: int = SEED, n_variants: int = 1,
                  max_attempts: int = MAX_ATTEMPTS, rungs: tuple[Rung, ...] = REF_RUNGS,
                  require_rung_parity: bool = True,
                  preserve_roundness: bool = PRESERVE_ROUNDNESS) -> ItemOutcome:
    """Resample one item's free numbers, deterministically.

    Draws a new value for every resamplable leaf, re-derives the step chain
    with `eval_expr`, rewrites the question numerals, the step spans (prose
    equation, <<...>> label, echoed result) and the final answer, and keeps
    the variant only if it passes every check including `confirm_clean`.
    `require_rung_parity` rejects a variant on which any reference rung
    available for the original item is unavailable."""
    leaves = classify_operands(item)
    if not leaves.usable:
        return ItemOutcome(item.item_id, leaves, (), ())
    windows = {v: plausibility_window(v, preserve_roundness=preserve_roundness)
               for v in leaves.values}
    rng = random.Random(_stable_seed(seed, item.item_id))
    variants: list[Resampled] = []
    rejections: list[str] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for attempt in range(1, max_attempts + 1):
        if len(variants) >= n_variants:
            break
        draw = tuple((v, rng.choice(windows[v])) for v in leaves.values)
        if draw in seen:
            rejections.append("duplicate_variant")
            continue
        seen.add(draw)
        try:
            variants.append(_build_variant(item, dict(draw), attempt, rungs,
                                           require_rung_parity))
        except _Reject as rejected:
            rejections.append(rejected.reason)
    return ItemOutcome(item.item_id, leaves, tuple(variants), tuple(rejections))


def _build_variant(item: WordProblemsItem, leaf_new: dict[int, int], attempt: int,
                   rungs: tuple[Rung, ...], require_rung_parity: bool) -> Resampled:
    """Build one candidate or raise _Reject with the reason. A failed check
    rejects the candidate; nothing is repaired, so text and arithmetic agree."""
    new_results, new_operands = _rederive(item, leaf_new)
    implied = _implied_substitution(item, leaf_new, new_results, new_operands)
    subst = {old: new for old, new in implied.items() if old != new}
    for old, new in subst.items():
        if (old == 1) != (new == 1):            # "1 egg" <-> "2 eggs" needs a word change
            raise _Reject("plural_boundary_crossed")

    new_gold = new_results[item.steps[-1].index]
    if new_gold == item.gold:
        raise _Reject("gold_unchanged")         # the gold answer must change
    before, _ = graded_values(item.gold, rungs)
    after, _ = graded_values(new_gold, rungs)
    if require_rung_parity and set(before) - set(after):
        raise _Reject("rung_availability_lost")

    question = _rewrite_question(item, leaf_new)
    new_answer, prose_rewrites = _rewrite_answer(item, new_results, new_operands,
                                                 new_gold, subst)
    if not (_numeral_only_diff(item.question, question)
            and _numeral_only_diff(item.raw_answer.strip(), new_answer)):
        raise _Reject("not_numeral_only_diff")
    if any(question_numeral_count(question, old) for old in subst):
        raise _Reject("stale_question_reference")

    steps, status = _parse_steps(new_answer)
    if status != TRACE_OK or [s.result for s in steps] != [new_results[s.index]
                                                           for s in item.steps]:
        raise _Reject("reparse_failed")
    new_item = WordProblemsItem(f"{item.item_id}:r{attempt}", f"{item.source}#resample:{attempt}",
                        question, new_gold, new_answer, steps, status)
    if not confirm_clean(new_item.trace(), gold=new_gold).ok:
        raise _Reject("independent_confirmation_failed")

    derived = tuple(sorted((s.result, new_results[s.index]) for s in item.steps
                           if new_results[s.index] != s.result))
    return Resampled(new_item, item.item_id, tuple(sorted(leaf_new.items())), derived,
                     item.gold, tuple(before), tuple(after), prose_rewrites, attempt)


def _rederive(item: WordProblemsItem, leaf_new: dict[int, int]
              ) -> tuple[dict[int, int], dict[int, tuple[int, ...]]]:
    """Re-evaluate every step under the substitution, in order.

    Derived operands take the new result of the step that produced them (step
    results are distinct, since classify_operands blocks the item otherwise,
    so the producer is unique). Resampled leaves take their drawn value and
    every other operand keeps its value. Evaluation uses `eval_expr`."""
    producer = {step.result: step.index for step in item.steps}
    new_results: dict[int, int] = {}
    new_operands: dict[int, tuple[int, ...]] = {}
    for step in item.steps:
        operands = []
        for value in step.operands:
            source = producer.get(value)
            if source is not None and source < step.index:
                operands.append(new_results[source])
            else:
                operands.append(leaf_new.get(value, value))
        operands = tuple(operands)
        try:
            result = eval_expr(_replace_numbers(step.expr, operands))
        except (ValueError, SyntaxError, ZeroDivisionError):
            raise _Reject("non_integer_step_result") from None
        if result <= 0:
            raise _Reject("non_positive_step_result")
        new_results[step.index] = result
        new_operands[step.index] = operands
    return new_results, new_operands


def _implied_substitution(item: WordProblemsItem, leaf_new: dict[int, int], new_results: dict[int, int],
                          new_operands: dict[int, tuple[int, ...]]) -> dict[int, int]:
    """The old -> new map the text rewrite applies.

    The rewrite is by value (every occurrence of a changed number becomes the
    new number), so the map must be a function and injective. A value can be
    fixed at one step and derived at a later one (not a function), and two
    distinct quantities can land on the same numeral (not injective, merging
    two quantities the story keeps apart). Both cases are rejected."""
    implied: dict[int, int] = {}

    def bind(old: int, new: int) -> bool:
        return implied.setdefault(old, new) == new

    for step in item.steps:
        for value, new_value in zip(step.operands, new_operands[step.index]):
            if not bind(value, new_value):
                raise _Reject("substitution_not_a_function")
    for step in item.steps:
        if not bind(step.result, new_results[step.index]):
            raise _Reject("substitution_not_a_function")
    for value, new_value in leaf_new.items():
        if not bind(value, new_value):
            raise _Reject("substitution_not_a_function")
    if len(set(implied.values())) != len(implied):
        raise _Reject("substitution_not_injective")
    return implied


# ------------------------------------------------------------ span rewriting

_ORDINAL_SUFFIXES = ("st", "nd", "rd", "th")


def _unsafe_context(text: str, start: int, end: int) -> bool:
    """True where a numeral cannot be swapped without changing a word or an
    unmodelled quantity: part of a decimal ('$2.50' -> '$7.50' rescales), a
    clock time ('3:30'), or an ordinal ('2nd' -> '7nd')."""
    before, after = text[start - 1:start], text[end:end + 1]
    if before in (".", ":") and start >= 2 and text[start - 2].isdigit():
        return True
    if after in (".", ":") and end + 1 <= len(text) - 1 and text[end + 1].isdigit():
        return True
    return text[end:end + 2].lower() in _ORDINAL_SUFFIXES


def _rewrite_question(item: WordProblemsItem, leaf_new: dict[int, int]) -> str:
    """Rewrite exactly the resampled leaves' numerals in the question.

    Each resampled leaf occurs exactly once as a numeral in the question
    (classify_operands requires it). The drawn value must not already occur in
    the question, or the rewritten question would use one numeral for two
    quantities."""
    edits: list[tuple[int, int, str]] = []
    for match in _NUMBER.finditer(item.question):
        try:
            value = _num_value(match.group(0))
        except ValueError:
            continue
        if value not in leaf_new:
            continue
        if _unsafe_context(item.question, match.start(), match.end()):
            raise _Reject("unsafe_numeral_context")
        edits.append((match.start(), match.end(),
                      _format_like(match.group(0), leaf_new[value])))
    if len(edits) != len(leaf_new):
        raise _Reject("stale_question_reference")   # a leaf's occurrence was not found
    question = _apply_edits(item.question, edits)
    for new_value in leaf_new.values():
        if question_numeral_count(question, new_value) != 1:
            raise _Reject("new_value_collides_in_question")
    return question


def _rewrite_answer(item: WordProblemsItem, new_results: dict[int, int],
                    new_operands: dict[int, tuple[int, ...]], new_gold: int,
                    subst: dict[int, int]) -> tuple[str, int]:
    """Rewrite the solution text: every step's prose equation, <<...>> label and
    echoed result, the '#### N' marker, and every other numeral that states a
    changed value. Returns the new text and the count of those other numerals.

    GSM8K solutions restate the question's numbers in prose ('If Seattle has
    20 sheep, ...'), and leaving them unchanged would make the narrative
    contradict the arithmetic (the condition `word_problems_tasks._stale_values`
    rejects corruptions for). Every occurrence of a changed value gets the same
    new value."""
    text = item.raw_answer.strip()
    marker = _FINAL_LINE.search(text)
    edits: list[tuple[int, int, str]] = []
    for step in item.steps:
        operands, result = new_operands[step.index], new_results[step.index]
        edits.append((*step.ann_span, f"<<{_replace_numbers(step.expr, operands)}={result}>>"))
        edits.append((*step.echo_span, _format_like(text[slice(*step.echo_span)], result)))
        edits.append((*step.prose_span,
                      _replace_numbers(text[slice(*step.prose_span)], operands)))
        if _unsafe_context(text, *step.echo_span):
            raise _Reject("unsafe_numeral_context")
    edits.append((marker.start(1), marker.end(1), _format_like(marker.group(1), new_gold)))

    covered = sorted((start, end) for start, end, _ in edits)
    prose_rewrites = 0
    for match in _NUMBER.finditer(text):
        if any(start < match.end() and match.start() < end for start, end in covered):
            continue
        try:
            value = _num_value(match.group(0))
        except ValueError:
            continue
        if value not in subst:
            continue
        if _unsafe_context(text, match.start(), match.end()):
            raise _Reject("unsafe_numeral_context")
        edits.append((match.start(), match.end(), _format_like(match.group(0), subst[value])))
        prose_rewrites += 1
    return _apply_edits(text, edits), prose_rewrites


def _numeral_only_diff(old: str, new: str) -> bool:
    """True when `new` differs from `old` only at numeral tokens.

    Both are split on the numeral pattern and the text between numerals must
    be identical. An item that would need a word changed (a plural, an
    article, a unit) fails here."""
    return _NUMBER.split(old) == _NUMBER.split(new)


# ------------------------------------------------------------------ corpus

@dataclass(frozen=True)
class ResampleReport:
    """Per-item outcomes for a corpus, with yield and rejection counts."""

    outcomes:tuple[ItemOutcome, ...]

    @property
    def variants(self) -> tuple[Resampled, ...]:
        return tuple(v for outcome in self.outcomes for v in outcome.variants)

    def yield_counts(self) -> dict[str, int]:
        """Counts of items, resampled items and variants, and of items per
        blocking or rejection reason."""
        counts = {"items": len(self.outcomes),
                  "resampled": sum(o.resampled for o in self.outcomes),
                  "variants": len(self.variants)}
        for outcome in self.outcomes:
            if outcome.leaves.block:
                key = f"block:{outcome.leaves.block}"
                counts[key] = counts.get(key, 0) + 1
            elif not outcome.resampled:
                # Every attempt failed: the item is counted under the reason
                # of its first rejected attempt.
                key = f"reject:{outcome.rejections[0] if outcome.rejections else 'unknown'}"
                counts[key] = counts.get(key, 0) + 1
        return counts

    def attempt_counts(self) -> dict[str, int]:
        """Rejected attempts per reason. An item can contribute several, including
        items that eventually produced a variant."""
        counts: dict[str, int] = {}
        for outcome in self.outcomes:
            for reason in outcome.rejections:
                counts[reason] = counts.get(reason, 0) + 1
        return counts


def resample_corpus(items: tuple[WordProblemsItem, ...] | list[WordProblemsItem], **kwargs) -> ResampleReport:
    """Resample a whole corpus. Trace-ineligible items appear as blocked
    outcomes, so the yield counts cover every loaded item."""
    return ResampleReport(tuple(resample_item(item, **kwargs) for item in items))


def write_jsonl(variants: tuple[Resampled, ...] | list[Resampled], path: str | Path) -> int:
    """Write variants as jsonl records for `word_problems_tasks.load_items`
    (see Resampled.to_record); returns the number written."""
    lines = [json.dumps(v.to_record(), ensure_ascii=False) for v in variants]
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def confirm_variant(variant: Resampled) -> tuple[str, ...]:
    """Re-verify an emitted variant from its stored text; an empty tuple means
    confirmed. Uses no build-time state, so it also applies to a corpus loaded
    from disk."""
    reasons: list[str] = []
    item = variant.item
    clean = confirm_clean(item.trace(), gold=item.gold)
    if not clean.ok:
        reasons.extend(f"trace:{r}" for r in clean.reasons)
    if item.trace_status != TRACE_OK:
        reasons.append(f"trace_status:{item.trace_status}")
    # Re-parse the stored text rather than relying on the stored structure.
    steps, status = _parse_steps(item.raw_answer)
    if status != TRACE_OK or steps != item.steps:
        reasons.append(f"reparse:{status}")
    if not render_trace(item.raw_answer).endswith(f"The answer is {item.gold}."):
        reasons.append("rendered_trace_does_not_state_gold")
    for old, new in variant.substitution:
        if question_numeral_count(item.question, new) != 1:
            reasons.append(f"new_leaf_not_unique_in_question:{new}")
        if question_numeral_count(item.question, old) != 0:
            reasons.append(f"old_leaf_survives_in_question:{old}")
    # Only the forward direction is checked: an old result may reappear as
    # another step's new result (the substitution is injective, not
    # order-preserving), so its presence says nothing.
    results = {step.result for step in item.steps}
    for old, new in variant.derived_shift:
        if new not in results:
            reasons.append(f"shifted_result_absent:{old}->{new}")
    if item.gold == variant.parent_gold:
        # The original answer must not be correct on the variant.
        reasons.append("gold_unchanged")
    return tuple(reasons)
