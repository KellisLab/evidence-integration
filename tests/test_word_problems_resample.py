"""Tests for number resampling of word problems.

1. Leaf identification on hand-built items whose correct classification is
   known by construction: derived operands, ambiguous question numerals, the
   pluralization boundary.
2. Guards, each with a minimal counterexample, plus verbatim GSM8K test items
   that exercise the number-word, prose-arithmetic and repeated-use rules.
3. Independent confirmation: every emitted variant is re-derived from its
   rendered text by the evaluator in word_problems_checks, with negative
   controls showing that the confirmation can fail.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from evidence_integration.word_problems_tasks import _NUMBER, _num_value, load_items
from evidence_integration.word_problems_checks import confirm_clean, evaluate, find_equations
from evidence_integration.word_problems_resampling import (ITEM_BLOCKS, LEAF_STATUSES, MAX_ATTEMPTS, REJECTIONS, SEED,
                                  _numeral_only_diff, classify_operands, confirm_variant,
                                  plausibility_window, question_numeral_count, resample_corpus,
                                  resample_item, spoken_values, unaccounted_prose_numerals,
                                  write_jsonl)

FIXTURE = Path(__file__).parent / "fixtures" / "gsm1_sample.jsonl"
REPO = Path(__file__).resolve().parent.parent


def _items(records: list[dict], tmp_path: Path):
    path = tmp_path / "items.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return load_items(path).items


def _one(question: str, answer: str, tmp_path: Path, item_id: str = "t"):
    return _items([{"id": item_id, "question": question, "answer": answer}], tmp_path)[0]


@pytest.fixture(scope="module")
def fixture_items():
    return load_items(FIXTURE).items


@pytest.fixture(scope="module")
def fixture_report(fixture_items):
    return resample_corpus(fixture_items)


# ------------------------------------------------------- leaf identification

TWO_STEP_Q = ("Tom has 24 marbles. He gives away 6 marbles. "
              "Then he buys 7 more marbles. How many marbles does he have?")
TWO_STEP_A = ("Tom has 24 - 6 = <<24-6=18>>18 marbles left.\n"
              "Then he has 18 + 7 = <<18+7=25>>25 marbles.\n#### 25")


def test_a_derived_operand_is_never_resamplable(tmp_path):
    """18 is step 0's result, so as an operand of step 1 it is classed
    `derived` and is not offered for resampling."""
    item = _one(TWO_STEP_Q, TWO_STEP_A, tmp_path)
    report = classify_operands(item)
    assert report.block is None
    derived = [s for s in report.sites if s.value == 18]
    assert derived and all(s.status == "derived" for s in derived)
    assert report.values == (6, 7, 24)               # 18 absent
    assert all(status in LEAF_STATUSES for status in report.status_counts())


def test_a_numeral_appearing_twice_in_the_question_is_frozen(tmp_path):
    """With two '5's in the question and one '5' in the arithmetic, the bound
    occurrence cannot be determined, so the leaf is held fixed."""
    item = _one("Ann has 5 red pens and 5 blue pens. She buys 8 more red pens. "
                "How many red pens does she have?",
                "Ann now has 5 + 8 = <<5+8=13>>13 red pens.\n#### 13", tmp_path)
    report = classify_operands(item)
    assert {s.value: s.status for s in report.sites} == {5: "ambiguous_in_question",
                                                         8: "resamplable"}
    assert report.values == (8,)
    for variant in resample_item(item).variants:
        assert question_numeral_count(variant.item.question, 5) == 2   # both untouched


def test_a_leaf_absent_from_the_question_is_frozen(tmp_path):
    """'7 days in a week' is not stated in the question, so there is no
    numeral to rewrite and the leaf is held fixed."""
    item = _one("Kim runs 4 miles every day. How many miles does she run in a week?",
                "Kim runs 4 * 7 = <<4*7=28>>28 miles.\n#### 28", tmp_path)
    report = classify_operands(item)
    assert {s.value: s.status for s in report.sites} == {4: "resamplable",
                                                         7: "not_in_question"}


def test_an_operand_that_is_both_an_earlier_result_and_a_question_numeral_blocks(tmp_path):
    """The '12' in step 1 could be step 0's result or the question's own 12.
    Rewriting the question changes one reading and not the other, so the item
    is blocked."""
    item = _one("A crate holds 12 jars. Bo fills 3 crates and then packs 12 jars "
                "into a box. How many jars does he pack in all?",
                "Bo fills 3 * 4 = <<3*4=12>>12 jars.\n"
                "He packs 12 + 12 = <<12+12=24>>24 jars.\n#### 24", tmp_path)
    assert classify_operands(item).block == "ambiguous_operand_binding"
    assert resample_item(item).variants == ()


def test_duplicate_step_results_block_the_item(tmp_path):
    """Two steps with the same result block the item, because the
    derived-operand rule needs to know which step produced an operand."""
    item = _one("Sam has 9 pens and 3 pads. He doubles his pens and buys 6 pads. "
                "How many items does he have?",
                "Sam has 9 + 3 = <<9+3=12>>12 items.\n"
                "He then has 6 + 6 = <<6+6=12>>12 more.\n#### 12", tmp_path)
    assert classify_operands(item).block == "duplicate_step_results"


def test_every_block_and_rejection_reason_is_a_known_code(fixture_report):
    for outcome in fixture_report.outcomes:
        assert outcome.leaves.block in (None, *ITEM_BLOCKS)
        for reason in outcome.rejections:
            assert reason in REJECTIONS


# ------------------------------------------------ real GSM8K items

# Verbatim GSM8K test-split items, each exercising one guard on real text.
BRITTANY_Q = ("Brittany's quilted comforter has many 1-foot by 1-foot colored squares. "
              "The comforter had 14 red squares, 4 more blue squares than red squares, "
              "6 more green squares than blue squares, and 12 fewer white squares than "
              "green squares.  How many square feet is Brittany's comforter?")
BRITTANY_A = ("With 4 more blue than red squares, the comforter has 14+4=<<14+4=18>>18 "
              "blue squares.\nWith 6 more green than blue squares, the comforter has 24 "
              "green squares.\nWith 12 fewer white squares than green squares, the "
              "comforter has 12 white squares.\nIn total, the comforter has 14+18+24+12 "
              "= <<14+18+24+12=68>>68 squares that are 1-foot by 1-foot in size.\nSince "
              "each square is 1-foot by 1-foot, then each square equals one square "
              "foot.\nThus, the comforter is 68 square feet.\n#### 68")

BRUCE_Q = ("Bruce works for 5 hours on Tuesday. On Wednesday he works twice the time he "
           "works on Tuesday. On Thursday he works 2 hours less than the time he works on "
           "Wednesday. How many hours does Bruce work in all these three days?")
BRUCE_A = ("On Wednesday, Bruce works for 2 * 5 = <<2*5=10>>10 hours.\n"
           "On Thursday, Bruce works for 10 – 2 = <<10-2=8>>8 hours.\n"
           "On these three days, Bruce works for 5 + 10 + 8 = <<5+10+8=23>>23 hours.\n#### 23")

PHONE_Q = ("The cell-phone recharges at the rate of 1 percentage-point of charge per 3 "
           "minutes. Now, the phone is at 60% charged. How long will it take to fully "
           "charge, in hours?")
PHONE_A = ("100-60=<<100-60=40>>40 percentage points.\n"
           "Then 40*3=<<40*3=120>>120 minutes to fully charge.\n"
           "And 120/60=<<120/60=2>>2 hours.\n#### 2")

JONES_Q = ("Grandma Jones baked 5 apple pies for the fireman's luncheon.  She cut each pie "
           "into 8 pieces and set the five pies out on the buffet table for the guests to "
           "serve themselves.  At the end of the evening, after the guests had taken and "
           "eaten their pieces of pie, there were 14 pieces of pie remaining.  How many "
           "pieces were taken by the guests?")
JONES_A = ("To start the evening, there were 5 pies, each with 8 pieces, which is "
           "5*8=<<5*8=40>>40 pieces of pie.\nIf only 14 remained, then "
           "40-14=<<40-14=26>>26 pieces of pie had been taken by guests.\n#### 26")


def test_unlabelled_prose_arithmetic_blocks_the_item(tmp_path):
    """GSM8K test item 693 states '24 green squares' with no equation (24 =
    18 + 6 is done in prose). The item is trace-eligible, since eligibility
    counts '=' signs, but resampling would hold 24 fixed while the blue count
    moves. The prose numeral is reported and the item is blocked."""
    item = _one(BRITTANY_Q, BRITTANY_A, tmp_path, "gsm8k-test-0693")
    assert item.trace_eligible                       # passes the '=' count rule
    assert unaccounted_prose_numerals(item) == (24,)
    assert classify_operands(item).block == "unaccounted_prose_numeral"
    assert resample_item(item).variants == ()


def test_a_value_also_spoken_as_a_word_is_frozen(tmp_path):
    """GSM8K test item 42 states one quantity twice, as '5 apple pies' and as
    'the five pies'. A numeral-only rewrite would change the first and not the
    second, so the leaf 5 is held fixed and the other leaves are resampled."""
    item = _one(JONES_Q, JONES_A, tmp_path, "gsm8k-test-0042")
    report = classify_operands(item)
    assert 5 in spoken_values(JONES_Q)               # the word 'five' states it too
    assert {s.value: s.status for s in report.sites}[5] == "bound_to_number_word"
    assert report.values == (8, 14)                  # 5 held fixed, the rest resamplable
    variants = resample_item(item).variants
    assert variants
    for variant in variants:
        assert "baked 5 apple pies" in variant.item.question
        assert "set the five pies out" in variant.item.question


def test_a_word_bound_multiplier_is_never_rewritten(tmp_path):
    """In GSM8K test item 915, '2' is both the question's '2 hours less' and
    the multiplier behind 'twice', and the question contains exactly one '2'.
    Two guards apply: the word 'twice' states the multiplier, and '5' is used
    at more operand positions than the question states it. With every leaf
    held fixed, the item is blocked as `no_resamplable_leaf`."""
    item = _one(BRUCE_Q, BRUCE_A, tmp_path, "gsm8k-test-0915")
    report = classify_operands(item)
    assert {s.value: s.status for s in report.sites} == {
        2: "bound_to_number_word", 5: "uses_exceed_statements", 10: "derived", 8: "derived"}
    assert report.block == "no_resamplable_leaf"
    assert resample_item(item).variants == ()


def test_a_value_used_more_often_than_the_question_states_it_is_frozen(tmp_path):
    """In GSM8K test item 328, '60' is the question's '60% charged' and, one
    step later, minutes per hour. Two uses against one statement in the
    question means at least one use is bound to an unstated quantity, so the
    leaf is held fixed."""
    item = _one(PHONE_Q, PHONE_A, tmp_path, "gsm8k-test-0328")
    report = classify_operands(item)
    assert {s.status for s in report.sites if s.value == 60} == {"uses_exceed_statements"}
    assert report.values == (3,)
    for variant in resample_item(item).variants:
        assert "60% charged" in variant.item.question
        assert "/60=" in variant.item.raw_answer     # minutes-per-hour untouched


def test_the_frozen_leaf_rules_are_not_vacuous(fixture_items):
    """The statuses `derived`, `not_in_question` and `uses_exceed_statements`
    each occur in the fixture."""
    seen = set()
    for item in fixture_items:
        seen |= {s.status for s in classify_operands(item).sites}
    assert {"derived", "not_in_question", "uses_exceed_statements"} <= seen


# --------------------------------------------- plausibility window and diff

@pytest.mark.parametrize("value, expected", [
    (7, (2, 3, 4, 5, 6, 8, 9)),                      # 1 excluded
    (20, (10, 30, 40, 50, 60, 70, 80, 90)),          # digit count and roundness kept
    (105, None), (1, ()), (0, ()),
])
def test_plausibility_window_rule(value, expected):
    window = plausibility_window(value)
    if expected is not None:
        assert window == expected
        return
    assert window and all(100 <= v <= 999 and v != value for v in window)


def test_window_never_offers_one_and_never_changes_digit_count():
    for value in range(2, 400):
        window = plausibility_window(value)
        assert 1 not in window
        assert all(len(str(v)) == len(str(value)) for v in window)
        assert value not in window


def test_numeral_only_diff_rejects_a_word_change():
    """A rewrite that changes any word or punctuation, such as '1 egg' to
    '2 eggs', is not a numeral-only diff."""
    assert _numeral_only_diff("she has 2 eggs", "she has 5 eggs")
    assert not _numeral_only_diff("she has 1 egg", "she has 2 eggs")
    assert not _numeral_only_diff("she has 2 eggs", "she has 2 apples")
    assert not _numeral_only_diff("she has 2 eggs", "she has 2 eggs.")


def test_the_pluralization_boundary_is_enforced_end_to_end(tmp_path):
    """A step result of 1 is never moved off 1, and no value is moved onto 1,
    because the surrounding prose says 'cake', not 'cakes'."""
    item = _one("Rita bakes 9 cakes and sells 8 of them. She then bakes 5 more cakes. "
                "How many cakes does she have?",
                "Rita has 9 - 8 = <<9-8=1>>1 cake left.\n"
                "Then she has 1 + 5 = <<1+5=6>>6 cakes.\n#### 6", tmp_path)
    outcome = resample_item(item)
    assert "plural_boundary_crossed" in outcome.rejections
    for variant in outcome.variants:
        assert 1 in {step.result for step in variant.item.steps}


def test_every_emitted_variant_differs_only_at_numerals(fixture_report, fixture_items):
    parents = {item.item_id: item for item in fixture_items}
    for variant in fixture_report.variants:
        parent = parents[variant.parent_id]
        assert _numeral_only_diff(parent.question, variant.item.question)
        assert _numeral_only_diff(parent.raw_answer.strip(), variant.item.raw_answer)


# ------------------------------------------------------------- determinism

def test_resampling_is_deterministic(fixture_items):
    first = resample_corpus(fixture_items).variants
    second = resample_corpus(fixture_items).variants
    assert [v.to_record() for v in first] == [v.to_record() for v in second]


def test_resampling_is_deterministic_across_processes(tmp_path):
    """Two processes with different PYTHONHASHSEED values produce identical
    variants. hash() is salted per process, while _stable_seed uses sha256."""
    script = tmp_path / "run.py"
    script.write_text(
        "import json, sys\n"
        f"sys.path.insert(0, {str(REPO / 'src')!r})\n"
        "from evidence_integration.word_problems_tasks import load_items\n"
        "from evidence_integration.word_problems_resampling import resample_corpus\n"
        f"report = resample_corpus(load_items({str(FIXTURE)!r}).items)\n"
        "print(json.dumps([v.to_record() for v in report.variants]))\n", encoding="utf-8")
    runs = [subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           check=True, env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"})
            for seed in ("0", "12345")]
    assert runs[0].stdout == runs[1].stdout
    assert json.loads(runs[0].stdout)


def test_a_different_seed_gives_different_numbers(fixture_items):
    baseline = {v.parent_id: v.substitution for v in resample_corpus(fixture_items).variants}
    shifted = {v.parent_id: v.substitution
               for v in resample_corpus(fixture_items, seed=SEED + 1).variants}
    shared = baseline.keys() & shifted.keys()
    assert shared and any(baseline[k] != shifted[k] for k in shared)


def test_variants_of_one_item_are_distinct(fixture_items):
    for item in fixture_items:
        variants = resample_item(item, n_variants=3).variants
        substitutions = [v.substitution for v in variants]
        assert len(set(substitutions)) == len(substitutions)
        assert len({v.item.item_id for v in variants}) == len(variants)


def test_the_attempt_budget_is_respected(fixture_items):
    for outcome in resample_corpus(fixture_items).outcomes:
        assert len(outcome.variants) + len(outcome.rejections) <= MAX_ATTEMPTS


# -------------------------------------------------- independent confirmation

def test_the_fixture_yields_variants(fixture_report):
    counts = fixture_report.yield_counts()
    assert counts["items"] == 47
    assert counts["resampled"] >= 15
    assert counts["variants"] == counts["resampled"]
    assert sum(v for k, v in counts.items() if k.startswith(("block:", "reject:"))) \
        == counts["items"] - counts["resampled"]


def test_every_variant_is_confirmed_by_the_independent_path(fixture_report):
    assert fixture_report.variants
    for variant in fixture_report.variants:
        assert confirm_variant(variant) == (), variant.item.item_id
        assert confirm_clean(variant.item.trace(), gold=variant.gold).ok


def test_every_step_re_derives_under_the_independent_evaluator(fixture_report):
    """The generator computes step results with an `ast` evaluator.
    word_problems_checks.evaluate, a recursive-descent Fraction evaluator,
    agrees on every equation of every rewritten trace, read from the rendered
    text."""
    checked = 0
    for variant in fixture_report.variants:
        equations = find_equations(variant.item.trace())
        assert len(equations) == len(variant.item.steps)
        for (lhs, rhs), step in zip(equations, variant.item.steps):
            assert evaluate(lhs) == step.result == int(rhs.replace(",", ""))
            checked += 1
    assert checked > 20


def test_the_confirmation_is_not_vacuous(fixture_report):
    """A confirmed variant broken in three ways (a wrong step result, an
    unchanged gold, swapped old and new leaf values) fails confirmation each
    time."""
    variant = fixture_report.variants[0]
    step = variant.item.steps[-1]
    tampered = (variant.item.raw_answer[:step.ann_span[0]]
                + f"<<{step.expr}={step.result + 1}>>"
                + variant.item.raw_answer[step.ann_span[1]:])
    assert not confirm_clean(tampered + "\nThe answer is 0.", gold=variant.gold).ok

    from dataclasses import replace
    assert confirm_variant(replace(variant, parent_gold=variant.gold))    # gold_unchanged
    stale = replace(variant, substitution=((variant.substitution[0][1],
                                            variant.substitution[0][0]),))
    assert confirm_variant(stale)                    # old/new leaf swapped -> caught


def test_the_answer_always_moves(fixture_report):
    """Every variant's gold answer differs from its parent's, so a memorized
    answer to the original item is wrong on the variant."""
    for variant in fixture_report.variants:
        assert variant.gold != variant.parent_gold
        assert variant.item.trace().endswith(f"The answer is {variant.gold}.")


def test_resampled_leaves_are_stated_exactly_once_in_the_new_question(fixture_report):
    for variant in fixture_report.variants:
        for old, new in variant.substitution:
            assert question_numeral_count(variant.item.question, new) == 1
            assert question_numeral_count(variant.item.question, old) == 0


def test_no_stale_numeral_survives_in_the_rewritten_answer(fixture_report):
    """No numeral in the rewritten solution is a pre-resampling leaf or step
    result that is not also a current value."""
    for variant in fixture_report.variants:
        stale = {old for old, _ in variant.substitution} | {old for old, _
                                                            in variant.derived_shift}
        current = ({new for _, new in variant.substitution}
                   | {step.result for step in variant.item.steps})
        for match in _NUMBER.finditer(variant.item.raw_answer):
            value = _num_value(match.group(0))
            assert value not in (stale - current), (variant.item.item_id, value)


# --------------------------------------------------- ladder and round trip

def test_rung_availability_is_preserved_and_recorded(fixture_report):
    """A resampled item keeps every U reference rung its parent had. Gained
    rungs are allowed and recorded."""
    for variant in fixture_report.variants:
        assert variant.rungs_lost == ()
        assert set(variant.rungs_before) <= set(variant.rungs_after)
        assert list(variant.rungs_after) == variant.to_record()["rungs_after"] != []


def test_rung_parity_can_be_relaxed_and_the_loss_is_still_recorded(fixture_items):
    """With require_rung_parity=False, variants may lose rungs, and the lost
    rungs are recorded in rungs_lost."""
    relaxed = resample_corpus(fixture_items, require_rung_parity=False)
    assert len(relaxed.variants) >= 15
    for variant in relaxed.variants:
        assert set(variant.rungs_lost) == set(variant.rungs_before) - set(variant.rungs_after)


def test_variants_round_trip_through_load_items(fixture_report, tmp_path):
    path = tmp_path / "resampled.jsonl"
    written = write_jsonl(fixture_report.variants, path)
    assert written == len(fixture_report.variants)
    reloaded = load_items(path)
    assert reloaded.dropped == ()
    assert len(reloaded.items) == written
    for original, loaded in zip(fixture_report.variants, reloaded.items):
        assert loaded.item_id == original.item.item_id
        assert loaded.question == original.item.question
        assert loaded.gold == original.gold
        assert loaded.steps == original.item.steps
        assert loaded.trace_status == original.item.trace_status
        assert confirm_clean(loaded.trace(), gold=loaded.gold).ok


def test_provenance_survives_serialization(fixture_report, tmp_path):
    path = tmp_path / "resampled.jsonl"
    write_jsonl(fixture_report.variants, path)
    for line, variant in zip(path.read_text(encoding="utf-8").splitlines(),
                             fixture_report.variants):
        record = json.loads(line)
        assert record["resampled"] is True
        assert record["parent_id"] == variant.parent_id
        assert record["parent_gold"] == variant.parent_gold != record["substitution"]
        assert {int(k): v for k, v in record["substitution"].items()} == dict(
            variant.substitution)
        assert record["seed"] == SEED


def test_resampled_items_still_build_the_full_trial_set(fixture_report):
    """A resampled item builds G, C and U trials through the same functions
    and content guards as its parent."""
    from evidence_integration.word_problems_tasks import build_c_trials, build_g_trials, build_u_trials, render_parts
    for variant in fixture_report.variants[:6]:
        item = variant.item
        trials = build_g_trials(item) + build_c_trials(item) + build_u_trials(item)
        assert [t for t in trials if t.task == "C"]
        for trial in trials:
            parts = render_parts(trial)              # raises RenderGuardError on violation
            assert item.question in parts["user"]
