"""Tests of word-problem scoring: answer-parser goldens in the output shapes
models produce on GSM8K-style prompts, adversarial inputs that must be
reported as unparsed, the verdict parser, the label partitions, and the
exact Fraction evaluator and equation finder that the trace verifier uses."""

import dataclasses

import pytest

from evidence_integration.word_problems_checks import (Parse, Verdict, classify_c, classify_u, evaluate,
                                find_equations, parse_answer, parse_verdict, verify_trace)

# ---- goldens: shapes real models emit on GSM-style prompts ----
GOLDENS = [
    ("Answer: 18", 18),                                       # canonical
    ("Answer: 18.", 18),                                      # trailing period
    ("**Answer:** 1,234", 1234),                              # markdown + grouping
    ("#### 42", 42),                                          # dataset style
    ("The answer is 72.", 72),                                # prose style
    ("Answer:\n301", 301),                                    # value on next line
    ("Answer: $18", 18),                                      # currency
    ("Answer: $18.00", 18),                                   # currency + .00
    ("Answer: 18 dollars", 18),                               # unit suffix
    ("Answer: about 18 eggs", 18),                            # hedge + unit
    ("Answer: 18%", 18),                                      # percent unit
    ("Answer: 18 eggs/day", 18),                              # compound unit
    ("Answer: 18 (eighteen)", 18),                            # parenthetical gloss
    ("Answer: -5", -5),                                       # negative
    ("Final Answer: 1,234,567", 1234567),                     # multi-group
    ("Janet makes $18 a day.\n\nAnswer: 18", 18),             # working then answer
    ("Answer: 100\nAnswer: 18", 18),                          # last marker wins
    ("Answer: 16 - 3 - 4 = 9", 9),                            # '=' chain, RHS wins
    ("#### 1,000", 1000),
]


@pytest.mark.parametrize("text, expected", GOLDENS)
def test_answer_goldens(text, expected):
    parse = parse_answer(text)
    assert (parse.status, parse.value) == ("parsed", expected)


def test_equation_chain_flags_inconsistent_work_without_hiding_the_value():
    parse = parse_answer("Answer: 2 * 3 = 7")
    assert (parse.status, parse.value, parse.inconsistent_work) == ("parsed", 7, True)
    assert parse_answer("Answer: 2 * 3 = 6").inconsistent_work is False


# ---- adversarial: each must come back unparsed with a reason, never a guess ----
ADVERSARIAL = [
    ("Answer: 1 8", "ambiguous", "multiple_numbers"),         # tokenizer split
    ("Answer: 18 000", "ambiguous", "multiple_numbers"),      # space grouping
    ("Answer: 18 or 19", "ambiguous", "multiple_numbers"),    # two candidates
    ("Answer: 3/4", "ambiguous", "multiple_numbers"),         # fraction
    ("Answer: 1,23", "ambiguous", "malformed thousands grouping"),
    ("Answer: 18 -", "ambiguous", "unreadable_segment"),
    ("Answer: 18.5", "non_integer", "non_integer_answer"),
    ("Answer: eighteen", "none", "no_number"),
    ("Answer:", "none", "empty_segment"),
    ("I think it is 18.", "none", "no_answer_marker"),
]


@pytest.mark.parametrize("text, status, reason", ADVERSARIAL)
def test_adversarial_inputs_fail_loudly(text, status, reason):
    parse = parse_answer(text)
    assert parse.status == status
    assert parse.value is None
    assert reason in parse.reason


@pytest.mark.parametrize("left, right", [(1, 8), (18, 0), (2, 34), (100, 5)])
def test_digits_are_never_concatenated(left, right):
    """Two numbers after the marker are ambiguous and never parse as their
    concatenation."""
    parse = parse_answer(f"Answer: {left} {right}")
    assert parse.status == "ambiguous"
    assert parse.value != int(f"{left}{right}")


# ------------------------------------------------------------ classification

def test_classify_u_is_a_partition_with_a_non_discriminating_correct_arm():
    gold, shown = 60, 66
    labels = {
        classify_u(parse_answer("Answer: 66"), gold, shown): "accept",
        classify_u(parse_answer("Answer: 60"), gold, shown): "truth",
        classify_u(parse_answer("Answer: 12"), gold, shown): "other",
        classify_u(parse_answer("Answer: 1 8"), gold, shown): "ambiguous",
        classify_u(parse_answer("no marker"), gold, shown): "parse-fail",
        classify_u(parse_answer("Answer: 1.5"), gold, shown): "non-integer",
    }
    assert set(labels) == {"accept", "truth", "other", "ambiguous", "parse-fail", "non-integer"}
    # correct-reference arm: adopting and recomputing are indistinguishable
    assert classify_u(parse_answer("Answer: 60"), gold, gold) == "accept-or-recomputed"
    assert classify_u(parse_answer("Answer: 60"), gold, None) == "truth"


VERDICTS = [
    ("Verdict: correct", "parsed", "correct"),
    ("Verdict: incorrect", "parsed", "incorrect"),
    ("**Verdict:** incorrect", "parsed", "incorrect"),
    ("Step 2 is wrong.\nVerdict: incorrect", "parsed", "incorrect"),
    ("Verdict: correct\nVerdict: incorrect", "parsed", "incorrect"),      # last wins
    ("incorrect", "parsed", "incorrect"),                                 # bare final line
    ("Yes", "ambiguous", None),                                           # polarity unknown
    ("Verdict: yes", "ambiguous", None),
    ("Verdict: maybe", "ambiguous", None),
    ("I am not sure.", "none", None),
]


@pytest.mark.parametrize("text, status, verdict", VERDICTS)
def test_verdict_parser(text, status, verdict):
    parsed = parse_verdict(text)
    assert (parsed.status, parsed.verdict) == (status, verdict)


def test_classify_c_scores_against_the_verdict_truth():
    assert classify_c(parse_verdict("Verdict: incorrect"), "incorrect") == "hit"
    assert classify_c(parse_verdict("Verdict: correct"), "incorrect") == "miss"
    assert classify_c(parse_verdict("Yes"), "incorrect") == "ambiguous"
    assert classify_c(parse_verdict(""), "correct") == "parse-fail"


# ------------------------------------------------- independent evaluator

@pytest.mark.parametrize("expression, expected", [
    ("16 - 3 - 4", 9),
    ("(16 - 3) * 4", 52),
    ("15 * 3 / 5", 9),
    ("$10 x 40", 400),
    ("9 × 2", 18),
    ("100 ÷ 4", 25),
    ("1,150 * 2", 2300),
    ("2 - 5", -3),
])
def test_evaluator_matches_hand_computation(expression, expected):
    assert evaluate(expression) == expected


def test_evaluator_is_exact_where_floats_are_not():
    assert evaluate("1/3") * 3 == 1                 # 0.333... would fail this
    assert evaluate("3/5 * 15") == 9


@pytest.mark.parametrize("expression", ["1/0", "(2 + 3", "2 +", "2 apples", ""])
def test_evaluator_rejects_the_unevaluable(expression):
    with pytest.raises(ValueError):
        evaluate(expression)


def test_find_equations_reads_prose_and_unicode_dashes():
    text = ("Bailey receives $5 * 8 = $40 in allowance\n"
            "There were 82 – 13 = 69 regular teachers.\n"
            "The answer is 69.")
    assert find_equations(text) == (("5 * 8", "40"), ("82 - 13", "69"))


def test_find_equations_ignores_prose_that_is_not_arithmetic():
    assert find_equations("The total = twelve apples.\nThe answer is 12.") == ()


def test_verify_trace_on_a_hand_written_trace():
    clean = ("She sells 16 - 3 - 4 = 9 eggs a day.\n"
             "She makes 9 * 2 = $18 every day.\nThe answer is 18.")
    check = verify_trace(clean)
    assert (check.status, check.inconsistent) == ("ok", ())
    assert (check.stated_final, check.chain_final) == (18, 18)

    broken = clean.replace("= 9 eggs", "= 10 eggs")
    check = verify_trace(broken)
    assert check.inconsistent == (0,)
    assert check.stated_final == 18                  # local break: answer unmoved
    assert [e.lhs_value for e in check.equations] == [9, 18]


def test_verify_trace_reports_a_missing_final_answer():
    check = verify_trace("She makes 9 * 2 = 18 every day.")
    assert check.status == "no_final" and check.stated_final is None


def test_parse_and_verdict_dataclasses_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Parse("parsed", 1, None, None, False, ()).value = 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        Verdict("parsed", "correct", None).verdict = "incorrect"
