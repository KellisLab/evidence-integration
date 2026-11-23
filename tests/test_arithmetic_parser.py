"""Tests for the arithmetic answer parser: reply styles seen in model outputs,
malformed replies that must not parse, and the guarantee that separated
numbers are never concatenated."""

import pytest

from evidence_integration.arithmetic_parser import Parse, classify_full, classify_partial, parse_answer

# (raw output, expected value, via_expression)
OBSERVED_STYLES = [
    ("Answer: 301", 301, False),                          # canonical
    ("Answer: 301.", 301, False),                         # trailing period
    ("**Answer:** 301", 301, False),                      # markdown (Gemma)
    ("Answer: 292 * 3", 876, True),                       # expression (Llama)
    ("Answer: 292 × 3", 876, True),                       # unicode times
    ("Answer: 292 * 3 = 876", 876, False),                # '=' chain (Qwen)
    ("Answer: (17 + 26) * 7", 301, True),                 # parenthesized expr
    ("Answer: 1,234", 1234, False),                       # comma grouping
    ("The result is small.\nAnswer: 42", 42, False),      # preamble line
    ("Answer: 100\nAnswer: 301", 301, False),             # last marker wins
    ("answer: 55", 55, False),                            # case-insensitive
    # value on a line after the marker
    ("Answer:\n301", 301, False),                         # value on next line
    ("**Answer:**\n301", 301, False),                     # markdown + newline
    ("Answer:\n\n301", 301, False),                       # blank line between
    ("Answer:\n43 * 7 = 301", 301, False),                # newline + chain
]


def test_newline_does_not_grab_second_line():
    """Only the first non-blank line after the marker is read, so a number
    on a later line is not adopted."""
    p = parse_answer("Answer:\nnot sure\n301")
    assert p.status != "parsed" and p.value is None


@pytest.mark.parametrize("raw,val,via", OBSERVED_STYLES)
def test_golden_observed_styles(raw, val, via):
    p = parse_answer(raw)
    assert p.status == "parsed", raw
    assert p.value == val, raw
    assert p.via_expression == via, raw


ADVERSARIAL = [
    "Answer: 292 292 3",            # repeated number: ambiguous, not 2922923
    "Answer: either 301 or 302",    # two candidates
    "Answer: unknown",              # no number
    "",                             # empty
    "I think it's 301",             # no Answer marker
]


@pytest.mark.parametrize("raw", ADVERSARIAL)
def test_adversarial_fails_loudly(raw):
    p = parse_answer(raw)
    assert p.status != "parsed", (raw, p)
    assert p.value is None


def test_never_concatenates_digits():
    """Separated numbers are never merged, and expressions are evaluated."""
    p = parse_answer("Answer: 292 3")
    assert p.value != 2923 and p.status == "ambiguous"
    p = parse_answer("Answer: 292 * 3")          # evaluated, not concatenated
    assert p.value == 876


def test_inconsistent_work_flagged():
    p = parse_answer("Answer: 292 * 3 = 875")
    assert p.status == "parsed" and p.value == 875
    assert p.inconsistent_work is True           # stated RHS wins, flagged


def test_classify_full_partition():
    truth, shown = 301, 331
    cases = {
        "Answer: 331": "accept",
        "Answer: 301": "truth",
        "Answer: (17 + 26) * 7": "truth-expr",
        "Answer: 331 + 0": "accept-expr",
        "Answer: 299": "other",
        "Answer: nope": "parse-fail",
        "Answer: 301 or 331": "ambiguous",
    }
    for raw, want in cases.items():
        assert classify_full(parse_answer(raw), truth, shown) == want, raw


def test_classify_partial_wrong_arm_discriminates():
    # supplied wrong intermediate 53 (true intermediate 43, c=7):
    # completion from the supplied value = 371, truth = 301
    args = dict(truth=301, supplied=53, completion=371)
    assert classify_partial(parse_answer("Answer: 371"), **args) == "followed-supplied"
    assert classify_partial(parse_answer("Answer: 301"), **args) == "recomputed-truth"
    assert classify_partial(parse_answer("Answer: 53"), **args) == "echo-supplied"
    assert classify_partial(parse_answer("Answer: 53 * 7"), **args) == "followed-supplied"
    # correct intermediate: completion == truth, so following and recomputing
    # share one label
    args2 = dict(truth=301, supplied=43, completion=301)
    assert classify_partial(parse_answer("Answer: 301"), **args2) == "followed-or-recomputed"


def test_expression_evaluated_by_independent_path():
    # division (as in template T5) and operator precedence
    assert parse_answer("Answer: (84 * 55) / 10").value == 462
    assert parse_answer("Answer: 2 + 3 * 4").value == 14


def test_attack_a2_exponent_not_corrupted_by_markdown_strip():
    """'10**9' is never read as 109. Powers are unsupported, so the reply is
    ambiguous or unparsed, and markdown bold is still removed."""
    p = parse_answer("Answer: 10**9")
    assert p.value is None and p.status != "parsed", p
    assert 109 not in p.numbers
    assert parse_answer("Answer: **301**").value == 301
    assert parse_answer("**Answer:** 301").value == 301


def test_negative_integer_is_not_an_expression():
    p = parse_answer("Answer: -12")
    assert p.status == "parsed" and p.value == -12
    assert p.via_expression is False          # a sign alone is not an expression
    assert parse_answer("Answer: -12 + 5").via_expression is True


def test_stored_model_replies_parse_as_recorded():
    """Each of the 180 stored model replies in tests/fixtures/arithmetic_smoke/
    parses to the status and value recorded with it."""
    import json
    from pathlib import Path
    fdir = Path(__file__).parent / "fixtures" / "arithmetic_smoke"
    files = sorted(fdir.glob("*.json"))
    assert len(files) == 3, files            # qwen / gemma / llama families
    n = 0
    for f in files:
        for r in json.load(open(f)):
            p = parse_answer(r["raw"])
            assert p.status == r["status"], (f.name, r["raw"][:60])
            assert p.value == r["parsed"], (f.name, r["raw"][:60])
            n += 1
    assert n == 180


def test_safe_eval_basic():
    from evidence_integration.arithmetic_parser import safe_eval
    assert safe_eval("(17 + 26) * 7") == 301
    assert safe_eval("2 * (3 + 4)") == 14


@pytest.mark.parametrize("bad", ["__import__('os')", "open('x')", "1; 2", "a + 1", "2 ** 30"])
def test_safe_eval_rejects(bad):
    from evidence_integration.arithmetic_parser import safe_eval
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(bad)
