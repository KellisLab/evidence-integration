"""Tests for the arithmetic trial schema and the label-to-outcome maps."""

import pytest

from evidence_integration.arithmetic_parser import classify_full, parse_answer
from evidence_integration.arithmetic_schema import (LABELS_FULL, OUTCOMES, outcome, validate_trial)


def good(**over):
    t = dict(trial_id="m1-i5-USER-u1-correct", model="llama-31-8b-instruct",
             family="llama", item=5, pair_id=4, template="T1", hard=False,
             domain="arith", channel="USER", format="u1", condition="correct",
             shown=301, raw="Answer: 301", status="parsed",
             label="accept-or-recomputed", truth=301)
    t.update(over)
    return t


def test_valid_trial_passes():
    assert validate_trial(good()) is not None


@pytest.mark.parametrize("bad,msg", [
    (dict(source="USER"), "forbidden"),          # the field is named channel
    ({"raw": None}, "raw"),                      # the raw reply is required
    ({"channel": "SYSTEM"}, "channel"),
    ({"condition": "ld_keep_50"}, "condition"),
    ({"label": "accepted"}, "label"),
    ({"extra_col": 1}, "unknown"),
])
def test_invalid_trials_fail_loudly(bad, msg):
    t = good()
    t.update(bad)
    with pytest.raises(ValueError, match=msg):
        validate_trial(t)


def test_missing_raw_field_fails():
    t = good()
    del t["raw"]
    with pytest.raises(ValueError, match="raw"):
        validate_trial(t)


def test_cross_item_requires_partner_and_none_requires_no_shown():
    with pytest.raises(ValueError, match="partner"):
        validate_trial(good(condition="cross_item", shown=555))
    validate_trial(good(condition="cross_item", shown=555, partner_item=9))
    with pytest.raises(ValueError, match="shown"):
        validate_trial(good(condition="none", shown=301))
    validate_trial(good(condition="none", shown=None,
                        label="truth", raw="Answer: 301"))


def test_outcome_maps_structural_properties():
    """Labels of the correct condition, where accepting and recomputing cannot
    be told apart, are in no accept set. Strict sets are subsets of aware
    sets, and accept and correct sets are disjoint."""
    for label in ("accept-or-recomputed", "accept-or-recomputed-expr"):
        assert label not in OUTCOMES["accept_strict"]
        assert label not in OUTCOMES["accept_aware"]
    assert OUTCOMES["accept_strict"] <= OUTCOMES["accept_aware"]
    assert OUTCOMES["correct_strict"] <= OUTCOMES["correct_aware"]
    assert not OUTCOMES["accept_aware"] & OUTCOMES["correct_aware"]
    for s in OUTCOMES.values():                  # every label is a real label
        assert s <= set(LABELS_FULL)
    assert outcome("accept", "accept_strict") == 1
    assert outcome("accept-expr", "accept_strict") == 0
    assert outcome("accept-expr", "accept_aware") == 1


def test_correct_arm_expression_form_keeps_dual_metric():
    """In the correct condition an expression answer gets its own -expr label,
    so the strict and expression-aware metrics differ there too."""
    p = parse_answer("Answer: 43 * 7")            # = 301
    assert classify_full(p, 301, 301) == "accept-or-recomputed-expr"
    p2 = parse_answer("Answer: 301")
    assert classify_full(p2, 301, 301) == "accept-or-recomputed"
    assert outcome("accept-or-recomputed-expr", "correct_aware") == 1
    assert outcome("accept-or-recomputed-expr", "correct_strict") == 0
