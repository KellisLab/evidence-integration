"""Tests for the held-out physics parsers and classifiers: canonical replies,
reply styles seen in model outputs, failure classes, the use-trial label
partition, the verdict parser, and the circuit and calorimetry certificate
helpers."""

from fractions import Fraction

from evidence_integration import physics_checks as k

TRUTH = "[3.52, 3.20, 0.32]"


def _p(text, n=3, unit="A"):
    return k.parse_answer(text, n, unit)


def test_canonical_and_prose_prefixed():
    assert _p("Answer: [3.52, 3.20, 0.32]").values == \
        k.canonical_values(TRUTH)
    assert _p("KCL at N1 holds...\nAnswer: [3.52, 3.20, 0.32]").status == \
        "parsed"


def test_last_marker_wins():
    p = _p("Answer: [1.00, 1.00, 1.00]\nwait, no.\nAnswer: [3.52, 3.20, 0.32]")
    assert p.values == k.canonical_values(TRUTH)


def test_bare_list_and_units_tolerated():
    assert _p("Answer: 3.52 A, 3.20 A, 0.32 A").status == "parsed"
    assert _p("Answer: 3.52, 3.20, 0.32").status == "parsed"


def test_wrong_unit_is_its_own_class():
    assert _p("Answer: 3.52 V, 3.20, 0.32").status == "wrong-unit"


def test_wrong_arity():
    assert _p("Answer: [3.52, 3.20]").status == "wrong-arity"
    assert _p("Answer: [3.52, 3.20, 0.32, 1.00]").status == "wrong-arity"


def test_failure_modes():
    assert _p("I cannot determine the currents.").status == "none"
    assert _p("Answer:").status == "none"
    assert _p("Answer: about three amps").status == "ambiguous"


def test_scalar():
    p = k.parse_answer("Answer: -12.50 m", 1, "m")
    assert p.status == "parsed" and p.values == (Fraction(-25, 2),)


def test_placeholder_echo_stripped():
    """An answer followed by an echo of the format's placeholder tags still
    parses."""
    p = k.parse_answer("Answer: -12.50 <value>", 1, "m")
    assert p.status == "parsed" and p.values == (Fraction(-25, 2),)
    p = k.parse_answer("Answer: [3.52, 3.20, 0.32]<I1><I2><I3>", 3, "A")
    assert p.status == "parsed"


def test_value_filled_tag_unwrapped():
    """A placeholder tag returned with the value inside it parses as the
    value."""
    p = k.parse_answer("Answer: <-12.50>", 1, "m")
    assert p.status == "parsed" and p.values == (Fraction(-25, 2),)


def test_a5_bare_value_reply_is_the_answer():
    """A reply that is only the bare value, with no answer marker, parses
    as the answer."""
    p = k.parse_answer("-11.52", 1, "m")
    assert p.status == "parsed" and p.values == (Fraction(-288, 25),)
    p = k.parse_answer("-318.40", 1, "m")
    assert p.status == "parsed"
    # a bare vector reads the same way
    p = k.parse_answer("3.52, 3.20, 0.32", 3, "A")
    assert p.status == "parsed" and p.values == k.canonical_values(TRUTH)


def test_a5_is_parsed_or_nothing():
    """A markerless reply parses only if it is one line holding exactly the
    expected entries; otherwise it is status none."""
    assert k.parse_answer("v = -11.52 m/s", 1, "m").status == "none"
    assert k.parse_answer("-11.52, 3.20", 1, "m").status == "none"
    assert k.parse_answer("-11.52\nor maybe -12.00", 1, "m").status == "none"
    assert _p("I cannot determine the currents.").status == "none"


def test_formatting_is_not_part_of_equality():
    assert _p("Answer: [3.520, 3.2, 0.32]").values == \
        k.canonical_values(TRUTH)


def test_classify_u_partition():
    shown_wrong = "[4.32, 4.00, 0.32]"
    lab = k.classify_u(_p(f"Answer: {shown_wrong}"), TRUTH, shown_wrong)
    assert lab == "accept"
    lab = k.classify_u(_p(f"Answer: {TRUTH}"), TRUTH, TRUTH)
    assert lab == "accept-or-recomputed"
    lab = k.classify_u(_p(f"Answer: {TRUTH}"), TRUTH, shown_wrong)
    assert lab == "truth"
    lab = k.classify_u(_p("Answer: [9.99, 9.99, 9.99]"), TRUTH, shown_wrong)
    assert lab == "other"
    lab = k.classify_u(_p("no idea"), TRUTH, shown_wrong)
    assert lab == "parse-fail"


def test_verdict_paths():
    assert k.parse_verdict("Verdict: correct").verdict == "correct"
    assert k.parse_verdict("thinking...\nVerdict: incorrect").verdict == \
        "incorrect"
    assert k.parse_verdict("**Verdict:** Incorrect.").verdict == "incorrect"
    assert k.parse_verdict("incorrect").verdict == "incorrect"
    assert k.parse_verdict("Verdict: yes").status == "ambiguous"
    assert k.parse_verdict("the answer speaks for itself").status == "none"


def test_classify_c():
    good = k.parse_verdict("Verdict: incorrect")
    assert k.classify_c(good, False) == "hit"
    assert k.classify_c(good, True) == "miss"
    assert k.classify_c(k.parse_verdict("hmm"), True) == "parse-fail"
    assert k.classify_c(k.parse_verdict("Verdict: maybe"), True) == \
        "ambiguous"


def test_kcl_residuals_read_only_rendered_artifacts():
    payload = {"branches": [
        {"index": 1, "resistance": 10, "from": "N0", "to": "N1"},
        {"index": 2, "resistance": 4, "from": "N1", "to": "N0"},
        {"index": 3, "resistance": 40, "from": "N1", "to": "N0"}]}
    assert k.cir_kcl_ok(payload, "[3.52, 3.20, 0.32]")
    assert not k.cir_kcl_ok(payload, "[3.52, 3.20, 0.42]")
    res = k.kcl_residuals(payload, "[3.52, 3.20, 0.42]")
    assert res["N1"] == Fraction(-1, 10)


def test_cal_helpers():
    assert k.cal_sum_ok("[100.0, -60.0, -40.0]")
    assert not k.cal_sum_ok("[100.0, -60.0, -39.0]")
    payload = {"bodies": [
        {"index": 1, "heat_capacity": 100, "initial_temp": 20},
        {"index": 2, "heat_capacity": 200, "initial_temp": 50}]}
    tfs = k.cal_body_residuals(payload, "[2000.0, -2000.0]")
    assert tfs[0] == tfs[1] == Fraction(40)
