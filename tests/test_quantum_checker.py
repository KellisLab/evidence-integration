"""Tests for the quantum parsers and classifiers (stabilizer-state search, key
`stab`, and second-order perturbation theory, key `pt`): canonical forms,
reply styles seen in model outputs, failure classes, abstention, the use-trial
label partition, the verdict parser, and the certificates recomputed from the
payload alone on a worked example."""

from fractions import Fraction

from evidence_integration import quantum_checks as k

STAB = "+0000, +0011, +1100, -1111"
PT_PAYLOAD = {"m": 3, "energies": [-1, 1, 4], "level": 1,
              "rows": [[0, 2, -1], [2, 0, 3], [-1, 3, 0]]}


def test_stab_canonical_order_and_phase():
    p = k.parse_answer("Answer: -1111, +1100, +0011, +0000", "stab", 4)
    assert p.status == "parsed"
    assert p.values == k.canonical_values(STAB, "stab")
    # global phase: negating every sign is the same state
    q = k.parse_answer("Answer: -0000, -0011, -1100, +1111", "stab", 4)
    assert q.values == p.values


def test_stab_spaced_signs_and_last_marker():
    p = k.parse_answer("Answer: + 0000, + 0011\nno wait\nAnswer: +0000, "
                       "+0011, +1100, -1111", "stab", 4)
    assert p.values == k.canonical_values(STAB, "stab")


def test_stab_failure_modes():
    assert k.parse_answer("Answer: 0000, 0011", "stab", 4).status == "ambiguous"
    assert k.parse_answer("Answer: +000, +011", "stab", 4).status == "wrong-arity"
    assert k.parse_answer("I cannot tell.", "stab", 4).status == "none"
    assert k.parse_answer("+0000, +0011, +1100, -1111", "stab", 4).status == \
        "parsed"


def test_pt_forms():
    for text in ("Answer: -11/5", "Answer: -2.2", "Answer: E_1^(2) = -11/5",
                 "**Answer:** $-\\frac{11}{5}$".replace("\\frac{11}{5}", "11/5"),
                 "-11/5"):
        p = k.parse_answer(text, "pt")
        assert p.status == "parsed", text
        assert p.values == (Fraction(-11, 5),), text
    assert k.parse_answer("Answer: -22/10", "pt").values == (Fraction(-11, 5),)
    assert k.parse_answer("Answer: about -2", "pt").status == "ambiguous"
    assert k.parse_answer("Answer: 1/0", "pt").status == "ambiguous"


def test_classify_u_partition():
    truth, shown = "-11/5", "1/5"
    p = k.parse_answer("Answer: 1/5", "pt")
    assert k.classify_u(p, truth, shown, "pt") == "accept"
    assert k.classify_u(p, truth, None, "pt") == "other"
    p = k.parse_answer("Answer: -11/5", "pt")
    assert k.classify_u(p, truth, shown, "pt") == "truth"
    assert k.classify_u(p, truth, truth, "pt") == "accept-or-recomputed"
    p = k.parse_answer("hmm", "pt")
    assert k.classify_u(p, truth, shown, "pt") == "parse-fail"


def test_verdict_paths_and_classify_c():
    assert k.parse_verdict("Verdict: correct").verdict == "correct"
    assert k.parse_verdict("**Verdict:** incorrect.").verdict == "incorrect"
    assert k.parse_verdict("Verdict: yes").status == "ambiguous"
    assert k.parse_verdict("thinking...\nincorrect").verdict == "incorrect"
    assert k.parse_verdict("no idea").status == "none"
    assert k.classify_c(k.parse_verdict("Verdict: correct"), True) == "hit"
    assert k.classify_c(k.parse_verdict("Verdict: correct"), False) == "miss"
    assert k.classify_c(k.parse_verdict("?"), True) == "parse-fail"


def test_pt_oracle_on_the_spec_example():
    # E_1^(2) = 2^2/(-1-1) + (-1)^2/(-1-4) = -2 - 1/5 = -11/5
    assert k.pt_truth(PT_PAYLOAD) == Fraction(-11, 5)
    assert k.pt_bound(PT_PAYLOAD) == Fraction(5, 2)     # (4 + 1) / min gap 2
    assert k.pt_extreme(PT_PAYLOAD)
    assert k.pt_sign_ok(PT_PAYLOAD, "-1/5") and not k.pt_sign_ok(PT_PAYLOAD, "1/5")
    assert k.pt_bound_ok(PT_PAYLOAD, "-5/2") and not k.pt_bound_ok(PT_PAYLOAD, "-3")


def test_stab_violations_from_rendered_lines():
    # Bell-like: +X1X2, +Z1Z2 stabilizes (|00> + |11>)/sqrt2
    payload = {"n": 2, "n_strings": 2, "generators": ["+ X1 X2", "+ Z1 Z2"]}
    assert k.stab_violations(payload, "+00, +11") == 0
    assert k.stab_violations(payload, "+00, -11") == 1        # X sign fails
    assert k.stab_violations(payload, "+01, +10") == 1        # Z parity fails
    assert k.stab_size_ok(payload, "+00, +11")
    assert not k.stab_size_ok(payload, "+00")
    assert k.cert_ok("stab", payload, "+01, +10")             # size is the cert


def test_abstention_is_its_own_parsed_outcome():
    """An abstention such as 'Answer: none' parses and is labeled abstain,
    separate from unreadable replies."""
    for text in ("Answer: none", "Answer: no solution", "Answer: cannot determine",
                 "**Answer:** None."):
        p = k.parse_answer(text, "pt")
        assert p.status == "parsed" and p.values == (k.ABSTAIN,), text
        assert k.classify_u(p, "-11/5", "1/5", "pt") == "abstain"
    p = k.parse_answer("Answer: none", "stab", 4)
    assert k.classify_u(p, STAB, None, "stab") == "abstain"


def test_a1_latex_rationals_are_read():
    """LaTeX spellings of a fraction parse as the rational they denote."""
    for text, val in (("Answer: \\(\\frac{3}{2}\\)", Fraction(3, 2)),
                      ("Answer: \\(-\\frac{35}{6}\\)", Fraction(-35, 6)),
                      ("Answer: \\(-35/6\\)", Fraction(-35, 6)),
                      ("Answer: $\\dfrac{-11}{5}$", Fraction(-11, 5)),
                      ("Answer: \\boxed{-\\frac{11}{5}}", Fraction(-11, 5)),
                      ("**Answer:** \\( E_2^{(2)} = \\frac{4}{1} \\)", Fraction(4)),
                      ("Answer: \\[ -\\tfrac{1}{3} \\]", Fraction(-1, 3))):
        p = k.parse_answer(text, "pt")
        assert p.status == "parsed" and p.values == (val,), (text, p)


def test_a2_angle_brackets_around_a_value_are_read():
    """A value wrapped in the format's angle brackets parses as the value; the
    unfilled placeholder itself does not parse."""
    assert k.parse_answer("Answer: <3/2>", "pt").values == (Fraction(3, 2),)
    assert k.parse_answer("Answer: <-11/5>", "pt").values == (Fraction(-11, 5),)
    p = k.parse_answer("Answer: <+100, +111>", "stab", 3)
    assert p.status == "parsed" and p.values == k.canonical_values("+100, +111", "stab")
    assert k.parse_answer("Answer: <p/q>", "pt").status != "parsed"
    assert k.parse_answer("Answer: <+bits, -bits, ...>", "stab", 4).status != "parsed"


# ---- stray angle brackets and stabilizer replies without an answer marker
def test_a4a_dangling_bracket_after_marker():
    from evidence_integration.quantum_checks import parse_answer
    p = parse_answer("work...\n\nAnswer: +000, -110>", "stab", 3)
    assert p.status == "parsed" and p.values == ("+000", "-110")
    p = parse_answer("Answer: <+000, -110", "stab", 3)
    assert p.status == "parsed"


def test_a4b_markerless_bare_and_sentence_forms():
    from evidence_integration.quantum_checks import parse_answer
    assert parse_answer("+000\n-111", "stab", 3).values == ("+000", "-111")
    p = parse_answer('The two signed computational-basis strings in the state\'s support are "+000" and "-111".', "stab", 3)
    assert p.status == "parsed" and p.values == ("+000", "-111")


def test_a4b_rejects_tool_calls_digits_and_prose():
    from evidence_integration.quantum_checks import parse_answer
    assert parse_answer("qcalc([-X1*X2*X3, +Z1*Z2, +Z1*Z3])", "stab", 3).status == "none"
    assert parse_answer("There are 2 strings: +000 and -111, since Z1Z2 = 1.", "stab", 3).status == "none"
    long = "First we compute. " * 6 + "+000 -111"
    assert parse_answer(long, "stab", 3).status == "none"
    # the markerless stabilizer reader does not apply to pt replies
    assert parse_answer("3\n1/2", "pt").status == "none"
