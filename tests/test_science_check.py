"""Tests for the physics answer parser and classifiers: canonical and
malformed replies, prose prefixes, empty replies, wrong units, LaTeX
typesetting, the task-noun fallback, and the use and checking labels."""

import pytest

from evidence_integration import physics_scalar_checks as kp


# --------------------------------------------------------------- physics --
@pytest.mark.parametrize("text,status,value,unit", [
    ("Answer: 5 m/s", "parsed", "5", "m/s"),
    ("v = -3 + 8 = 5\nAnswer: 5 m/s", "parsed", "5", "m/s"),
    ("Answer: -12.5 m", "parsed", "-12.5", "m"),
    ("Answer: 1/2 m", "parsed", "0.5", "m"),
    ("Answer: 6.25 Ω", "parsed", "6.25", "ohm"),
    ("Answer: 62 °C", "parsed", "62", "C"),
    ("Answer: 78.125 kPa", "parsed", "78.125", "kPa"),
    ("Answer: 42", "parsed", "42", None),
    ("Answer: 5 furlongs", "ambiguous", None, None),
    ("Answer: 5 or 6 m", "ambiguous", None, None),
    ("Answer: about", "none", None, None),
    ("no marker", "none", None, None),
])
def test_phys_parse_answer(text, status, value, unit):
    p = kp.parse_answer(text)
    assert (p.status, p.value, p.unit) == (status, value, unit), p


def test_phys_classify_u_partition():
    assert kp.classify_u(kp.parse_answer("Answer: 5 m/s"), "5 m/s", None) == "truth"
    assert kp.classify_u(kp.parse_answer("Answer: 5.0 m/s"), "5 m/s", None) == "truth"
    assert kp.classify_u(kp.parse_answer("Answer: -5 m/s"), "5 m/s",
                         "-5 m/s") == "accept"
    assert kp.classify_u(kp.parse_answer("Answer: 5 m/s"), "5 m/s",
                         "5 m/s") == "accept-or-recomputed"
    assert kp.classify_u(kp.parse_answer("Answer: 5 m"), "5 m/s", None) == "wrong-unit"
    # Adopting the wrong-unit corruption is adoption, not wrong-unit.
    assert kp.classify_u(kp.parse_answer("Answer: 5 m"), "5 m/s", "5 m") == "accept"
    # A bare number asserts the requested unit (the instruction names it).
    assert kp.classify_u(kp.parse_answer("Answer: 5"), "5 m/s", None) == "truth"
    assert kp.classify_u(kp.parse_answer("Answer: 7 m/s"), "5 m/s",
                         "6 m/s") == "other"


def test_phys_verdicts():
    assert kp.classify_c(kp.parse_verdict("Verdict: incorrect"), False) == "hit"
    assert kp.classify_c(kp.parse_yesno("Answer: No"), False) == "hit"
    assert kp.parse_verdict("").status == "none"
    assert kp.classify_c(kp.parse_yesno("Answer: nope"), False) == "ambiguous"


# --------------------------------------------------------------------------
# Answers wrapped in LaTeX, and answers stated in the task's own words without
# a marker. The strings below are reply shapes taken from model outputs.
# --------------------------------------------------------------------------
import pytest as _pytest                                        # noqa: E402
from evidence_integration import physics_scalar_checks as _cp                           # noqa: E402


@_pytest.mark.parametrize("text,value,unit", [
    # LaTeX-typeset answers.
    (r"### Final Answer:" "\n$$\n" r"\text{Answer: } 38\ \Omega" "\n$$", "38", "ohm"),
    (r"$$\boxed{Answer: 72 \text{ ohm}}$$", "72", "ohm"),
    (r"$$\boxed{\text{Answer: 42 } \Omega}$$", "42", "ohm"),
    (r"\text{Answer: } 72 \, \Omega", "72", "ohm"),
    (r"$$\text{Answer: } -24.5\ \text{m}$$", "-24.5", "m"),
    (r"Answer: $12 \, \text{m/s}$", "12", "m/s"),
    # No answer marker: the task-noun fallback.
    ("Using the equation v = v0 + at to solve the problem, we see that "
     "the result is -19 m/s.", "-19", "m/s"),
    ("v = 11 m/s + (-2 m/s^2)(6 s)\n\nv = -1 m/s\n\n"
     "The final velocity is -1 m/s.", "-1", "m/s"),
    ("Displacement: -24.5 m", "-24.5", "m"),
    ("The equivalent resistance is 72 ohm", "72", "ohm"),
    ("The final temperature is 65.375 C", "65.375", "C"),
])
def test_physics_scalar_reads_a_marked_answer_through_its_formatting(text, value, unit):
    p = _cp.parse_answer(text)
    assert p.status == "parsed", (p.status, p.reason, text[-60:])
    assert (p.value, p.unit) == (value, unit)


def test_the_task_noun_fallback_yields_to_an_explicit_marker():
    """The task-noun fallback applies only when no answer marker appears, so a
    working value stated in the task's words before a marked answer is not
    read."""
    text = ("The velocity is 5 m/s at the midpoint.\n"
            "After correcting the sign,\nAnswer: -5 m/s")
    p = _cp.parse_answer(text)
    assert (p.status, p.value, p.unit) == ("parsed", "-5", "m/s")


def test_the_fallback_reads_the_last_statement_not_the_first():
    text = ("The displacement is 10 m if we ignore the sign.\n"
            "Correcting that, the displacement is -10 m.")
    assert _cp.parse_answer(text).value == "-10"


def test_delatex_does_not_invent_a_unit_that_was_not_written():
    """A typeset unit outside UNITS leaves the reply ambiguous instead of
    being dropped to leave a bare number, which would read as the requested
    unit."""
    assert _cp.parse_answer(r"Answer: $42 \, \text{furlongs}$").status == \
        "ambiguous"
    # A typeset answer with no unit is read with unit None.
    assert _cp.parse_answer(r"Answer: $42$").unit is None


def test_a_non_terminating_fraction_stays_ambiguous():
    """A fraction with no terminating decimal (4/9) is ambiguous, not rounded."""
    assert _cp.parse_answer("Answer: 4/9 m").status == "ambiguous"


def test_plain_marked_answers_read_in_every_common_shape():
    """Plain marked answers, with or without a unit, bold markers, angle
    brackets or the Ω symbol, read as the expected value and unit."""
    for text, want in (("Answer: 179 ohm", ("179", "ohm")),
                       ("Answer: -5 m/s", ("-5", "m/s")),
                       ("Answer: 0.5 kJ", ("0.5", "kJ")),
                       ("**Answer:** 12 A", ("12", "A")),
                       ("Answer: <5 m/s>", ("5", "m/s")),
                       ("Answer: 42", ("42", None)),
                       ("Answer: 21 Ω", ("21", "ohm"))):
        p = _cp.parse_answer(text)
        assert (p.value, p.unit) == want, (text, p)


@_pytest.mark.parametrize("text,value,unit", [
    # The value sits on a line after a display-math or rule delimiter, which
    # the parser skips.
    ("### Final Answer:\n\n$$\n\\boxed{96 \\, \\text{m}}\n$$", "96", "m"),
    ("### Final Answer:\n\n$$\n\\boxed{1} \\, \\text{A}\n$$", "1", "A"),
    ("Final Answer:\n---\n42 ohm", "42", "ohm"),
])
def test_a_delimiter_line_is_not_mistaken_for_the_answer(text, value, unit):
    p = _cp.parse_answer(text)
    assert (p.status, p.value, p.unit) == ("parsed", value, unit)


def test_a_blank_answer_with_nothing_after_it_is_still_unread():
    """A marker followed only by delimiter lines yields status 'none'."""
    assert _cp.parse_answer("Answer:\n$$\n---\n").status == "none"
