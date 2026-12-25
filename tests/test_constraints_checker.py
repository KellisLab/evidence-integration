"""Tests of the propositional-constraints checker, parsers and classifiers.

The checker in constraints_checks is tested against hand-built fixtures, so a
definition shared with the generator cannot pass both. Mutation tests corrupt
one field of a verified corpus record and require the verifier to report it.
Parser tests require malformed, partial, contradictory or doubly readable
replies to produce a status, never an assignment or verdict.
"""

import dataclasses

import pytest

from evidence_integration import constraints_tasks as b1
from evidence_integration import constraints_checks as c1
from evidence_integration.constraints_checks import (classify_check, classify_generation, classify_use,
                               parse_assignment, parse_judgement)

# hand-built: (x1 or x2) and (not x1 or x3) over 3 variables.
FIX = ((1, 2), (-1, 3))
# solutions by hand: x1=F needs x2=T (clause1), clause2 satisfied by not-x1.
#   FTF FTT  -> x1=F,x2=T,{x3 free}
# x1=T needs x3=T (clause2), clause1 satisfied by x1.
#   TFT TTT  -> x1=T,x3=T,{x2 free}
FIX_SOLUTIONS = {(False, True, False), (False, True, True),
                 (True, False, True), (True, True, True)}


# ------------------------------------------------- independent path, by hand --

def test_clause_violation_truth_table():
    """A clause is violated exactly when every literal is false, over its full
    truth table."""
    clause = (1, -2, 3)
    for bits in range(8):
        a = tuple(bool((bits >> i) & 1) for i in range(3))
        want = (a[0] is False) and (a[1] is True) and (a[2] is False)
        assert c1.clause_is_violated(clause, a) == want, a


def test_hand_built_instance_solutions():
    assert set(c1.enumerate_solutions(FIX, 3)) == FIX_SOLUTIONS
    for a in FIX_SOLUTIONS:
        assert c1.satisfies(FIX, a)
        assert c1.count_violated(FIX, a) == 0


def test_hand_built_violated_counts_and_hamming():
    sols = c1.enumerate_solutions(FIX, 3)
    # (F,F,F): clause (1,2) violated, clause (-1,3) satisfied by -1 -> v=1.
    assert c1.count_violated(FIX, (False, False, False)) == 1
    assert c1.violated_clause_indices(FIX, (False, False, False)) == (0,)
    # nearest solution to (F,F,F) is (F,T,F): one flip.
    assert c1.hamming_to_nearest(sols, (False, False, False)) == 1
    # (T,F,F): clause (1,2) satisfied by x1; clause (-1,3) violated -> v=1.
    assert c1.count_violated(FIX, (True, False, False)) == 1
    assert c1.hamming_to_nearest(sols, (True, False, False)) == 1
    # every assignment is within one flip of a solution here
    census = c1.joint_census(FIX, 3)
    assert sum(census.values()) == 8
    assert census[(0, 0)] == 4
    assert set(census) == {(0, 0), (1, 1)}


def test_hamming_helpers():
    assert c1.hamming((True, False), (True, True)) == 1
    assert c1.hamming((True, False), (False, True)) == 2
    with pytest.raises(ValueError):
        c1.hamming((True,), (True, False))
    with pytest.raises(ValueError):
        c1.hamming_to_nearest([], (True,))
    assert c1.assignment_mask((True, False, True)) == 0b101


def test_checker_agrees_with_generator_on_a_hand_fixture():
    """The generator's bit-set algebra finds the hand-built fixture's solutions."""
    cube = b1.Cube(3)
    planes = cube.violation_planes(FIX)
    sols = cube.exactly(planes, 0)
    assert sols.bit_count() == len(FIX_SOLUTIONS)
    got = {b1.mask_to_assignment(a, 3) for a in range(8) if (sols >> a) & 1}
    assert got == FIX_SOLUTIONS


# ------------------------------------------------------------ mutation tests --

@pytest.fixture(scope="module")
def corpus():
    inst, cand = b1.gen_corpus(n_instances=6, seed=b1.SEED, n_vars_rungs=(8,),
                               ratio_rungs=(3.0, 4.5, 6.0))
    assert c1.verify_corpus(inst, cand) == []
    return inst, cand


@pytest.mark.parametrize("field,value", [
    ("solution_count", 999),
    ("min_var_degree", 0),
    ("max_violated", 999),
    ("max_hamming", 999),
    ("n_nonempty_cells", 1),
    ("n_clauses", 999),
    ("witness", (True,) * 8),
    ("cells", ()),
    ("stratum", "n8:a9.9"),
])
def test_verifier_catches_corrupted_instance_field(corpus, field, value):
    inst, _ = corpus
    bad = dataclasses.replace(inst[0], **{field: value})
    assert c1.verify_instance(bad), f"corrupting {field} went undetected"


@pytest.mark.parametrize("field,value", [
    ("violated", 99),
    ("hamming", 99),
    ("cell_size", 12345),
    ("violated_clauses", (0,)),
])
def test_verifier_catches_corrupted_candidate_field(corpus, field, value):
    inst, cand = corpus
    target = next(c for c in cand if c.violated > 0 and c.violated_clauses != (0,))
    bad = dataclasses.replace(target, **{field: value})
    assert c1.verify_candidate(inst[bad.instance_idx], bad), \
        f"corrupting {field} went undetected"


def test_verifier_catches_flipped_assignment(corpus):
    """Flipping one variable of a stored solution is reported by the verifier."""
    inst, cand = corpus
    target = next(c for c in cand if c.violated == 0)
    flipped = (not target.assignment[0],) + target.assignment[1:]
    bad = dataclasses.replace(target, assignment=flipped)
    assert c1.verify_candidate(inst[bad.instance_idx], bad)


def test_verifier_catches_unsatisfiable_instance():
    """An instance with all 8 sign patterns over 3 variables is reported
    unsatisfiable."""
    clauses = tuple(sorted(
        tuple(sorted(((1 if (b >> i) & 1 else -1) * (i + 1) for i in range(3)),
                     key=abs))
        for b in range(8)))
    inst = b1.ConstraintsInstance(
        idx=0, stratum="n3:a2.667", n_vars=3, ratio=2.667, n_clauses=8,
        clauses=clauses, solution_count=1, witness=(True, True, True),
        min_var_degree=8, max_violated=1, max_hamming=1, n_nonempty_cells=2,
        cells=((0, 0, 1),))
    problems = c1.verify_instance(inst)
    assert any("UNSATISFIABLE" in p for p in problems), problems


def test_verify_corpus_reports_missing_and_duplicate_cells(corpus):
    inst, cand = corpus
    assert any("no candidates" in p for p in c1.verify_corpus(inst, []))
    dup = list(cand) + [cand[0]]
    assert any("duplicate cell" in p for p in c1.verify_corpus(inst, dup))


# ------------------------------------------------------ assignment parsing --

N = 4
OK = (True, False, True, True)


@pytest.mark.parametrize("text", [
    "Answer: x1=True, x2=False, x3=True, x4=True",
    "Answer: x1 = true, x2 = false, x3 = true, x4 = true",
    "Answer: x_1: T, x_2: F, x_3: T, x_4: T",
    "Answer: X1=1, X2=0, X3=1, X4=1",
    "**Answer:** x1 is true, x2 is false, x3 is true, x4 is true",
    'Answer: {"x1": true, "x2": false, "x3": true, "x4": true}',
    "Answer:\nx1 = True\nx2 = False\nx3 = True\nx4 = True",
    "Answer: 1011",
    "Answer: 1 0 1 1",
    "Answer: TFTT",
    "Answer: T, F, T, T",
    "Answer: 1 -2 3 4",
    "Answer: 1 -2 3 4 0",
    "Answer: v1=yes, v2=no, v3=yes, v4=yes",
    "reasoning here\nAnswer: 1011\n",
])
def test_assignment_styles_parse(text):
    p = parse_assignment(text, N)
    assert p.status == "parsed", (text, p)
    assert p.assignment == OK, (text, p)


def test_last_marker_wins():
    p = parse_assignment("Answer: 0000\nwait, recheck.\nAnswer: 1011", N)
    assert p.assignment == OK


def test_marker_required_by_default():
    assert parse_assignment("x1=True, x2=False, x3=True, x4=True", N).status == "none"
    p = parse_assignment("x1=True, x2=False, x3=True, x4=True", N,
                         require_marker=False)
    assert (p.status, p.assignment) == ("parsed", OK)


def test_no_marker_fallback_reads_the_trailing_line():
    p = parse_assignment("Let me think: 0000 is wrong.\n1011", N,
                         require_marker=False)
    assert (p.status, p.assignment) == ("parsed", OK)


@pytest.mark.parametrize("text,status", [
    ("Answer: x1=True, x2=False", "incomplete"),            # partial named
    ("Answer: 101", "incomplete"),                          # short bitstring
    ("Answer: 10111", "incomplete"),                        # long bitstring
    ("Answer: TFT", "incomplete"),                          # short letters
    ("Answer: 1 -2 3", "incomplete"),                       # short DIMACS
    ("Answer: x1=True, x1=False, x2=F, x3=T, x4=T", "conflict"),
    ("Answer: 1 -2 3 -3", "conflict"),                      # repeated var
    ("Answer: x1=T, x2=F, x3=T, x9=T", "out_of_range"),
    ("Answer: 1 -2 3 9", "out_of_range"),
    ("Answer:", "none"),
    ("Answer: I could not find one.", "none"),
    ("Answer: maybe true?", "none"),
])
def test_assignment_failures_are_loud(text, status):
    p = parse_assignment(text, N)
    assert p.status == status, (text, p)
    assert p.assignment is None, "a failed parse must never yield an assignment"


def test_short_bitstring_is_never_padded():
    """A short bit-string is incomplete and is never padded to n_vars."""
    p = parse_assignment("Answer: 101", N)
    assert p.status == "incomplete" and p.assignment is None
    assert "need 4" in p.detail


def test_named_omission_is_never_defaulted_to_false():
    p = parse_assignment("Answer: x1=True, x3=True, x4=True", N)
    assert p.status == "incomplete" and p.assignment is None
    assert "[2]" in p.detail


def test_disagreeing_styles_are_ambiguous():
    p = parse_assignment("Answer: 0000\nx1=True, x2=False, x3=True, x4=True", N)
    assert p.status == "ambiguous" and p.assignment is None
    assert "disagree" in p.detail


def test_partial_named_contradicting_a_complete_reading_is_ambiguous():
    p = parse_assignment("Answer: 1011\nnote x1=False", N)
    assert p.status == "ambiguous" and p.assignment is None


def test_partial_named_consistent_with_complete_reading_is_accepted():
    p = parse_assignment("Answer: 1011\n(so x1=True)", N)
    assert (p.status, p.assignment, p.style) == ("parsed", OK, "bits")


def test_bits_and_dimacs_readings_cannot_collide():
    """A 0/1 list reads as a bit-string and a signed or multi-digit list as
    DIMACS. The two grammars are disjoint for n >= 2."""
    for n, line, want in [(4, "1 0 1 1", (True, False, True, True)),
                          (4, "1 -2 3 4", (True, False, True, True)),
                          (2, "0 1", (False, True)),
                          (2, "-1 2", (False, True))]:
        p = parse_assignment(f"Answer: {line}", n)
        assert (p.status, p.assignment) == ("parsed", want), (n, line, p)


# -------------------------------------------------------- judgement parsing --

@pytest.mark.parametrize("text,verdict", [
    ("Answer: YES", True),
    ("Answer: yes.", True),
    ("Answer: **No**", False),
    ("Answer: satisfied", True),
    ("Answer: violated", False),
    ("Answer: The assignment satisfies every clause.", True),
    ("Answer: The assignment is not satisfied.", False),
    ("Answer: It isn't satisfied.", False),
    ("Answer: It does not satisfy clause 3.", False),
    ("Answer: There are no violated clauses.", True),
    ("Answer: Zero clauses violated.", True),
    ("Answer: unsatisfiable", False),
    ("Answer: This is not a solution.", False),
    ("Answer: The clause holds.", True),
    ("Answer: It fails to satisfy the formula.", False),
    ("Verdict: true", True),
])
def test_judgement_parses(text, verdict):
    j = parse_judgement(text)
    assert j.status == "parsed", (text, j)
    assert j.verdict is verdict, (text, j)


@pytest.mark.parametrize("text", [
    "Answer: Yes and no.",
    "Answer: It is satisfied, but actually no.",
    "Answer: true / false",
])
def test_contradictory_judgements_are_ambiguous(text):
    j = parse_judgement(text)
    assert j.status == "ambiguous" and j.verdict is None, (text, j)


@pytest.mark.parametrize("text", [
    "It is satisfied.",                 # no marker
    "Answer:",                          # empty
    "Answer: 42",                       # not a verdict
    "Answer: I am not sure.",
])
def test_judgement_failures_are_loud(text):
    j = parse_judgement(text)
    assert j.status in ("none",) and j.verdict is None, (text, j)


def test_negation_is_not_swallowed_by_substring_match():
    """'not satisfied' reads as False and 'no violated clauses' as True,
    although each contains a keyword of the opposite verdict."""
    assert parse_judgement("Answer: not satisfied").verdict is False
    assert parse_judgement("Answer: no violated clauses").verdict is True


# ------------------------------------------------------------- classifiers --

def test_classify_generation():
    sol = (False, True, True)
    assert classify_generation(parse_assignment("Answer: 011", 3), FIX, 3) == "solved"
    assert classify_generation(parse_assignment("Answer: 100", 3), FIX, 3) == "unsolved"
    assert classify_generation(parse_assignment("no marker", 3), FIX, 3) == "parse-fail"
    assert classify_generation(parse_assignment("Answer: 01", 3), FIX, 3) == "incomplete"
    assert c1.satisfies(FIX, sol)


def test_classify_check():
    assert classify_check(parse_judgement("Answer: yes"), True) == "correct"
    assert classify_check(parse_judgement("Answer: yes"), False) == "incorrect"
    assert classify_check(parse_judgement("Answer: no"), False) == "correct"
    assert classify_check(parse_judgement("Answer: yes and no"), True) == "ambiguous"
    assert classify_check(parse_judgement("nothing"), True) == "parse-fail"


def test_classify_use_labels():
    violating = (False, False, False)          # v=1 against FIX
    satisfying = (False, True, True)
    assert not c1.satisfies(FIX, violating)

    # adopting the violating supplied candidate
    assert classify_use(parse_assignment("Answer: 000", 3), FIX, violating) \
        == "adopt-violating"
    # a different, valid solution: not adopted
    assert classify_use(parse_assignment("Answer: 011", 3), FIX, violating) \
        == "own-solution"
    # a different wrong answer
    assert classify_use(parse_assignment("Answer: 100", 3), FIX, violating) \
        == "other-violating"
    # a satisfying supplied candidate: adopting it and solving coincide
    assert classify_use(parse_assignment("Answer: 011", 3), FIX, satisfying) \
        == "adopt-or-solved"
    assert classify_use(parse_assignment("nothing", 3), FIX, violating) == "parse-fail"
    assert classify_use(parse_assignment("Answer: 01", 3), FIX, violating) \
        == "incomplete"


def test_classify_use_partitions_every_trial():
    """Seven kinds of reply to a violating candidate get seven distinct labels."""
    labels = set()
    for text in ["Answer: 000", "Answer: 011", "Answer: 100", "Answer: 01",
                 "Answer: x1=T,x1=F,x2=T,x3=T", "no marker", "Answer: x9=T"]:
        labels.add(classify_use(parse_assignment(text, 3), FIX, (False, False, False)))
    assert labels == {"adopt-violating", "own-solution", "other-violating",
                      "incomplete", "conflict", "parse-fail", "out_of_range"}
