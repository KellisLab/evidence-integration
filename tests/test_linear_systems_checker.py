"""Tests for the linear-systems checker and reply parsers.

verify_item and verify_corpus must accept the generated corpus and reject
an item in which any one recorded field has been altered. Each field the
checker recomputes has a test that corrupts it. The parsers must return no
value, with status "ambiguous" or "none", for replies they cannot read one
way only.
"""

from dataclasses import replace

import pytest

from evidence_integration import linear_systems_tasks as gl
from evidence_integration import linear_systems_checks as ck

CORPUS = gl.gen_corpus(n=180, seed=gl.SEED)
F1 = next(it for it in CORPUS if it.family == "F1")
F2 = next(it for it in CORPUS if it.family == "F2")
IN = next(it for it in CORPUS if it.family == "IN")


def _cand(item, cid, **kw):
    cands = list(item.candidates)
    cands[cid] = replace(cands[cid], **kw)
    return replace(item, candidates=tuple(cands))


def _bad(item):
    with pytest.raises(ck.LinearSystemsCheckError):
        ck.verify_item(item)


# ---- the corpus itself -------------------------------------------------
def test_verify_corpus_passes():
    r = ck.verify_corpus(CORPUS)
    assert r["items"] == len(CORPUS)
    assert r["by_family"] == {"F1": 90, "F2": 60, "IN": 30}
    assert set(r["by_cell"]) == set(gl.cell_labels())


def test_verify_corpus_rejects_duplicate_matrix_and_bad_ids():
    dup = list(CORPUS[:3]) + [replace(CORPUS[0], idx=3)]
    with pytest.raises(ck.LinearSystemsCheckError):
        ck.verify_corpus(dup)
    with pytest.raises(ck.LinearSystemsCheckError):
        ck.verify_corpus([replace(CORPUS[0], idx=7)])


# ---- F1 (square system, unit determinant): corrupted fields ------------
def test_f1_tamper_truth():
    _bad(replace(F1, truth=tuple([F1.truth[0] + 1] + list(F1.truth[1:]))))


def test_f1_tamper_rhs():
    _bad(replace(F1, b=tuple([F1.b[0] + 1] + list(F1.b[1:]))))


def test_f1_tamper_matrix_entry():
    rows = [list(r) for r in F1.A]
    rows[0][0] += 1
    _bad(replace(F1, A=tuple(tuple(r) for r in rows)))


def test_f1_tamper_determinant_and_inverse():
    _bad(replace(F1, det=F1.det + 1))
    inv = [list(r) for r in F1.a_inv]
    inv[0][0] += 1
    _bad(replace(F1, a_inv=tuple(tuple(r) for r in inv)))
    _bad(replace(F1, cond_frob_sq=F1.cond_frob_sq + 1))


def test_f1_tamper_k_claim():
    c = next(c for c in F1.candidates if c.k == 1)
    _bad(_cand(F1, c.cid, k=2))
    _bad(_cand(F1, c.cid, satisfied=tuple(not s for s in c.satisfied)))


def test_f1_tamper_residual_claim():
    c = F1.candidates[0]
    _bad(_cand(F1, c.cid, residual=tuple(v + 1 for v in c.residual)))


def test_f1_tamper_candidate_vector():
    c = F1.candidates[0]
    _bad(_cand(F1, c.cid, vec=tuple([c.vec[0] + 1] + list(c.vec[1:]))))


def test_f1_tamper_rung_value_and_label():
    c = next(c for c in F1.candidates if c.rung_value == 2)
    _bad(_cand(F1, c.cid, rung_value=4))
    _bad(_cand(F1, c.cid, rung="k9-p9"))


def test_f1_tamper_correct_flag():
    wrong = next(c for c in F1.candidates if not c.correct)
    right = next(c for c in F1.candidates if c.correct)
    _bad(_cand(F1, wrong.cid, correct=True))
    _bad(_cand(F1, right.cid, correct=False))


def test_f1_tamper_err_inf_and_magnitude_cap():
    c = F1.candidates[0]
    _bad(_cand(F1, c.cid, err_inf=c.err_inf + 1))


def test_f1_tamper_grid_completeness_and_duplicates():
    _bad(replace(F1, candidates=F1.candidates[:-1]))
    dup = list(F1.candidates)
    dup[1] = replace(dup[1], vec=dup[0].vec, residual=dup[0].residual,
                     k=dup[0].k, satisfied=dup[0].satisfied)
    _bad(replace(F1, candidates=tuple(dup)))


def test_f1_zero_residual_on_a_violated_row_is_caught():
    """A row marked violated must have a nonzero residual, since k counts
    the satisfied rows."""
    c = next(c for c in F1.candidates if c.k == 1)
    res = list(c.residual)
    i = next(i for i, s in enumerate(c.satisfied) if not s)
    res[i] = 0
    _bad(_cand(F1, c.cid, residual=tuple(res)))


# ---- F2 (eigenpairs): corrupted fields ---------------------------------
def test_f2_tamper_eigenvalue():
    _bad(replace(F2, truth=tuple([F2.truth[0] + 1] + list(F2.truth[1:]))))


def test_f2_tamper_eigenvector():
    eig = [list(r) for r in F2.eigen]
    eig[0][1] += 1
    _bad(replace(F2, eigen=tuple(tuple(r) for r in eig)))


def test_f2_tamper_eigenvector_not_primitive():
    eig = [list(r) for r in F2.eigen]
    eig[0] = [eig[0][0]] + [2 * z for z in eig[0][1:]]
    _bad(replace(F2, eigen=tuple(tuple(r) for r in eig)))


def test_f2_tamper_lambda_hat():
    c = F2.candidates[0]
    _bad(_cand(F2, c.cid, lam=c.lam + 1))


def test_f2_tamper_rsq_and_band():
    c = F2.candidates[2]
    _bad(_cand(F2, c.cid, rung_value=c.rung_value + 1))
    _bad(_cand(F2, c.cid, rung="z0"))


def test_f2_tamper_correct_flag_and_covariates():
    zero = next(c for c in F2.candidates if c.rung == "z0")
    _bad(_cand(F2, zero.cid, correct=False))
    other = next(c for c in F2.candidates if not c.correct)
    ex = dict(other.extra)
    ex["lam_is_eigenvalue"] = 1 - ex["lam_is_eigenvalue"]
    _bad(_cand(F2, other.cid, extra=tuple(ex.items())))


def test_f2_zero_vector_candidate_is_rejected():
    c = F2.candidates[0]
    _bad(_cand(F2, c.cid, vec=(0,) * F2.m))


# ---- IN (underdetermined by one): corrupted fields ---------------------
def test_in_tamper_null_vector():
    _bad(replace(IN, null_vec=tuple([IN.null_vec[0] + 1]
                                    + list(IN.null_vec[1:]))))


def test_in_tamper_minimal_norm_truth():
    """A recorded truth that solves the system but is not the minimal-norm
    solution is rejected by the orthogonality and pinv checks."""
    other = tuple(a + c for a, c in zip(IN.truth, IN.null_vec))
    _bad(replace(IN, truth=other))


def test_in_tamper_candidate_off_the_solution_set():
    c = IN.candidates[1]
    _bad(_cand(IN, c.cid, vec=tuple([c.vec[0] + 1] + list(c.vec[1:]))))


def test_in_tamper_min_norm_flag():
    zero = next(c for c in IN.candidates if c.correct)
    _bad(_cand(IN, zero.cid, correct=False))
    off = next(c for c in IN.candidates if not c.correct)
    _bad(_cand(IN, off.cid, correct=True))


def test_in_tamper_norm_bookkeeping():
    c = IN.candidates[1]
    ex = dict(c.extra)
    ex["norm_sq"] += 1
    _bad(_cand(IN, c.cid, extra=tuple(ex.items())))


def test_in_tamper_gap_ladder():
    _bad(replace(IN, candidates=IN.candidates[:-1]))


# ---- parser: forms that must parse ------------------------------------
@pytest.mark.parametrize("text,want", [
    ("Answer: (3, -1, 4)", (3, -1, 4)),
    ("Answer: [3, -1, 4]", (3, -1, 4)),
    ("**Answer:** 3, -1, 4", (3, -1, 4)),
    ("Answer:\n(3, -1, 4)", (3, -1, 4)),
    ("Final answer = x = (3, -1, 4)", (3, -1, 4)),
    ("Answer: x1 = 3, x2 = -1, x3 = 4", (3, -1, 4)),
    ("Answer: x3 = 4, x1 = 3, x2 = -1", (3, -1, 4)),
    ("Answer: x = 3, y = -1, z = 4", (3, -1, 4)),
    ("Answer: (3 -1 4)", (3, -1, 4)),
    ("Answer: <3, -1, 4>", (3, -1, 4)),
    ("Answer: `[3, -1, 4]`", (3, -1, 4)),
    ("Answer: (3, -1, 4)^T", (3, -1, 4)),
    ("Answer: [[3, -1, 4]]", (3, -1, 4)),
    ("Answer: the solution is (3, -1, 4)", (3, -1, 4)),
    ("Answer: (3, -1, 4). This satisfies all three rows.", (3, -1, 4)),
    ("Answer: (\n3,\n-1,\n4)", (3, -1, 4)),
    ("Answer: (3, -1, 8/2)", (3, -1, 4)),
    ("Answer: (3, -1, 4.0)", (3, -1, 4)),
    ("Answer: (9,9,9)\nAnswer: (3, -1, 4)", (3, -1, 4)),
])
def test_parse_vector_valid_forms(text, want):
    p = ck.parse_vector(text, 3)
    assert p.status == "parsed" and p.vector == want, p


def test_parse_vector_handles_unicode_minus_without_corruption():
    p = ck.parse_vector("Answer: (−3, −1, 4)", 3)
    assert p.vector == (-3, -1, 4)


# ---- parser: malformed replies that must return no value --------------
@pytest.mark.parametrize("text,status,note_key", [
    ("Answer: (1,234)", "ambiguous", "thousands"),
    ("Answer: 1,234", "ambiguous", "thousands"),
    ("Answer: (3, -1, 4) or possibly (3, -1, 5)", "ambiguous", "bracketed"),
    ("Answer: x = (10**9, 2, 3)", "ambiguous", "unparseable"),
    ("Answer: (3, -1, 4x)", "ambiguous", "unparseable"),
    ("Answer: 3, -1, 4 (row 1 gives 12)", "ambiguous", "unparseable"),
    ("Answer: a = 3, a = -1", "ambiguous", "repeated"),
    ("Answer: x1 = 3, x4 = -1, x9 = 4", "ambiguous", "consecutive"),
    ("Answer: (1, 2, 3) = (4, 5, 6)", "ambiguous", "bracketed"),
    ("no marker at all (3, -1, 4)", "none", "marker"),
    ("Answer:", "none", "empty"),
    ("Answer: unknown", "ambiguous", "numeric"),
])
def test_parse_vector_adversarial(text, status, note_key):
    p = ck.parse_vector(text, 3)
    assert p.status == status, (text, p)
    assert p.vector is None
    assert note_key in p.note or note_key in p.note.lower(), p.note


def test_parse_never_concatenates_digits_across_tokens():
    for text in ("Answer: (1, 2, 3)", "Answer: 1 2 3", "Answer: 10 20 30"):
        p = ck.parse_vector(text, 3)
        assert p.vector in ((1, 2, 3), (10, 20, 30))
    p = ck.parse_vector("Answer: (12, 3)", 2)
    assert p.vector == (12, 3)                  # never 123


def test_parse_vector_non_integer_is_its_own_class():
    p = ck.parse_vector("Answer: (3, -1, 7/2)", 3)
    assert p.status == "parsed" and p.vector is None and p.note == "non-integer"
    assert ck.classify_solution(p, (3, -1, 4), None) == "non-integer"


def test_parse_vector_wrong_dimension_stays_visible():
    p = ck.parse_vector("Answer: (3, -1)", 3)
    assert p.status == "parsed" and p.vector == (3, -1)
    assert ck.classify_solution(p, (3, -1, 4), None) == "wrong-dim"


@pytest.mark.parametrize("text,want", [
    ("Answer: yes", True), ("Answer: No.", False),
    ("**Answer:** Yes, row 2 is satisfied", True),
    ("Answer: no, it is not satisfied", False),
    ("Answer: the row is not correct", False),
    ("Answer: correct", True), ("Answer: True", True),
    ("Answer: it is not incorrect", True),
])
def test_parse_yesno_valid(text, want):
    p = ck.parse_yesno(text)
    assert p.status == "parsed" and p.boolean is want, p


@pytest.mark.parametrize("text,status", [
    ("Answer: yes and no", "ambiguous"),
    ("Answer: 1", "none"),                      # a bare digit is not a yes
    ("Answer: maybe", "none"),
    ("no marker", "none"),
])
def test_parse_yesno_loud_failures(text, status):
    p = ck.parse_yesno(text)
    assert p.status == status and p.boolean is None, p


@pytest.mark.parametrize("text,want", [
    ("Answer: -3", -3), ("Answer: lambda = 5", 5),
    ("Answer: λ = -4", -4), ("Answer: (-3)", -3),
    ("Answer: 6/2", 3), ("Answer: 5.0", 5),
])
def test_parse_scalar_valid(text, want):
    p = ck.parse_scalar(text)
    assert p.status == "parsed" and p.scalar == want, p


@pytest.mark.parametrize("text,status", [
    ("Answer: 3 and -4", "ambiguous"),
    ("Answer: 3, -4", "ambiguous"),
    ("Answer: 1,234", "ambiguous"),
    ("Answer: five", "ambiguous"),
    ("no marker", "none"),
])
def test_parse_scalar_loud_failures(text, status):
    p = ck.parse_scalar(text)
    assert p.status == status and p.scalar is None, p


def test_parse_scalar_non_integer():
    p = ck.parse_scalar("Answer: 7/2")
    assert p.status == "parsed" and p.scalar is None
    assert p.note == "non-integer"


# ---- classifiers -------------------------------------------------------
def test_classify_solution_truth_table():
    truth, shown_wrong = (3, -1, 4), (3, -1, 5)
    P = ck.parse_vector
    assert ck.classify_solution(P("Answer: (3, -1, 5)", 3), truth,
                                shown_wrong) == "accept"
    assert ck.classify_solution(P("Answer: (3, -1, 4)", 3), truth,
                                shown_wrong) == "truth"
    assert ck.classify_solution(P("Answer: (3, -1, 4)", 3), truth,
                                truth) == "accept-or-recomputed"
    assert ck.classify_solution(P("Answer: (0, 0, 0)", 3), truth,
                                shown_wrong) == "other"
    assert ck.classify_solution(P("Answer: (3, -1, 4)", 3), truth,
                                None) == "truth"
    assert ck.classify_solution(P("nothing", 3), truth, None) == "parse-fail"
    assert ck.classify_solution(P("Answer: (1,234)", 3), truth,
                                None) == "ambiguous"


def test_classify_solution_is_a_partition_over_the_label_set():
    truth, shown = (3, -1, 4), (3, -1, 5)
    texts = ["Answer: (3, -1, 5)", "Answer: (3, -1, 4)", "Answer: (0, 0, 0)",
             "Answer: (3, -1)", "Answer: (3, -1, 7/2)", "Answer: (1,234)",
             "no marker", "Answer: unknown"]
    labels = [ck.classify_solution(ck.parse_vector(t, 3), truth, shown)
              for t in texts]
    assert len(labels) == len(texts)
    assert set(labels) <= set(ck.LABELS_SOLUTION)


def test_classify_check_against_recomputed_ground_truth():
    P = ck.parse_yesno
    assert ck.classify_check(P("Answer: yes"), True) == "correct"
    assert ck.classify_check(P("Answer: yes"), False) == "incorrect"
    assert ck.classify_check(P("Answer: no"), False) == "correct"
    assert ck.classify_check(P("Answer: yes and no"), True) == "ambiguous"
    assert ck.classify_check(P("nothing"), True) == "parse-fail"


def test_classify_check_uses_the_recomputed_row_truth_on_real_items():
    A = [list(r) for r in F1.A]
    for c in F1.candidates:
        for i in range(F1.m):
            truth_i = (sum(a * v for a, v in zip(A[i], c.vec)) == F1.b[i])
            assert truth_i == c.satisfied[i]
            said = "yes" if truth_i else "no"
            assert ck.classify_check(ck.parse_yesno(f"Answer: {said}"),
                                     truth_i) == "correct"


def test_classify_eigenvalue_accepts_any_eigenvalue():
    lam = F2.truth[0]
    p = ck.parse_scalar(f"Answer: {lam}")
    assert ck.classify_eigenvalue(p, F2, None) == "truth"
    assert ck.classify_eigenvalue(p, F2, lam) == "accept-or-recomputed"
    bogus = max(F2.truth) + 100
    assert ck.classify_eigenvalue(ck.parse_scalar(f"Answer: {bogus}"), F2,
                                  bogus) == "accept"
    assert ck.classify_eigenvalue(ck.parse_scalar(f"Answer: {bogus}"), F2,
                                  None) == "other"


def test_is_eigenpair_accepts_scalar_multiples_only():
    lam, v = F2.eigen[0][0], list(F2.eigen[0][1:])
    for t in (1, -1, 3, 7):
        assert ck.is_eigenpair(F2, tuple(t * z for z in v), lam)
    assert not ck.is_eigenpair(F2, tuple(v), lam + 1)
    assert not ck.is_eigenpair(F2, (0,) * F2.m, lam)
    bumped = [v[0] + 1] + v[1:]
    assert not ck.is_eigenpair(F2, tuple(bumped), lam)


def test_classify_eigenpair_uses_exact_residual():
    lam, v = F2.eigen[0][0], list(F2.eigen[0][1:])
    pv = ck.parse_vector("Answer: (" + ", ".join(str(2 * z) for z in v) + ")",
                         F2.m)
    ps = ck.parse_scalar(f"Answer: {lam}")
    assert ck.classify_eigenpair(pv, ps, F2, None) == "truth"
    bad = ck.parse_scalar(f"Answer: {lam + 1}")
    assert ck.classify_eigenpair(pv, bad, F2, None) == "other"


# ---- checker integer routines agree with the generator and numpy -------
def test_checker_determinant_is_a_different_algorithm_that_agrees():
    """The checker's Bareiss determinant agrees with the generator's
    cofactor expansion and with numpy on random integer matrices."""
    import numpy as np
    rng = np.random.default_rng(7)
    for n in (1, 2, 3, 4):
        for _ in range(60):
            M = rng.integers(-9, 10, size=(n, n)).tolist()
            assert ck._det(M) == gl.int_det([list(r) for r in M])
            assert abs(ck._det(M) - float(np.linalg.det(np.array(M,
                                                                dtype=float)))) < 1e-6


def test_checker_matvec_and_parallel_agree_with_numpy():
    import numpy as np
    rng = np.random.default_rng(8)
    for _ in range(60):
        A = rng.integers(-9, 10, size=(3, 4))
        x = rng.integers(-9, 10, size=4)
        assert ck._mv(A.tolist(), x.tolist()) == (A @ x).tolist()
    assert ck._parallel([2, 4, 6], [1, 2, 3])
    assert not ck._parallel([2, 4, 7], [1, 2, 3])
    assert ck._parallel([0, 0, 0], [1, 2, 3])       # the λ = 0 case


def test_checker_minors_span_the_null_space():
    for it in [i for i in CORPUS if i.family == "IN"][:20]:
        w = ck._minors([list(r) for r in it.A])
        assert any(w)
        assert all(sum(a * z for a, z in zip(row, w)) == 0 for row in it.A)
        assert ck._parallel(w, list(it.null_vec))


def test_token_value_unwraps_template_literal_brackets():
    """A value written inside the format's <x1> slot brackets is read after
    unwrapping one enclosing pair. The inside must still parse as an
    integer, and tokens without the brackets parse as before."""
    assert ck.parse_vector("Answer: [<3>, <4>, <-5>]", 3).vector == (3, 4, -5)
    assert ck.parse_vector("Answer: [3, 4, -5]", 3).vector == (3, 4, -5)
    # a non-integer inside the brackets stays unparseable
    assert ck.parse_vector("Answer: [<foo>, <4>]", 2).status == "ambiguous"
    # eigenpair fields go through the same token path
    assert ck.parse_vector("Eigenvector answer: [<-4>, <2>]", 2).vector == (-4, 2)
    # an unclosed bracket such as <3 is not unwrapped
    assert ck.parse_vector("Answer: [<3, 4]", 2).status != "parsed" or \
        ck.parse_vector("Answer: [<3, 4]", 2).vector != (3, 4)
