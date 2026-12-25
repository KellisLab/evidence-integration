"""Tests for the linear-systems generator: determinism, recomputation of
every truth and every candidate's k and residual, exact enumeration showing
each matrix can fill every cell, distinct candidates, exact rungs, and the
difficulty classes.

Truths and candidate properties are recomputed from item.A with integer
arithmetic or numpy, not taken from the generator's intermediate values.
"""

import itertools
import statistics
from collections import Counter, defaultdict

import numpy as np
import pytest

from evidence_integration import linear_systems_tasks as gl

CORPUS = gl.gen_corpus(n=360, seed=gl.SEED)      # 10 items per cell
F1 = [it for it in CORPUS if it.family == "F1"]
F2 = [it for it in CORPUS if it.family == "F2"]
IN = [it for it in CORPUS if it.family == "IN"]


# ---- determinism -------------------------------------------------------
def test_determinism_byte_identical():
    again = gl.gen_corpus(n=360, seed=gl.SEED)
    assert [it.to_dict() for it in again] == [it.to_dict() for it in CORPUS]


def test_seed_sensitivity():
    other = gl.gen_corpus(n=360, seed=gl.SEED + 1)
    assert [it.A for it in other] != [it.A for it in CORPUS]


def test_no_float_anywhere_in_corpus():
    """Every recorded quantity is an exact integer, so regeneration does not
    depend on the platform's floating point."""
    def walk(v):
        if isinstance(v, dict):
            for z in v.values():
                walk(z)
        elif isinstance(v, (list, tuple)):
            for z in v:
                walk(z)
        else:
            assert not isinstance(v, float), v
    for it in CORPUS[:60]:
        walk(it.to_dict())


def test_stratification_counts():
    per = Counter(it.cell for it in CORPUS)
    assert set(per) == set(gl.cell_labels())
    assert min(per.values()) == max(per.values()) == 360 // 36
    assert [it.idx for it in CORPUS] == list(range(len(CORPUS)))


# ---- F1: square system with unit determinant ---------------------------
def test_f1_matrix_invariants():
    for it in F1:
        A = np.array(it.A, dtype=np.int64)
        cls = gl.F1_A_CLASSES[dict(it.params)["a_class"]]
        assert gl.int_det(list(map(list, it.A))) == it.det
        assert abs(it.det) == 1
        assert int(np.abs(A).min()) >= 1            # no zero entries in A
        assert cls.entry_min <= int(np.abs(A).max()) <= cls.entry_max
        Ai = np.array(it.a_inv, dtype=np.int64)
        assert np.array_equal(A @ Ai, np.eye(it.m, dtype=np.int64))
        assert int(np.abs(Ai).max()) <= cls.inv_max
        assert it.cond_frob_sq <= cls.condf_sq
        assert len({tuple(r) for r in it.A}) == it.m
        assert min(abs(v) for v in it.b) >= gl.F1_B_MIN
        assert gl.matvec(list(map(list, it.A)), it.truth) == list(it.b)


def test_f1_conditioning_bounds_error_by_residual():
    """A candidate's error is bounded by ‖A⁻¹‖ times its residual, so a small
    residual means a candidate close to the truth."""
    for it in F1:
        Ai = np.array(it.a_inv, dtype=np.int64)
        bound = int(np.abs(Ai).sum(axis=1).max())
        for c in it.candidates:
            assert c.err_inf <= bound * max(abs(v) for v in c.residual) or \
                c.k == it.m
        assert float(np.linalg.cond(np.array(it.A, dtype=np.float64))) < 3000


def test_f1_k_is_exact_recomputed_independently():
    for it in F1:
        A = list(map(list, it.A))
        for c in it.candidates:
            res = [rv - bv for rv, bv in zip(gl.matvec(A, c.vec), it.b)]
            assert tuple(res) == c.residual
            assert sum(v == 0 for v in res) == c.k          # exactly k rows
            assert tuple(v == 0 for v in res) == c.satisfied
            assert (c.k == it.m) == (tuple(c.vec) == tuple(it.truth))
            assert (c.k == it.m) == c.correct


def test_f1_violated_residuals_are_exactly_the_rung_and_nonzero():
    for it in F1:
        for c in it.candidates:
            viol = [abs(v) for v, s in zip(c.residual, c.satisfied) if not s]
            if c.k == it.m:
                assert viol == [] and c.rung_value == 0
            else:
                assert viol and set(viol) == {c.rung_value}
                assert 0 not in viol
                assert c.rung_value in gl.F1_RUNGS


def test_f1_grid_complete_per_item():
    want = {(k, rho) for k in range(3) for rho in gl.F1_RUNGS}
    for it in F1:
        got = {(c.k, c.rung_value) for c in it.candidates}
        full = {(k, rho) for k in range(it.m) for rho in gl.F1_RUNGS} \
            | {(it.m, 0)}
        assert got == full
        assert want <= got
        assert len(it.candidates) == it.m * len(gl.F1_RUNGS) + 1


def test_f1_magnitude_cap_and_matching_across_k():
    """Each candidate's error is at most F1_ERR_PER_RUNG times its rung, and
    at a fixed rung the median error is matched across k within a factor
    of two. Error grows with the rung, since ‖x̂ − x‖ scales with ρ."""
    by = defaultdict(list)
    for it in F1:
        for c in it.candidates:
            assert c.err_inf <= gl.F1_ERR_PER_RUNG * c.rung_value
            assert c.err_inf == max(abs(a - t)
                                    for a, t in zip(c.vec, it.truth))
            if c.k < it.m:
                by[(it.m, c.rung_value)].append((c.k, c.err_inf))
    for (m, rho), rows in by.items():
        med = {k: statistics.median([e for kk, e in rows if kk == k])
               for k in range(m)}
        assert max(med.values()) <= 2.0 * min(med.values()), (m, rho, med)


def test_f1_no_collisions():
    for it in F1:
        vecs = [c.vec for c in it.candidates]
        assert len(set(vecs)) == len(vecs)
        assert len({c.residual for c in it.candidates}) == len(vecs)
        for c in it.candidates:
            if c.k < it.m:
                assert tuple(c.vec) != tuple(it.truth)


def test_f1_satisfied_row_positions_balanced():
    """Among partially satisfied candidates, each row position is satisfied
    between 35% and 65% of the time, so position does not predict which
    rows hold."""
    hit, tot = Counter(), Counter()
    for it in F1:
        for c in it.candidates:
            if 0 < c.k < it.m:
                for i, s in enumerate(c.satisfied):
                    tot[(it.m, i)] += 1
                    hit[(it.m, i)] += int(s)
    for key, n in tot.items():
        assert 0.35 < hit[key] / n < 0.65, (key, hit[key] / n)


def test_f1_cell_feasibility_exact_enumeration_every_matrix():
    """Exact enumeration shows every accepted matrix supplies at least one
    candidate for every (k, rung) cell, and each enumerated realization has
    the stated zero pattern and rung."""
    for it in F1:
        Ai = np.array(it.a_inv, dtype=np.int64)
        cells = gl.f1_cell_feasibility(Ai, it.m)
        assert min(cells.values()) >= 1, (it.idx, cells)
        for k in range(it.m):
            for rho in gl.F1_RUNGS:
                reals = gl.f1_realizations(Ai, it.m, k, rho)
                assert len(reals) == cells[(k, rho)]
                for r, e in reals:
                    assert sum(v == 0 for v in r) == k
                    assert set(abs(v) for v in r if v) == {rho}
                    assert np.array_equal(np.array(it.A) @ np.array(e),
                                          np.array(r))


def test_f1_constructive_feasibility_any_residual_is_reachable():
    """Since |det A| = 1, A⁻¹ is integral and every integer residual vector,
    including ones the generator never draws, is realized by an integer
    candidate x + A⁻¹r."""
    rng = np.random.default_rng(0)
    for it in F1[:40]:
        A = np.array(it.A, dtype=np.int64)
        Ai = np.array(it.a_inv, dtype=np.int64)
        for _ in range(20):
            r = rng.integers(-25, 26, size=it.m)
            e = Ai @ r
            assert np.array_equal(A @ e, r)         # integral, exact
            x_hat = np.array(it.truth) + e
            assert np.array_equal(A @ x_hat - np.array(it.b), r)


def test_f1_matrix_pool_exhaustive_lower_bound():
    """Exact enumeration of the m=3 a-small core matrices: the accepted pool
    is far larger than the number of distinct matrices the full corpus uses."""
    cen = gl.f1_pool_exhaustive(3, "a-small")
    needed = 84 * len(gl.F1_X_CLASSES)              # 84 items per cell
    assert cen["accepted"] >= needed
    assert cen["cell_complete"] == cen["accepted"]
    assert cen["accepted"] * cen["variants_per_core"] > 100 * needed


@pytest.mark.parametrize("m,ac", [(4, "a-large"), (4, "a-med"), (3, "a-large")])
def test_f1_matrix_pool_sampled_margin(m, ac):
    """For the cells with the lowest acceptance rates, the expected number of
    draws for 84 items is under a quarter of the draw ceiling."""
    cen = gl.f1_pool_census(m, ac, draws=6000)
    rate = cen["cell_complete"] / cen["draws"]
    assert rate > 0.0005, cen["rejections"]
    expected_draws = 84 / rate
    assert expected_draws < 84 * gl._DRAWS_PER_ITEM / 4


# ---- F2: eigenpairs ----------------------------------------------------
def test_f2_rung_bands_monotone_and_disjoint():
    bands = gl.F2_RUNG_BANDS
    assert bands[0][1] == bands[0][2] == 0          # exact-zero rung exists
    for (_, lo, hi), (_, lo2, hi2) in zip(bands, bands[1:]):
        assert lo <= hi < lo2 <= hi2                # monotone, disjoint


def test_f2_eigenpairs_exact_and_spectrum_complete():
    for it in F2:
        A = list(map(list, it.A))
        lam = list(it.truth)
        assert len(set(lam)) == it.m
        for rec in it.eigen:
            lj, v = rec[0], list(rec[1:])
            assert gl.matvec(A, v) == [lj * z for z in v]
            assert int(np.gcd.reduce(np.abs(np.array(v)))) == 1
            assert any(v)
        # sum and product of the eigenvalues match the trace and determinant
        assert sum(lam) == sum(A[i][i] for i in range(it.m))
        prod = 1
        for z in lam:
            prod *= z
        assert prod == gl.int_det(A) == it.det
        assert int(np.abs(np.array(it.A)).min()) >= 1      # no zero entries


def test_f2_residual_exact_and_in_band():
    for it in F2:
        A = list(map(list, it.A))
        for c in it.candidates:
            res = [a - c.lam * v for a, v in zip(gl.matvec(A, c.vec), c.vec)]
            assert tuple(res) == c.residual
            rsq = sum(v * v for v in res)
            assert rsq == c.rung_value
            lo, hi = next((lo, hi) for n, lo, hi in gl.F2_RUNG_BANDS
                          if n == c.rung)
            assert lo <= rsq <= hi
            assert any(c.vec)                        # v̂ = 0 is not a candidate
            assert (rsq == 0) == c.correct
            assert c.k == sum(v == 0 for v in res)


def test_f2_zero_rung_is_a_true_eigenpair_and_others_are_not():
    for it in F2:
        for c in it.candidates:
            exact = all(v == 0 for v in c.residual)
            assert exact == (c.rung == "z0")
            if exact:
                assert c.lam in it.truth
                # any nonzero multiple of an eigenvector is legitimate
                v0 = next(list(rec[1:]) for rec in it.eigen if rec[0] == c.lam)
                assert gl.parallel(list(c.vec), v0)


def test_f2_band_feasibility_enumerated_per_item():
    for it in F2:
        lam = tuple(it.truth)
        vecs = tuple(np.array(rec[1:], dtype=np.int64) for rec in it.eigen)
        blocks, band_index = gl.f2_enumerate(
            np.array(it.A, dtype=np.int64), lam, vecs, it.m)
        counts = gl.f2_band_counts(band_index)
        assert min(counts.values()) >= 1, (it.idx, counts)
        assert {c.rung for c in it.candidates} == set(counts)


def test_f2_no_collisions():
    for it in F2:
        pairs = [(c.vec, c.lam) for c in it.candidates]
        assert len(set(pairs)) == len(pairs)
        assert len({c.rung for c in it.candidates}) == len(pairs)


# ---- IN: underdetermined by one ----------------------------------------
def test_in_is_underdetermined_with_a_one_dimensional_null_space():
    for it in IN:
        assert it.m == it.n - 1
        A = list(map(list, it.A))
        w = gl.cross_minors(A)
        assert any(w) and gl.parallel(w, list(it.null_vec))
        assert int(np.linalg.matrix_rank(np.array(A, dtype=float))) == it.m
        assert all(sum(a * z for a, z in zip(row, it.null_vec)) == 0
                   for row in A)


def test_in_row_certificate_is_uninformative_by_construction():
    """Every IN candidate satisfies every row, so the row check cannot
    separate candidates."""
    for it in IN:
        A = list(map(list, it.A))
        for c in it.candidates:
            assert gl.matvec(A, c.vec) == list(it.b)
            assert c.k == it.m and all(c.satisfied)
            assert c.residual == (0,) * it.m


def test_in_minimal_norm_truth_and_graded_gaps():
    for it in IN:
        v = list(it.null_vec)
        assert sum(a * z for a, z in zip(it.truth, v)) == 0     # x* ⟂ null
        nsq = sum(z * z for z in it.truth)
        seen = {}
        for c in it.candidates:
            ex = dict(c.extra)
            assert sum(z * z for z in c.vec) == ex["norm_sq"]
            assert ex["norm_sq"] == nsq + ex["t"] ** 2 * sum(z * z for z in v)
            # minimal norm recomputed from orthogonality, not from t
            is_min = sum(a * z for a, z in zip(c.vec, v)) == 0
            assert is_min == c.correct == (ex["t"] == 0)
            assert ex["norm_sq"] >= nsq
            seen.setdefault(abs(ex["t"]), []).append(ex["gap"])
        gaps = [statistics.median(seen[t]) for t in sorted(seen)]
        assert gaps == sorted(gaps) and gaps[0] == 0
        assert len(set(gaps)) == len(gaps)          # strictly graded


def test_in_orthogonal_pool_is_exactly_enumerated():
    for it in IN[:40]:
        vmax, box, xmax = gl.IN_CLASSES[dict(it.params)["i_class"]]
        pool = gl.in_orthogonal_pool(it.null_vec, box)
        assert len(pool) >= it.n + 3
        for row in it.A:
            assert tuple(row) in pool
        assert tuple(it.truth) in pool
        brute = [u for u in itertools.product(range(-box, box + 1),
                                              repeat=it.n)
                 if any(u) and all(z != 0 for z in u)
                 and sum(a * c for a, c in zip(u, it.null_vec)) == 0]
        assert sorted(pool) == sorted(brute)        # brute-force check


@pytest.mark.parametrize("n,ic", [(3, "i-small"), (4, "i-large")])
def test_in_pool_census_has_headroom(n, ic):
    cen = gl.in_pool_census(n, ic, draws=200)
    assert cen["pool_min"] >= n + 3
    assert cen["xstar_pool_min"] >= 1
    assert cen["pool_ok"] == cen["usable_v"]


# ---- difficulty classes ------------------------------------------------
def test_difficulty_knobs_are_monotone():
    def med(items, key):
        return statistics.median([key(i) for i in items])

    amax = {ac: med([i for i in F1 if dict(i.params)["a_class"] == ac],
                    lambda i: max(abs(v) for r in i.A for v in r))
            for ac in gl.F1_A_CLASSES}
    assert amax["a-small"] < amax["a-med"] < amax["a-large"]
    xmax = {xc: med([i for i in F1 if dict(i.params)["x_class"] == xc],
                    lambda i: max(abs(v) for v in i.truth))
            for xc in gl.F1_X_CLASSES}
    assert xmax["x-small"] < xmax["x-med"] < xmax["x-large"]
    emax = {ec: med([i for i in F2 if dict(i.params)["e_class"] == ec],
                    lambda i: max(abs(v) for r in i.A for v in r))
            for ec in gl.F2_V_CLASSES}
    assert emax["e-small"] < emax["e-med"] < emax["e-large"]
    imax = {ic: med([i for i in IN if dict(i.params)["i_class"] == ic],
                    lambda i: max(abs(v) for r in i.A for v in r))
            for ic in gl.IN_CLASSES}
    assert imax["i-small"] < imax["i-med"] < imax["i-large"]


def test_difficulty_grid_spans_a_wide_work_range():
    """A coarse work proxy (rows × largest entry × largest solution entry)
    varies by more than a factor of ten in median across the F1 cells, so
    the cells cover a wide range of generation difficulty."""
    work = {}
    for it in F1:
        w = it.m * max(abs(v) for r in it.A for v in r) \
            * max(abs(v) for v in it.truth)
        work.setdefault(it.cell, []).append(w)
    meds = {c: statistics.median(v) for c, v in work.items()}
    assert max(meds.values()) / min(meds.values()) > 10
    assert len(meds) == len(gl.F1_MS) * len(gl.F1_A_CLASSES) \
        * len(gl.F1_X_CLASSES)


def test_corpus_census_shape():
    cen = gl.corpus_census(CORPUS)
    assert set(cen) == set(gl.cell_labels())
    for cell, d in cen.items():
        assert d["items"] == 360 // 36
        if cell.startswith("F1"):
            m = int(cell.split(":")[1][1:])
            assert d["candidates"] == d["items"] * (m * len(gl.F1_RUNGS) + 1)
        elif cell.startswith("F2"):
            assert d["candidates"] == d["items"] * len(gl.F2_RUNG_BANDS)
        else:
            assert d["candidates"] == d["items"] * len(gl.IN_TS)


def test_generator_raises_loudly_when_a_cell_cannot_be_filled():
    """gen_corpus raises instead of returning a corpus with an unfilled
    cell."""
    with pytest.raises(ValueError):
        gl.gen_corpus(n=10)                         # < 1 item per cell


def test_f2_matrices_are_nonsingular_with_no_proportional_rows():
    """F2 excludes λ = 0, which makes A singular. At m = 2 a singular A has
    proportional rows, which reveal an eigenvalue without computation."""
    for it in F2:
        assert 0 not in it.truth
        assert it.det != 0
        for i in range(it.m):
            for j in range(i + 1, it.m):
                assert not gl.parallel(list(it.A[i]), list(it.A[j]))


def test_eigenvector_covariate_counts_the_zero_eigenvalue_case():
    """A nonzero v̂ with Av̂ = 0 counts as an eigenvector, with eigenvalue 0:
    the zero vector is parallel to every vector."""
    assert gl.parallel([0, 0], [1, 1])
    assert int(np.linalg.matrix_rank(np.array([[0, 0], [1, 1]],
                                              dtype=float))) <= 1
    A = np.array([[-6, 6], [-4, 4]], dtype=np.int64)     # singular, λ = 0, −2
    assert gl.int_det(A.tolist()) == 0
    assert gl.matvec(A.tolist(), [1, 1]) == [0, 0]
    assert gl.parallel(gl.matvec(A.tolist(), [1, 1]), [1, 1])
