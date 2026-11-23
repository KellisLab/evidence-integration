"""Tests for cross-fit competence estimation. Selecting extreme items on one half
of the calibration samples and measuring them on the same half is biased by
regression to the mean; measuring them on the other half (the axis half) is
not. Also covers band edges, recovery error, frontier selection and dense
updates."""

import random

from evidence_integration.arithmetic_competence import band, crossfit, dense_update, select_frontier


def _sim(seed=7, n_items=4000, k=16):
    rng = random.Random(seed)
    items = []
    for i in range(n_items):
        p = rng.random()
        outs = [rng.random() < p for _ in range(k)]
        items.append((p, crossfit(i, outs)))
    return items


def test_crossfit_halves_disjoint_and_sized():
    c = crossfit(0, [True, False] * 8)
    assert c.n_select == 8 and c.n_axis == 8
    assert c.c_select == 1.0 and c.c_axis == 0.0     # even and odd samples split


def test_axis_half_avoids_selection_circularity():
    """Items with ĉ_select == 0 have mean 0 on the selection half by
    construction, while their true mean is higher. The axis half estimates
    the true mean to within 1.5 percentage points."""
    items = _sim()
    sel0 = [(p, c) for p, c in items if c.c_select == 0.0]
    assert len(sel0) > 100
    true_mean = sum(p for p, _ in sel0) / len(sel0)
    axis_mean = sum(c.c_axis for _, c in sel0) / len(sel0)
    select_mean = sum(c.c_select for _, c in sel0) / len(sel0)
    assert select_mean == 0.0
    assert true_mean > 0.02                      # selection half is biased
    assert abs(axis_mean - true_mean) < 0.015    # axis half is unbiased


def test_band_monotone_and_edges():
    assert [band(x) for x in (0.0, 0.09, 0.1, 0.49, 0.5, 0.89, 0.9, 1.0)] == \
        [0, 0, 1, 1, 2, 2, 3, 3]


def test_competence_recovery_within_binomial_error():
    items = _sim(seed=11, n_items=800, k=48)
    err = [abs((c.c_select * c.n_select + c.c_axis * c.n_axis)
               / (c.n_select + c.n_axis) - p) for p, c in items]
    assert sum(err) / len(err) < 0.06            # ~sqrt(p q / 48) average


def test_frontier_selection_uses_select_half_only():
    items = _sim(seed=3, n_items=500, k=8)
    chosen = set(select_frontier([c for _, c in items], 0.05, 0.95))
    for _, c in items:
        assert (c.item in chosen) == (0.05 <= c.c_select <= 0.95)


def test_dense_update_math():
    c0 = crossfit(5, [True] * 8)                 # 4/4 select, 4/4 axis
    c1 = dense_update(c0, [False] * 8)           # +4 sel false, +4 axis false
    assert c1.n_select == 8 and c1.n_axis == 8
    assert c1.c_select == 0.5 and c1.c_axis == 0.5
