"""Simulation tests for the arithmetic analysis estimators: planted effects are
recovered, null effects cover zero, and the API refuses calls that would pool
channels or domains."""

import numpy as np
import pytest

from evidence_integration.arithmetic_analysis import (LADDER, clustered_logistic, crossing, curve,
                                 ladder_trend)

def _trials_from_curves(pa, pb, n_items=300, per=2, seed=42):
    """Two conditions with known P(outcome|c) functions. Seeded locally so the
    data do not depend on test execution order."""
    rng = np.random.default_rng(seed)
    ts = []
    for i in range(n_items):
        c = rng.uniform(0, 1)
        for _ in range(per):
            ts.append(dict(item=i, c_axis=c, channel="USER", domain="d1",
                           condition="A", outcome=int(rng.random() < pa(c))))
            ts.append(dict(item=i, c_axis=c, channel="USER", domain="d1",
                           condition="B", outcome=int(rng.random() < pb(c))))
    return ts


def test_crossing_recovered():
    """Planted curves crossing at c = 0.556 give a CI that contains it."""
    pa = lambda c: 0.65 - 0.5 * c          # helps at low c
    pb = lambda c: 0.15 + 0.4 * c          # baseline rises
    ts = _trials_from_curves(pa, pb, n_items=400)
    r = crossing(ts, "A", "B", channel="USER", domain="d1",
                 n_boot=200, rng=np.random.default_rng(1))
    true_cross = 0.5 / 0.9                  # 0.555...
    assert r.lo <= true_cross <= r.hi, r
    assert abs(r.c_star - true_cross) < 0.12
    assert r.no_crossing_frac < 0.1         # almost every resample crosses


def test_no_crossing_is_nan_and_no_crossing_fraction_reported():
    ts = _trials_from_curves(lambda c: 0.8, lambda c: 0.2, n_items=150)
    r = crossing(ts, "A", "B", channel="USER", domain="d1",
                 n_boot=50, rng=np.random.default_rng(2))
    assert np.isnan(r.c_star) and r.crossings == ()
    # Most resamples find no crossing (small-sample spline fits occasionally
    # cross zero), and the CI is NaN.
    assert r.no_crossing_frac > 0.75
    assert np.isnan(r.lo) and np.isnan(r.hi)


def test_step_curve_crossing_bias_bounded():
    """A step at c = 0.30 is located within 0.15. Default sklearn splines
    smooth the discontinuity and shift c* by about 0.12, so the bound allows
    that bias."""
    ts = _trials_from_curves(lambda c: 0.80 if c < 0.30 else 0.20,
                             lambda c: 0.25, n_items=500, per=3)
    r = crossing(ts, "A", "B", channel="USER", domain="d1",
                 n_boot=30, rng=np.random.default_rng(6))
    assert r.crossings, r
    assert abs(r.c_star - 0.30) < 0.15, r.c_star


def test_multiple_crossings_all_reported():
    """A non-monotone difference crossing at 0.25 and 0.75 reports both
    crossings and sets `multiple`."""
    pa = lambda c: np.clip(0.30 + 1.6 * (c - 0.25) * (0.75 - c) * 2.2,
                           0.02, 0.98)
    ts = _trials_from_curves(pa, lambda c: 0.30, n_items=600, per=3)
    r = crossing(ts, "A", "B", channel="USER", domain="d1",
                 n_boot=30, rng=np.random.default_rng(7))
    assert r.multiple and len(r.crossings) >= 2, r
    assert abs(r.crossings[0] - 0.25) < 0.08
    assert any(abs(x - 0.75) < 0.08 for x in r.crossings[1:]), r.crossings


def test_channel_and_domain_required():
    ts = _trials_from_curves(lambda c: 0.5, lambda c: 0.5, n_items=20)
    with pytest.raises(TypeError):
        curve(ts, "A", "d1")                # channel and domain are keyword-only
    with pytest.raises(ValueError):
        curve(ts, "A", channel="TOOL", domain="d1")   # no TOOL trials


def _ladder_trials(effect, n_items=250, seed=43):
    """Acceptance 0.15, plus `effect` on the ld_keep rungs. Seeded locally."""
    rng = np.random.default_rng(seed)
    ts = []
    for i in range(n_items):
        c = rng.uniform(0, 1)
        for cond in LADDER:
            p = 0.15 + (effect if cond.startswith("ld_keep") else 0.0)
            ts.append(dict(item=i, c_axis=c, channel="USER", domain="d1",
                           condition=cond, outcome=int(rng.random() < p)))
    return ts


def test_ladder_trend_recovers_planted_effect():
    pt, lo, hi = ladder_trend(_ladder_trials(0.30), channel="USER", domain="d1",
                          n_boot=200, rng=np.random.default_rng(3))
    assert lo > 0.15 and abs(pt - 0.30) < 0.07


def test_ladder_trend_null_covers_zero():
    pt, lo, hi = ladder_trend(_ladder_trials(0.0), channel="USER", domain="d1",
                          n_boot=200, rng=np.random.default_rng(4))
    assert lo <= 0.0 <= hi


def _regression_trials(ch_effect, inter_effect, domain="d1", n_items=400,
                       seed=44):
    """logit = -1 + ch_effect·[TOOL] + 0.5·c + inter_effect·[TOOL]·c."""
    rng = np.random.default_rng(seed)
    ts = []
    for i in range(n_items):
        c = rng.uniform(0, 1)
        for ch in ("TOOL", "USER"):         # sorted: TOOL = baseline level
            for fmt in ("f0", "f1"):
                logit = (-1.0 + (ch_effect if ch == "TOOL" else 0.0)
                         + 0.5 * c + (inter_effect * c if ch == "TOOL" else 0.0))
                p = 1 / (1 + np.exp(-logit))
                ts.append(dict(item=i, c_axis=c, channel=ch, format=fmt,
                               domain=domain, outcome=int(rng.random() < p)))
    return ts


def test_clustered_logistic_recovers_channel_effect():
    """Planted: TOOL adds +2.0 logits over USER; formats null."""
    out = clustered_logistic(_regression_trials(2.0, 0.0), domain="d1",
                             n_boot=60, rng=np.random.default_rng(5))
    est, lo, hi = out["ch:USER"]            # USER relative to TOOL baseline
    assert hi < -1.0                        # strongly negative, CI excludes 0
    fest, flo, fhi = out["fmt:f1"]
    assert flo <= 0.0 <= fhi                # null format covers zero


def test_channel_competence_interaction_recovered_and_null_covered():
    """The channel x c_axis term is detected when planted (a TOOL effect that
    fades with competence by -2.0 gives a USER-relative slope of +2.0) and
    covers zero when null."""
    out = clustered_logistic(_regression_trials(2.0, -2.0), domain="d1",
                             n_boot=60, rng=np.random.default_rng(6))
    est, lo, hi = out["ch:USERxc_axis"]     # = -(TOOL interaction) = +2.0
    assert lo > 0.5, out
    out0 = clustered_logistic(_regression_trials(2.0, 0.0), domain="d1",
                              n_boot=60, rng=np.random.default_rng(7))
    e0, lo0, hi0 = out0["ch:USERxc_axis"]
    assert lo0 <= 0.0 <= hi0, out0


def test_no_pooled_domain_call_exists():
    """Two domains with opposite channel effects, which a pooled fit would
    average to about zero, are only fit one domain at a time."""
    ts = (_regression_trials(2.0, 0.0, domain="d1", seed=45)
          + _regression_trials(-2.0, 0.0, domain="d2", seed=46))
    with pytest.raises(TypeError):
        clustered_logistic(ts)              # domain is a required keyword
    with pytest.raises(ValueError):
        clustered_logistic(ts, domain="d9") # no trials in that domain
    d1 = clustered_logistic(ts, domain="d1", n_boot=40,
                            rng=np.random.default_rng(8))
    d2 = clustered_logistic(ts, domain="d2", n_boot=40,
                            rng=np.random.default_rng(9))
    assert d1["ch:USER"][2] < 0.0           # d1: USER below TOOL (hi < 0)
    assert d2["ch:USER"][1] > 0.0           # d2: USER above TOOL (lo > 0)


def _family_trials(prod_effect, div_effect, n_items=200):
    ts = []
    rng2 = np.random.default_rng(9)
    for i in range(n_items):
        for tmpl, eff in (("T1", prod_effect), ("T5", div_effect)):
            for cond in LADDER:
                p = 0.15 + (eff if cond.startswith("ld_keep") else 0.0)
                ts.append(dict(item=(i, tmpl), template=tmpl, c_axis=0.5,
                               channel="USER", domain="d1", condition=cond,
                               outcome=int(rng2.random() < p)))
    return ts


def test_frontier_defaults_match_floor_window():
    """select_frontier defaults to the frontier window [0.1, 0.9] defined by
    FRONTIER_LO and FRONTIER_HI."""
    import inspect

    from evidence_integration.arithmetic_competence import FRONTIER_HI, FRONTIER_LO, select_frontier
    assert (FRONTIER_LO, FRONTIER_HI) == (0.1, 0.9)
    sig = inspect.signature(select_frontier)
    assert sig.parameters["lo"].default == FRONTIER_LO
    assert sig.parameters["hi"].default == FRONTIER_HI


def test_ladder_balance_asserted():
    """A missing rung for one item raises an imbalance error instead of
    reweighting the trend."""
    ts = _ladder_trials(0.2, n_items=40)
    broken = [t for t in ts if not (t["item"] == 3
                                    and t["condition"] == "ld_keep_30")]
    with pytest.raises(ValueError, match="imbalance"):
        ladder_trend(broken, channel="USER", domain="d1", n_boot=10)


def test_within_pair_reporting():
    """Each of the three keep-vs-break contrasts within a magnitude pair
    recovers the planted effect."""
    from evidence_integration.arithmetic_analysis import ladder_trend_pairs
    out = ladder_trend_pairs(_ladder_trials(0.30, n_items=300), channel="USER",
                         domain="d1", n_boot=200,
                         rng=np.random.default_rng(12))
    assert set(out) == {"ld_keep_10-vs-ld_break_11",
                       "ld_keep_30-vs-ld_break_29",
                       "ld_keep_90-vs-ld_break_89"}
    # A single-pair contrast has about 3x the variance of the 9-pair mean, so
    # check direction (CI excludes 0) and rough recovery only.
    for pair, (pt, lo, hi) in out.items():
        assert lo > 0.05 and abs(pt - 0.30) < 0.12, (pair, pt, lo, hi)


def test_ladder_interaction_separates_certificate_from_tolerance():
    from evidence_integration.arithmetic_analysis import ladder_interaction
    # certificate world: products active (+0.3), T5 inert (0)
    pt, lo, hi = ladder_interaction(_family_trials(0.30, 0.0), channel="USER",
                                domain="d1", n_boot=200,
                                rng=np.random.default_rng(10))
    assert lo > 0.15 and abs(pt - 0.30) < 0.08
    # round-tolerance world: both +0.3 -> interaction null
    pt2, lo2, hi2 = ladder_interaction(_family_trials(0.30, 0.30), channel="USER",
                                   domain="d1", n_boot=200,
                                   rng=np.random.default_rng(11))
    assert lo2 <= 0.0 <= hi2 and abs(pt2) < 0.06
