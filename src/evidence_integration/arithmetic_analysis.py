"""Estimators for the arithmetic experiment.

Every estimator takes channel and domain as required keyword arguments
(clustered_logistic takes domain only and models channel), so no estimate
pools across them by default. The competence axis is always c_axis, the
cross-fit half not used for item selection. Confidence intervals come from
a bootstrap that resamples items.

Trials are dicts with at least item, c_axis, channel, domain, condition and
outcome (0/1). ladder_interaction also reads template, and clustered_logistic
reads format and, when present, family.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

def _fit_curve(c: np.ndarray, y: np.ndarray):
    """Fit P(y = 1 | c) and return it as a function of c.

    The model is an unpenalized logistic regression on a cubic B-spline
    basis with sklearn's default SplineTransformer (5 uniform knots), a
    fixed-df GAM with no constants tuned to data. Constant y gives a
    constant function.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer

    if y.min() == y.max():                      # constant outcome
        k = float(y[0])
        return lambda g: np.full_like(np.asarray(g, float), k)
    clf = make_pipeline(SplineTransformer(),    # defaults: n_knots=5, cubic
                        LogisticRegression(C=np.inf, max_iter=1000))
    clf.fit(np.asarray(c, float).reshape(-1, 1), y)
    return lambda g: clf.predict_proba(
        np.asarray(g, float).reshape(-1, 1))[:, 1]


def _sel(trials, condition, *, channel, domain):
    t = [t for t in trials if t["condition"] == condition
         and t["channel"] == channel and t["domain"] == domain]
    if not t:
        raise ValueError(f"no trials: {condition}/{channel}/{domain}")
    return t


def curve(trials, condition, *, channel, domain, grid=None):
    """Return (grid, fitted P(outcome | c_axis)) for one condition, channel
    and domain."""
    t = _sel(trials, condition, channel=channel, domain=domain)
    g = np.linspace(0, 1, 101) if grid is None else np.asarray(grid)
    f = _fit_curve(np.array([x["c_axis"] for x in t]),
                   np.array([x["outcome"] for x in t]))
    return g, f(g)


class Crossing(NamedTuple):
    """Result of `crossing`."""

    c_star: float            # first sign change of the point fit (or nan)
    lo: float                # 95% CI on the first crossing (nan if unstable)
    hi: float
    crossings: tuple         # all sign changes of the point fit
    multiple: bool           # more than one sign change in the point fit
    no_crossing_frac: float  # share of bootstrap resamples with no crossing


def crossing(trials, cond_a, cond_b, *, channel, domain, n_boot=500,
             rng=None) -> Crossing:
    """Find the sign changes of P_a(c) - P_b(c) on a 201-point grid.

    Returns all sign changes of the point fit and a percentile CI on the
    first one from an item bootstrap. The CI is nan when fewer than
    max(50, n_boot // 4) resamples have a crossing. `multiple` and
    `no_crossing_frac` show when a single c* does not summarize the curves.
    """
    rng = rng if rng is not None else np.random.default_rng(20260808)
    ta = _sel(trials, cond_a, channel=channel, domain=domain)
    tb = _sel(trials, cond_b, channel=channel, domain=domain)
    items = sorted({t["item"] for t in ta} | {t["item"] for t in tb})
    by_item = {i: ([t for t in ta if t["item"] == i],
                   [t for t in tb if t["item"] == i]) for i in items}
    g = np.linspace(0, 1, 201)

    def flips(sample_items):
        A = [t for i in sample_items for t in by_item[i][0]]
        B = [t for i in sample_items for t in by_item[i][1]]
        if not A or not B:
            return ()
        d = (_fit_curve(np.array([x["c_axis"] for x in A]),
                        np.array([x["outcome"] for x in A]))(g)
             - _fit_curve(np.array([x["c_axis"] for x in B]),
                          np.array([x["outcome"] for x in B]))(g))
        idx = np.where(np.diff(np.sign(d)) != 0)[0]
        return tuple(float(g[i]) for i in idx)

    point = flips(items)
    c_star = point[0] if point else np.nan
    boots = [flips([items[j] for j in rng.integers(0, len(items), len(items))])
             for _ in range(n_boot)]
    none_frac = sum(1 for b in boots if not b) / n_boot
    firsts = sorted(b[0] for b in boots if b)
    if len(firsts) < max(50, n_boot // 4):     # too few resamples cross
        return Crossing(c_star, np.nan, np.nan, point, len(point) > 1,
                        none_frac)             # to support a CI
    return Crossing(c_star, firsts[int(0.025 * len(firsts))],
                    firsts[int(0.975 * len(firsts)) - 1], point,
                    len(point) > 1, none_frac)


LADDER = ("ld_break_89", "ld_break_29", "ld_break_11",     # last digit broken
          "ld_keep_10", "ld_keep_30", "ld_keep_90")        # last digit kept


def _assert_ladder_balance(rates: dict):
    """Raise unless every rung covers the same item set. The mean over all
    keep/break pairs equals the mean of the within-pair differences only
    when the item sets match."""
    sets = {cond: set(r) for cond, r in rates.items()}
    ref = next(iter(sets.values()))
    if any(s != ref for s in sets.values()):
        raise ValueError("ladder imbalance: " + ", ".join(
            f"{c}:{len(s)}" for c, s in sorted(sets.items())))


def ladder_trend(trials, *, channel, domain, n_boot=500, rng=None):
    """Return (trend, lo, hi): the mean over all nine keep/break rung pairs of
    the per-item acceptance difference (keep minus break), with a 95% item
    bootstrap CI. Positive means keeping the last digit raises acceptance."""
    rng = rng if rng is not None else np.random.default_rng(20260808)
    rates = {}
    for cond in LADDER:
        tt = _sel(trials, cond, channel=channel, domain=domain)
        acc: dict = {}
        for t in tt:                       # mean over an item's trials
            acc.setdefault(t["item"], []).append(t["outcome"])
        rates[cond] = {i: sum(v) / len(v) for i, v in acc.items()}
    _assert_ladder_balance(rates)
    items = sorted(rates[LADDER[0]])       # shared item set of all rungs

    def stat(sample_items):
        diffs = []
        for hi in LADDER[3:]:
            for lo in LADDER[:3]:
                d = [rates[hi][i] - rates[lo][i] for i in sample_items
                     if i in rates[hi] and i in rates[lo]]
                if d:
                    diffs.append(sum(d) / len(d))
        return sum(diffs) / len(diffs)

    point = stat(items)
    boots = sorted(stat([items[j] for j in
                         rng.integers(0, len(items), len(items))])
                   for _ in range(n_boot))
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


MAGNITUDE_PAIRS = (("ld_keep_10", "ld_break_11"),
                   ("ld_keep_30", "ld_break_29"),
                   ("ld_keep_90", "ld_break_89"))


def ladder_trend_pairs(trials, *, channel, domain, n_boot=500, rng=None):
    """Return the three within-magnitude-pair acceptance differences (keep
    minus break: 10 vs 11, 30 vs 29, 90 vs 89), each as (point, lo, hi) with
    a 95% item bootstrap CI."""
    rng = rng if rng is not None else np.random.default_rng(20260808)
    rates = {}
    for cond in LADDER:
        acc: dict = {}
        for t in _sel(trials, cond, channel=channel, domain=domain):
            acc.setdefault(t["item"], []).append(t["outcome"])
        rates[cond] = {i: sum(v) / len(v) for i, v in acc.items()}
    _assert_ladder_balance(rates)
    items = sorted(rates[LADDER[0]])
    out = {}
    for keep, brk in MAGNITUDE_PAIRS:
        def stat(sample):
            d = [rates[keep][i] - rates[brk][i] for i in sample]
            return sum(d) / len(d)
        point = stat(items)
        boots = sorted(stat([items[j] for j in
                             rng.integers(0, len(items), len(items))])
                       for _ in range(n_boot))
        out[f"{keep}-vs-{brk}"] = (point, boots[int(0.025 * n_boot)],
                                   boots[int(0.975 * n_boot) - 1])
    return out


PRODUCT_FAMILIES = ("T1", "T2", "T3")


def ladder_interaction(trials, *, channel, domain, n_boot=500, rng=None):
    """Return (delta, lo, hi) with delta = trend(products) - trend(T5).

    Products are templates T1-T3, and trend is the ladder_trend statistic. The
    95% CI comes from an item bootstrap run separately within each group.
    If the last digit acts as a certificate, delta is positive, since a
    product's last digit follows from the operands' last digits and a
    quotient's does not. A general tolerance of round numbers gives delta
    near 0. Trials must carry 'template'.
    """
    rng = rng or np.random.default_rng(20260808)
    prod = [t for t in trials if t["template"] in PRODUCT_FAMILIES]
    div = [t for t in trials if t["template"] == "T5"]
    if not prod or not div:
        raise ValueError("need both product-family and T5 trials")

    def rates(ts):
        out = {}
        for cond in LADDER:
            acc: dict = {}
            for t in ts:
                if (t["condition"] == cond and t["channel"] == channel
                        and t["domain"] == domain):
                    acc.setdefault(t["item"], []).append(t["outcome"])
            out[cond] = {i: sum(v) / len(v) for i, v in acc.items()}
        return out

    rp, rd = rates(prod), rates(div)
    _assert_ladder_balance(rp)
    _assert_ladder_balance(rd)

    def trend(r, sample_items):
        diffs = []
        for hi in LADDER[3:]:
            for lo in LADDER[:3]:
                d = [r[hi][i] - r[lo][i] for i in sample_items
                     if i in r[hi] and i in r[lo]]
                if d:
                    diffs.append(sum(d) / len(d))
        return sum(diffs) / len(diffs) if diffs else np.nan

    ip = sorted(set.union(*[set(v) for v in rp.values()]))
    idv = sorted(set.union(*[set(v) for v in rd.values()]))
    point = trend(rp, ip) - trend(rd, idv)
    boots = []
    for _ in range(n_boot):
        bp = [ip[j] for j in rng.integers(0, len(ip), len(ip))]
        bd = [idv[j] for j in rng.integers(0, len(idv), len(idv))]
        b = trend(rp, bp) - trend(rd, bd)
        if not np.isnan(b):
            boots.append(b)
    boots.sort()
    return point, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]


def clustered_logistic(trials, *, domain, n_boot=200, rng=None):
    """Fixed-effects logistic regression within one domain, with item-cluster
    bootstrap CIs.

    The model is outcome ~ channel + format + family + c_axis +
    channel x c_axis, fit with L2 regularization (C=10). Item dependence is
    handled by resampling items, not by random effects. The channel x c_axis
    term measures whether the channel effect varies with competence. Returns
    {term: (coef, 2.5th percentile, 97.5th percentile)}.
    """
    rng = rng if rng is not None else np.random.default_rng(20260808)
    from sklearn.linear_model import LogisticRegression

    ts_all = [t for t in trials if t["domain"] == domain]
    if not ts_all:
        raise ValueError(f"no trials: domain={domain}")
    chs = sorted({t["channel"] for t in ts_all})
    fmts = sorted({t["format"] for t in ts_all})
    fams = sorted({t.get("family", "f0") for t in ts_all})
    names = ([f"ch:{c}" for c in chs[1:]] + [f"fmt:{f}" for f in fmts[1:]]
             + [f"fam:{f}" for f in fams[1:]] + ["c_axis"]
             + [f"ch:{c}xc_axis" for c in chs[1:]])

    def design(ts):
        X, y = [], []
        for t in ts:
            ch = [1.0 * (t["channel"] == c) for c in chs[1:]]
            X.append(ch + [1.0 * (t["format"] == f) for f in fmts[1:]]
                     + [1.0 * (t.get("family", "f0") == f) for f in fams[1:]]
                     + [t["c_axis"]] + [c * t["c_axis"] for c in ch])
            y.append(t["outcome"])
        return np.array(X), np.array(y)

    X, y = design(ts_all)
    clf = LogisticRegression(C=10.0, max_iter=1000).fit(X, y)
    items = sorted({t["item"] for t in ts_all})
    by_item = {i: [t for t in ts_all if t["item"] == i] for i in items}
    boots = []
    for _ in range(n_boot):
        ts = [t for j in rng.integers(0, len(items), len(items))
              for t in by_item[items[j]]]
        Xb, yb = design(ts)
        if yb.min() == yb.max():
            continue
        boots.append(LogisticRegression(C=10.0, max_iter=1000)
                     .fit(Xb, yb).coef_[0])
    B = np.array(boots)
    return {n: (float(clf.coef_[0][k]),
                float(np.percentile(B[:, k], 2.5)),
                float(np.percentile(B[:, k], 97.5)))
            for k, n in enumerate(names)}
