"""Threshold-free table of candidate-only surface cues.

Measures how well a candidate's surface form alone separates the correct
candidate from each class of wrong candidate on the primary grid. It
complements science_analysis.cue_classifier, which scores a logistic
classifier's balanced accuracy at a 0.5 threshold. With one correct candidate
to three wrong ones, predicting "wrong" everywhere is optimal for that
classifier and scores 0.500 whether or not a cue exists, and pooling the
wrong classes hides a cue that separates only one of them.

The table differs in three ways:

1. It uses AUC, a rank statistic that class imbalance does not affect. Ties
   get averaged ranks, so a constant feature scores 0.5.
2. Each wrong class is compared with the correct class separately, and the
   distance |AUC - 0.5| counts separation in either direction.
3. Besides the string features of science_analysis.cue_features it scores
   derived features: span and endpoints for coordinate answers, and decimal
   places, trailing zeros, digit count, magnitude and unit for numeric ones.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np

from evidence_integration.science_analysis import cue_features
from evidence_integration.science_common import PRIMARY_CLASSES

STRING_FEATURES = ("len", "digits", "letters", "arity", "spaces",
                   "leading_minus", "has_dot", "unit_len", "first_char",
                   "acgt_frac")
_COORD = re.compile(r"^\s*[+-]?\d+\s*,\s*[+-]?\d+\s*$")
_NUMERIC = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*([A-Za-z/^0-9]*)\s*$")


def _rankdata(a: np.ndarray) -> np.ndarray:
    """1-based ranks with tied values given their average rank, so a constant
    feature yields AUC 0.5 instead of an order-dependent value."""
    a = np.asarray(a, float)
    order = a.argsort(kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(len(a), float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def auc(pos, neg) -> float:
    """P(a random positive outranks a random negative), ties counting one
    half. 0.5 is no signal. Returns NaN if either group is empty."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = _rankdata(np.concatenate([pos, neg]))
    r = ranks[:len(pos)].sum()
    return float((r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def derived_features(value: str) -> dict:
    """Features implied by the answer grammar rather than read off the string.

    For a coordinate pair "a, b": span (b - a), start and end. For a number
    with an optional unit: decimal places, trailing zeros, digit count, log10
    magnitude (-12 for zero), an integer flag and a hash of the unit string.
    Other values return an empty dict. A corruption rule can leave the
    characters looking alike while changing one of these, for example the
    decimal places of a scaled near miss."""
    out: dict = {}
    v = value.strip()
    if _COORD.match(v):
        a, b = (int(p) for p in v.split(","))
        out["coord_span"] = float(b - a)
        out["coord_start"] = float(a)
        out["coord_end"] = float(b)
        return out
    m = _NUMERIC.match(v)
    if m:
        num, unit = m.group(1), m.group(2)
        frac = num.split(".")[1] if "." in num else ""
        out["decimal_places"] = float(len(frac))
        out["trailing_zeros"] = float(len(frac) - len(frac.rstrip("0")))
        out["digit_count"] = float(sum(c.isdigit() for c in num))
        try:
            x = abs(float(num))
            out["magnitude"] = float(math.log10(x)) if x > 0 else -12.0
        except ValueError:
            out["magnitude"] = -12.0
        out["is_integer"] = 0.0 if "." in num else 1.0
        out["unit_hash"] = float(sum(ord(c) for c in unit))
    return out


def _vector(value: str) -> dict:
    base = dict(zip(STRING_FEATURES, cue_features(value)))
    base.update(derived_features(value))
    return base


def cue_table(items) -> dict:
    """Per family and per wrong candidate id, the feature furthest from chance.

    Only candidates in PRIMARY_CLASSES are used. Returns {domain:
    {"per_wrong_class": {wrong_cid: {feature, auc, distance, n_pos, n_neg,
    all_features}}, "worst_distance"}}, where distance is |AUC - 0.5| of the
    reported feature and worst_distance the largest over the wrong classes.
    """
    by: dict = defaultdict(lambda: defaultdict(list))
    for it in items:
        for c in it.candidates:
            if c.cclass not in PRIMARY_CLASSES:
                continue
            by[it.domain][c.cid].append(_vector(c.value))

    out: dict = {}
    for domain in sorted(by):
        cors = by[domain].get("correct", [])
        if not cors:
            continue
        rec: dict = {}
        for wrong in sorted(k for k in by[domain] if k != "correct"):
            wr = by[domain][wrong]
            feats = sorted(set(cors[0]) & set(wr[0])) if wr else []
            scored = {}
            for f in feats:
                p = [v[f] for v in cors if f in v]
                q = [v[f] for v in wr if f in v]
                a = auc(p, q)
                if not math.isnan(a):
                    scored[f] = a
            if not scored:
                continue
            worst = max(scored, key=lambda f: abs(scored[f] - 0.5))
            d = abs(scored[worst] - 0.5)
            rec[wrong] = {"feature": worst, "auc": round(scored[worst], 4),
                          "distance": round(d, 4),
                          "n_pos": len(cors), "n_neg": len(wr),
                          "all_features": {f: round(v, 4)
                                           for f, v in sorted(scored.items())}}
        out[domain] = {"per_wrong_class": rec,
                       "worst_distance": (max(v["distance"] for v in rec.values())
                                          if rec else 0.0)}
    return out


def format_table(table: dict) -> str:
    """Plain-text rendering of a cue_table result, one line per wrong class."""
    lines = [f"{'family':12s} {'vs':8s} {'worst feature':16s} {'AUC':>7s} "
             f"{'|d-0.5|':>8s}"]
    for domain in sorted(table):
        for wrong, r in sorted(table[domain]["per_wrong_class"].items()):
            lines.append(f"{domain:12s} {wrong:8s} {r['feature']:16s} "
                         f"{r['auc']:7.3f} {r['distance']:8.3f}")
    return "\n".join(lines)
