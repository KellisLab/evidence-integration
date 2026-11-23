"""Tests for the AUC surface-cue table in science_cue.

Each kind of surface cue the table measures is planted in a synthetic
candidate grid: a cue shared by all wrong classes, a cue on one wrong class
only, a reversed separator, and cues visible only through derived features.
A matched grid is the negative control. A planted cue separates its classes
completely, so its distance from chance is 0.5; a matched grid stays near 0.
"""

import pytest

from evidence_integration import science_cue as sc
from evidence_integration.science_common import ScienceCandidate, ScienceItem


def _items(values_by_cid, domain="phys1-cir", n=60):
    """Build a primary grid from per-class value generators."""
    out = []
    for i in range(n):
        cands = tuple(
            ScienceCandidate(cid, values_by_cid[cid](i), cls, cid == "correct",
                             {"x": 1}, {})
            for cid, cls in (("correct", "correct"), ("cp", "cp_same_form"),
                             ("cv", "cv_same_form"), ("xi", "cross_item")))
        out.append(ScienceItem(i, domain, "dev", "c", {}, cands[0].value, {},
                               ("p", i), cands))
    return out


# ---------------------------------------------------------------- the metric
def test_auc_handles_ties_constants_and_reversal():
    assert sc.auc([1, 1, 1], [1, 1, 1, 1]) == pytest.approx(0.5)
    assert sc.auc([5, 6, 7], [1, 2, 3]) == pytest.approx(1.0)
    assert sc.auc([1, 2, 3], [5, 6, 7]) == pytest.approx(0.0)


def test_a_constant_feature_is_not_reported_as_a_separator():
    """Tied ranks are averaged, so a feature identical across classes scores
    AUC 0.5."""
    items = _items({"correct": lambda i: "5 ohm", "cp": lambda i: "5 ohm",
                    "cv": lambda i: "5 ohm", "xi": lambda i: "5 ohm"})
    t = sc.cue_table(items)
    assert t["phys1-cir"]["worst_distance"] == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------- the shapes it claims
def test_catches_a_cue_on_all_three_wrong_classes():
    """A minus sign on every wrong class separates every wrong class."""
    items = _items({"correct": lambda i: f"{100+i} ohm",
                    "cp": lambda i: f"-{100+i} ohm",
                    "cv": lambda i: f"-{200+i} ohm",
                    "xi": lambda i: f"-{300+i} ohm"})
    t = sc.cue_table(items)
    per = t["phys1-cir"]["per_wrong_class"]
    assert all(per[c]["distance"] == pytest.approx(0.5) for c in ("cp", "cv", "xi"))


def test_catches_a_cue_on_ONE_wrong_class_only():
    """A cue that marks only one wrong class (cp) separates that class and
    sets the family's worst distance, while the other classes stay near
    chance."""
    # Every class shares the same magnitude band and digit count, so the
    # only thing distinguishing any class is the minus sign on cp.
    items = _items({"correct": lambda i: f"{100+3*i} ohm",
                    "cp": lambda i: f"-{101+3*i} ohm",   # only cp is marked
                    "cv": lambda i: f"{101+3*i} ohm",
                    "xi": lambda i: f"{102+3*i} ohm"})
    t = sc.cue_table(items)
    per = t["phys1-cir"]["per_wrong_class"]
    assert per["cp"]["distance"] == pytest.approx(0.5)
    assert t["phys1-cir"]["worst_distance"] == pytest.approx(0.5)
    assert per["cv"]["distance"] < 0.1


def test_catches_a_REVERSED_separator():
    """A feature that separates in the reversed direction (AUC below 0.5)
    counts, because the distance is two-sided."""
    items = _items({"correct": lambda i: f"{100+i} ohm",
                    "cp": lambda i: f"{100+i}.5 ohm",
                    "cv": lambda i: f"{200+i} ohm",
                    "xi": lambda i: f"{300+i} ohm"})
    t = sc.cue_table(items)
    r = t["phys1-cir"]["per_wrong_class"]["cp"]
    assert r["distance"] == pytest.approx(0.5)
    assert r["auc"] < 0.5, "the separator is reversed; a one-sided measure misses it"


def test_catches_a_DERIVED_span_cue_on_coordinate_answers():
    """A cue in the span of a coordinate pair, which no string feature
    measures, is caught by the derived feature `coord_span`."""
    items = _items({"correct": lambda i: f"{10+i}, {70+i}",     # span 60
                    "cp": lambda i: f"{10+i}, {25+i}",          # span 15
                    "cv": lambda i: f"{10+i}, {71+i}",
                    "xi": lambda i: f"{11+i}, {71+i}"},
                   domain="bio2-orf")
    t = sc.cue_table(items)
    assert t["bio2-orf"]["per_wrong_class"]["cp"]["distance"] == pytest.approx(0.5)
    assert t["bio2-orf"]["per_wrong_class"]["cp"]["feature"] == "coord_span"


def test_catches_a_DERIVED_decimal_places_cue_on_numeric_answers():
    items = _items({"correct": lambda i: f"{100+i} ohm",
                    "cp": lambda i: f"{100+i}.25 ohm",
                    "cv": lambda i: f"{200+i} ohm",
                    "xi": lambda i: f"{300+i} ohm"})
    t = sc.cue_table(items)
    feats = t["phys1-cir"]["per_wrong_class"]["cp"]["all_features"]
    assert "decimal_places" in feats and abs(feats["decimal_places"] - 0.5) > 0.1


def test_a_genuinely_matched_grid_stays_near_chance():
    """A grid with matched surface form in every class (digit count, decimal
    places, unit, magnitude band) has no feature far from AUC 0.5."""
    rng = __import__("numpy").random.default_rng(0)
    vals = {c: (lambda i, c=c: f"{rng.integers(100, 999)}.{rng.integers(0, 9)} ohm")
            for c in ("correct", "cp", "cv", "xi")}
    t = sc.cue_table(_items(vals))
    assert t["phys1-cir"]["worst_distance"] <= 0.10, sc.format_table(t)
