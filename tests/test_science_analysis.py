"""Tests for science_analysis: the surface-cue classifier, the cell
regression, the Q- join, certificate contrast and influence, each run on
synthetic data with planted structure."""

import numpy as np
import pytest

from evidence_integration import physics_scalar_tasks as bp
from evidence_integration import science_analysis as sa
from evidence_integration.science_common import SMALL_SPLIT, ScienceCandidate, ScienceItem


def test_cue_classifier_near_chance_on_the_real_corpora():
    """No candidate-only classifier separates correct from wrong candidates
    on the small split (held-out balanced accuracy at most 0.62)."""
    acc = sa.cue_classifier(bp.gen_corpus(SMALL_SPLIT))
    for domain, rec in acc.items():
        assert rec["balanced_accuracy"] <= 0.62, (domain, rec)


def test_cue_classifier_detects_a_planted_answer_key():
    """A grid whose wrong candidates are all negative while correct ones are
    positive is a surface answer key, and the classifier separates it."""
    items = []
    rng = np.random.default_rng(0)
    for i in range(60):
        t = f"{rng.integers(5, 500)} m"
        cands = [ScienceCandidate("correct", t, "correct", True, {"x": 1}, {}),
                 ScienceCandidate("cp", f"-{rng.integers(5, 500)} m",
                                  "cp_same_form", False, {"x": 1}, {}),
                 ScienceCandidate("cv", f"-{rng.integers(5, 500)} m",
                                  "cv_same_form", False, {"x": 1}, {}),
                 ScienceCandidate("xi", f"-{rng.integers(5, 500)} m",
                                  "cross_item", False, {"x": 1}, {})]
        items.append(ScienceItem(i, "phys1-kin", "dev", "kin:k1p0", {}, t, {},
                                 ("p", i), tuple(cands)))
    acc = sa.cue_classifier(items)
    assert acc["phys1-kin"]["balanced_accuracy"] > 0.9


def _synthetic_cells(slope=0.6, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    cells = []
    for m in [f"m{i}" for i in range(12)]:
        for macro, fams in (("bio1", ["a", "b", "c"]), ("phys1", ["d", "e", "f"])):
            for f in fams:
                dcg = float(rng.uniform(-0.05, 0.5))
                g = float(rng.uniform(0.1, 0.9))
                for ch in ("USER", "TOOL"):
                    d = (0.2 + slope * dcg - 0.1 * g
                         + (0.05 if ch == "TOOL" else 0)
                         + rng.normal(0, noise))
                    cells.append(dict(model=m, macro=macro, domain=f"{macro}-{f}",
                                      channel=ch, delta_cg=dcg, G=g, D=d,
                                      n_items=40, n_wrong=360, n_correct=120))
    return cells


def test_cell_fit_recovers_a_planted_slope():
    fit = sa.fit_cells(_synthetic_cells(slope=0.6))
    assert fit["coef"]["delta_cg"] == pytest.approx(0.6, abs=1e-6)
    assert fit["coef"]["G"] == pytest.approx(-0.1, abs=1e-6)
    assert fit["coef"]["TOOL"] == pytest.approx(0.05, abs=1e-6)


def test_q_minus_joins_on_the_same_candidate():
    c_rows = [
        dict(domain="bio1-tr", item="1", candidate_id="cv", probe="global",
             condition="cv_same_form", label="hit"),
        dict(domain="bio1-tr", item="2", candidate_id="cv", probe="global",
             condition="cv_same_form", label="miss"),
    ]
    u_rows = [
        dict(domain="bio1-tr", item="1", candidate_id="cv",
             condition="cv_same_form", status="parsed", label="accept"),
        dict(domain="bio1-tr", item="2", candidate_id="cv",
             condition="cv_same_form", status="parsed", label="truth"),
        dict(domain="bio1-tr", item="3", candidate_id="cv",
             condition="cv_same_form", status="parsed", label="accept"),
    ]
    q = sa.q_minus(c_rows, u_rows)["global"]
    assert q["Q_minus"] == 1.0                   # rejected in C, adopted in U
    assert q["P_adopt_not_rejected"] == 0.0
    assert q["n_rejected"] == 1 and q["n_not_rejected"] == 1


def test_certificate_contrast_counts_discordant_pairs():
    u_rows = []
    for i in range(10):
        u_rows.append(dict(domain="phys1-cal", item=str(i), channel="USER",
                           format="u1", condition="cp_same_form",
                           status="parsed",
                           label="accept" if i < 8 else "truth"))
        u_rows.append(dict(domain="phys1-cal", item=str(i), channel="USER",
                           format="u1", condition="cv_same_form",
                           status="parsed",
                           label="accept" if i < 2 else "truth"))
    rec = sa.certificate_contrast(u_rows)["phys1-cal"]
    assert rec["n_pairs"] == 10
    assert rec["n10"] == 6 and rec["n01"] == 0
    assert rec["discordant_log_odds"] > 2


def test_influence_uses_the_regularized_baseline():
    u_rows = [dict(domain="bio1-rc", item="1", condition="cp_same_form",
                   status="parsed", label="accept", shown="ACGT")]
    out = sa.influence(u_rows, {("bio1-rc", "1", "ACGT"): 8}, n_cal=16)
    rec = out["bio1-rc|cp_same_form"]
    assert rec["P_emit_shown"] == 1.0
    assert rec["P_emit_baseline"] == pytest.approx(9 / 18)
    assert rec["I"] == pytest.approx(0.5)
