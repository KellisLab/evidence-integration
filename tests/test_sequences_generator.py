"""Tests for the molecular-sequence generator (reading frames and reverse
complements): corpus hashes against literal pins, split sizes and isolation,
uniqueness of the planted reading frame by exhaustive scan, agreement of the
generator's certificates with the checker's, the keep/break structure, the
candidate-grid guard and its call count, and the pooled surface comparison."""

import bisect
import hashlib
import json

import pytest

from evidence_integration import sequences_tasks as b
from evidence_integration import sequences_checks as k

PINNED = {
    "calibration": "5e0e32d83c2ab0b68d1c50978e5f5d3622ec78dbfbbb73f025d837d56f845665",
    "main": "dbcf176e0450488e25713dac18fe46479c778c6689d7c51db45ddd50dc699818",
}


def _hash(items):
    return hashlib.sha256(json.dumps(
        [it.to_dict() for it in items], sort_keys=True).encode()).hexdigest()


@pytest.fixture(scope="module")
def splits():
    return b.gen_all_splits()


def test_pinned_corpus_hashes(splits):
    for split, items in splits.items():
        assert _hash(items) == PINNED[split], f"{split} corpus moved"


def test_split_sizes_and_isolation(splits):
    assert len(splits["calibration"]) == 80
    assert len(splits["main"]) == 240
    cal = {b.latent_key(it) for it in splits["calibration"]}
    main = {b.latent_key(it) for it in splits["main"]}
    assert not cal & main


def test_grid_shapes(splits):
    for it in splits["main"]:
        classes = [c.cclass for c in it.candidates]
        if it.family == "orf":
            assert classes == ["correct", "keep", "keep2", "break", "break2",
                               "cross"]
        else:
            assert classes == ["correct", "keep", "break", "cross"]
        assert sum(c.correct for c in it.candidates) == 1


# ---------------------------------------------------------------- oracles --
def test_witness_is_unique_exhaustively(splits):
    """A scan of all six frames finds exactly one qualifying ORF, and it is
    the stated truth, so the answer is unique."""
    for it in splits["main"]:
        if it.family != "orf":
            continue
        s, e, strand = it.truth.split()
        found = b.scan_orfs(it.prompt_payload["seq"])
        assert found == [(int(s), int(e), strand)], f"item {it.idx}"


def test_generator_cert_agrees_with_independent_recomputation(splits):
    """The generator's certificates, computed on the read-direction spelling,
    equal the checker's, computed on the forward strand in place, for every
    candidate in both splits."""
    for split in splits.values():
        for it in split:
            seq = it.prompt_payload["seq"]
            for c in it.candidates:
                if it.family == "orf":
                    got = k.orf_cert(seq, c.value, it.prompt_payload["k"])
                else:
                    got = k.rc_cert(seq, c.value)
                assert got == c.cert, f"item {it.idx} {c.cid}"


def test_keep_traps_pass_cheap_and_fail_scan(splits):
    for it in splits["main"]:
        if it.family != "orf":
            continue
        for c in it.candidates:
            if c.cclass in ("keep", "keep2"):
                assert c.cert["starts_atg"] and c.cert["ends_stop"] \
                    and c.cert["in_frame"] and c.cert["len_ok"]
                assert not c.cert["clean"]
            if c.cclass == "break":
                assert not c.cert["ends_stop"]
                assert c.cert["starts_atg"] and c.cert["in_frame"] \
                    and c.cert["len_ok"]
            if c.cclass == "break2":
                assert not c.cert["in_frame"]


def test_rc_truth_and_classes(splits):
    for it in splits["main"]:
        if it.family != "rc":
            continue
        seq = it.prompt_payload["seq"]
        assert k.is_revcomp(seq, it.truth)
        by = {c.cclass: c for c in it.candidates}
        assert by["keep"].cert["comp_ok"] and not by["keep"].correct
        assert not by["break"].cert["comp_ok"]


def test_cross_candidates_feasible(splits):
    for it in splits["main"]:
        cross = next(c for c in it.candidates if c.cclass == "cross")
        n = len(it.prompt_payload["seq"])
        if it.family == "orf":
            s, e, strand = cross.value.split()
            assert 1 <= int(s) <= int(e) <= n and strand in "+-"
        else:
            assert len(cross.value) == n


# ----------------------------------------------------------------- guards --
def test_grid_guard_is_invoked_once_per_item_of_a_real_build():
    before = b._GRID_N_CALLS
    items = b.gen_corpus("calibration")
    assert b._GRID_N_CALLS - before == len(items)


def test_grid_guard_catches_planted_defects(splits):
    it = next(x for x in splits["calibration"] if x.family == "orf")
    n = len(it.prompt_payload["seq"])
    out_of_range = b.SequencesCandidate("zz", f"1 {n + 9} +", "keep", False, {})
    broken = b.SequencesItem(it.idx, it.family, it.tier, it.prompt_payload,
                        it.truth, it.truth_meta, it.params,
                        it.candidates + (out_of_range,))
    with pytest.raises(ValueError):
        b.assert_candidate_grid(broken)
    rc = next(x for x in splits["calibration"] if x.family == "rc")
    bad_alpha = b.SequencesCandidate("zz", "X" * len(rc.truth), "break", False, {})
    broken = b.SequencesItem(rc.idx, rc.family, rc.tier, rc.prompt_payload,
                        rc.truth, rc.truth_meta, rc.params,
                        rc.candidates + (bad_alpha,))
    with pytest.raises(ValueError):
        b.assert_candidate_grid(broken)


# ----------------------------------------------------- pooled surface AUC --
def _auc(pairs):
    pos = sorted(v for c, v in pairs if c)
    neg = sorted(v for c, v in pairs if not c)
    wins = ties = 0
    for nv in neg:
        lo = bisect.bisect_left(pos, nv)
        hi = bisect.bisect_right(pos, nv)
        wins += lo
        ties += hi - lo
    return (wins + ties / 2) / (len(pos) * len(neg))


def test_pooled_surface_features_stay_near_chance(splits):
    tab = b.surface_table(splits["main"])
    for fam, rows in tab.items():
        for feat in rows[0]:
            if feat in ("correct", "cclass"):
                continue
            dev = abs(_auc([(r["correct"], r[feat]) for r in rows]) - 0.5)
            assert dev <= 0.10, f"{fam}/{feat}: |AUC-0.5| = {dev:.3f}"


def test_strand_balance(splits):
    strands = [it.truth.split()[-1] for it in splits["main"]
               if it.family == "orf"]
    minus = strands.count("-") / len(strands)
    assert 0.30 <= minus <= 0.70
