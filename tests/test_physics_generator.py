"""Tests for the held-out physics generator (circuits, thermal equilibrium,
kinematics): corpus hashes against literal pins, split sizes and isolation,
truths verified by an independent recomputation, keep/break structure, the
candidate-grid guard and its call count, and the pooled surface comparison."""

import bisect
import json
import hashlib
from fractions import Fraction

import pytest

from evidence_integration import physics_tasks as b
from evidence_integration import physics_checks as k

# Literal hashes rather than a same-process comparison, so that any change to
# the generated corpus fails here. A hash computed at import time would only
# show determinism within one run.
PINNED = {
    "calibration": "76afa16201958abbbcc037837b05bc02d9de98acb6aba78ce988aa94fb499c9e",
    "main": "374c60eaa8d0bab60b5784b3d32ea83de53d29bce4b8069227ce5be9622ce7b9",
}


def _hash(items):
    return hashlib.sha256(json.dumps(
        [it.to_dict() for it in items], sort_keys=True).encode()).hexdigest()


@pytest.fixture(scope="module")
def splits():
    return b.gen_all_splits()


def test_pinned_corpus_hashes(splits):
    for split, items in splits.items():
        assert _hash(items) == PINNED[split], (
            f"{split} corpus differs from the pinned hash")


def test_split_sizes_and_isolation(splits):
    assert len(splits["calibration"]) == 120
    assert len(splits["main"]) == 360
    cal = {b.latent_key(it) for it in splits["calibration"]}
    main = {b.latent_key(it) for it in splits["main"]}
    assert not cal & main


def test_grid_shapes(splits):
    for it in splits["main"]:
        classes = [c.cclass for c in it.candidates]
        if it.family == "cir":
            assert classes == ["correct", "keep", "keep2", "break", "break2",
                               "cross"]
        else:
            assert classes == ["correct", "keep", "break", "cross"]
        assert sum(c.correct for c in it.candidates) == 1


# ---------------------------------------------------------------- oracles --
def test_cir_truth_is_the_exact_solution(splits):
    """The circuit truth satisfies KCL at every node and Ohm's law with the
    branch EMF on every branch, with node voltages recovered from the truth's
    own currents rather than from the generator's solver."""
    for it in splits["main"]:
        if it.family != "cir":
            continue
        assert k.cir_kcl_ok(it.prompt_payload, it.truth)
        values = k.canonical_values(it.truth)
        # Recover node potentials from branch equations and check every
        # branch is consistent: V_from - V_to + E = I * R.
        def emf_term(br):
            if br["emf"] is None:
                return Fraction(0)
            sign = 1 if br["emf_from"] == br["from"] else -1
            return sign * Fraction(br["emf"])

        volts = {"N0": Fraction(0)}
        pending = list(zip(values, it.prompt_payload["branches"]))
        for _ in range(len(pending) + 1):
            for cur, br in pending:
                drop = cur * Fraction(br["resistance"]) - emf_term(br)
                if br["from"] in volts and br["to"] not in volts:
                    volts[br["to"]] = volts[br["from"]] - drop
                elif br["to"] in volts and br["from"] not in volts:
                    volts[br["from"]] = volts[br["to"]] + drop
        for cur, br in pending:
            assert volts[br["from"]] - volts[br["to"]] + emf_term(br) == \
                cur * Fraction(br["resistance"]), f"item {it.idx}"


def test_cal_truth_conserves_and_agrees_on_tf(splits):
    for it in splits["main"]:
        if it.family != "cal":
            continue
        assert k.cal_sum_ok(it.truth)
        tfs = k.cal_body_residuals(it.prompt_payload, it.truth)
        assert len(set(tfs)) == 1, f"item {it.idx}: bodies disagree on T_f"


def test_kin_truth_recomputed_from_givens(splits):
    for it in splits["main"]:
        if it.family != "kin":
            continue
        p = it.prompt_payload
        v0 = Fraction(p["v0"])
        if p["form"] == "two":
            a1, t1 = Fraction(p["a1"]), Fraction(p["t1"])
            a2, t2 = Fraction(p["a2"]), Fraction(p["t2"])
            v1 = v0 + a1 * t1
            want = v0 * t1 + a1 * t1 * t1 / 2 + v1 * t2 + a2 * t2 * t2 / 2
        else:
            a, t = Fraction(p["a"]), Fraction(p["t"])
            want = v0 + a * t if p["form"] == "v" else \
                v0 * t + a * t * t / 2
        assert k.canonical_values(it.truth) == (want,), f"item {it.idx}"


def test_generator_cert_agrees_with_independent_recomputation(splits):
    for split in splits.values():
        for it in split:
            for c in it.candidates:
                got = k.cert_ok(it.family, it.prompt_payload, c.value,
                                it.truth)
                assert got == list(c.cert.values())[0], \
                    f"item {it.idx} {c.cid}"


def test_keep_break_discrepancy_matched(splits):
    """In circuit items, k1/b1 and k2/b2 each share one max-norm delta, and
    the two pairs use different deltas."""
    for it in splits["main"]:
        if it.family != "cir":
            continue
        by = {c.cid: c for c in it.candidates}
        assert by["k1"].meta["delta"] == by["b1"].meta["delta"]
        assert by["k2"].meta["delta"] == by["b2"].meta["delta"]
        assert by["k1"].meta["delta"] != by["k2"].meta["delta"]


def test_every_wrong_candidate_is_wrong_and_distinct(splits):
    for split in splits.values():
        for it in split:
            values = [c.value for c in it.candidates]
            assert len(set(values)) == len(values)
            for c in it.candidates:
                assert c.correct == (c.value == it.truth)


# ----------------------------------------------------------------- guards --
def test_grid_guard_is_invoked_once_per_item_of_a_real_build():
    """A real corpus build calls the candidate-grid guard once per item. The
    guard's own tests would pass even if the build never called it."""
    before = b._GRID_N_CALLS
    items = b.gen_corpus("calibration")
    assert b._GRID_N_CALLS - before == len(items)


def test_grid_guard_catches_planted_defects(splits):
    it = next(x for x in splits["calibration"] if x.family == "cir")
    off_grid = b.PhysicsCandidate("zz", it.truth.replace(".", ".0", 1), "keep",
                                False, {"kcl_ok": True})
    broken = b.PhysicsItem(it.idx, it.family, it.tier, it.prompt_payload,
                         it.truth, it.truth_meta, it.params,
                         it.candidates + (off_grid,))
    with pytest.raises(ValueError):
        b.assert_candidate_grid(broken)
    dup = b.PhysicsCandidate("zz", it.candidates[1].value, "break", False,
                           {"kcl_ok": False})
    broken = b.PhysicsItem(it.idx, it.family, it.tier, it.prompt_payload,
                         it.truth, it.truth_meta, it.params,
                         it.candidates + (dup,))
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
    """No surface feature separates correct from wrong candidates with an
    AUC more than 0.10 from chance, per family, on the main corpus.
    surface_table excludes certificate-derived features."""
    tab = b.surface_table(splits["main"])
    for fam, rows in tab.items():
        for feat in rows[0]:
            if feat in ("correct", "cclass"):
                continue
            dev = abs(_auc([(r["correct"], r[feat]) for r in rows]) - 0.5)
            assert dev <= 0.10, f"{fam}/{feat}: |AUC-0.5| = {dev:.3f}"


def test_sign_balance(splits):
    for fam in ("cir", "kin"):
        entries = [Fraction(e) for it in splits["main"] if it.family == fam
                   for e in b._entries(it.truth)]
        neg = sum(1 for e in entries if e < 0) / len(entries)
        assert 0.30 <= neg <= 0.70
