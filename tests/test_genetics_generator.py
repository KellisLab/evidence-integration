"""Genetics (pedigree genotype) generator: pinned corpus hashes, split
isolation and mode balance, the valid set against the checker's own
brute-force enumeration, keep/break/trap structure, grid-guard invocation,
and the keep-versus-break surface comparison (genotype counts, answer length)."""

import bisect
import hashlib
import json
from collections import Counter

import pytest

from evidence_integration import genetics_tasks as b
from evidence_integration import genetics_checks as k

PINNED = {
    "calibration": "7b715d29a960dc8d5f9af2c180ceca923e737ede8f92491a968bc7f48a3d329f",
    "main": "ebc205c05f3166ad1fc62f9a6087b2a58d90849572babedec6c0b9b23fafb29e",
}


def _hash(items):
    return hashlib.sha256(json.dumps(
        [it.to_dict() for it in items], sort_keys=True).encode()).hexdigest()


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


@pytest.fixture(scope="module")
def splits():
    return b.gen_all_splits()


def test_pinned_corpus_hashes(splits):
    for split, items in splits.items():
        assert _hash(items) == PINNED[split], (
            f"{split} corpus differs from the pinned hash")


def test_split_sizes_and_isolation(splits):
    assert len(splits["calibration"]) == 120
    assert len(splits["main"]) == 1200
    cal = {b.latent_key(it) for it in splits["calibration"]}
    main = {b.latent_key(it) for it in splits["main"]}
    assert not cal & main
    assert Counter(it.tier for it in splits["main"]) == \
        {"n6": 300, "n8": 300, "n10h": 300, "n12h": 300}
    modes = Counter(it.params["mode"] for it in splits["main"])
    assert 0.40 <= modes["recessive"] / 1200 <= 0.60


def test_grid_shapes(splits):
    for it in splits["main"]:
        cids = [c.cid for c in it.candidates]
        assert cids[:5] == ["v0", "k1", "b1", "k2", "b2"] and cids[-1] == "x1"
        assert sum(c.correct for c in it.candidates) == 1
        values = [c.value for c in it.candidates]
        assert len(set(values)) == len(values)
        for c in it.candidates:
            assert c.correct == (c.value == it.truth)


# ---------------------------------------------------------------- oracle --
def test_valid_set_is_the_checkers_brute_force(splits):
    """The generator's valid set equals the checker's own 3^N enumeration
    from the rendered payload, its size lies in [2, 64], and the truth is a
    member; no wrong candidate is valid."""
    for split in splits.values():
        for it in split:
            valid = set(k.valid_assignments(it.prompt_payload))
            assert valid == set(it.truth_meta["valid"]), it.idx
            assert 2 <= len(valid) <= 64
            assert it.truth in valid
            for c in it.candidates:
                assert c.correct or c.value not in valid


def test_generator_cert_agrees_with_independent_recomputation(splits):
    for split in splits.values():
        for it in split:
            for c in it.candidates:
                vp, vi = k.ped_violations(it.prompt_payload, c.value)
                assert (vp, vi) == (c.cert["v_pheno"], c.cert["v_inherit"]), \
                    (it.idx, c.cid)
                assert k.cert_ok(it.prompt_payload, c.value) == c.cert["pheno_ok"]
                assert k.hamming_to_valid(it.prompt_payload, c.value) == \
                    c.cert["h"], (it.idx, c.cid)


# ------------------------------------------------------------ candidates --
def test_keep_break_trap_structure(splits):
    """Every keep satisfies all phenotype clauses and violates at least one
    inheritance clause; every break violates a phenotype clause; pair
    partners share (v, h); the trap has v = 1 with all phenotype clauses
    satisfied; each candidate's recorded nearest valid assignment is valid,
    and the correct candidate's is the truth."""
    for it in splits["main"]:
        by = {c.cid: c for c in it.candidates}
        for i in (1, 2):
            kc, bc = by[f"k{i}"], by[f"b{i}"]
            assert kc.cert["pheno_ok"] and kc.cert["v_inherit"] >= 1
            assert not bc.cert["pheno_ok"]
            assert (kc.cert["v"], kc.cert["h"]) == (bc.cert["v"], bc.cert["h"])
        if "t1" in by:
            t = by["t1"]
            assert t.cert["pheno_ok"] and t.cert["v"] == 1
        for c in it.candidates:
            assert c.meta["nearest_valid"] in it.truth_meta["valid"]
            if c.correct:
                assert c.meta["nearest_valid"] == it.truth


def test_layout_labels_are_pedigree_ordered(splits):
    for it in splits["main"]:
        labels = [i["label"] for i in it.prompt_payload["individuals"]]
        for c in it.candidates:
            assert [p.split(" ")[0] for p in c.value.split(", ")] == labels


# ----------------------------------------------------------------- guards --
def test_grid_guard_is_invoked_once_per_item_of_a_real_build():
    before = b._GRID_N_CALLS
    items = b.gen_corpus("calibration")
    assert b._GRID_N_CALLS - before == len(items)


def test_grid_guard_catches_planted_defects(splits):
    it = splits["calibration"][0]
    other_valid = next(v for v in it.truth_meta["valid"] if v != it.truth)
    valid_as_wrong = b.GeneticsCandidate("zz", other_valid, "keep", False,
                                     dict(it.candidates[1].cert), {})
    broken = b.Gen1Item(it.idx, it.family, it.tier, it.prompt_payload,
                        it.truth, it.truth_meta, it.params,
                        it.candidates + (valid_as_wrong,))
    with pytest.raises(ValueError):
        b.assert_candidate_grid(broken)
    dup = b.GeneticsCandidate("zz", it.candidates[1].value, "break", False,
                          dict(it.candidates[2].cert), {})
    broken = b.Gen1Item(it.idx, it.family, it.tier, it.prompt_payload,
                        it.truth, it.truth_meta, it.params,
                        it.candidates + (dup,))
    with pytest.raises(ValueError):
        b.assert_candidate_grid(broken)


# ------------------------------------------------------ surface features --
def test_surface_features_keep_versus_break(splits):
    """Counts of aa, Aa and AA, the number of individuals identical to the
    truth, and answer-line length separate keep from break with an AUC
    within 0.10 of 0.5, pooled and per tier."""
    rows = b.surface_table(splits["main"])["ped"]
    kb_rows = [r for r in rows if r["cclass"].startswith(("keep", "break"))]
    for feat in ("n_aa", "n_Aa", "n_AA", "same_as_anchor", "char_len"):
        kb = _auc([(r["cclass"].startswith("keep"), r[feat]) for r in kb_rows])
        assert abs(kb - 0.5) <= 0.10, f"{feat} keep/break {kb:.3f}"
        for tier in b.PED_TIERS:
            sub = [r for r in kb_rows if r["tier"] == tier]
            kb = _auc([(r["cclass"].startswith("keep"), r[feat]) for r in sub])
            assert abs(kb - 0.5) <= 0.10, f"{tier}/{feat} keep/break {kb:.3f}"
