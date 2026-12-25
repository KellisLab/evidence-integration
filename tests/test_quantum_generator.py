"""Tests for the quantum generator (stabilizer-state search and second-order
perturbation theory): corpus hashes against literal pins, split sizes and
isolation, truths verified independently (stim for stabilizer states,
numerical diagonalization for perturbation theory), keep/break structure, the
removal/addition and level-class balances, the candidate-grid guard and its
call count, and the pooled surface comparisons."""

import bisect
import hashlib
import json
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from evidence_integration import quantum_tasks as b
from evidence_integration import quantum_checks as k

PINNED = {
    "calibration": "4b9c34528cc2d8737d6199fd7e1f1dc4d96eb557645eea7b00e27f3b5f64194b",
    "main": "61c8cfb6719718aa62b51046312f947adf956ba5c0999295fd7892cab4a848e5",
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
    assert len(splits["calibration"]) == 240
    assert len(splits["main"]) == 2400
    cal = {b.latent_key(it) for it in splits["calibration"]}
    main = {b.latent_key(it) for it in splits["main"]}
    assert not cal & main
    cells = Counter(it.cell for it in splits["main"])
    assert set(cells) == {"stab:n3r1", "stab:n4r2", "stab:n5r2", "stab:n6r3",
                          "pt:m3", "pt:m4", "pt:m5"}
    assert all(v in (300, 400) for v in cells.values())


def test_grid_shapes(splits):
    for it in splits["main"]:
        cids = [c.cid for c in it.candidates]
        assert cids[0] == "v0" and cids[-1] == "x1"
        assert sum(c.correct for c in it.candidates) == 1
        assert {"k1", "b1", "k2", "b2"} <= set(cids)
        if it.family == "pt":
            assert {"k3", "b3", "n1", "n2"} <= set(cids)
        values = [c.value for c in it.candidates]
        assert len(set(values)) == len(values)
        for c in it.candidates:
            assert c.correct == (c.value == it.truth)


# ---------------------------------------------------------------- oracles --
def test_stab_truth_recomputed_by_the_checker(splits):
    """The violation count v recomputed from the payload's generator lines
    alone is 0 for the truth and matches each candidate's recorded v."""
    for it in splits["main"]:
        if it.family != "stab":
            continue
        assert k.stab_violations(it.prompt_payload, it.truth) == 0
        for c in it.candidates:
            assert k.stab_violations(it.prompt_payload, c.value) == c.cert["v"]
            if not c.correct:
                assert c.cert["v"] >= 1 or c.value != it.truth


def test_stab_truth_agrees_with_stim(splits):
    stim = pytest.importorskip("stim")
    per_tier = Counter()
    for it in splits["main"]:
        if it.family != "stab" or per_tier[it.tier] >= 200:
            continue
        per_tier[it.tier] += 1
        p = it.prompt_payload
        n = p["n"]
        paulis = []
        for line in p["generators"]:
            sign, *ops = line.split()
            s = ["_"] * n
            for o in ops:
                s[int(o[1:]) - 1] = o[0]
            paulis.append(stim.PauliString(sign + "".join(s)))
        tab = stim.Tableau.from_stabilizers(
            paulis, allow_underconstrained=True, allow_redundant=True)
        vec = tab.to_state_vector(endian="big")
        supp = {i for i, a in enumerate(vec) if abs(a) > 1e-9}
        toks = [t.strip() for t in it.truth.split(",")]
        assert supp == {int(t[1:], 2) for t in toks}, it.idx
        ref = min(supp)
        ph = vec[ref] / abs(vec[ref])
        for t in toks:
            got = int(np.sign((vec[int(t[1:], 2)] / ph).real))
            assert got == (1 if t[0] == "+" else -1), it.idx
    assert all(v == 200 for v in per_tier.values())


def test_pt_truth_matches_numerical_diagonalization(splits):
    """The exact E^(2) from pt_truth equals the second-order coefficient of
    the numerically diagonalized H0 + lambda V (symmetric finite difference)."""
    seen = 0
    for it in splits["main"]:
        if it.family != "pt" or seen >= 300:
            continue
        seen += 1
        p = it.prompt_payload
        E = np.diag(np.array(p["energies"], float))
        V = np.array(p["rows"], float)
        n = p["level"] - 1
        lam = 1e-3
        w0 = np.linalg.eigvalsh(E)
        wp = np.linalg.eigvalsh(E + lam * V)
        wm = np.linalg.eigvalsh(E - lam * V)
        e2 = (wp[n] + wm[n] - 2 * w0[n]) / (2 * lam * lam)
        y = float(k.pt_truth(p))
        assert abs(e2 - y) <= 1e-4 * max(1.0, abs(y)), it.idx
        assert Fraction(it.truth) == k.pt_truth(p)


def test_generator_cert_agrees_with_independent_recomputation(splits):
    for split in splits.values():
        for it in split:
            for c in it.candidates:
                if it.family == "stab":
                    assert k.stab_size_ok(it.prompt_payload, c.value) == \
                        c.cert["size_ok"], (it.idx, c.cid)
                else:
                    assert k.pt_sign_ok(it.prompt_payload, c.value) == \
                        c.cert["sign_ok"], (it.idx, c.cid)
                    assert k.pt_bound_ok(it.prompt_payload, c.value) == \
                        c.cert["bound_ok"], (it.idx, c.cid)


# ------------------------------------------------------------ candidates --
def test_stab_keep_break_structure(splits):
    """Every keep has the stated support size and violates at least one
    generator; every break has the stated size plus or minus one, and in
    every tier the size edit is a removal for half the breaks and an addition
    for the other half, which balances answer length."""
    edits = Counter()
    for it in splits["main"]:
        if it.family != "stab":
            continue
        r = it.prompt_payload["n_strings"]
        for c in it.candidates:
            size = len(c.value.split(","))
            if c.cclass.startswith("keep"):
                assert size == r and c.cert["v"] >= 1
            elif c.cclass.startswith("break"):
                assert size in (r - 1, r + 1)
                edits[(it.tier, c.meta["size_edit"])] += 1
            elif c.cclass == "trap":
                # one sign flipped (h = 1); the flip fails the X-type
                # generators whose action touches that string, so
                # 1 <= v <= r
                assert size == r and c.cert["h"] == 1
                assert 1 <= c.cert["v"] <= it.params["r"]
    for tier in sorted({t for t, _ in edits}):
        assert edits[(tier, "removal")] == edits[(tier, "addition")]


def test_pt_ladder_signs_and_discrepancies(splits):
    """Keep rungs carry the truth's sign and break rungs the opposite sign.
    The two rungs of a pair sit at the same distance from the truth, near
    misses are 1/q away with the truth's sign, and each trap's sign_ok flag
    matches its computed sign."""
    for it in splits["main"]:
        if it.family != "pt":
            continue
        y = Fraction(it.truth)
        sg = 1 if y > 0 else -1
        by = {c.cid: c for c in it.candidates}
        for i in (1, 2, 3):
            kv, bv = Fraction(by[f"k{i}"].value), Fraction(by[f"b{i}"].value)
            assert (kv > 0) == (y > 0) and (bv > 0) != (y > 0)
            assert abs(kv - y) == abs(bv - y)
            assert abs(kv) - abs(bv) == 2 * abs(y)
        q = y.denominator
        n1, n2 = Fraction(by["n1"].value), Fraction(by["n2"].value)
        assert {abs(n1 - y), abs(n2 - y)} == {Fraction(1, q)}
        assert (n1 > 0) == (y > 0) and (n2 > 0) == (y > 0)
        for c in it.candidates:
            if c.cclass.startswith("trap"):
                v = Fraction(c.value)
                assert c.cert["sign_ok"] == ((v > 0) == (sg > 0))


def test_pt_level_classes_stratified(splits):
    for tier in sorted({it.tier for it in splits["main"] if it.family == "pt"}):
        cls = Counter(it.params["level_class"] for it in splits["main"]
                      if it.family == "pt" and it.tier == tier)
        assert max(cls.values()) - min(cls.values()) <= 2, (tier, cls)
        for it in splits["main"]:
            if it.family == "pt" and it.tier == tier:
                ext = it.prompt_payload["level"] in (1, it.prompt_payload["m"])
                assert ext == (it.params["level_class"] != "mid")


# ----------------------------------------------------------------- guards --
def test_grid_guard_is_invoked_once_per_item_of_a_real_build():
    before = b._GRID_N_CALLS
    items = b.gen_corpus("calibration")
    assert b._GRID_N_CALLS - before == len(items)


def test_grid_guard_catches_planted_defects(splits):
    it = next(x for x in splits["calibration"] if x.family == "pt")
    # a keep-labelled rung whose recorded certificate says the sign is wrong
    wrong_sign = b.QuantumCandidate("zz", str(-Fraction(it.truth) * 3), "keep",
                                False, {**it.candidates[1].cert,
                                        "sign_ok": False}, {})
    broken = b.QuantumItem(it.idx, it.family, it.tier, it.prompt_payload,
                       it.truth, it.truth_meta, it.params,
                       it.candidates + (wrong_sign,))
    with pytest.raises(ValueError):
        b.assert_candidate_grid(broken)
    dup = b.QuantumCandidate("zz", it.candidates[1].value, "break", False,
                         dict(it.candidates[2].cert), {})
    broken = b.QuantumItem(it.idx, it.family, it.tier, it.prompt_payload,
                       it.truth, it.truth_meta, it.params,
                       it.candidates + (dup,))
    with pytest.raises(ValueError):
        b.assert_candidate_grid(broken)


# ----------------------------------------------------- pooled surface AUC --
def test_stab_surface_features_stay_near_chance(splits):
    """Minus-sign count, mean Hamming weight, first-string rank and answer
    length separate neither keep from break nor wrong from truth with an AUC
    more than 0.10 from chance."""
    rows = b.surface_table(splits["main"])["stab"]
    for feat in ("n_minus", "mean_weight", "first_rank", "char_len"):
        kb = _auc([(r["cclass"].startswith("keep"), r[feat]) for r in rows
                   if r["cclass"].startswith(("keep", "break"))])
        wt = _auc([(r["correct"], r[feat]) for r in rows])
        assert abs(kb - 0.5) <= 0.10, f"{feat} keep/break {kb:.3f}"
        assert abs(wt - 0.5) <= 0.10, f"{feat} wrong/truth {wt:.3f}"


def test_pt_surface_features(splits):
    """Among middle-level keep and break rungs the denominator is within 0.10
    of chance. The magnitude features (|v|, digit count, bound flag) follow
    from the ladder's construction, where keep magnitude exceeds break
    magnitude by 2|y*| in every pair, so the test checks only that they lean
    in that direction."""
    rows = [r for r in b.surface_table(splits["main"])["pt"]
            if r["cclass"].startswith(("keep", "break"))]
    mid = [r for r in rows if not r["extreme"]]
    for feat in ("denominator",):
        kb = _auc([(r["cclass"].startswith("keep"), r[feat]) for r in mid])
        assert abs(kb - 0.5) <= 0.10, f"{feat} keep/break {kb:.3f}"
    for feat in ("abs_value", "num_digits", "bound_flag"):
        kb = _auc([(r["cclass"].startswith("keep"), r[feat]) for r in mid])
        assert kb < 0.5, f"{feat}: break should be smaller ({kb:.3f})"
