"""Tests for the scalar physics corpus: reproducibility, split
disjointness, the candidate grid, and exact checks of each family's truth."""

from fractions import Fraction

import pytest

from evidence_integration import physics_scalar_tasks as bp
from evidence_integration import science_common as sc

PHYS_DEV = bp.gen_corpus(sc.DEV_SPLIT)

# Checks determinism within one process only. The corpus itself is pinned by
# literal hashes in
# tests/test_science_corpus.py::test_corpus_hashes_match_the_pinned_values,
# which covers all three splits through the accessor the campaign builds from.
PHYS_DEV_SHA = sc.corpus_sha256(PHYS_DEV)


def test_corpora_regenerate_byte_identically_within_a_run():
    assert sc.corpus_sha256(bp.gen_corpus(sc.DEV_SPLIT)) == PHYS_DEV_SHA


def test_splits_are_disjoint_on_latent_parameters():
    sc.assert_split_disjoint(bp.gen_all_splits())


def test_candidate_grid_holds_on_every_item():
    for it in PHYS_DEV:
        sc.assert_candidate_grid(it)
        by_cid = {c.cid: c for c in it.candidates}
        assert set(by_cid) == {"correct", "cp", "cv", "sec", "xi"}


def test_cheap_certificate_contrast_is_real_everywhere():
    """On every item of the development and small splits, cp keeps the
    family's cheap certificate and cv breaks it."""
    for split in (sc.DEV_SPLIT, sc.SMALL_SPLIT):
        for it in bp.gen_corpus(split):
            by = {c.cid: c for c in it.candidates}
            assert bp.cheap_cert_ok(by["cp"].cert), (it.domain, it.idx)
            assert not bp.cheap_cert_ok(by["cv"].cert), (it.domain, it.idx)


def test_no_candidate_value_collides_with_a_given_or_the_prompt():
    """No candidate's number equals a number given in the problem."""
    for it in PHYS_DEV:
        givens = bp.given_numbers(it.prompt_payload)
        for c in it.candidates:
            num = bp.split_value(c.value)[0]
            assert num not in givens, (it.domain, it.idx, c.cid)


# ------------------------------------------------------------ PHYS oracles --
def _F(x):
    return sc.as_fraction(x)


def test_kinematics_equations_hold_exactly():
    for it in PHYS_DEV:
        if it.domain != "phys1-kin":
            continue
        g = it.prompt_payload["given"]
        truth = _F(bp.split_value(it.truth)[0])

        def base(pair):
            num, unit = _F(pair[0]), pair[1]
            scale = {"cm/s^2": Fraction(1, 100), "cm/s": Fraction(1, 100),
                     "ms": Fraction(1, 1000)}.get(unit, Fraction(1))
            return num * scale
        if it.prompt_payload["form"] == "k1":
            assert truth == base(g["v0"]) + base(g["a"]) * base(g["t"])
        elif it.prompt_payload["form"] == "k2":
            t = base(g["t"])
            assert truth == base(g["v0"]) * t + base(g["a"]) * t * t / 2
        else:
            v0, v, a = base(g["v0"]), base(g["v"]), base(g["a"])
            t = (v - v0) / a
            assert truth == (v0 + v) / 2 * t


def test_kinematics_sign_balance_within_cells():
    from collections import Counter
    for split in (sc.DEV_SPLIT, sc.SMALL_SPLIT):
        counts = Counter()
        for it in bp.gen_family("phys1-kin", split):
            counts[(it.cell, it.truth.startswith("-"))] += 1
        for cell in bp.KIN_CELLS:
            neg, pos = counts[(cell, True)], counts[(cell, False)]
            assert abs(neg - pos) <= 1, (split, cell, neg, pos)


def test_circuit_solutions_and_kirchhoff():
    for it in PHYS_DEV:
        if it.domain != "phys1-cir":
            continue
        rs = [int(r[1]) for r in it.prompt_payload["resistors"]]
        truth = _F(bp.split_value(it.truth)[0])
        topo = it.prompt_payload["topology"]
        if topo == "series":
            assert truth == sum(rs)
            assert truth > max(rs)
        elif topo == "parallel":
            assert truth == Fraction(rs[0] * rs[1], rs[0] + rs[1])
            assert truth < min(rs)
        elif topo == "series_parallel":
            assert truth == rs[0] + Fraction(rs[1] * rs[2], rs[1] + rs[2])
        else:
            e1, e2 = (int(e[1]) for e in it.prompt_payload["emf"])
            i1, i2 = it.truth_meta["kcl"]["i1"], it.truth_meta["kcl"]["i2"]
            assert truth == i2
            # KVL both loops, KCL at the shared branch, exactly.
            assert e1 == i1 * rs[0] + (i1 + i2) * rs[2]
            assert e2 == i2 * rs[1] + (i1 + i2) * rs[2]


def test_calorimetry_conservation_and_bounds():
    for it in PHYS_DEV:
        if it.domain != "phys1-cal":
            continue
        truth = _F(bp.split_value(it.truth)[0])
        if it.prompt_payload["form"] in ("t1", "t4"):
            bodies = it.prompt_payload["bodies"]
            ws = [int(b["m"]) * int(b["c"]) for b in bodies]
            ts = [int(b["T"]) for b in bodies]
            assert truth == Fraction(sum(w * t for w, t in zip(ws, ts)),
                                     sum(ws))
            assert min(ts) < truth < max(ts)
            # Net heat flow is zero at equilibrium, exactly.
            assert sum(w * (truth - t) for w, t in zip(ws, ts)) == 0
        else:
            p = it.prompt_payload
            q = int(p["m"]) * int(p["c"]) * (int(p["T2"]) - int(p["T1"]))
            if p["unit"] == "kJ":
                assert truth == Fraction(q, 1000)
            else:
                assert truth == q


def test_canonical_numbers_are_exact_and_terminating():
    assert sc.canon_number(Fraction(1, 2)) == "0.5"
    assert sc.canon_number(Fraction(-125, 100)) == "-1.25"
    assert sc.canon_number(20) == "20"
    with pytest.raises(ValueError):
        sc.canon_number(Fraction(1, 3))
    for it in PHYS_DEV:
        for c in it.candidates:
            num = bp.split_value(c.value)[0]
            assert sc.canon_number(sc.as_fraction(num)) == num
