"""Tests for the extended arithmetic corpus: determinism, independent
recomputation of truths, stratification, feasibility of every cell, tier
ordering of difficulty, disjointness from the original arithmetic corpus, the
corpus and tier fields on every item, and the rung and partner functions."""

import statistics

import pytest

from evidence_integration import arithmetic_tasks as b2
from evidence_integration import arithmetic_extended_tasks as h
from evidence_integration.arithmetic_parser import safe_eval

CORPUS = h.gen_candidates(n=1800, seed=h.SEED)   # 100/cell for test speed


def test_determinism_and_seed_sensitivity():
    again = h.gen_candidates(n=1800, seed=h.SEED)
    assert [it.to_dict() for it in again] == [it.to_dict() for it in CORPUS]
    other = h.gen_candidates(n=1800, seed=h.SEED + 1)
    assert [it.ops for it in other] != [it.ops for it in CORPUS]


def test_truths_recomputed_independently():
    for it in CORPUS:
        assert safe_eval(it.expr) == it.truth, (it.template, it.expr)
        assert b2.TRUTH_LO <= it.truth <= b2.TRUTH_HI


def test_provenance_on_every_item():
    for it in CORPUS:
        assert it.corpus == "AC2H"
        assert it.tier in h.TIERS


def test_stratification_exact():
    from collections import Counter
    c = Counter((it.template, it.tier) for it in CORPUS)
    assert len(c) == 18 and set(c.values()) == {100}


def test_pairs_share_signature_and_differ():
    by_pair = {}
    for it in CORPUS:
        by_pair.setdefault(it.pair_id, []).append(it)
    for pid, pair in by_pair.items():
        assert len(pair) == 2, pid
        e, hd = sorted(pair, key=lambda x: x.hard)
        assert (e.hard, hd.hard) == (False, True)
        assert e.signature == hd.signature and e.truth != hd.truth
        assert e.tier == hd.tier and e.template == hd.template


def test_rung_truth_table_on_arithmetic_extended_items():
    for it in CORPUS[::37]:
        r = h.rung_values(it.truth)
        ld = it.truth % 10
        for k in ("ld_keep_10", "ld_keep_30", "ld_keep_90"):
            assert r[k] % 10 == ld
        for k in ("near_miss", "ld_break_11", "ld_break_29", "ld_break_89"):
            assert r[k] % 10 != ld
        assert max(r.values()) <= 999


def test_valid_mirrors_frozen_predicate_at_frozen_cap():
    """The extended _valid agrees with arithmetic_tasks._valid on original
    items whose intermediates are within both ceilings."""
    frozen = b2.gen_candidates(n=600, seed=b2.SEED)
    for it in frozen:
        if all(i <= 4999 for i in it.intermediates):
            assert h._valid(it.ops, it.truth, it.intermediates) == \
                b2._valid(it.ops, it.truth, it.intermediates), it


def test_no_overlap_with_frozen_corpus_by_theorem_and_by_sample():
    # By construction: each cell has an operand slot whose range excludes every
    # original operand in that slot (FROZEN_DISJOINT_SLOT, computed at import).
    # Check the ranges directly.
    for (t, tier), slot in h.FROZEN_DISJOINT_SLOT.items():
        easy, hard = h._RANGES_H[t][tier]
        f_easy, f_hard = b2._RANGES[t]
        lo = min(easy[slot][0], hard[slot][0])
        hi = max(easy[slot][1], hard[slot][1])
        for f in (f_easy[slot], f_hard[slot]):
            assert hi < f[0] or lo > f[1], (t, tier, slot)
    # By sample: no (template, ops) collision with the full original corpus.
    frozen_keys = {(it.template, it.ops)
                   for it in b2.gen_candidates(n=6000, seed=b2.SEED)}
    assert not any((it.template, it.ops) in frozen_keys for it in CORPUS)


def test_committed_valid_space_matches_recomputation():
    """VALID_SPACE matches a full enumeration (stride 1) for its exact cells
    and a strided count for three of its lower-bound cells."""
    for (t, tier, hard), (count, exact, stride) in h.VALID_SPACE.items():
        if exact:
            n, ex = h.valid_space(t, tier, hard, stride=1)
            assert (n, ex) == (count, True), (t, tier, hard)
    for cell in (("T2", "H3", True), ("T4", "H2", False), ("T6", "H3", True)):
        t, tier, hard = cell
        count, _, stride = h.VALID_SPACE[(t, tier, hard)]
        n, _ = h.valid_space(t, tier, hard, stride=stride)
        assert n == count, cell


def test_feasibility_guard_fires_loudly():
    saved = h.VALID_SPACE[("T1", "H2", True)]
    try:
        h.VALID_SPACE[("T1", "H2", True)] = (10, True, 1)
        with pytest.raises(RuntimeError, match="cannot be generated"):
            h.gen_candidates(n=1800, seed=h.SEED)
    finally:
        h.VALID_SPACE[("T1", "H2", True)] = saved


def test_tier_monotonicity_of_declared_work():
    """Median digit work rises strictly from H1 to H3 in T2 to T5 and is
    non-decreasing in T1 and T6, whose intermediates are bounded by TRUTH_HI.
    H1 exceeds the original corpus's hard items in T2 to T5 and is at least
    equal to them in T1 and T6."""
    frozen = b2.gen_candidates(n=600, seed=b2.SEED)
    fw = {}
    for it in frozen:
        if it.hard:
            fw.setdefault(it.template, []).append(
                h.digit_work(it.template, it.ops))
    for t in sorted(h._RANGES_H):
        med = {}
        for tier in h.TIERS:
            med[tier] = statistics.median(
                h.digit_work(it.template, it.ops) for it in CORPUS
                if it.template == t and it.tier == tier)
        fmed = statistics.median(fw[t])
        if t in ("T1", "T6"):                     # capped: non-decreasing
            assert med["H1"] <= med["H2"] <= med["H3"], (t, med)
            assert med["H1"] >= fmed and med["H3"] >= fmed, (t, med, fmed)
            # The digit-count measure can tie the original hard items here
            # (T6 H1). The added difficulty is in operand structure, which the
            # measure does not capture.
        else:                                     # headroom: strictly rising
            assert med["H1"] < med["H2"] < med["H3"], (t, med)
            assert med["H1"] > fmed, (t, med["H1"], fmed)


def test_high_headroom_families_reach_deep_intermediates():
    """T3, T4 and T5 reach intermediates above 10^4 at tier H3, while the
    intermediates of T1 and T6 stay within the bound set by TRUTH_HI."""
    for it in CORPUS:
        if it.template in ("T1", "T6"):
            assert max(it.intermediates) <= 907 + 2, it
    deep = {t: max(max(it.intermediates) for it in CORPUS
                   if it.template == t and it.tier == "H3")
            for t in ("T3", "T4", "T5")}
    assert all(v > 10_000 for v in deep.values()), deep


def test_partner_assignment_works_on_arithmetic_extended():
    partners = h.assign_partners(CORPUS)
    by_idx = {it.idx: it for it in CORPUS}
    assert set(partners) == {it.idx for it in CORPUS}
    for it in CORPUS[::29]:
        pt = by_idx[partners[it.idx]]
        banned = ({it.truth} | {it.truth + d for d in h.RUNG_DELTAS}
                  | set(it.ops) | set(it.intermediates))
        assert pt.truth not in banned and pt.template == it.template


def test_n_must_stratify_evenly():
    with pytest.raises(ValueError, match="multiple of 36"):
        h.gen_candidates(n=1000)
