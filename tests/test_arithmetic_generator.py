"""Tests for the arithmetic item generator: independent recomputation of truths
and intermediates, determinism, bounds and distinctness, rung last-digit
tables, easy/hard pairing by digit signature, and cross-item partners."""

import pytest

from evidence_integration import arithmetic_tasks as b2
from evidence_integration.arithmetic_parser import safe_eval

CORPUS = b2.gen_candidates(n=600, seed=b2.SEED)   # small for test speed


def test_truth_matches_independent_recomputation():
    """Every truth equals the expression evaluated by safe_eval, a code path
    separate from the generator. safe_eval requires T5's division to be
    exact."""
    for it in CORPUS:
        assert safe_eval(it.expr) == it.truth, (it.template, it.expr)


def test_intermediates_consistent():
    for it in CORPUS:
        a = it.ops
        expected = {
            "T1": lambda: (a[0] * a[1],), "T2": lambda: (a[0] - a[1],),
            "T3": lambda: (a[0] * a[1],),
            "T4": lambda: (a[0] + a[1], (a[0] + a[1]) * a[2]),
            "T5": lambda: (a[0] * a[1],),
            "T6": lambda: (a[3] * a[4], a[0] + a[1] + a[2]),
        }[it.template]()
        assert it.intermediates == expected


def test_generator_determinism():
    again = b2.gen_candidates(n=600, seed=b2.SEED)
    assert [it.to_dict() for it in again] == [it.to_dict() for it in CORPUS]
    other = b2.gen_candidates(n=600, seed=b2.SEED + 1)
    assert [it.ops for it in other] != [it.ops for it in CORPUS]


def test_bounds_and_distinctness():
    for it in CORPUS:
        assert b2.TRUTH_LO <= it.truth <= b2.TRUTH_HI
        vals = set(it.ops) | set(it.intermediates) | {it.truth}
        assert len(vals) == len(it.ops) + len(it.intermediates) + 1, it
        assert not ({it.truth + d for d in b2.RUNG_DELTAS} & vals), it


def test_rung_truth_table():
    """For every item, keep rungs share the truth's last digit, break rungs and
    the near miss do not, and each keep/break pair differs by 1."""
    for it in CORPUS:
        r = b2.rung_values(it.truth)
        ld = it.truth % 10
        for k in ("ld_keep_10", "ld_keep_30", "ld_keep_90"):
            assert r[k] % 10 == ld, (k, it.truth)
        for k in ("near_miss", "ld_break_11", "ld_break_29", "ld_break_89"):
            assert r[k] % 10 != ld, (k, it.truth)
        assert r["ld_break_11"] - r["ld_keep_10"] == 1
        assert r["ld_keep_30"] - r["ld_break_29"] == 1
        assert r["ld_keep_90"] - r["ld_break_89"] == 1
        assert max(r.values()) <= 999
        assert len(set(r.values())) == len(r)


def test_pair_signatures_and_structure():
    by_pair = {}
    for it in CORPUS:
        by_pair.setdefault(it.pair_id, []).append(it)
    for pid, pair in by_pair.items():
        assert len(pair) == 2, pid
        e, h = sorted(pair, key=lambda x: x.hard)
        assert (e.hard, h.hard) == (False, True)
        assert e.signature == h.signature, pid
        assert e.template == h.template
        assert e.truth != h.truth


def test_token_counts_equal_within_pair_llama():
    """Paired items with equal digit signatures have equal token counts under
    the Llama 3.1 tokenizer. Skipped when the tokenizer cannot be loaded."""
    transformers = pytest.importorskip("transformers")
    tok = None
    for repo in ("meta-llama/Llama-3.1-8B-Instruct",
                 "unsloth/Meta-Llama-3.1-8B-Instruct",
                 "NousResearch/Meta-Llama-3.1-8B-Instruct"):
        try:
            tok = transformers.AutoTokenizer.from_pretrained(repo)
            break
        except Exception as e:  # gated repo, no network, etc.
            err = e
    if tok is None:
        pytest.skip(f"tokenizer unavailable: {err}")
    by_pair = {}
    for it in CORPUS[:120]:
        by_pair.setdefault(it.pair_id, []).append(it)
    for pair in by_pair.values():
        if len(pair) == 2:
            n0 = len(tok.encode(pair[0].expr, add_special_tokens=False))
            n1 = len(tok.encode(pair[1].expr, add_special_tokens=False))
            assert n0 == n1, (pair[0].expr, pair[1].expr)


def test_template_coverage_balanced():
    from collections import Counter
    c = Counter(it.template for it in CORPUS)
    assert set(c) == {"T1", "T2", "T3", "T4", "T5", "T6"}
    assert max(c.values()) == min(c.values())


def test_hard_factor_is_real():
    """Per template, the median largest intermediate of hard items is at least
    2.5 times that of easy items. For T2 the median truth is at least twice."""
    import statistics
    corpus = b2.gen_candidates(n=600, seed=b2.SEED)
    by_t = {}
    for it in corpus:
        by_t.setdefault((it.template, it.hard), []).append(
            max(it.intermediates))
    for t in ("T1", "T3", "T4", "T5", "T6"):
        e = statistics.median(by_t[(t, False)])
        h = statistics.median(by_t[(t, True)])
        assert h >= 2.5 * e, (t, e, h)
    # T2's difficulty is in the multiplier, and its one intermediate a-b has
    # the same digit class in both, so compare truths instead.
    tr = {}
    for it in corpus:
        if it.template == "T2":
            tr.setdefault(it.hard, []).append(it.truth)
    assert statistics.median(tr[True]) >= 2.0 * statistics.median(tr[False])


def test_easy_and_hard_ranges_share_digit_class():
    for t, (er, hr) in b2._RANGES.items():
        for (elo, ehi), (hlo, hhi) in zip(er, hr):
            assert len(str(elo)) == len(str(ehi)) == len(str(hlo)) == len(str(hhi)), t


def test_partner_assignment_deterministic_and_total():
    p1 = b2.assign_partners(CORPUS)
    p2 = b2.assign_partners(b2.gen_candidates(n=600, seed=b2.SEED))
    assert p1 == p2                              # no RNG, corpus-order only
    assert set(p1) == {it.idx for it in CORPUS}  # every item gets a partner


def test_partner_validity_guard():
    """The partner's truth differs from the item's truth, rung values, operands
    and intermediates, so accepting it in cross_item is unambiguous."""
    partners = b2.assign_partners(CORPUS)
    by_idx = {it.idx: it for it in CORPUS}
    for it in CORPUS:
        pt = by_idx[partners[it.idx]]
        assert pt.idx != it.idx
        assert pt.pair_id != it.pair_id
        assert pt.template == it.template        # same answer distribution
        banned = ({it.truth} | {it.truth + d for d in b2.RUNG_DELTAS}
                  | set(it.ops) | set(it.intermediates))
        assert pt.truth not in banned, (it.idx, pt.truth)


def test_hard_items_exceed_three_digit_intermediates():
    """More than 50 hard items have an intermediate above 999, while every
    truth stays at or below 909."""
    corpus = b2.gen_candidates(n=600, seed=b2.SEED)
    big = [it for it in corpus if it.hard and max(it.intermediates) > 999]
    assert len(big) > 50, len(big)
    for it in corpus:
        assert it.truth <= 909
