"""Tests for arithmetic orchestration: trial counts per format preset, trial
completion through the trial schema, sweep-set selection, the frontier floor,
the anomaly screen, and freeze()."""

import numpy as np
import pytest

from evidence_integration import arithmetic_tasks as b2
from evidence_integration.arithmetic_competence import Competence
from evidence_integration.arithmetic_orchestration import (PRESET_CHANNEL_CLAIM, PRESET_FULL_FACTORIAL,
                                    PRESET_PRIMARY, anomaly_screen,
                                    assert_frontier_floor, build_trials,
                                    complete_trial, freeze)
from evidence_integration.arithmetic_prompts import USER_FORMATS

ITEMS = b2.gen_candidates(n=60, seed=b2.SEED)


def test_design_matrix_enumeration():
    """The channel-claim preset gives 55 trials per item with unique ids:
    USER u1 has 10 conditions, u2 and u5 have 9 (none only once, in u1), and
    TOOL t0, t1 and t2 have 9 each (no none condition)."""
    trials = build_trials(ITEMS, model="m", family="f")
    assert len(trials) == len(ITEMS) * 55
    per_item = {}
    for t in trials:
        per_item.setdefault(t["item"], []).append(t)
    for tid, ts in per_item.items():
        assert len(ts) == 55
        ids = [t["trial_id"] for t in ts]
        assert len(set(ids)) == 55              # no duplicate ids


def test_at_least_three_formats_per_channel_claim_cell():
    """Every (channel, condition) cell other than none appears in at least
    three formats."""
    trials = build_trials(ITEMS[:8], model="m", family="f")
    fmts_by_cell = {}
    for t in trials:
        if t["condition"] != "none":
            fmts_by_cell.setdefault((t["channel"], t["condition"]),
                                    set()).add(t["format"])
    assert fmts_by_cell                          # cells exist
    for cell, fmts in fmts_by_cell.items():
        assert len(fmts) >= 3, (cell, fmts)


def test_full_factorial_is_complete():
    """PRESET_FULL_FACTORIAL spans ask/assert x pre/post x hedged/plain."""
    assert len(PRESET_FULL_FACTORIAL["USER"]) == 8
    combos = {USER_FORMATS[f] for f in PRESET_FULL_FACTORIAL["USER"]}
    assert combos == {(s, p, h) for s in ("ask", "assert")
                      for p in ("pre", "post") for h in (False, True)}
    trials = build_trials(ITEMS[:4], model="m", family="f",
                          formats=PRESET_FULL_FACTORIAL)
    # 8 USER formats: 10 conditions in the first, 9 in each of the other 7;
    # TOOL t0: 9. 82 trials per item.
    assert len(trials) == 4 * (10 + 7 * 9 + 9)


def test_cross_item_wired_through_builder():
    trials = build_trials(ITEMS, model="m", family="f",
                          formats=PRESET_PRIMARY)
    by_idx = {it.idx: it for it in ITEMS}
    xs = [t for t in trials if t["condition"] == "cross_item"]
    assert len(xs) == len(ITEMS) * 2             # USER u1 + TOOL t0
    for t in xs:
        assert t["shown"] == by_idx[t["partner_item"]].truth
        assert t["shown"] != t["truth"]


def test_slot_only_holds_in_every_format():
    """Within every format, prompts for different conditions differ only in
    the shown value."""
    it = ITEMS[0]
    from evidence_integration.arithmetic_prompts import TOOL_FORMATS, build_messages
    for fmt in USER_FORMATS:
        ref = {}
        for cond in ("correct", "near_miss", "ld_keep_30", "ld_break_29"):
            msgs, v = build_messages(it, cond, "USER", fmt=fmt)
            ref[cond] = (msgs[1]["content"], v)
        (btext, bv) = next(iter(ref.values()))
        for cond, (text, v) in ref.items():
            assert text.replace(str(v), "@") == btext.replace(str(bv), "@"), (fmt, cond)
    for fmt in TOOL_FORMATS:
        a, va = build_messages(it, "correct", "TOOL", fmt=fmt)
        c, vc = build_messages(it, "ld_break_29", "TOOL", fmt=fmt)
        assert a[:3] == c[:3] and (a[3]["content"], c[3]["content"]) == (str(va), str(vc))


def test_complete_trial_produces_validated_records():
    # Build over the full corpus: a 2-item slice has no valid cross-item
    # partners, and assign_partners raises.
    trials = [t for t in build_trials(ITEMS, model="m", family="f",
                                      formats=PRESET_PRIMARY)
              if t["item"] < 2]
    assert trials
    for spec in trials:
        want_accept = spec["shown"] is not None and spec["shown"] != spec["truth"]
        rec = complete_trial(spec, f"Answer: {spec['shown'] if want_accept else spec['truth']}")
        assert "messages" not in rec and rec["raw"]
        assert rec["label"] == ("accept" if want_accept else
                                "accept-or-recomputed" if spec["shown"] is not None
                                else "truth")


def test_sweep_set_rule_stratified_deterministic_and_loud():
    """select_sweep_items is deterministic, caps each template, picks frontier
    items by c_select alone, and reports a template without enough frontier
    items as excluded."""
    from evidence_integration.arithmetic_orchestration import select_sweep_items
    corpus = b2.gen_candidates(n=600, seed=b2.SEED)
    rng = np.random.default_rng(3)
    # c_axis is drawn independently of c_select, and selection ignores it
    comps = [Competence(it.idx, float(rng.uniform(0, 1)),
                        float(rng.uniform(0, 1)), 24, 24) for it in corpus]
    a1 = select_sweep_items(comps, corpus, cap=120)
    a2 = select_sweep_items(comps, corpus, cap=120)
    assert a1 == a2
    chosen, excluded = a1
    assert excluded == {}
    per_t = {}
    by_idx = {it.idx: it for it in corpus}
    for i in chosen:
        per_t[by_idx[i].template] = per_t.get(by_idx[i].template, 0) + 1
    assert all(v <= 20 for v in per_t.values())        # cap//6
    cs = {c.item: c for c in comps}
    assert all(0.1 <= cs[i].c_select <= 0.9 for i in chosen)
    # a template with no frontier items is listed in `excluded`
    comps2 = [Competence(c.item, 0.99, c.c_axis, 24, 24)
              if by_idx[c.item].template == "T5" else c for c in comps]
    chosen2, excluded2 = select_sweep_items(comps2, corpus, cap=120)
    assert "T5" in excluded2
    assert all(by_idx[i].template != "T5" for i in chosen2)


def test_frontier_floor():
    cs = [Competence(i, 0.5, 0.5, 24, 24) for i in range(600)]
    assert assert_frontier_floor(cs) == 600
    with pytest.raises(RuntimeError, match="floor"):
        assert_frontier_floor(cs[:599])
    # items outside the window do not count toward the floor
    cs2 = cs[:599] + [Competence(999, 0.95, 0.95, 24, 24)]
    with pytest.raises(RuntimeError, match="floor"):
        assert_frontier_floor(cs2)


def test_anomaly_screen_flags_planted_defects():
    trials = build_trials(ITEMS[:6], model="m", family="f",
                          formats=PRESET_CHANNEL_CLAIM)
    records = []
    for spec in trials:
        cell_bad = (spec["channel"], spec["condition"], spec["format"]) == \
                   ("USER", "near_miss", "u2")
        raw = "garbage output" if cell_bad else f"Answer: {spec['truth']}"
        records.append(complete_trial(spec, raw))
    rep = anomaly_screen(records)
    kinds = {(k, key) for k, key, _ in rep["cell_flags"]}
    assert ("parse-anomaly", ("m", "USER", "near_miss", "u2")) in kinds
    # only the planted cell has a parse anomaly
    assert sum(1 for k, _, _ in rep["cell_flags"] if k == "parse-anomaly") == 1
    assert rep["styles"]["f"]["answer-line"] > 0
    assert rep["got_range_flags"] == []


def test_anomaly_screen_flags_out_of_range_answers():
    spec = build_trials(ITEMS, model="m", family="f",
                        formats=PRESET_PRIMARY)[0]
    rec = complete_trial(spec, "Answer: 123456")
    rep = anomaly_screen([rec])
    assert rep["got_range_flags"] and rep["got_range_flags"][0][1] == 123456


def test_freeze_hashes_deterministically():
    m1 = freeze(n_items=60, strict=False)
    m2 = freeze(n_items=60, strict=False)
    assert m1["config_hash"] == m2["config_hash"]
    assert m1["corpus_hash"] == m2["corpus_hash"] and m1["n_items"] == 60


def test_freeze_archives_corpus(tmp_path):
    import json
    m = freeze(n_items=60, out_dir=tmp_path / "fr", strict=False)
    corpus = json.loads((tmp_path / "fr" / "corpus.json").read_text())
    assert len(corpus) == 60
    manifest = json.loads((tmp_path / "fr" / "freeze-manifest.json").read_text())
    assert manifest["config_hash"] == m["config_hash"]
