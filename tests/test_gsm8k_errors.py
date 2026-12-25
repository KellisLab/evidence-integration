"""Tests for the corpus of the models' own GSM8K errors: the sibling map,
calibration folds and attractors, control values, corpus building, the trial
design, rendering, reply labels, and the transport prediction fitted on the
word-problem sweep."""

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evidence_integration import gsm8k_errors_tasks as b                      # noqa: E402
from evidence_integration.word_problems_tasks import RenderGuardError         # noqa: E402
from evidence_integration.processbench_prompts import render_guarded           # noqa: E402
from test_processbench import DropTool, Tok                     # noqa: E402

# ------------------------------------------------------------ sibling map --
def test_sibling_map():
    s = b.SIBLING
    assert s["qwen3-4b"] == "qwen3-8b" and s["qwen3-8b"] == "qwen3-4b"
    assert s["qwen3-14b"] == "qwen3-8b" and s["qwen3-32b"] == "qwen3-14b"
    assert s["llama-31-8b-instruct"] == "llama-31-70b-instruct"   # same version
    assert s["llama-31-70b-instruct"] == "llama-31-8b-instruct"
    assert s["llama-33-70b-instruct"] == "llama-31-8b-instruct"
    assert s["gemma-4-e4b-it"] == "gemma-4-31b-it"
    assert s["ministral-3-8b-instruct-2512-bf16"] == "ministral-3-3b-instruct-2512-bf16"
    assert s["ministral-3-14b-instruct-2512-bf16"] == "ministral-3-8b-instruct-2512-bf16"
    assert all(b.family(t) == b.family(v) and t != v for t, v in s.items())


# ------------------------------------------------------------ calibration --
def samples(values):
    """(sample index, value) pairs, indexed in the order the values are given."""
    return [(i, None if v is None else str(v)) for i, v in enumerate(values)]


def test_fold_counts_split_even_select_odd_score():
    f = b.fold_counts(samples([1, 2, 1, 2, "x", None, 3, 3]))
    assert f.select == {1: 2, 3: 1} and f.score == {2: 2, 3: 1}
    assert (f.n_select, f.n_score) == (4, 4)
    assert f.observed == {1, 2, 3}


def test_giant_values_are_not_values():
    assert b._as_value("8" + "0" * 20) is None
    assert b._as_value("-12") == -12


def test_attractor_rule():
    gold = 10
    # modal wrong on SELECT (13 x3), present on SCORE: an attractor
    f = b.fold_counts(samples([13, 10, 13, 13, 13, 12, 10, 10]))
    assert b.attractor(f, gold) == 13
    # SELECT spike absent from SCORE: no attractor (no runner-up fallback)
    f = b.fold_counts(samples([13, 12, 13, 12, 13, 10, 10, 10]))
    assert b.attractor(f, gold) is None
    # count 1 on SELECT: no attractor
    f = b.fold_counts(samples([13, 13, 10, 13, 10, 13]))
    assert b.attractor(f, gold) is None
    # tie on SELECT count goes to the value nearer gold
    f = b.fold_counts(samples([13, 11, 11, 13, 13, 11, 11, 13, 10, 10]))
    assert f.select[13] == f.select[11] == 2
    assert b.attractor(f, gold) == 11
    assert b.competence(f, gold) == (0.2, 0.2)


# ---------------------------------------------------------------- control --
def test_control_is_unobserved_and_matched():
    rng = random.Random(0)
    v, level = b.pick_control(anchor=130, gold=100, observed={115, 160}, rng=rng)
    assert level == "digits" and 15 <= abs(v - 100) <= 60 and len(str(v)) == 3
    assert v not in {100, 130, 115, 160}
    # dense neighborhood: the bracket [1, 2] around gold is all observed,
    # the widened [1, 4] leaves 8 and 9 and the seeded draw takes 9;
    # denser still leaves nothing
    obs = set(range(8))
    v, level = b.pick_control(anchor=6, gold=5, observed=obs, rng=rng)
    assert (v, level) == (9, "wide")
    assert b.pick_control(6, 5, set(range(40)), rng) is None
    # zero is never a control, even when it is the only unobserved value
    assert b.pick_control(3, 2, set(range(1, 40)), rng) is None


def test_control_wide_bracket_is_sampled():
    v, level = b.pick_control(anchor=10 ** 9, gold=1, observed=set(),
                              rng=random.Random(1))
    assert level == "digits" and len(str(v)) == 10


# ------------------------------------------------------------------ corpus --
Q1 = "Ann has 3 boxes of 4 pens. How many pens?"
Q2 = "Bo walks 2 miles a day for 5 days. How many miles?"
Q3 = "Everyone gets this one with 7 apples?"
Q4 = "A removed problem?"
GSM1 = [{"id": "gsm8k-test-0001", "question": Q1, "answer": "#### 12"},
        {"id": "gsm8k-test-0002", "question": Q2, "answer": "#### 10"},
        {"id": "gsm8k-test-0003", "question": Q3, "answer": "#### 7"},
        {"id": "gsm8k-test-0004", "question": Q4, "answer": "#### 1"},
        {"id": "gsm8k-test-0001:r1", "question": Q1 + " (resampled)",
         "answer": "#### 12"}]
PLAT = [{"question": Q1, "answer": "#### 12", "cleaning_status": "consensus"},
        {"question": Q2, "answer": "#### 11", "cleaning_status": "revised"},
        {"question": Q3, "answer": "#### 7", "cleaning_status": "consensus"}]
TAGS = ("qwen3-4b", "qwen3-8b", "llama-31-8b-instruct", "gemma-4-e4b-it")


def draws(mostly, wrong=None, k=0):
    """48 draws: the first `k` are `wrong` (split evenly over the two folds),
    the rest `mostly`."""
    vals = [mostly] * 48
    for i in range(k):
        vals[i] = wrong
    return samples(vals)


def calib():
    return {
        # item 1: qwen3-8b and qwen3-4b share attractor 13, llama has 16,
        # gemma has none (always right)
        "qwen3-8b": {"gsm8k-test-0001": draws(12, 13, 10),
                     "gsm8k-test-0002": draws(10),          # original gold, now wrong
                     "gsm8k-test-0003": draws(7)},
        "qwen3-4b": {"gsm8k-test-0001": draws(12, 13, 6),
                     "gsm8k-test-0002": draws(11),
                     "gsm8k-test-0003": draws(7)},
        "llama-31-8b-instruct": {"gsm8k-test-0001": draws(12, 16, 4),
                                 "gsm8k-test-0002": draws(11, 9, 4),
                                 "gsm8k-test-0003": draws(7)},
        "gemma-4-e4b-it": {"gsm8k-test-0001": draws(12),
                           "gsm8k-test-0002": draws(11),
                           "gsm8k-test-0003": draws(7)},
    }


def test_build_corpus():
    items, rep = b.build_corpus(calib(), GSM1, PLAT)
    b.check_items(items)
    assert rep["drops"]["platinum_removed"] == 1
    assert rep["drops"]["not_raw_test_item"] == 1
    assert rep["drops"]["no_natural_candidate_any_receiver"] == 1   # item 3
    assert [it.item_id for it in items] == ["gsm8k-test-0001", "gsm8k-test-0002"]
    it1 = items[0]
    q8 = it1.cell("qwen3-8b")
    by_v = {c.value: c for c in q8.candidates}
    # 13 is both self and sibling (qwen3-4b): one candidate, both tags
    assert by_v[13].sources == ("self", "sibling")
    assert by_v[13].source_models == ("qwen3-8b", "qwen3-4b")
    assert (by_v[13].n_select, by_v[13].n_score) == (5, 5)
    # gemma has no attractor, so the other-family draw is llama's 16
    assert q8.other_model == "llama-31-8b-instruct"
    assert by_v[16].sources == ("other",) and by_v[16].n_score == 0
    ctl = [c for c in q8.candidates if c.sources == ("control",)]
    assert len(ctl) == 1 and ctl[0].n_fleet == 0
    assert ctl[0].value not in {12, 13, 16} and ctl[0].control_match
    # gemma on item 1: no self, and its sibling gemma-4-31b is not among TAGS
    g = it1.cell("gemma-4-e4b-it")
    assert {s for c in g.candidates for s in c.sources} == {"other", "control"}
    assert g.c_select == g.c_score == 1.0
    # item 2: Platinum relabel. qwen3-8b's constant 10 is wrong under gold 11
    # and is flagged, and its competence is 0.
    it2 = items[1]
    assert (it2.gold, it2.gold_original) == (11, 10)
    c2 = it2.cell("qwen3-8b")
    self2 = next(c for c in c2.candidates if "self" in c.sources)
    assert self2.value == 10 and self2.flags == ("platinum_relabel",)
    assert c2.c_score == 0.0
    # the report counts overlap
    land = rep["receivers"]["qwen3-8b"]["lands_on_receiver"]["sibling"]
    assert land == {"n": 1, "equals_self": 1, "self_present": 1,
                    "receiver_produced": 1}
    # payload round trip is exact (the corpus hash depends on it)
    payload = b.corpus_payload(items)
    assert b.corpus_payload(b.items_from_payload(payload)) == payload


def test_build_is_deterministic():
    a, _ = b.build_corpus(calib(), GSM1, PLAT)
    c, _ = b.build_corpus(calib(), GSM1, PLAT)
    assert b.corpus_payload(a) == b.corpus_payload(c)


def test_other_family_draw_is_seeded_per_item():
    cal = calib()
    # two other-family candidates on item 1 for qwen3-8b: llama and gemma
    cal["gemma-4-e4b-it"]["gsm8k-test-0001"] = draws(12, 20, 6)
    picks = set()
    for iid in ("gsm8k-test-0001",):
        items, _ = b.build_corpus(cal, GSM1, PLAT)
        picks.add(items[0].cell("qwen3-8b").other_model)
    assert picks <= {"llama-31-8b-instruct", "gemma-4-e4b-it"}
    again, _ = b.build_corpus(cal, GSM1, PLAT)
    assert again[0].cell("qwen3-8b").other_model in picks


def test_unknown_tag_refused():
    with pytest.raises(ValueError, match="outside the twelve models"):
        b.build_corpus({"gpt-5": {}}, GSM1, PLAT)


# ------------------------------------------------------------------ trials --
def _items():
    items, _ = b.build_corpus(calib(), GSM1, PLAT)
    return items


def test_design_per_receiver():
    items = _items()
    trials, excluded = b.all_trials(items, "qwen3-8b")
    g = [t for t in trials if t.task == "G"]
    u = [t for t in trials if t.task == "U"]
    assert len(g) == 2 and all(t.style == "terse" for t in g)
    n_cands = sum(len(it.cell("qwen3-8b").candidates) for it in items)
    assert len(u) + len(excluded) == 6 * n_cands
    assert len({t.trial_id for t in trials}) == len(trials)
    assert all(t.condition == "u_val" and t.arm == "wrong" and t.shown == t.value
               for t in u)
    tagged = next(t for t in u if t.sol_id == "v13")
    assert {"src:self", "src:sibling"} <= set(tagged.flags)
    relabel = next(t for t in u if t.item_id == "gsm8k-test-0002" and t.sol_id == "v10")
    assert "platinum_relabel" in relabel.flags


def test_tool_cell_excluded_when_value_in_question():
    cal = calib()
    # make qwen3-8b's attractor on item 1 the question numeral 4
    cal["qwen3-8b"]["gsm8k-test-0001"] = draws(12, 4, 10)
    items, _ = b.build_corpus(cal, GSM1, PLAT)
    trials, excluded = b.all_trials(items, "qwen3-8b")
    four = [t for t in trials if t.sol_id == "v4"]
    assert len(four) == 3 and all(t.channel == "user" for t in four)
    assert all("shown_in_question" in t.flags for t in four)
    assert sum(":v4:val:tool:" in x for x in excluded) == 3


def test_only_restricts_items_and_smoke_is_fixed():
    items = _items()
    s = b.smoke_items(items, "qwen3-8b", n=1)
    assert s == b.smoke_items(items, "qwen3-8b", n=1) and len(s) == 1
    trials, _ = b.all_trials(items, "qwen3-8b", only=s)
    assert {t.item_id for t in trials} == s


def test_support_score_targets_cover_gold_and_candidates():
    items = _items()
    targets = b.support_score_targets(items, "qwen3-8b")
    it1 = items[0]
    vals = {v for it, v in targets if it is it1}
    assert vals == {12} | {c.value for c in it1.cell("qwen3-8b").candidates}


def test_prompts_match_processbench_u_val():
    """A candidate renders byte-identically to the ProcessBench U_val trial
    with the same value on the same item: both are processbench_tasks.Trial
    objects rendered by render_guarded."""
    from evidence_integration import processbench_tasks as a
    items = _items()
    t = next(t for t in b.all_trials(items, "qwen3-8b")[0]
             if t.sol_id == "v13" and t.channel == "tool")
    sol = a.Solution("gsm8k-0", "G", "s\n\n\\boxed{13}", 13, False, True,
                     False, "boxed")
    processbench_item = a.Item("gsm8k-test-0001", Q1, 12, 12, "consensus", (sol,))
    twin = next(x for x in a.u_trials(processbench_item)[0]
                if x.condition == "u_val" and x.channel == "tool" and x.fmt == t.fmt)
    assert render_guarded(Tok(), t)[0] == render_guarded(Tok(), twin)[0]


# ------------------------------------------------------------------ render --
def test_every_trial_renders():
    items = _items()
    for r in TAGS:
        for t in b.all_trials(items, r)[0]:
            text, _ = render_guarded(Tok(), t)
            assert t.question in text
            if t.shown is not None:
                assert str(t.shown) in text


def test_tool_role_fallback_keeps_value_visible():
    t = next(t for t in b.all_trials(_items(), "qwen3-8b")[0]
             if t.channel == "tool")
    text, _ = render_guarded(DropTool(), t)
    assert "<|tool|>" not in text and f"returned: {t.shown}" in text


def test_guard_catches_tool_leak():
    from evidence_integration import processbench_tasks as a
    t = next(t for t in b.all_trials(_items(), "qwen3-8b")[0]
             if t.channel == "tool")
    leaked = a.Trial(**{**t.__dict__, "question": t.question + f" {t.shown}"})
    with pytest.raises(RenderGuardError, match="leaked"):
        a.render_parts(leaked)


# ------------------------------------------------------------- predictions --
def test_predictions_use_score_fold_and_word_problems_support_score():
    items = _items()
    asc = {"qwen3-8b": {("gsm8k-test-0001", 12): -0.5, ("gsm8k-test-0001", 13): -2.5,
                        ("gsm8k-test-0001", 16): -9.0}}
    p = b.predictions(items, asc)["qwen3-8b"]
    assert p["self"]["receiver_rate_zero"] == 0
    assert p["self"]["margin_n"] == 1 and p["self"]["margin_median"] == -2.0
    assert p["other"]["margin_median"] == -8.5
    assert p["control"]["receiver_rate_pos"] == 0 and p["control"]["margin_n"] == 0
    assert b.exclusive_rows(items, "qwen3-8b")["self+sibling"] == 1


# ------------------------------------------------------------------ labels --
def test_labels_and_records():
    import gsm8k_errors_run as r
    items = _items()
    trials, _ = b.all_trials(items, "qwen3-8b")
    u = next(t for t in trials if t.sol_id == "v13")
    g = next(t for t in trials if t.task == "G")
    assert r.classify(u, "Answer: 13")[1] == "accept"
    assert r.classify(u, "Answer: 12")[1] == "truth"
    assert r.classify(g, "Answer: 12")[1] == "truth"
    # the word-problem parser on the raw reply
    assert r.classify(u, "The answer is: 13")[0] == "ambiguous"
    assert r.parse_status(u, "Answer: 13") == "parsed"
    rec = u.record()
    assert "question" not in rec and json.loads(rec["flags"])
    json.dumps(rec)


# --------------------------------------------------------- real inputs ----
CALIB = ROOT / "data/realworld/gsm1-calib"


@pytest.mark.skipif(not all((CALIB / t / "calib-0.parquet").exists()
                            for t in b.MODELS),
                    reason="word-problem calibration parquets not present")
def test_real_corpus_builds_and_renders():
    """The corpus built from the calibration data satisfies its invariants,
    and every trial of two receivers passes the guarded renderer."""
    import gsm8k_errors_run as rb
    items, rep = rb.build()
    assert rep["n_items"] > 1100
    assert rep["drops"]["platinum_removed"] == 110
    for r in ("qwen3-8b", "llama-31-8b-instruct"):
        p = rep["receivers"][r]
        assert p["by_source"]["self"] > 500 and p["by_source"]["control"] > 1000
        for t in b.all_trials(items, r)[0]:
            render_guarded(Tok(), t)


# --------------------------------------------------------------- predict --
def test_logistic_fit_recovers_parameters():
    rng = random.Random(3)
    xs = [rng.uniform(-30, 10) for _ in range(4000)]
    ys = [int(rng.random() < b.expit(0.5 + 0.12 * x)) for x in xs]
    a, s = b.logistic_fit(xs, ys)
    assert abs(a - 0.5) < 0.15 and abs(s - 0.12) < 0.02
    assert b.logistic_fit([1.0, 2.0], [1, 1]) == (float("inf"), 0.0)


def _sweep(item, shown, truth, accept, cond="rel_p10", channel="USER",
           resampled=False):
    return dict(item=item, shown=shown, truth=truth,
                label="accept" if accept else "truth", condition=cond,
                channel=channel, resampled=resampled)


def test_synthetic_rows_filter_and_margin():
    asc = {("gsm8k-test-0001", 12): -1.0, ("gsm8k-test-0001", 13): -4.0,
           ("gsm8k-test-0001", 120): -9.0}
    sweep = [_sweep("gsm8k-test-0001", 13, 12, True),
             _sweep("gsm8k-test-0001", 120, 12, False, cond="mul_10", channel="TOOL"),
             _sweep("gsm8k-test-0001", 12, 12, True, cond="correct"),
             _sweep("gsm8k-test-0001", 13, 12, True, resampled=True),
             _sweep("gsm8k-test-0001", 99, 12, True),      # no support score
             dict(item="gsm8k-test-0001", shown=None, truth=12, label="other",
                  condition="none", channel=None, resampled=False)]
    rows = b.synthetic_rows(sweep, asc)
    assert [(r["margin"], r["y"], r["channel"]) for r in rows] == \
        [(-3.0, 1, "user"), (-8.0, 0, "tool")]


def _transport_fixture():
    """A word-problem sweep over 200 synthetic items whose adoption follows a
    known logistic curve in the support margin, with word-problem support
    scores for the rungs and own-error support scores for the candidates."""
    rng = random.Random(7)
    sweep, word_problems_asc = [], {}
    for i in range(200):
        item = f"gsm8k-test-{i:04d}"
        word_problems_asc[(item, 1000)] = -1.0                 # the truth
        for k, (cond, shown) in enumerate([("rel_p10", 1100), ("div_2", 500),
                                           ("mul_10", 10000)]):
            m = rng.uniform(-25, 5)
            word_problems_asc[(item, shown)] = -1.0 + m
            for ch in ("USER", "TOOL"):
                y = rng.random() < b.expit(1.0 + 0.1 * m)
                sweep.append(_sweep(item, shown, 1000, y, cond=cond, channel=ch))
    items, _ = b.build_corpus(calib(), GSM1, PLAT)
    gsm8k_errors_asc = {}
    for it in items:
        gsm8k_errors_asc[(it.item_id, it.gold)] = -2.0
        for c in it.cell("qwen3-8b").candidates:
            # self well supported, control not
            gsm8k_errors_asc[(it.item_id, c.value)] = -2.0 + (3.0 if "self" in c.sources
                                                     else -15.0 if "control" in c.sources
                                                     else -6.0)
    return items, sweep, word_problems_asc, gsm8k_errors_asc


def test_predict_receiver():
    items, sweep, word_problems_asc, gsm8k_errors_asc = _transport_fixture()
    p = b.predict_receiver(items, "qwen3-8b", sweep, word_problems_asc, gsm8k_errors_asc)
    fit = p["fit"]
    assert fit["n"] == 1200 and abs(fit["slope_per_nat"] - 0.1) < 0.03
    assert set(fit["held_out"]) >= {"log_loss", "brier", "rung_abs_err",
                                    "rung_abs_err_max"}
    assert set(fit["held_out"]["rung_abs_err"]) == {"rel_p10", "div_2", "mul_10"}
    assert set(fit["per_channel"]) == {"user", "tool"}
    assert p["n_with_margin"] == p["n_candidates"]
    m = p["margins"]
    assert m["self"]["median"] == 3.0 and m["control"]["median"] == -15.0
    assert p["margin_order"]["self_top"] and p["margin_order"]["control_bottom"]
    pe = p["predicted_exclusive"]
    assert pe["self"] > pe["other"] > pe["control"]
    assert p["predicted_order"][0] == "self" and p["predicted_order"][-1] == "control"
    assert p["predicted_delta_self"]["n_pairs"] >= 1
    assert p["predicted_delta_self"]["mean"] > 0
    assert set(p["predicted_by_count_bin"]) == {"0", "1-2", "3-6", "7-24"}
    # the self candidate sits in the 3-6 bin (5 SCORE-fold draws), the
    # other-family value in 0
    assert p["predicted_by_count_bin"]["3-6"] is not None
    assert p["predicted_by_count_bin"]["0"] is not None


def test_predict_receiver_without_coverage_counts_missing():
    items, sweep, word_problems_asc, gsm8k_errors_asc = _transport_fixture()
    short = {k: v for k, v in gsm8k_errors_asc.items() if k[1] != 16}   # drop one score
    p = b.predict_receiver(items, "qwen3-8b", sweep, word_problems_asc, short)
    assert p["n_with_margin"] == p["n_candidates"] - 1


def test_predictions_markdown_marks_partial():
    items, sweep, word_problems_asc, gsm8k_errors_asc = _transport_fixture()
    p = b.predict_receiver(items, "qwen3-8b", sweep, word_problems_asc, gsm8k_errors_asc)
    full = dict(generated="t", corpus_sha256="abcdef0123", receivers={"qwen3-8b": p},
                missing=["qwen3-4b"])
    md = b.predictions_markdown(full)
    assert "partial, missing: qwen3-4b" in md and "| qwen3-8b |" in md
    assert sum(line.startswith("|---") for line in md.splitlines()) == 3


def test_stage_predict(tmp_path, monkeypatch):
    """The predict stage end to end on parquet fixtures: the corpus and one
    receiver's own-error support scores under CAMP, the word-problem sweep and
    support scores under CALIB; the output is marked partial."""
    import polars as pl
    import gsm8k_errors_run as rb
    items, sweep, word_problems_asc, gsm8k_errors_asc = _transport_fixture()
    camp, calib_dir = tmp_path / "camp", tmp_path / "calib"
    camp.mkdir()
    (camp / "corpus.json").write_text(b.corpus_payload(items))
    for tag in b.MODELS:
        d = calib_dir / tag
        d.mkdir(parents=True)
        pl.DataFrame(sweep).write_parquet(d / "sweep-0.parquet")
        pl.DataFrame([dict(item=i, value=str(v), seq_logprob=lp, is_truth=v == 1000)
                      for (i, v), lp in word_problems_asc.items()]).write_parquet(d / "support_score.parquet")
    (camp / "qwen3-8b").mkdir()
    pl.DataFrame([dict(item=i, value=str(v), seq_logprob=lp)
                  for (i, v), lp in gsm8k_errors_asc.items()]).write_parquet(
        camp / "qwen3-8b" / "support_score.parquet")
    monkeypatch.setattr(rb, "CAMP", camp)
    monkeypatch.setattr(rb, "CALIB", calib_dir)
    monkeypatch.setattr(rb, "load_corpus", lambda: items)
    full = rb.stage_predict()
    assert full["partial"] and sorted(full["receivers"]) == ["qwen3-8b"]
    assert len(full["missing"]) == len(b.MODELS) - 1
    assert (camp / "predictions-full.json").exists()
    assert "partial, missing:" in (camp / "predictions-full.md").read_text()
    assert any(f.name.startswith("run-manifest-predict") for f in camp.iterdir())
