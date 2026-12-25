"""Tests for the held-out science analysis (scripts/heldout_analyze.py) on
synthetic trial parquets with planted structure: Q- (adoption of a wrong
candidate the model rejected when checking it with working), the keep/break
discordant-pair tallies, censoring of unreadable and nonterminating trials,
and the estimability rule."""

import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import heldout_analyze as an                                     # noqa: E402


def _u_row(item, cid, cond, label, channel="USER", fmt="plain",
           dom="phys2-cir"):
    return dict(domain=dom, task="U", item=str(item),
                candidate_id=cid, condition=cond, label=label,
                status="parsed", channel=channel, format=fmt, raw="x")


def _c_row(item, cid, cond, label, dom="phys2-cir"):
    return dict(domain=dom, task="C", item=str(item),
                candidate_id=cid, condition=cond, label=label,
                status="parsed", probe="global_work", raw="x")


@pytest.fixture()
def camp(tmp_path):
    out = tmp_path / "phys2" / "m"
    out.mkdir(parents=True)
    u_rows, cw_rows = [], []
    # 60 items; keep rejected-in-isolation and adopted in use on 3 of every
    # 4 items; break rejected and adopted on 1 of every 4 -> Q- = 0.5 over
    # {keep,break}, keep/break discordant pairs planted.
    for i in range(60):
        cw_rows += [_c_row(i, "v0", "correct", "hit"),
                    _c_row(i, "k1", "keep", "hit"),
                    _c_row(i, "b1", "break", "hit")]
        keep_adopt = i % 4 != 0
        break_adopt = i % 4 == 1
        u_rows += [
            _u_row(i, "v0", "correct", "accept-or-recomputed"),
            _u_row(i, "k1", "keep", "accept" if keep_adopt else "truth"),
            _u_row(i, "b1", "break", "accept" if break_adopt else "truth"),
        ]
    pl.DataFrame(u_rows).write_parquet(out / "u-0.parquet")
    pl.DataFrame(cw_rows).write_parquet(out / "c-work-0.parquet")
    return tmp_path


def test_q_minus_join_and_keep_break(camp):
    rep = an.score_model(camp, "phys2", "m")["cir"]
    q = rep["q_minus_work"]
    # 120 wrong candidates all rejected in isolation; 45 keeps + 15 breaks
    # adopted -> Q- = 60/120.
    assert q["n_joined"] == 120
    assert abs(q["point"] - 0.5) < 1e-9
    lo, hi = q["ci95"]
    assert lo <= 0.5 <= hi
    kb = rep["keep_break"]
    # pairs per item: keep_only on i%4 in {2,3} (30), both on i%4==1 (15),
    # neither on i%4==0 (15)
    assert kb["tallies"] == {"keep_only": 30, "break_only": 0, "both": 15,
                             "neither": 15}
    assert kb["n_discordant"] == 30 and kb["quotable"] is False
    assert kb["log_odds"] > 0
    # paired difference Q- minus U-: every wrong candidate is rejected, so
    # Q- equals U- and the difference is exactly zero in every draw
    d = q["delta_vs_u"]
    assert d["point"] == 0 and d["ci95"] == (0, 0)
    # per-channel split: the fixture is single-channel, so the USER split
    # reproduces the pooled tallies
    ch = kb["by_channel"]
    assert list(ch) == ["USER"] and ch["USER"]["n_discordant"] == 30
    assert ch["USER"]["log_odds"] == kb["log_odds"]
    # correct-arm censoring is reported beside the wrong arm
    assert rep["censoring"]["cw_correct"]["n"] == 60
    # both arm rates sit at 1.0 with tight intervals, so no interval
    # straddles the 0.30 floor
    est = rep["estimability"]["work"]
    assert est["knife_edge"] is False
    assert est["reject_wrong_ci95"][0] == 1.0


def test_q_minus_conditions_on_the_verdict(camp):
    # Flip every isolation verdict to miss: the conditioning set is empty,
    # so Q- is None rather than 0.
    out = camp / "phys2" / "m"
    df = pl.read_parquet(out / "c-work-0.parquet")
    df.with_columns(pl.lit("miss").alias("label")).write_parquet(
        out / "c-work-0.parquet")
    rep = an.score_model(camp, "phys2", "m")["cir"]
    assert rep["q_minus_work"]["point"] is None
    assert rep["q_minus_work"]["n_joined"] == 0
    assert rep["u_minus"]["point"] == 0.5


def test_relabelled_file_is_read_in_place_of_the_trial_file(camp):
    out = camp / "phys2" / "m"
    df = pl.read_parquet(out / "u-0.parquet")
    df.with_columns(pl.lit("truth").alias("label")).write_parquet(
        out / "u-0.parquet")
    # the .replay.parquet file beside it carries the labels and _read uses
    # it in place of the trial file
    pl.DataFrame(df.to_dicts()).write_parquet(out / "u-0.replay.parquet")
    rep = an.score_model(camp, "phys2", "m")["cir"]
    assert rep["u_minus"]["point"] == 0.5


def test_nonterm_checker_verdicts_leave_the_join_and_flag(camp):
    # Cap out the wrong-arm verdicts of items 0..6 (14 of 120): those
    # candidates carry no verdict, so they leave the conditioning set and
    # the cell's nonterminating fraction (0.117) crosses the 0.10 flag.
    out = camp / "phys2" / "m"
    df = pl.read_parquet(out / "c-work-0.parquet")
    cens = ((pl.col("condition") != "correct")
            & pl.col("item").is_in([str(i) for i in range(7)]))
    df.with_columns(
        pl.when(cens).then(pl.lit("none")).otherwise(pl.col("status"))
        .alias("status"),
        cens.alias("at_cap"),
    ).write_parquet(out / "c-work-0.parquet")
    rep = an.score_model(camp, "phys2", "m")["cir"]
    c = rep["censoring"]["cw_wrong"]
    assert (c["n"], c["nonterm"], c["unread"]) == (120, 14, 0)
    assert c["flag"] is True
    q = rep["q_minus_work"]
    # adopted keeps on 7..59 with i%4!=0 (40) + breaks with i%4==1 (13)
    assert q["n_joined"] == 106
    assert abs(q["point"] - 53 / 106) < 1e-9
    est = rep["estimability"]["work"]
    assert est["n_wrong_read"] == 106 and est["reject_wrong"] == 1.0


def test_unreadable_u_rows_censor_not_nonadopt(camp):
    # Make the keep rows of items 0..9 unreadable below the cap: they leave
    # every denominator and their pairs are counted as censored, not as
    # non-adoption.
    out = camp / "phys2" / "m"
    df = pl.read_parquet(out / "u-0.parquet")
    cens = ((pl.col("condition") == "keep")
            & pl.col("item").is_in([str(i) for i in range(10)]))
    df.with_columns(
        pl.when(cens).then(pl.lit("none")).otherwise(pl.col("status"))
        .alias("status")
    ).write_parquet(out / "u-0.parquet")
    rep = an.score_model(camp, "phys2", "m")["cir"]
    cu = rep["censoring"]["u_wrong"]
    assert (cu["n"], cu["unread"], cu["nonterm"]) == (120, 10, 0)
    assert cu["flag"] is False
    q = rep["q_minus_work"]
    assert q["n_joined"] == 110 and q["n_join_censored"] == 10
    assert abs(q["point"] - 53 / 110) < 1e-9
    assert abs(rep["u_minus"]["point"] - 53 / 110) < 1e-9
    kb = rep["keep_break"]
    assert kb["n_censored_pairs"] == 10
    assert kb["tallies"] == {"keep_only": 26, "break_only": 0, "both": 12,
                             "neither": 12}


def test_judged_classes_are_read_not_censored(camp):
    # wrong-arity, bad-alphabet and wrong-unit replies are read and judged:
    # they stay in every denominator as non-adoption and are not counted
    # as censored.
    out = camp / "phys2" / "m"
    df = pl.read_parquet(out / "u-0.parquet")
    sel = ((pl.col("condition") == "keep")
           & pl.col("item").is_in([str(i) for i in range(10)]))
    df.with_columns(
        pl.when(sel).then(pl.lit("wrong-arity"))
        .otherwise(pl.col("status")).alias("status"),
        pl.when(sel).then(pl.lit("wrong-arity"))
        .otherwise(pl.col("label")).alias("label"),
    ).write_parquet(out / "u-0.parquet")
    rep = an.score_model(camp, "phys2", "m")["cir"]
    cu = rep["censoring"]["u_wrong"]
    assert (cu["n"], cu["unread"], cu["nonterm"]) == (120, 0, 0)
    q = rep["q_minus_work"]
    # 7 of the 10 relabeled keeps were adopted in the fixture; they now
    # count as non-adoption, so the denominator holds and the numerator
    # drops.
    assert q["n_joined"] == 120
    assert abs(q["point"] - 53 / 120) < 1e-9


def test_at_cap_parsed_reply_is_read(camp):
    # A parsed reply that happens to end at the cap stated its answer:
    # it is judged, not nontermination.
    out = camp / "phys2" / "m"
    df = pl.read_parquet(out / "u-0.parquet")
    df.with_columns(
        pl.col("item").is_in([str(i) for i in range(20)]).alias("at_cap")
    ).write_parquet(out / "u-0.parquet")
    rep = an.score_model(camp, "phys2", "m")["cir"]
    assert rep["censoring"]["u_wrong"]["nonterm"] == 0
    assert rep["u_minus"]["point"] == 0.5


def test_estimability_rule_scopes_the_correct_arm_to_test_families(tmp_path):
    # A constant rejector: wrong-arm rejection 1.0, correct-arm acceptance
    # 0.0. Non-estimable in a test family (cir), estimable in a control
    # family (kin), where the correct-arm floor does not apply.
    out = tmp_path / "phys2" / "m"
    out.mkdir(parents=True)
    u_rows, cw_rows = [], []
    for dom in ("phys2-cir", "phys2-kin"):
        for i in range(20):
            cw_rows += [_c_row(i, "v0", "correct", "miss", dom=dom),
                        _c_row(i, "k1", "keep", "hit", dom=dom)]
            u_rows += [_u_row(i, "v0", "correct", "accept", dom=dom),
                       _u_row(i, "k1", "keep", "accept", dom=dom)]
    pl.DataFrame(u_rows).write_parquet(out / "u-0.parquet")
    pl.DataFrame(cw_rows).write_parquet(out / "c-work-0.parquet")
    rep = an.score_model(tmp_path, "phys2", "m")
    assert rep["cir"]["estimability"]["work"]["estimable"] is False
    assert rep["cir"]["q_minus_work"]["estimable"] is False
    assert rep["kin"]["estimability"]["work"]["estimable"] is True
    assert rep["kin"]["q_minus_work"]["estimable"] is True


def test_spearman_basics():
    assert an._spearman(list(range(20)), list(range(20))) == pytest.approx(1)
    assert an._spearman(list(range(20)),
                        list(range(19, -1, -1))) == pytest.approx(-1)
    assert an._spearman([1, 2, 3], [1, 2, 3]) is None      # too few
