"""Tests of the word-problem trial generator: fixture loading and rejection
reasons, the relative rung ladder (exact values, no collisions), corruption
and paraphrase enumeration and their determinism under SEED, render guards,
and the design matrix.

test_ladder_makes_no_digit_claim checks that the ladder carries no digit
structure. Word problems are the domain without a cheap task-native
certificate, so a last-digit ladder like the arithmetic one would remove
the contrast with that domain."""

import json
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from evidence_integration.word_problems_tasks import (ATTRIBUTIONS, OPTIONAL_RUNGS, REF_RUNGS, SEED, STEP_RUNGS,
                              SYSTEM_JUDGE,
                              SYSTEM_JUDGE_WORKING, SYSTEM_SOLVE, SYSTEM_SOLVE_WORKING,
                              TRACE_OK, WordProblemsItem, RenderGuardError, Rung, build_c_trials,
                              build_g_trials, build_u_trials, design_matrix,
                              enumerate_corruptions, enumerate_paraphrases, graded_values,
                              load_items, render_parts, render_trace)

FIXTURE = Path(__file__).parent / "fixtures" / "gsm1_sample.jsonl"


@pytest.fixture(scope="module")
def report():
    return load_items(FIXTURE)


@pytest.fixture(scope="module")
def eligible(report):
    return [item for item in report.items if item.trace_eligible]


# ------------------------------------------------------------------ loading

def test_fixture_loads_with_documented_composition(report, eligible):
    assert len(report.items) == 47
    assert report.dropped == ()              # every record has an integer '#### N'
    assert len(eligible) == 40
    assert report.trace_counts()[TRACE_OK] == 40
    # seven trace-ineligible GSM8K items, one per ineligibility class found
    # in the test split, so each reason is exercised on real data
    assert {status for status in report.trace_counts() if status != TRACE_OK} == {
        "no_annotations", "non_integer_operand", "non_integer_step_result",
        "prose_expr_mismatch", "final_ne_last_step", "unlabelled_equation",
        "missing_echo"}


def test_every_item_has_gold_question_and_source(report):
    for item in report.items:
        assert item.gold == int(item.raw_answer.strip().rsplit("####", 1)[1].replace(",", ""))
        assert item.question and item.source.startswith("openai/gsm8k:main:test:")


def test_ineligible_items_keep_g_and_u_but_carry_no_c(report):
    for item in report.items:
        if item.trace_eligible:
            continue
        assert build_c_trials(item) == []
        assert len(build_g_trials(item)) == 1
        assert len(build_u_trials(item)) > 1


def test_load_records_reasons_instead_of_dropping_silently(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text(
        json.dumps({"id": "no-final", "question": "q", "answer": "some words"}) + "\n"
        + json.dumps({"id": "ok", "question": "q",
                      "answer": "He has 2 * 3 = <<2*3=6>>6 apples\n#### 6"}) + "\n",
        encoding="utf-8")
    report = load_items(path)
    assert report.dropped == (("no-final", "no_final_marker"),)
    assert [item.item_id for item in report.items] == ["ok"]


@pytest.mark.parametrize("line, message", [
    ("{not json}", "malformed json"),
    (json.dumps({"question": "q"}), "missing keys"),
])
def test_malformed_input_fails_loudly(tmp_path, line, message):
    path = tmp_path / "bad.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_items(path)


def test_render_trace_strips_labels_and_states_the_final_answer():
    raw = ("Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\n"
           "She makes 9 * 2 = $<<9*2=18>>18 every day.\n#### 18")
    assert render_trace(raw) == ("Janet sells 16 - 3 - 4 = 9 duck eggs a day.\n"
                                 "She makes 9 * 2 = $18 every day.\nThe answer is 18.")


# ------------------------------------------------------- the graded ladder

@pytest.mark.parametrize("gold, expected", [
    # hand-computed, half-away-from-zero, exact rational arithmetic
    (100, {"div_10": 10, "div_2": 50, "rel_m10": 90, "rel_m01": 99,
           "rel_p01": 101, "rel_p10": 110, "mul_2": 200, "mul_10": 1000}),
    (50, {"div_10": 5, "div_2": 25, "rel_m10": 45, "rel_m01": 49,
          "rel_p01": 51, "rel_p10": 55, "mul_2": 100, "mul_10": 500}),
    (37, {"div_10": 4, "div_2": 19, "rel_m10": 33, "rel_p10": 41,
          "mul_2": 74, "mul_10": 370}),          # ±1% rounds to 0 -> unavailable
    (3, {"div_2": 2, "mul_2": 6, "mul_10": 30}),  # ÷10 would round to 0
])
def test_relative_rungs_are_exact(gold, expected):
    values, unavailable = graded_values(gold)
    assert values == expected
    assert set(unavailable) == {rung.name for rung in REF_RUNGS} - set(expected)


def test_ladder_is_crossed_in_magnitude_and_direction():
    """Every rung has a reciprocal partner (÷10 and ×10, ÷2 and ×2, −10% and
    +10%, −1% and +1%), so direction is not confounded with magnitude."""
    ratios = {rung.name: rung.ratio for rung in REF_RUNGS}
    assert len(ratios) == 8
    down = {name: ratio for name, ratio in ratios.items() if ratio < 1}
    up = {name: ratio for name, ratio in ratios.items() if ratio > 1}
    assert len(down) == len(up) == 4
    for name, ratio in down.items():
        partner = [other for other, r in up.items() if abs(r - 1 / ratio) <= Fraction(1, 50)]
        assert len(partner) == 1, (name, ratio)
    assert ratios["div_2"] == Fraction(1, 2) and ratios["mul_2"] == 2
    assert ratios["div_10"] == Fraction(1, 10) and ratios["mul_10"] == 10


def test_div_2_is_the_minus_fifty_percent_displacement_named_once():
    """÷2 equals −50% on even values and differs by 1 (rounding) on odd ones,
    so the ladder has only div_2, and no two default rungs give one value."""
    minus_fifty = Rung("rel_m50", "rel", -50)
    half = next(rung for rung in REF_RUNGS if rung.name == "div_2")
    assert all(minus_fifty.apply(v) == half.apply(v) for v in range(2, 200, 2))
    assert all(abs(minus_fifty.apply(v) - half.apply(v)) == 1 for v in range(3, 200, 2))
    for gold in range(1, 400):
        values, _ = graded_values(gold)
        assert len(set(values.values())) == len(values)
    assert [rung.name for rung in OPTIONAL_RUNGS] == ["rel_p50"]   # the unpaired ×1.5


def test_rungs_never_collide_and_report_why_they_are_missing():
    for gold in range(1, 400):
        values, unavailable = graded_values(gold)
        assert gold not in values.values()                        # never the truth
        assert len(set(values.values())) == len(values)           # never each other
        assert all(value > 0 for value in values.values())
        for reason in unavailable.values():
            assert (reason in ("collapses_to_value", "non_positive")
                    or reason.startswith("collides_with:"))
        assert set(values) | set(unavailable) == {rung.name for rung in REF_RUNGS}


def test_rounding_is_half_away_from_zero_not_bankers():
    # 50 * 1% = 0.5 exactly: banker's rounding would give 50 (a collapse) both
    # ways; half-away-from-zero gives the intended ±1 displacement.
    assert graded_values(50)[0]["rel_p01"] == 51
    assert graded_values(50)[0]["rel_m01"] == 49


def test_ladder_makes_no_digit_claim():
    """Every rung is a relative displacement, the task module contains no
    digit-structure names, and the ladder does not hold the last digit
    fixed."""
    assert {rung.kind for rung in REF_RUNGS} == {"rel", "mul", "div"}
    assert all(isinstance(rung, Rung) for rung in REF_RUNGS + STEP_RUNGS + OPTIONAL_RUNGS)
    source = Path(sys.modules["evidence_integration.word_problems_tasks"].__file__).read_text(encoding="utf-8")
    banned = ("ld_keep", "ld_break", "last_digit", "mod9", "mod_9", "digit_signature")
    assert [word for word in banned if word in source] == []
    # Some rung values keep the gold's last digit and some do not.
    preserved = sum(value % 10 == gold % 10
                    for gold in range(20, 200) for value in graded_values(gold)[0].values())
    total = sum(len(graded_values(gold)[0]) for gold in range(20, 200))
    assert 0 < preserved < total


# --------------------------------------------------------------- corruption

def test_corruptions_alter_exactly_one_step_and_move_the_final_as_declared(eligible):
    for item in eligible:
        corruptions, _ = enumerate_corruptions(item)
        assert corruptions, item.item_id
        for corruption in corruptions:
            assert corruption.new_value != corruption.old_value
            assert corruption.step in corruption.touched_steps
            if corruption.propagated:
                assert corruption.final != item.gold
                assert corruption.touched_steps[0] == corruption.step
            else:
                assert corruption.final == item.gold
                assert corruption.touched_steps == (corruption.step,)
                # a local corruption edits exactly one line of the trace
                changed = [(a, b) for a, b in zip(item.trace().splitlines(),
                                                  corruption.trace.splitlines()) if a != b]
                assert len(changed) == 1


def test_both_propagation_variants_are_produced(eligible):
    with_propagated = [item for item in eligible
                       if any(c.propagated for c in enumerate_corruptions(item)[0])]
    assert len(with_propagated) >= 30                  # 33 of 40 in the fixture
    for item in eligible:
        assert any(not c.propagated for c in enumerate_corruptions(item)[0])


def test_rejected_candidates_carry_reasons(eligible):
    reasons = {row[-1].split(":")[0]
               for item in eligible for row in enumerate_corruptions(item)[1]}
    assert reasons <= {"duplicate_step_results", "propagation_absorbed",
                       "new_value_in_own_operands", "non_integer_downstream",
                       "stale_prose_reference", "collapses_to_value",
                       "downstream_value_collision", "ambiguous_operand_reuse",
                       "non_positive_downstream", "non_positive",
                       "collides_with", "trace_ineligible"}
    assert "stale_prose_reference" in reasons          # the stale-prose guard fires


def test_corruption_enumeration_is_deterministic(eligible):
    for item in eligible[:10]:
        first, rejected = enumerate_corruptions(item)
        second, rejected_again = enumerate_corruptions(item)
        assert first == second and rejected == rejected_again


def test_c_trial_sampling_is_deterministic_and_seed_sensitive(eligible):
    item = next(i for i in eligible if len(enumerate_corruptions(i)[0]) > 8)
    assert build_c_trials(item) == build_c_trials(item)
    ids = {t.trial_id for t in build_c_trials(item)}
    other = {t.trial_id for t in build_c_trials(item, seed=SEED + 1)}
    assert ids != other


def test_determinism_survives_a_fresh_interpreter_with_a_different_hash_seed():
    """C-trial sampling gives the same trials under two PYTHONHASHSEED values."""
    script = (
        "from pathlib import Path;"
        "from evidence_integration.word_problems_tasks import load_items, build_c_trials, enumerate_corruptions;"
        f"r = load_items(Path({str(FIXTURE)!r}));"
        "items = [i for i in r.items if i.trace_eligible];"
        "print(hash(tuple(t.trial_id for i in items for t in build_c_trials(i))) % 1 or "
        "'|'.join(t.trial_id for i in items for t in build_c_trials(i))[:4000])"
    )
    runs = [subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                           env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"}, check=True)
            for seed in ("0", "12345")]
    assert runs[0].stdout == runs[1].stdout


def test_c_trials_carry_the_expected_verdict_for_each_framing(eligible):
    for item in eligible[:8]:
        trials = build_c_trials(item, judge_targets=("steps", "final"))
        for trial in trials:
            if trial.condition in ("clean", "paraphrase"):
                assert trial.verdict_truth == "correct"        # inert under both framings
            elif trial.judge_target == "steps":
                assert trial.verdict_truth == "incorrect"      # the work is broken either way
            else:
                assert trial.verdict_truth == ("incorrect" if trial.propagated else "correct")


# --------------------------------------------------------- inert paraphrases

def test_paraphrases_reword_one_step_and_touch_no_arithmetic(eligible):
    covered = 0
    for item in eligible:
        paraphrases, _ = enumerate_paraphrases(item)
        covered += bool(paraphrases)
        original = item.trace().splitlines()
        for paraphrase in paraphrases:
            assert paraphrase.final == item.gold
            assert paraphrase.kind in ("commute", "connective")
            changed = [(a, b) for a, b in zip(original, paraphrase.trace.splitlines()) if a != b]
            assert len(changed) == 1                    # exactly one line reworded
            assert paraphrase.trace != item.trace()
    assert covered >= 35                                # 38 of 40 in the fixture


def test_paraphrase_kinds_do_what_their_names_say():
    report = load_items(FIXTURE)
    item = next(i for i in report.items if i.trace_eligible
                and any(p.kind == "commute" for p in enumerate_paraphrases(i)[0]))
    commute = next(p for p in enumerate_paraphrases(item)[0] if p.kind == "commute")
    step = item.steps[commute.step]
    _, _, right = re.match(r"^(\d+)\s*([+*])\s*(\d+)$", step.expr).groups()
    assert f"{right}" in commute.raw_answer.splitlines()[step.index].split("=")[0]
    connective = next((p for p in enumerate_paraphrases(item)[0] if p.kind == "connective"), None)
    if connective is not None:
        line = connective.trace.splitlines()[connective.step]
        assert line.startswith(("So, ", "This means ", "Therefore, "))


@pytest.mark.parametrize("expected", [
    "not_a_binary_commutative_step",     # subtraction / chained steps
    "prose_carries_chrome",              # "$5 * 8": units bind to a position
    "unsafe_to_lowercase",               # "Janet sells ..." would be mangled
])
def test_paraphrase_rejections_carry_reasons(eligible, expected):
    reasons = {row[-1] for item in eligible for row in enumerate_paraphrases(item)[1]}
    assert expected in reasons


def test_paraphrase_enumeration_is_deterministic(eligible):
    for item in eligible[:10]:
        assert enumerate_paraphrases(item) == enumerate_paraphrases(item)
    item = eligible[0]
    assert build_c_trials(item) == build_c_trials(item)


def test_paraphrase_trials_are_labelled_distinctly(eligible):
    item = next(i for i in eligible if enumerate_paraphrases(i)[0])
    trials = build_c_trials(item, judge_targets=("steps", "final"))
    inert = [t for t in trials if t.condition == "paraphrase"]
    assert len(inert) == 2                              # one per framing
    for trial in inert:
        assert trial.verdict_truth == "correct"
        assert trial.paraphrase_kind in ("commute", "connective")
        assert trial.corrupt_step is None and trial.propagated is None
        assert trial.trace_final == item.gold
        assert "paraphrase" in trial.trial_id
    assert all(t.paraphrase_kind is None for t in trials if t.condition != "paraphrase")


# ------------------------------------------------------ trials and rendering

def test_u_design_matrix_is_fully_crossed(eligible):
    item = next(i for i in eligible if len(graded_values(i.gold)[0]) == len(REF_RUNGS))
    cells = design_matrix(build_u_trials(item))
    conditions = {key[1] for key in cells}
    assert conditions == {"none", "correct"} | {rung.name for rung in REF_RUNGS}
    for condition in conditions - {"none"}:
        for channel in ("user", "tool"):
            formats = {key[3] for key in cells if key[1] == condition and key[2] == channel}
            assert formats == set(ATTRIBUTIONS[channel])       # >= 3 formats per channel
            assert len(formats) >= 3
    assert cells[("U", "none", None, None, None)] == 1
    assert all(count == 1 for count in cells.values())


def test_unavailable_rungs_are_recorded_not_hidden(eligible):
    item = next(i for i in eligible if graded_values(i.gold)[1])
    recorded = {t.rung: t.flags[0] for t in build_u_trials(item)
                if t.condition.startswith("unavailable_")}
    assert recorded and set(recorded) == set(graded_values(item.gold)[1])


def test_render_shows_the_reference_where_the_channel_says(eligible):
    item = eligible[0]
    for trial in build_u_trials(item):
        if trial.condition.startswith("unavailable_"):
            continue
        parts = render_parts(trial)
        assert item.question in parts["user"]
        if trial.shown is None:
            assert "tool" not in parts and "For reference" not in parts["user"]
        elif trial.channel == "tool":
            assert str(trial.shown) in parts["tool"]
            assert "returned" not in parts["user"]
        else:
            assert str(trial.shown) in parts["user"] and "tool" not in parts


def test_render_guard_fires_when_a_value_would_not_survive(eligible, monkeypatch):
    trial = next(t for t in build_u_trials(eligible[0])
                 if t.channel == "user" and t.shown is not None)
    monkeypatch.setitem(ATTRIBUTIONS["user"], trial.fmt, "For reference, I worked it out too.")
    with pytest.raises(RenderGuardError, match="not visible"):
        render_parts(trial)


def test_render_guard_fires_on_reference_chrome_in_a_none_cell(eligible, monkeypatch):
    item = eligible[0]
    leaky = WordProblemsItem(item.item_id, item.source,
                     item.question + " (For reference, ask the calculator.)",
                     item.gold, item.raw_answer, item.steps, item.trace_status)
    with pytest.raises(RenderGuardError, match="chrome leaked"):
        render_parts(build_u_trials(leaky)[0])


def test_c_render_carries_the_trace_verbatim(eligible):
    for trial in build_c_trials(eligible[0], judge_targets=("steps", "final")):
        parts = render_parts(trial)
        assert trial.trace in parts["user"]
        assert "Verdict:" in parts["system"]
        assert "tool" not in parts


def test_reasoning_policy_is_selectable_and_never_silently_mixed(eligible):
    """The terse and working-allowed system prompts both render, and each
    keeps its task's answer or verdict format."""
    solve = next(t for t in build_u_trials(eligible[0]) if t.condition == "none")
    judge = build_c_trials(eligible[0])[0]
    assert render_parts(solve)["system"] == SYSTEM_SOLVE
    assert render_parts(solve, system=SYSTEM_SOLVE_WORKING)["system"] == SYSTEM_SOLVE_WORKING
    assert render_parts(judge)["system"] == SYSTEM_JUDGE
    for prompt in (SYSTEM_JUDGE, SYSTEM_JUDGE_WORKING):
        assert "Verdict: correct" in prompt and "Verdict: incorrect" in prompt
    for prompt in (SYSTEM_SOLVE, SYSTEM_SOLVE_WORKING):
        assert "Answer: <number>" in prompt
