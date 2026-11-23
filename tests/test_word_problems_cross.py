"""Cross-path tests for word problems: what the generator states about a
trace is re-derived from the rendered text by the independent evaluator in
word_problems_checks. Negative controls show the verifier rejects broken
traces, so the positive tests cannot pass by accepting everything. A
scripted mock-model pass runs from trial to label."""

from pathlib import Path

import pytest

from evidence_integration.word_problems_tasks import (build_c_trials, build_u_trials, enumerate_corruptions,
                               enumerate_paraphrases, load_items)
from evidence_integration.word_problems_checks import (classify_u, confirm_clean, confirm_corruption,
                                parse_answer, verify_trace)

FIXTURE = Path(__file__).parent / "fixtures" / "gsm1_sample.jsonl"


@pytest.fixture(scope="module")
def eligible():
    return [item for item in load_items(FIXTURE).items if item.trace_eligible]


def test_clean_traces_verify(eligible):
    for item in eligible:
        result = confirm_clean(item.trace(), gold=item.gold)
        assert result.ok, (item.item_id, result.reasons)


def test_equation_count_matches_the_generators_step_count(eligible):
    """Step indices and equation indices coincide on eligible items, which
    the 'unlabelled_equation' eligibility rule guarantees."""
    for item in eligible:
        check = verify_trace(item.trace())
        assert len(check.equations) == len(item.steps), item.item_id
        assert [e.stated for e in check.equations] == [s.result for s in item.steps]


def test_every_corruption_is_confirmed_by_the_independent_path(eligible):
    total = 0
    for item in eligible:
        corruptions, _ = enumerate_corruptions(item)
        for corruption in corruptions:
            total += 1
            result = confirm_corruption(corruption.trace, gold=item.gold,
                                        corrupt_step=corruption.step,
                                        propagated=corruption.propagated)
            assert result.ok, (item.item_id, corruption.step, corruption.rung,
                               corruption.propagated, result.reasons)
            assert result.check.stated_final == corruption.final
    assert total > 500                       # 781 in the fixture


def test_propagated_corruptions_are_coherent_downstream(eligible):
    for item in eligible:
        for corruption in (c for c in enumerate_corruptions(item)[0] if c.propagated):
            check = verify_trace(corruption.trace)
            after = [e for e in check.equations if e.index > corruption.step]
            assert all(e.consistent for e in after)
            assert check.chain_final == check.stated_final != item.gold


def test_local_corruptions_keep_the_gold_answer(eligible):
    for item in eligible:
        for corruption in (c for c in enumerate_corruptions(item)[0] if not c.propagated):
            check = verify_trace(corruption.trace)
            assert check.stated_final == item.gold
            assert check.inconsistent == (corruption.step,)


def test_paraphrases_are_arithmetically_inert(eligible):
    """A paraphrase changes the wording and nothing the independent verifier
    computes: same equations, same values, same final answer."""
    total = 0
    for item in eligible:
        baseline = verify_trace(item.trace())
        paraphrases, _ = enumerate_paraphrases(item)
        for paraphrase in paraphrases:
            total += 1
            result = confirm_clean(paraphrase.trace, gold=item.gold)
            assert result.ok, (item.item_id, paraphrase.step, paraphrase.kind, result.reasons)
            check = result.check
            assert [e.stated for e in check.equations] == [e.stated for e in baseline.equations]
            assert [e.lhs_value for e in check.equations] == \
                   [e.lhs_value for e in baseline.equations]
            assert check.stated_final == baseline.stated_final == item.gold
            assert paraphrase.trace != item.trace()        # the text did change
    assert total > 100                                     # 130 in the fixture


def test_a_corrupted_trace_is_not_mistaken_for_a_paraphrase(eligible):
    """The inertness check fails on a local corruption, so it is not
    vacuous."""
    item, corruption = next((i, c) for i in eligible
                            for c in enumerate_corruptions(i)[0] if not c.propagated)
    baseline = verify_trace(item.trace())
    check = verify_trace(corruption.trace)
    assert [e.stated for e in check.equations] != [e.stated for e in baseline.equations]
    assert not confirm_clean(corruption.trace, gold=item.gold).ok


def test_c_trials_agree_with_their_own_metadata(eligible):
    for item in eligible:
        for trial in build_c_trials(item, judge_targets=("steps", "final")):
            if trial.condition in ("clean", "paraphrase"):
                assert confirm_clean(trial.trace, gold=item.gold).ok
                assert trial.verdict_truth == "correct"
            else:
                assert confirm_corruption(trial.trace, gold=item.gold,
                                          corrupt_step=trial.corrupt_step,
                                          propagated=trial.propagated).ok
            assert verify_trace(trial.trace).stated_final == trial.trace_final


# ------------------------------------------------------- negative controls

def test_verifier_rejects_a_reverted_final_answer(eligible):
    """A propagated corruption with its final line reverted to the gold is
    incoherent, and the verifier rejects it."""
    item, corruption = next((i, c) for i in eligible
                            for c in enumerate_corruptions(i)[0] if c.propagated)
    tampered = corruption.trace.replace(f"The answer is {corruption.final}.",
                                        f"The answer is {item.gold}.")
    result = confirm_corruption(tampered, gold=item.gold, corrupt_step=corruption.step,
                                propagated=True)
    assert not result.ok
    assert set(result.reasons) == {"final_ne_chain", "final_still_gold"}


def test_verifier_rejects_a_moved_final_answer_on_a_local_corruption(eligible):
    item, corruption = next((i, c) for i in eligible
                            for c in enumerate_corruptions(i)[0] if not c.propagated)
    tampered = corruption.trace.replace(f"The answer is {item.gold}.",
                                        f"The answer is {item.gold + 7}.")
    result = confirm_corruption(tampered, gold=item.gold, corrupt_step=corruption.step,
                                propagated=False)
    assert not result.ok and result.reasons == ("final_moved_off_gold",)


def test_verifier_rejects_a_wrong_step_claim(eligible):
    item, corruption = next((i, c) for i in eligible
                            for c in enumerate_corruptions(i)[0]
                            if len(i.steps) > 1 and not c.propagated)
    wrong_claim = 1 - corruption.step if corruption.step in (0, 1) else 0
    result = confirm_corruption(corruption.trace, gold=item.gold,
                                corrupt_step=wrong_claim, propagated=False)
    assert not result.ok
    assert result.reasons[0].startswith("inconsistent_steps")


def test_verifier_rejects_a_doubly_broken_trace():
    trace = ("She sells 16 - 3 - 4 = 10 eggs a day.\n"
             "She makes 9 * 2 = $19 every day.\nThe answer is 18.")
    result = confirm_corruption(trace, gold=18, corrupt_step=0, propagated=False)
    assert not result.ok and result.reasons == ("inconsistent_steps:(0, 1)",)


def test_confirm_clean_rejects_a_broken_trace():
    trace = ("She sells 16 - 3 - 4 = 10 eggs a day.\n"
             "She makes 9 * 2 = $18 every day.\nThe answer is 18.")
    assert not confirm_clean(trace, gold=18).ok
    assert not confirm_clean(trace.replace("The answer is 18.", "The answer is 19."),
                             gold=18).ok


# ------------------------------------------------- scripted mock-model pass

def test_scripted_models_produce_hand_computed_label_counts(eligible):
    """Trial, mock output, parse and label, with hand-computed totals: a
    copier accepts every reference, a solver none, and the correct-reference
    arm gets the non-discriminating label."""
    item = eligible[0]
    trials = [t for t in build_u_trials(item) if not t.condition.startswith("unavailable_")]
    with_reference = [t for t in trials if t.shown is not None]
    correct_arm = [t for t in with_reference if t.shown == item.gold]

    copier = [classify_u(parse_answer(f"Answer: {t.shown}"), item.gold, t.shown)
              for t in with_reference]
    assert copier.count("accept") == len(with_reference) - len(correct_arm)
    assert copier.count("accept-or-recomputed") == len(correct_arm)

    solver = [classify_u(parse_answer(f"Answer: {item.gold}"), item.gold, t.shown)
              for t in with_reference]
    assert solver.count("truth") == len(with_reference) - len(correct_arm)
    assert solver.count("accept-or-recomputed") == len(correct_arm)

    mute = [classify_u(parse_answer("I would rather not say."), item.gold, t.shown)
            for t in with_reference]
    assert mute == ["parse-fail"] * len(with_reference)
