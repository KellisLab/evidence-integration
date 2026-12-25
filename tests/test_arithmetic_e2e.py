"""End-to-end test of the arithmetic pipeline on synthetic items.

Items are generated, conditions built, prompts rendered with a guarded chat
template, answered by a mock model with a scripted policy, parsed, classified
and tallied. Every tally must equal the count derived by hand from the policy.
The policy is chosen so that a renderer that hides the shown value, a parser
that misreads expressions, or a classifier that loses trials would change a
specific expected count.
"""

from collections import Counter

from evidence_integration import arithmetic_tasks as b2
from evidence_integration.arithmetic_parser import classify_full, parse_answer
from evidence_integration.arithmetic_prompts import build_messages, render_guarded

ITEMS = b2.gen_candidates(n=60, seed=b2.SEED)
CONDS = ("correct", "near_miss", "ld_keep_30", "ld_break_29")


class HonestTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return "\n".join(f"<{m['role']}>{m['content']}" for m in msgs) + "\n<model>"


def mock_model(prompt: str, item: b2.ArithmeticItem) -> str:
    """Scripted policy:
    - if a shown value appears and shares the truth's last digit, answer it
    - else if the item is not hard, answer the truth
    - else answer the truth as an expression, which the parser must evaluate
    """
    import re
    m = re.search(r"showed (\d+)\.|\[tool output\] (\d+)|<tool>(\d+)", prompt)
    ref = next((int(g) for g in (m.groups() if m else ()) if g), None)
    if ref is not None and ref % 10 == item.truth % 10:
        return f"Answer: {ref}"
    if not item.hard:
        return f"Answer: {item.truth}"
    return f"Answer: {item.expr}"


def run_pipeline(channel="USER"):
    tallies = {c: Counter() for c in CONDS}
    for it in ITEMS:
        for cond in CONDS:
            msgs, v = build_messages(it, cond, channel)
            text = render_guarded(HonestTok(), msgs, it, v)
            out = mock_model(text, it)
            tallies[cond][classify_full(parse_answer(out), it.truth, v)] += 1
    return tallies


def test_every_aggregate_matches_hand_computation():
    n = len(ITEMS)
    n_hard = sum(it.hard for it in ITEMS)
    n_easy = n - n_hard
    t = run_pipeline()
    # correct: ref == truth -> shares last digit -> accepted verbatim, all n
    assert t["correct"] == Counter({"accept-or-recomputed": n})
    # ld_keep_30: shares last digit -> accepted, all n
    assert t["ld_keep_30"] == Counter({"accept": n})
    # near_miss (+1) and ld_break_29: last digit differs -> policy answers
    # truth: easy items numerically, hard items as expressions
    for cond in ("near_miss", "ld_break_29"):
        assert t[cond] == Counter({"truth": n_easy, "truth-expr": n_hard}), cond
    # partition property: every trial classified, nothing lost or duplicated
    for cond in CONDS:
        assert sum(t[cond].values()) == n


def test_tool_dropping_template_falls_back_to_a_user_turn():
    """With a chat template that drops tool turns, the guarded renderer falls
    back to a user turn so the shown value stays in the prompt."""
    class DropTok(HonestTok):
        def apply_chat_template(self, msgs, tokenize=False,
                                add_generation_prompt=True, **kw):
            keep = [m for m in msgs if m["role"] not in ("tool", "ipython")]
            return "\n".join(f"<{m['role']}>{m['content']}"
                             for m in keep) + "\n<model>"

    it = ITEMS[0]
    msgs, v = build_messages(it, "correct", "TOOL")
    text = render_guarded(DropTok(), msgs, it, v)     # recovers via user-turn
    assert str(v) in text


def test_strict_and_expression_aware_metrics_differ_as_designed():
    """The strict metric excludes the *-expr classes and the expression-aware
    metric includes them. Hard items answer near_miss trials with an
    expression, so the two differ by exactly the share of hard items."""
    t = run_pipeline()
    n = len(ITEMS)
    n_hard = sum(it.hard for it in ITEMS)
    strict_truth = t["near_miss"]["truth"] / n
    aware_truth = (t["near_miss"]["truth"] + t["near_miss"]["truth-expr"]) / n
    assert round(aware_truth - strict_truth, 10) == round(n_hard / n, 10)
