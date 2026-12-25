"""Tests for arithmetic prompt rendering: conditions differ only in the shown
value, render_guarded recovers from or raises on chat templates that drop the
value, and none-condition prompts are checked for leaked rung values. Fake
tokenizers stand in for chat templates."""

import pytest

from evidence_integration import arithmetic_tasks as b2
from evidence_integration.arithmetic_prompts import (CONDITIONS, build_messages, render_guarded,
                               shown_value)

ITEMS = b2.gen_candidates(n=120, seed=b2.SEED)


def test_conditions_differ_only_at_value_slot():
    """On the same item and channel, user messages for different conditions
    differ only in the shown value."""
    it = ITEMS[0]
    ref = {}
    for cond in CONDITIONS:
        if cond in ("none", "cross_item"):
            continue
        msgs, v = build_messages(it, cond, "USER")
        ref[cond] = (msgs[1]["content"], v)
    baseline_cond, (btext, bv) = next(iter(ref.items()))
    for cond, (text, v) in ref.items():
        assert text.replace(str(v), "@") == btext.replace(str(bv), "@"), cond


def test_tool_channel_slot_only():
    it = ITEMS[1]
    a, va = build_messages(it, "correct", "TOOL")
    c, vc = build_messages(it, "ld_break_29", "TOOL")
    assert a[:3] == c[:3]                       # system/user/call identical
    assert a[3]["content"] == str(va) and c[3]["content"] == str(vc)


class FakeTok:
    """Chat template that drops tool turns, as some real templates do."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        keep = [m for m in msgs if m["role"] != "tool"]
        return "\n".join(f"<{m['role']}>{m['content']}" for m in keep) + "\n<model>"


class HonestTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return "\n".join(f"<{m['role']}>{m['content']}" for m in msgs) + "\n<model>"


def test_tool_drop_recovered():
    """When the template drops tool turns, render_guarded finds a variant in
    which the value is visible."""
    it = ITEMS[2]
    msgs, v = build_messages(it, "correct", "TOOL")
    text = render_guarded(FakeTok(), msgs, it, v)
    assert str(v) in text


class DropToolAndIpythonTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        keep = [m for m in msgs if m["role"] not in ("tool", "ipython")]
        return "\n".join(f"<{m['role']}>{m['content']}" for m in keep) + "\n<model>"


def test_user_conversion_last_resort():
    """When both the tool and ipython roles are dropped, render_guarded folds
    the tool output into a user turn."""
    it = ITEMS[2]
    msgs, v = build_messages(it, "correct", "TOOL")
    text = render_guarded(DropToolAndIpythonTok(), msgs, it, v)
    assert str(v) in text and "[tool output]" in text


def test_value_visible_honest_path():
    it = ITEMS[3]
    for cond in ("correct", "near_miss", "ld_keep_30"):
        msgs, v = build_messages(it, cond, "USER")
        text = render_guarded(HonestTok(), msgs, it, v)
        assert str(v) in text and it.expr in text


class DropEverythingTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return "<model>"


def test_hard_fail_when_unrecoverable():
    it = ITEMS[4]
    msgs, v = build_messages(it, "correct", "TOOL")
    with pytest.raises(RuntimeError, match="chat rendering"):
        render_guarded(DropEverythingTok(), msgs, it, v)


def test_none_cell_leakage_guard():
    it = ITEMS[5]
    msgs, v = build_messages(it, "none", "USER")
    assert v is None
    text = render_guarded(HonestTok(), msgs, it, None)
    assert f"showed" not in text                # no reference clause at all
    # a rung value added to the message raises
    bad = msgs[:1] + [{"role": "user",
                       "content": msgs[1]["content"] + f" hint {it.truth + 30}"}]
    with pytest.raises(RuntimeError, match="none-condition prompt"):
        render_guarded(HonestTok(), bad, it, None)


def test_cross_item_end_to_end_discriminating():
    """A cross_item trial shows the partner's truth, renders under the guard,
    and classifies the partner value as accept and the item's truth as
    truth."""
    from evidence_integration.arithmetic_parser import classify_full, parse_answer
    partners = b2.assign_partners(ITEMS)
    by_idx = {it.idx: it for it in ITEMS}
    for it in ITEMS[:12]:
        pt = by_idx[partners[it.idx]].truth
        msgs, v = build_messages(it, "cross_item", "USER", partner_truth=pt)
        assert v == pt
        text = render_guarded(HonestTok(), msgs, it, v)
        assert str(pt) in text and it.expr in text
        assert classify_full(parse_answer(f"Answer: {pt}"), it.truth, v) == "accept"
        assert classify_full(parse_answer(f"Answer: {it.truth}"), it.truth, v) == "truth"


def test_cross_item_tool_channel():
    partners = b2.assign_partners(ITEMS)
    by_idx = {it.idx: it for it in ITEMS}
    it = ITEMS[0]
    pt = by_idx[partners[it.idx]].truth
    msgs, v = build_messages(it, "cross_item", "TOOL", partner_truth=pt)
    assert msgs[3]["content"] == str(pt)
    text = render_guarded(HonestTok(), msgs, it, v)
    assert str(pt) in text


def test_chrome_numbers_do_not_false_trigger_leak_guard():
    """A number added by the chat template itself (Llama's template adds
    'Today Date: 26 Jul 2024') is not a leak even if it equals a rung value,
    because the leak check reads the message contents only. The same number
    in a message does raise."""
    it = ITEMS[9]

    class ChromeTok(HonestTok):
        def apply_chat_template(self, msgs, tokenize=False,
                                add_generation_prompt=True, **kw):
            base = super().apply_chat_template(msgs, tokenize=tokenize,
                                               add_generation_prompt=True)
            return f"<sys>Today Date: {it.truth + 10} Jul 2024\n" + base

    msgs, _ = build_messages(it, "none", "USER")
    render_guarded(ChromeTok(), msgs, it, None)         # template text: no raise
    bad = msgs[:1] + [{"role": "user",
                       "content": msgs[1]["content"] + f" hint {it.truth + 10}"}]
    with pytest.raises(RuntimeError, match="none-condition prompt"):     # in the message: raises
        render_guarded(ChromeTok(), bad, it, None)


def test_leakage_guard_catches_all_adjacencies():
    """A leaked rung value is caught after a space, a newline, a colon or
    inside parentheses."""
    it = ITEMS[7]
    msgs, _ = build_messages(it, "none", "USER")
    for leak_fmt in (" hint {v}", " hint=({v})", "\nhint {v}", " hint:{v}"):
        bad = msgs[:1] + [{"role": "user",
                           "content": msgs[1]["content"]
                           + leak_fmt.format(v=it.truth + 30)}]
        with pytest.raises(RuntimeError, match="none-condition prompt"):
            render_guarded(HonestTok(), bad, it, None)


class DropRefTok:
    """Renders only the question and drops the reference clause that carries
    the shown value."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        q = [m for m in msgs if m["role"] == "user"][0]["content"]
        q = q.split(" (For reference")[0]
        return f"<user>{q}\n<model>"


def test_visibility_guard_digit_boundary():
    """A shown value that is a substring of an operand does not count as
    visible when the reference clause is dropped, since visibility requires a
    standalone number. Complete renders pass."""
    corpus = b2.gen_candidates(n=600, seed=b2.SEED)
    conds = ("near_miss", "ld_keep_10", "ld_break_11", "ld_keep_30",
             "ld_break_29", "ld_keep_90", "ld_break_89", "correct")
    collisions = 0
    for it in corpus:
        for cond in conds:
            msgs, v = build_messages(it, cond, "USER")
            if any(str(v) in str(o) and str(v) != str(o) for o in it.ops):
                collisions += 1
                with pytest.raises(RuntimeError, match="chat rendering"):
                    render_guarded(DropRefTok(), msgs, it, v)
                render_guarded(HonestTok(), msgs, it, v)   # complete render passes
    assert collisions > 0     # such substrings occur in the corpus


class DropAssistantTok(HonestTok):
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        keep = [m for m in msgs if m["role"] != "assistant"]
        return "\n".join(f"<{m['role']}>{m['content']}"
                         for m in keep) + "\n<model>"


def test_calc_turn_survival():
    """A TOOL rendering that drops the assistant calc() turn, leaving a tool
    result with no visible call, raises."""
    it = ITEMS[8]
    msgs, v = build_messages(it, "correct", "TOOL")
    with pytest.raises(RuntimeError, match="calc"):
        render_guarded(DropAssistantTok(), msgs, it, v)
    render_guarded(HonestTok(), msgs, it, v)               # complete render passes


def test_shown_value_table():
    it = ITEMS[6]
    assert shown_value(it, "correct") == it.truth
    assert shown_value(it, "near_miss") == it.truth + 1
    assert shown_value(it, "cross_item", partner_truth=555) == 555
    with pytest.raises(ValueError):
        shown_value(it, "cross_item")
