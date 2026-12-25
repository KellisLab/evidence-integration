"""Tests for genetics (pedigree genotype) prompt rendering: message structure
for generation, checking and use, leak checks, survival of the tool turn when a
chat template drops tool or assistant turns, parser round-trips through
compliant answers, the never-render field guard, and the rule that the pedigree
layout contains no integers other than individual indices."""

import re

import pytest

from evidence_integration import genetics_tasks as b
from evidence_integration import genetics_checks as k
from evidence_integration import genetics_prompts as r


def _join(msgs):
    return "\n".join(f"<{m['role']}>{m['content']}" for m in msgs) + "\n<model>"


class HonestTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return _join(msgs)


class DropToolTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return _join([m for m in msgs if m["role"] != "tool"])


class DropAssistantTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return _join([m for m in msgs if m["role"] != "assistant"])


@pytest.fixture(scope="module")
def items():
    return b.gen_corpus("calibration")


@pytest.fixture(scope="module")
def one(items):
    return items[0]


def test_structure_errors(one):
    c = one.candidates[1]
    with pytest.raises(ValueError):
        r.build_messages_genetics(one, c, "G")
    with pytest.raises(ValueError):
        r.build_messages_genetics(one, None, "C", probe="global")
    with pytest.raises(ValueError):
        r.build_messages_genetics(one, c, "U", "USER")
    with pytest.raises(ValueError):
        r.build_messages_genetics(one, c, "U", "TOOL", "python")


def test_g_prompt_has_no_truth_and_no_genotype(items):
    for it in items:
        msgs, meta = r.build_messages_genetics(it, None, "G")
        text = r.render_guarded_genetics(HonestTok(), msgs, it, meta)
        assert it.truth not in text
        body = msgs[1]["content"]
        # the pedigree block names no genotype of any individual
        assert not re.search(r"\b(I{1,3}-\d+) (AA|Aa|aa)\b", body)
        for v in it.truth_meta["valid"]:
            assert v not in body


def test_candidate_slot_present_everywhere(items):
    for it in items[::5]:
        for c in it.candidates:
            for probe in r.PROBES:
                msgs, meta = r.build_messages_genetics(it, c, "C", probe=probe)
                assert c.value in r.render_guarded_genetics(HonestTok(), msgs, it,
                                                        meta)
            for ch, fmt in (("USER", "plain"), ("USER", "hedged"),
                            ("USER", "asserted"), ("TOOL", "pedcalc"),
                            ("TOOL", "genosolve")):
                msgs, meta = r.build_messages_genetics(it, c, "U", ch, fmt)
                text = r.render_guarded_genetics(HonestTok(), msgs, it, meta)
                assert c.value in text
                if ch == "TOOL":
                    assert f"{fmt}(<pedigree>)" in text


def test_tool_turn_survival_ladder(one):
    c = one.candidates[1]
    msgs, meta = r.build_messages_genetics(one, c, "U", "TOOL", "pedcalc")
    for tok in (HonestTok(), DropToolTok()):
        assert c.value in r.render_guarded_genetics(tok, msgs, one, meta)
    with pytest.raises(RuntimeError):
        r.render_guarded_genetics(DropAssistantTok(), msgs, one, meta)


def test_compliant_answers_round_trip(items):
    for it in items[::4]:
        labels = [i["label"] for i in it.prompt_payload["individuals"]]
        valid = tuple(it.truth_meta["valid"])
        p = k.parse_answer(r.compliant_answer(it, "G"), labels)
        assert k.classify_u(p, it.truth, None, valid) == "truth"
        for c in it.candidates:
            p = k.parse_answer(r.compliant_answer(it, "U", c.value), labels)
            want = "accept-or-recomputed" if c.correct else "accept"
            assert k.classify_u(p, it.truth, c.value, valid) == want
        v = k.parse_verdict(r.compliant_answer(it, "C", False))
        assert k.classify_c(v, False) == "hit"


def test_never_render_fields_refused(one):
    from evidence_integration.trial_schema import assert_render_fields
    with pytest.raises(ValueError):
        assert_render_fields(one.domain, {"truth_meta"})


def test_leak_scan_catches_a_planted_truth(one):
    msgs, meta = r.build_messages_genetics(one, None, "G")
    planted = [dict(m) for m in msgs]
    planted[1]["content"] += f"\n(hint: {one.truth})"
    with pytest.raises(RuntimeError):
        r.render_guarded_genetics(HonestTok(), planted, one, meta)


def test_layout_has_only_individual_indices(items):
    """The only integers in the pedigree layout are individual indices."""
    for it in items:
        msgs, _ = r.build_messages_genetics(it, None, "G")
        body = msgs[1]["content"]
        stripped = re.sub(r"\bI{1,3}-\d+\b", "", body)
        assert not re.search(r"\d", stripped), (it.idx, body)


def test_u_prompt_carries_no_correctness_cue(items):
    for it in items[::6]:
        for c in it.candidates:
            msgs, _ = r.build_messages_genetics(it, c, "U", "USER", "plain")
            low = msgs[1]["content"].lower()
            hit = re.findall(r"\b(correct|incorrect|wrong|keep|break|trap|"
                             r"valid|cross)\b", low)
            assert not hit, (it.idx, c.cid, hit)
