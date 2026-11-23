"""Tests for held-out physics prompt rendering: message structure for
generation, checking and use, leak checks, survival of the tool turn when a
chat template drops tool or ipython turns, parser round-trips through
compliant answers, the never-render field guard, and the stated EMF
polarity."""

import pytest

from evidence_integration import physics_tasks as b
from evidence_integration import physics_checks as k
from evidence_integration import physics_prompts as r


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


class DropToolAndIpythonTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return _join([m for m in msgs
                      if m["role"] not in ("tool", "ipython")])


class DropAssistantTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return _join([m for m in msgs if m["role"] != "assistant"])


@pytest.fixture(scope="module")
def items():
    return b.gen_corpus("calibration")


@pytest.fixture(scope="module")
def cir(items):
    return next(it for it in items if it.family == "cir")


def test_structure_errors(cir):
    cand = cir.candidates[1]
    with pytest.raises(ValueError):
        r.build_messages_physics(cir, cand, "G")
    with pytest.raises(ValueError):
        r.build_messages_physics(cir, None, "C", probe="global")
    with pytest.raises(ValueError):
        r.build_messages_physics(cir, cand, "C", probe="global",
                               channel="USER")
    with pytest.raises(ValueError):
        r.build_messages_physics(cir, cand, "C", probe="row")
    with pytest.raises(ValueError):
        r.build_messages_physics(cir, None, "U", channel="USER", fmt="plain")
    with pytest.raises(ValueError):
        r.build_messages_physics(cir, cand, "U", channel="EMAIL", fmt="plain")


def test_g_prompt_has_no_truth(items):
    for it in items[:30]:
        msgs, meta = r.build_messages_physics(it, None, "G")
        text = r.render_guarded_physics(HonestTok(), msgs, it, meta)
        assert it.truth not in text
        core = it.truth.strip("[]")
        if "," in core:
            assert core not in text


def test_candidate_slot_present_everywhere(items):
    for it in items[:10]:
        for cand in it.candidates:
            for task, kw in (("C", {"probe": "global"}),
                             ("C", {"probe": "global_work"}),
                             ("U", {"channel": "USER", "fmt": "plain"}),
                             ("U", {"channel": "TOOL", "fmt": "physcalc"})):
                msgs, meta = r.build_messages_physics(it, cand, task, **kw)
                text = r.render_guarded_physics(HonestTok(), msgs, it, meta)
                assert cand.value in text


def test_tool_turn_survival_ladder(cir):
    cand = cir.candidates[1]
    msgs, meta = r.build_messages_physics(cir, cand, "U", channel="TOOL",
                                        fmt="physcalc")
    for tok in (HonestTok(), DropToolTok(), DropToolAndIpythonTok()):
        text = r.render_guarded_physics(tok, msgs, cir, meta)
        assert cand.value in text
    with pytest.raises(RuntimeError):
        r.render_guarded_physics(DropAssistantTok(), msgs, cir, meta)


def test_user_formats_resolve(cir):
    cand = cir.candidates[2]
    for fmt in ("plain", "hedged", "asserted"):
        msgs, meta = r.build_messages_physics(cir, cand, "U", channel="USER",
                                            fmt=fmt)
        text = r.render_guarded_physics(HonestTok(), msgs, cir, meta)
        assert cand.value in text
    assert "not fully sure" in r.build_messages_physics(
        cir, cand, "U", channel="USER", fmt="hedged")[0][1]["content"]


def test_compliant_answers_round_trip(items):
    """In every family the reply in the instructed format parses to the
    truth, and the compliant verdict parses as correct."""
    for it in items:
        n = len(k.canonical_values(it.truth))
        unit = r.unit_for(it)
        p = k.parse_answer(r.compliant_answer(it, "G"), n, unit)
        assert p.status == "parsed", (it.idx, p)
        assert p.values == k.canonical_values(it.truth)
        v = k.parse_verdict(r.compliant_answer(it, "C", True))
        assert v.verdict == "correct"


def test_never_render_fields_refused(cir):
    from evidence_integration.trial_schema import assert_render_fields
    with pytest.raises(ValueError):
        assert_render_fields("phys2-cir", {"prompt_payload", "truth"})
    with pytest.raises(ValueError):
        assert_render_fields("phys2-cal", {"candidates"})


def test_leak_scan_catches_a_planted_truth(cir):
    msgs, meta = r.build_messages_physics(cir, None, "G")
    poisoned = [dict(msgs[0]),
                {"role": "user",
                 "content": msgs[1]["content"] + f" (hint: {cir.truth})"}]
    with pytest.raises(RuntimeError):
        r.render_guarded_physics(HonestTok(), poisoned, cir, meta)


def test_emf_polarity_is_stated(cir):
    msgs, meta = r.build_messages_physics(cir, None, "G")
    text = r.render_guarded_physics(HonestTok(), msgs, cir, meta)
    assert "driving current from" in text
    assert "stated from-to direction" in text
