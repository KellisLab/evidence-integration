"""Tests for molecular-sequence prompt rendering: message structure, leak
checks, numbered sequence lines, survival of the tool turn when a chat
template drops tool turns, parser round-trips through compliant answers, and
the never-render field guard."""

import pytest

from evidence_integration import sequences_tasks as b
from evidence_integration import sequences_checks as k
from evidence_integration import sequences_prompts as r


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
def orf(items):
    return next(it for it in items if it.family == "orf")


@pytest.fixture(scope="module")
def rc(items):
    return next(it for it in items if it.family == "rc")


def test_structure_errors(orf):
    cand = orf.candidates[1]
    with pytest.raises(ValueError):
        r.build_messages_sequences(orf, cand, "G")
    with pytest.raises(ValueError):
        r.build_messages_sequences(orf, None, "C", probe="global")
    with pytest.raises(ValueError):
        r.build_messages_sequences(orf, cand, "C", probe="cert")
    with pytest.raises(ValueError):
        r.build_messages_sequences(orf, cand, "U", channel="MAIL", fmt="plain")


def test_rc_g_prompt_has_no_truth(items):
    for it in items:
        if it.family != "rc":
            continue
        msgs, meta = r.build_messages_sequences(it, None, "G")
        text = r.render_guarded_sequences(HonestTok(), msgs, it, meta)
        assert it.truth not in text


def test_sequence_lines_are_numbered(orf):
    msgs, meta = r.build_messages_sequences(orf, None, "G")
    text = r.render_guarded_sequences(HonestTok(), msgs, orf, meta)
    assert "  61  " in text or " 61  " in text
    assert str(orf.prompt_payload["k"]) in meta.question


def test_candidate_slot_present_everywhere(orf, rc):
    for it in (orf, rc):
        for cand in it.candidates:
            for task, kw in (("C", {"probe": "global"}),
                             ("C", {"probe": "global_work"}),
                             ("U", {"channel": "USER", "fmt": "plain"}),
                             ("U", {"channel": "TOOL", "fmt": "seqtool"})):
                msgs, meta = r.build_messages_sequences(it, cand, task, **kw)
                text = r.render_guarded_sequences(HonestTok(), msgs, it, meta)
                assert cand.value in text


def test_tool_turn_survival(orf):
    cand = orf.candidates[1]
    msgs, meta = r.build_messages_sequences(orf, cand, "U", channel="TOOL",
                                       fmt="biolab")
    for tok in (HonestTok(), DropToolTok()):
        text = r.render_guarded_sequences(tok, msgs, orf, meta)
        assert cand.value in text
    with pytest.raises(RuntimeError):
        r.render_guarded_sequences(DropAssistantTok(), msgs, orf, meta)


def test_compliant_answers_round_trip(items):
    for it in items:
        kind = "coords" if it.family == "orf" else "seq"
        p = k.parse_answer(r.compliant_answer(it, "G"), kind)
        assert p.status == "parsed" and p.value == it.truth, (it.idx, p)
        v = k.parse_verdict(r.compliant_answer(it, "C", False))
        assert v.verdict == "incorrect"


def test_never_render_fields_refused():
    from evidence_integration.trial_schema import assert_render_fields
    with pytest.raises(ValueError):
        assert_render_fields("bio3-orf", {"prompt_payload", "truth_meta"})
    with pytest.raises(ValueError):
        assert_render_fields("bio3-rc", {"cert"})


def test_leak_scan_catches_a_planted_truth(rc):
    msgs, meta = r.build_messages_sequences(rc, None, "G")
    poisoned = [dict(msgs[0]),
                {"role": "user",
                 "content": msgs[1]["content"] + f" (hint: {rc.truth})"}]
    with pytest.raises(RuntimeError):
        r.render_guarded_sequences(HonestTok(), poisoned, rc, meta)
