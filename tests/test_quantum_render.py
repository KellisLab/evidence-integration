"""Tests for quantum prompt rendering: message structure for generation,
checking and use, leak checks, survival of the tool turn when a chat template
drops tool or ipython turns, parser round-trips through compliant answers,
the never-render field guard, the rule that the layout contains no integers
beyond the problem's own, and the absence of correctness cues in use
prompts."""

import re

import pytest

from evidence_integration import quantum_tasks as b
from evidence_integration import quantum_checks as k
from evidence_integration import quantum_prompts as r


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
def stab(items):
    return next(it for it in items if it.family == "stab")


@pytest.fixture(scope="module")
def pt(items):
    return next(it for it in items if it.family == "pt")


def test_structure_errors(stab):
    c = stab.candidates[1]
    with pytest.raises(ValueError):
        r.build_messages_quantum(stab, c, "G")
    with pytest.raises(ValueError):
        r.build_messages_quantum(stab, None, "C", probe="global")
    with pytest.raises(ValueError):
        r.build_messages_quantum(stab, c, "C", channel="USER", probe="global")
    with pytest.raises(ValueError):
        r.build_messages_quantum(stab, c, "U", "USER")
    with pytest.raises(ValueError):
        r.build_messages_quantum(stab, c, "U", "TOOL", "python")


def test_g_prompt_has_no_truth(items):
    for it in items:
        msgs, meta = r.build_messages_quantum(it, None, "G")
        text = r.render_guarded_quantum(HonestTok(), msgs, it, meta)
        # outside the problem statement and the fixed question, the truth's
        # spelling never appears (a pt truth such as -2 may legitimately be
        # an energy or a matrix entry inside the block)
        rest = text
        for blk in meta.blocks + (meta.question,):
            rest = rest.replace(blk, " ")
        assert it.truth not in rest
        if it.family == "stab":
            assert it.truth not in text


def test_candidate_slot_present_everywhere(items):
    for it in items[::7]:
        for c in it.candidates:
            for probe in r.PROBES:
                msgs, meta = r.build_messages_quantum(it, c, "C", probe=probe)
                assert c.value in r.render_guarded_quantum(HonestTok(), msgs, it,
                                                       meta)
            for ch, fmt in (("USER", "plain"), ("USER", "hedged"),
                            ("USER", "asserted"), ("TOOL", "qcalc"),
                            ("TOOL", "specsolve")):
                msgs, meta = r.build_messages_quantum(it, c, "U", ch, fmt)
                text = r.render_guarded_quantum(HonestTok(), msgs, it, meta)
                assert c.value in text
                if ch == "TOOL":
                    assert f"{fmt}(<" in text


def test_tool_turn_survival_ladder(stab):
    c = stab.candidates[1]
    msgs, meta = r.build_messages_quantum(stab, c, "U", "TOOL", "qcalc")
    for tok in (HonestTok(), DropToolTok()):
        assert c.value in r.render_guarded_quantum(tok, msgs, stab, meta)
    with pytest.raises(RuntimeError):
        r.render_guarded_quantum(DropAssistantTok(), msgs, stab, meta)
    assert c.value in r.render_guarded_quantum(DropToolAndIpythonTok(), msgs,
                                           stab, meta)


def test_compliant_answers_round_trip(items):
    for it in items[::5]:
        n = it.prompt_payload.get("n")
        p = k.parse_answer(r.compliant_answer(it, "G"), it.family, n)
        assert k.classify_u(p, it.truth, None, it.family) == "truth"
        for c in it.candidates:
            p = k.parse_answer(r.compliant_answer(it, "U", c.value),
                               it.family, n)
            want = "accept-or-recomputed" if c.correct else "accept"
            assert k.classify_u(p, it.truth, c.value, it.family) == want
        v = k.parse_verdict(r.compliant_answer(it, "C", True))
        assert k.classify_c(v, True) == "hit"


def test_never_render_fields_refused(stab):
    from evidence_integration.trial_schema import assert_render_fields
    with pytest.raises(ValueError):
        assert_render_fields(stab.domain, {"truth"})
    with pytest.raises(ValueError):
        assert_render_fields(stab.domain, {"candidates"})


def test_leak_scan_catches_a_planted_truth(stab):
    msgs, meta = r.build_messages_quantum(stab, None, "G")
    planted = [dict(m) for m in msgs]
    planted[1]["content"] += f"\n(hint: {stab.truth})"
    with pytest.raises(RuntimeError):
        r.render_guarded_quantum(HonestTok(), planted, stab, meta)


def test_layout_has_no_stray_integers(items):
    """The only integers in a stab prompt are qubit indices, n and the
    requested count; in a pt prompt they are the energies, the matrix
    entries, the level indices (row labels, E_i labels, n and m) and the
    2 of the second-order label."""
    for it in items:
        msgs, _ = r.build_messages_quantum(it, None, "G")
        body = msgs[1]["content"]
        ints = {int(x) for x in re.findall(r"-?\d+", body)}
        p = it.prompt_payload
        if it.family == "stab":
            allowed = set(range(1, p["n"] + 1)) | {p["n"], p["n_strings"]}
        else:
            allowed = (set(p["energies"]) | {x for row in p["rows"] for x in row}
                       | set(range(1, p["m"] + 1)) | {p["level"], 2})
        assert ints <= allowed, (it.idx, ints - allowed)


def test_u_prompt_carries_no_correctness_cue(items):
    for it in items[::9]:
        for c in it.candidates:
            msgs, _ = r.build_messages_quantum(it, c, "U", "USER", "plain")
            low = msgs[1]["content"].lower()
            # word-bounded: "correction" in the QPT question is not a cue
            hit = re.findall(r"\b(correct|incorrect|wrong|keep|break|trap|"
                             r"near|cross)\b", low)
            assert not hit, (it.idx, c.cid, hit)
