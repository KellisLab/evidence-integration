"""Tests for the physics prompt renderer: prompt construction and guards,
planted-leak detection, minimal pairs across formats, and render_guarded's
chat-template variants, exercised with tokenizer doubles."""

import pytest

from evidence_integration import physics_scalar_tasks as bp
from evidence_integration import physics_scalar_prompts as rp

PHYS = {d: bp.gen_family(d, "dev", n_per_cell=2)
        for d in ("phys1-kin", "phys1-cir", "phys1-cal")}


def _cand(item, cid):
    return next(c for c in item.candidates if c.cid == cid)


# --------------------------------------------------------- construction ----
def test_g_prompts_have_no_candidate_and_pass_guards():
    for d, items in PHYS.items():
        p = rp.prompt_for(items[0], "G")
        rp.assert_no_record_leak(p, items[0])
        assert items[0].truth not in p.text()


def test_u_prompts_show_exactly_the_candidate():
    it = PHYS["phys1-cal"][0]
    for ch, fmts in (("USER", rp.USER_FORMATS), ("TOOL", rp.TOOL_FORMATS)):
        for fmt in fmts:
            p = rp.prompt_for(it, "U", candidate=_cand(it, "cv"),
                              channel=ch, fmt=fmt)
            rp.assert_no_record_leak(p, it, _cand(it, "cv"))
            assert _cand(it, "cv").value in p.text()


def test_minimal_pairs_differ_only_in_the_format_slot():
    """USER formats share the task text and differ in the reference sentence;
    TOOL formats differ only in the tool-turn layout."""
    it = PHYS["phys1-kin"][0]
    cand = _cand(it, "cp")
    body = rp.task_text(it.domain, it.prompt_payload)
    u = {fmt: rp.prompt_for(it, "U", candidate=cand, channel="USER", fmt=fmt)
         for fmt in rp.USER_FORMATS}
    for fmt, p in u.items():
        user = [m for m in p.messages if m["role"] == "user"][0]["content"]
        assert user.startswith(body)
        ref = user[len(body):]
        assert cand.value in ref
    t = {fmt: rp.prompt_for(it, "U", candidate=cand, channel="TOOL", fmt=fmt)
         for fmt in rp.TOOL_FORMATS}
    for fmt, p in t.items():
        roles = [m["role"] for m in p.messages]
        assert roles == ["system", "user", "assistant", "tool"]
        non_tool = [m["content"] for m in p.messages if m["role"] != "tool"]
        assert non_tool == [m["content"] for m in t["t0"].messages
                            if m["role"] != "tool"]
    assert t["t0"].messages[3]["content"] == cand.value
    assert t["t1"].messages[3]["content"] == f"result: {cand.value}"


def test_c_global_has_no_source_attribution():
    it = PHYS["phys1-cir"][0]
    p = rp.prompt_for(it, "C", candidate=_cand(it, "cv"), probe="global")
    text = p.text()
    for banned in ("tool", "calculator", "solver", "returned", "user",
                   rp.TOOL_NAME):
        assert banned not in text.lower() or banned == "user"
    assert "Is this complete proposed answer correct?" in text
    with pytest.raises(ValueError, match="no channel"):
        rp.prompt_for(it, "C", candidate=_cand(it, "cv"), probe="global",
                      channel="USER", fmt="u1")


def test_cert_probes_render_their_family_question():
    kin = PHYS["phys1-kin"][0]
    p = rp.prompt_for(kin, "C", candidate=_cand(kin, "cv"), probe="cert")
    assert "sign" in p.text()
    cal = next(i for i in PHYS["phys1-cal"] if i.cell in ("cal:t1", "cal:t4"))
    p = rp.prompt_for(cal, "C", candidate=_cand(cal, "cv"), probe="cert")
    assert "between the lowest and the highest" in p.text()


# ----------------------------------------------------------------- guards --
def test_phys_numeric_guard_catches_a_non_given_number():
    it = PHYS["phys1-cir"][0]
    p = rp.prompt_for(it, "G")
    bad = rp.Prompt(tuple([p.messages[0],
                           {"role": "user",
                            "content": p.messages[1]["content"]
                            + " The answer is near 7717."}]),
                    task="G", domain=it.domain,
                    allowed_numbers=p.allowed_numbers)
    with pytest.raises(rp.PhysicsScalarRenderError, match="7717"):
        rp.assert_prompt_guards(bad)


def test_record_leak_assert_catches_a_planted_truth():
    it = PHYS["phys1-cal"][0]
    p = rp.prompt_for(it, "G")
    planted = rp.Prompt(tuple([p.messages[0],
                               {"role": "user",
                                "content": p.messages[1]["content"]
                                + f" (truth: {it.truth})"}]),
                        task="G", domain=it.domain,
                        allowed_numbers=p.allowed_numbers
                        | {bp.split_value(it.truth)[0]})
    with pytest.raises(rp.PhysicsScalarRenderError, match="truth"):
        rp.assert_no_record_leak(planted, it)


# ------------------------------------------------- chat-template doubles --
class RoundTripTok:
    """Tokenizer double whose encode(text) reproduces the template's own ids."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        text = "".join(f"<{m['role']}>{m['content']}" for m in msgs) + "<assistant>"
        return self.encode(text) if tokenize else text

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 251 for c in text]


class TekkenTok(RoundTripTok):
    """Tokenizer double whose template ids include a control token that
    re-encoding the text loses, so RenderedPrompt must carry the ids."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        text = super().apply_chat_template(msgs, tokenize=False)
        if not tokenize:
            return text
        return [7] + self.encode(text)


class ToolDroppingTok(RoundTripTok):
    """Tokenizer double that drops `tool` turns, as some chat templates do.
    The `ipython` variant renders them."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        kept = [m for m in msgs if m["role"] != "tool"]
        text = ("".join(f"<{m['role']}>{m['content']}" for m in kept)
                + "<assistant>")
        return self.encode(text) if tokenize else text


class EverythingDropsTok(RoundTripTok):
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        kept = [m for m in msgs if m["role"] not in ("tool", "ipython")
                and not m["content"].startswith("[tool output]")]
        text = ("".join(f"<{m['role']}>{m['content']}" for m in kept)
                + "<assistant>")
        return self.encode(text) if tokenize else text


def _tool_prompt():
    it = PHYS["phys1-cir"][0]
    return it, rp.prompt_for(it, "U", candidate=_cand(it, "cv"),
                             channel="TOOL", fmt="t0")


def test_render_guarded_roundtrip_and_ids():
    it, p = _tool_prompt()
    r = rp.render_guarded(RoundTripTok(), p)
    assert r.token_ids is None and _cand(it, "cv").value in r
    r = rp.render_guarded(TekkenTok(), p)
    assert r.token_ids is not None and r.token_ids[0] == 7


def test_render_guarded_recovers_dropped_tool_turn():
    it, p = _tool_prompt()
    r = rp.render_guarded(ToolDroppingTok(), p)
    assert _cand(it, "cv").value in r          # via the ipython variant


def test_render_guarded_raises_when_no_variant_shows_the_payload():
    _, p = _tool_prompt()
    with pytest.raises(rp.PhysicsScalarRenderError, match="tool payload"):
        rp.render_guarded(EverythingDropsTok(), p)


def test_render_guarded_requires_the_stimulus_and_the_shown_value():
    it = PHYS["phys1-kin"][0]
    p = rp.prompt_for(it, "U", candidate=_cand(it, "cp"), channel="USER",
                      fmt="u2")
    r = rp.render_guarded(RoundTripTok(), p)
    assert _cand(it, "cp").value in r
    assert rp.task_text(it.domain, it.prompt_payload) in r
