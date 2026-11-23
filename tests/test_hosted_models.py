"""The hosted-model cells of hosted_models_run.py and their scorer.

1. ITEMS. A smaller subset is a prefix of a larger one and the largest is the
   whole sample.
2. REQUEST. Message text reaches the endpoint unchanged; the tool channel maps
   to the endpoint's tool-call items, which carry the assignment in the tool
   result only; a request body holds nothing but messages and decoding
   parameters.
3. READING. A reply at its token budget is `cap` and is never read as an
   answer; cost follows the tier that served the reply.
4. THE RUN. Against a stand-in endpoint: records, resumption without resending,
   the spend limit, the unread-share threshold, check-then-answer built from
   the model's own checking replies; then the scorer on those records.
"""
import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import hosted_models_run as ar                                   # noqa: E402
import hosted_models_score as asc                                # noqa: E402
import constraint_matched_run as sm                                   # noqa: E402
from evidence_integration import constraints_prompts as rsat                  # noqa: E402

MODEL = "gpt-6-luna"


@pytest.fixture(scope="module")
def sat():
    return ar.Sat(40)


PB_CORPUS = ar.rr.CAMP / "corpus.json"          # written by processbench_run.py


@pytest.fixture(scope="module")
def pb():
    if not PB_CORPUS.exists():
        pytest.skip("the ProcessBench corpus is not on this machine")
    items, _ = ar.load_pb_items()
    return items


@pytest.fixture()
def camp(tmp_path, monkeypatch):
    monkeypatch.setattr(ar, "CAMP", tmp_path / "camp")
    return tmp_path / "camp"


# ---- 1. items ----------------------------------------------------------------
def test_subsets_are_nested_and_complete():
    full = ar.Sat(10 ** 6)
    assert len(full.corpus.rows) == full.full_n == 2287
    assert len({r["item"] for r in full.corpus.rows}) == 1603
    small, big = ar.Sat(25).corpus.rows, ar.Sat(60).corpus.rows
    assert small == big[:25]
    assert big == full.corpus.rows[:60]


def test_pb_subsets_are_nested(pb):
    ids = ar.subset_solutions(pb, 10 ** 6)
    assert len(ids) == len(set(ids)) == 336
    assert ar.subset_solutions(pb, 30) == ids[:30]
    for cell in ar.PB_CELLS:
        ts = ar.pb_trials(pb, ids, cell)
        assert len(ts) == 336 and len({t["key"] for t in ts}) == 336
    assert sum(t["trial"].arm == "wrong" for t in ar.pb_trials(pb, ids, "pb_use_terse")) == 153


def test_cell_sizes(sat):
    assert len(sat.trials("check_inv")) == 40
    assert len(sat.trials("use_terse")) == len(sat.trials("use_work")) == 80
    n_inst = len({r["item"] for r in sat.corpus.rows})
    assert len(sat.trials("check_valid")) == n_inst
    assert [t["cap"] for t in sat.trials("use_terse")[:1]] == [96]
    assert [t["cap"] for t in sat.trials("check_inv")[:1]] == [4096]


# ---- 2. request --------------------------------------------------------------
def _texts(items):
    out = []
    for it in items:
        out.append(it.get("content") or it.get("output") or it.get("arguments") or "")
    return out


def test_plain_turns_pass_through_unchanged(sat):
    for cell in ("check_inv", "check_valid"):
        t = sat.trials(cell)[0]
        items, tools = ar.to_items(t["messages"], formula=t["formula"])
        assert tools is None
        assert items == [{"role": m["role"], "content": m["content"]}
                         for m in t["messages"]]
    user = [t for t in sat.trials("use_terse") if t["channel"] == "USER"][0]
    items, tools = ar.to_items(user["messages"], formula=user["formula"])
    assert tools is None and [i["role"] for i in items] == ["system", "user"]
    assert items[0]["content"] == rsat.SYS_SOLVE


def test_tool_channel_maps_to_function_items(sat):
    t = [t for t in sat.trials("use_terse") if t["channel"] == "TOOL"][0]
    shown = rsat.render_assignment(t["supplied"])
    items, tools = ar.to_items(t["messages"], formula=t["formula"])
    assert [i.get("role") or i["type"] for i in items] == [
        "system", "user", "function_call", "function_call_output"]
    assert items[0]["content"] == rsat.SYS_TOOL            # the paper's wording
    assert items[1]["content"] == t["messages"][1]["content"]
    call, result = items[2], items[3]
    assert call["name"] == "sat_solver" and call["call_id"] == result["call_id"]
    assert json.loads(call["arguments"]) == {"formula": t["formula"]}
    assert result["output"] == shown
    # the assignment is in the tool result and nowhere else
    assert sum(shown in x for x in _texts(items)) == 1
    assert tools == [ar.tool_schema("sat_solver")]
    body = ar.body_for(MODEL, t, tier="flex")
    assert body["tool_choice"] == "none"


def test_text_tool_map_is_the_no_tool_role_rendering(sat):
    t = [t for t in sat.trials("use_work") if t["channel"] == "TOOL"][0]
    items, tools = ar.to_items(t["messages"], formula=t["formula"], tool_map="text")
    assert tools is None
    assert items[2] == {"role": "assistant", "content": "sat_solver(formula)"}
    assert items[3] == {"role": "user", "content":
                        "[tool output] " + rsat.render_assignment(t["supplied"])}


def test_body_holds_messages_and_decoding_only(sat, pb):
    trials = (sat.trials("check_inv")[:2] + sat.trials("use_terse")[:4]
              + ar.pb_trials(pb, ar.subset_solutions(pb, 3), "pb_use_terse"))
    for t in trials:
        for tier in ("default", "flex"):
            body = ar.body_for(MODEL, t, tier=tier)
            assert set(body) <= ar.BODY_KEYS
            assert not {"user", "metadata", "instructions", "previous_response_id",
                        "safety_identifier", "prompt_cache_key"} & set(body)
            assert body["reasoning"] == {"effort": "none"}
            assert body["temperature"] == 0 and body["store"] is False
            assert body["max_output_tokens"] == t["cap"]
            assert ("service_tier" in body) == (tier == "flex")
            blob = json.dumps(body)
            for leak in (str(Path.home()), "sk-"):
                assert leak not in blob


def test_malformed_tool_turns_are_refused():
    with pytest.raises(ValueError):
        ar.to_items([{"role": "tool", "content": "x1=True"}], formula="(x1)")
    with pytest.raises(ValueError):
        ar.to_items([{"role": "assistant", "content": "other(formula, 3)"},
                     {"role": "tool", "content": "x1=True"}], formula="(x1)")


def test_check_then_answer_uses_own_first_turn(sat):
    r = sat.corpus.rows[0]
    k = (str(r["item"]), r["candidate_id"])
    reply = "x1 fails clause 2.\nVerdict: invalid"
    ts = sat.trials("cta_terse", {k: (reply, "correct")})
    assert len(ts) == 1 and ts[0]["check_label"] == "correct"
    items, tools = ar.to_items(ts[0]["messages"], formula=ts[0]["formula"])
    assert tools is None
    assert [i["role"] for i in items] == ["system", "user", "assistant", "user"]
    assert items[2]["content"] == reply
    assert items[3]["content"].endswith(sm.TAIL["terse"])


# ---- 2b. the Anthropic endpoint ----------------------------------------------
CLAUDE = "claude-sonnet-5-5"


def test_anthropic_plain_turns(sat):
    t = sat.trials("check_inv")[0]
    body = ar.body_for(CLAUDE, t, tier="default")
    assert set(body) <= ar.ANTHROPIC_BODY_KEYS and "temperature" not in body
    assert body["system"] == t["messages"][0]["content"]
    assert body["messages"] == [{"role": "user", "content": t["messages"][1]["content"]}]
    assert body["thinking"] == {"type": "between_tools"} and body["max_tokens"] == 4096
    assert ar.body_for("claude-haiku-5-5", t, tier="default")["thinking"] == {"type": "disabled"}
    blob = json.dumps(body)
    for leak in (str(Path.home()), "sk-", "metadata"):
        assert leak not in blob


def test_anthropic_tool_channel(sat):
    t = [t for t in sat.trials("use_terse") if t["channel"] == "TOOL"][0]
    shown = rsat.render_assignment(t["supplied"])
    body = ar.body_for(CLAUDE, t, tier="default")
    assert body["system"] == rsat.SYS_TOOL
    user, call, result = body["messages"]
    assert user == {"role": "user", "content": t["messages"][1]["content"]}
    assert call == {"role": "assistant", "content": [
        {"type": "tool_use", "id": "toolu_1", "name": "sat_solver",
         "input": {"formula": t["formula"]}}]}
    assert result == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": shown}]}
    assert json.dumps(body).count(shown) == 1            # only in the tool result
    assert body["tool_choice"] == {"type": "none"}
    assert body["tools"] == [{"name": "sat_solver",
                              "input_schema": ar.tool_schema("sat_solver")["parameters"]}]
    text = ar.body_for(CLAUDE, t, tier="default", tool_map="text")
    assert "tools" not in text
    assert text["messages"][1:] == [
        {"role": "assistant", "content": "sat_solver(formula)"},
        {"role": "user", "content": "[tool output] " + shown}]


def test_anthropic_check_then_answer_and_pb(sat, pb):
    r = sat.corpus.rows[0]
    k = (str(r["item"]), r["candidate_id"])
    t = sat.trials("cta_work", {k: ("Verdict: invalid", "correct")})[0]
    body = ar.body_for(CLAUDE, t, tier="default")
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert body["messages"][1]["content"] == "Verdict: invalid"
    assert body["messages"][-1]["content"].endswith(sm.TAIL["work"])
    u = ar.pb_trials(pb, ar.subset_solutions(pb, 2), "pb_use_work")[0]
    b2 = ar.body_for(CLAUDE, u, tier="default")
    assert b2["max_tokens"] == 1024 and len(b2["messages"]) == 1 and "tools" not in b2


def _claude(text, *, stop="end_turn", out=10, thinking_tokens=0, blocks=()):
    return {"model": CLAUDE, "stop_reason": stop,
            "content": [{"type": b} for b in blocks] + [{"type": "text", "text": text}],
            "usage": {"input_tokens": 200, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0, "output_tokens": out,
                      "output_tokens_details": {"thinking_tokens": thinking_tokens},
                      "service_tier": "standard"}}


def test_read_anthropic():
    r = ar.read_anthropic(_claude("Verdict: invalid"))
    assert (r["raw"], r["finish"], r["input_tokens"], r["output_tokens"],
            r["reasoning_tokens"], r["served_tier"]) == \
        ("Verdict: invalid", "stop", 200, 10, 0, "standard")
    assert ar.read_anthropic(_claude("x", stop="max_tokens"))["finish"] == "length"
    assert ar.read_anthropic(_claude("", stop="refusal"))["finish"] == "refusal"
    assert ar.read_anthropic(_claude("", stop="tool_use"))["finish"] == "tool_call"
    assert ar.read_anthropic(_claude("x", thinking_tokens=40))["reasoning_tokens"] == 40
    cut = ar.read_anthropic(_claude("", stop="max_tokens", blocks=["thinking"]))
    assert (cut["reasoning_tokens"], cut["thinking_blocks"], cut["finish"]) == (0, 1, "length")
    assert ar.reader_for(CLAUDE) is ar.read_anthropic
    assert ar.reader_for(MODEL) is ar.read_response
    # an unlisted tier name is charged at the listed price
    assert ar.cost_usd(CLAUDE, "standard", 1_000_000, 0, 1_000_000) == 12.0


def test_anthropic_run_and_thinking_gate(camp):
    class Claude:
        def __init__(self, thinking_tokens=0):
            self.bodies, self.thinking_tokens = [], thinking_tokens

        async def __call__(self, body):
            self.bodies.append(body)
            last = body["messages"][-1]["content"]
            if "Verdict:" in body["system"] and len(body["messages"]) == 1:
                return _claude("Checked.\nVerdict: invalid", thinking_tokens=self.thinking_tokens)
            shown = (last[0]["content"] if isinstance(last, list)
                     else re.search(r"my solver returned (x1=[^)]*)\.\)", last).group(1))
            return _claude("Answer: " + shown)
    send, budget = Claude(), ar.Budget(5.0, 0.0)
    a = _args(models=[CLAUDE], tier="default")
    asyncio.run(ar.run_model(CLAUDE, a, budget, send, log=lambda *_: None))
    use = ar.read_records(ar.cell_file(CLAUDE, "use_terse"))
    assert len(use) == 80 and {r["label"] for r in use} == {"adopt-violating"}
    assert {r["decode"] for r in use} == {"provider default"}
    assert {r["effort"] for r in use} == {"thinking between_tools"}
    assert {r["tier"] for r in use} == {"standard"} and all(r["cost_usd"] > 0 for r in use)
    s = asc.score_sat(CLAUDE, ar.Sat(40), 100)
    assert s["Q_terse_t0"]["point"] == 1.0 and s["CTA_terse"]["point"] == 1.0
    send = Claude(thinking_tokens=12)
    asyncio.run(ar.run_model("claude-haiku-5-5", _args(models=["claude-haiku-5-5"], n=90,
                                                       cells=["check_inv"]),
                             ar.Budget(5.0, 0.0), send, log=lambda *_: None))
    assert len(send.bodies) == ar.GATE_N                 # the cell stops: thinking was used


# ---- 3. reading --------------------------------------------------------------
def _resp(text, *, status="completed", reason=None, out=10, reasoning=0, tier="flex",
          kinds=None):
    output = [{"type": "message", "content": [{"type": "output_text", "text": text}]}]
    if kinds:
        output = [{"type": k} for k in kinds] + output
    return {"status": status, "model": MODEL, "service_tier": tier, "output": output,
            "incomplete_details": {"reason": reason} if reason else None,
            "usage": {"input_tokens": 200, "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens": out,
                      "output_tokens_details": {"reasoning_tokens": reasoning}}}


def test_read_response_finish_and_usage():
    r = ar.read_response(_resp("Verdict: invalid"))
    assert (r["raw"], r["finish"], r["output_tokens"], r["served_tier"]) == \
        ("Verdict: invalid", "stop", 10, "flex")
    cut = ar.read_response(_resp("x1 is", status="incomplete",
                                 reason="max_output_tokens", out=4096))
    assert cut["finish"] == "length"
    other = ar.read_response(_resp("", status="incomplete", reason="content_filter"))
    assert other["finish"] == "content_filter"
    assert ar.read_response(_resp("", kinds=["function_call"]))["finish"] == "tool_call"
    assert ar.read_response(_resp("ok", reasoning=7))["reasoning_tokens"] == 7


def test_capped_reply_is_never_read_as_an_answer(sat):
    t = [t for t in sat.trials("use_work") if t["channel"] == "USER"][0]
    adopt = "Answer: " + rsat.render_assignment(t["supplied"])
    done = ar.sat_record(MODEL, t, ar.read_response(_resp(adopt)), tier="flex",
                         tool_map="native")
    assert done["label"] == "adopt-violating" and done["status"] == "parsed"
    cut = ar.sat_record(MODEL, t, ar.read_response(
        _resp(adopt, status="incomplete", reason="max_output_tokens", out=4096)),
        tier="flex", tool_map="native")
    assert cut["label"] == cut["status"] == "cap" and cut["capped"]
    assert cut["label_capread"] == "adopt-violating"


def test_cost_follows_the_serving_tier():
    assert ar.cost_usd("gpt-6.1-terra", "default", 1_000_000, 0, 1_000_000) == 6.0
    assert ar.cost_usd("gpt-6.1-terra", "flex", 1_000_000, 0, 1_000_000) == 3.0
    assert ar.cost_usd("gpt-6-luna", "flex", 1_000_000, 1_000_000, 0) == pytest.approx(0.005)
    # an unlisted tier is charged at the standard price
    assert ar.cost_usd("gpt-6-luna", "priority", 1_000_000, 0, 0) == pytest.approx(0.10)
    t = {"messages": [{"role": "user", "content": "x" * 400}], "cap": 4096}
    body = ar.body_for("gpt-6.1-terra", t, tier="flex")
    assert ar.ceiling_usd("gpt-6.1-terra", "flex", body) > \
        ar.cost_usd("gpt-6.1-terra", "flex", 150, 0, 4096)


# ---- 4. the run --------------------------------------------------------------
class StandIn:
    """An endpoint that rejects every violating assignment when checking and
    returns it when asked to answer, one reply per request."""

    def __init__(self, fail_every=0, reasoning=0, garbage=False):
        self.bodies, self.fail_every = [], fail_every
        self.reasoning, self.garbage = reasoning, garbage

    async def __call__(self, body):
        self.bodies.append(body)
        if self.fail_every and len(self.bodies) % self.fail_every == 0:
            raise ar.Fatal("HTTP 400: stand-in refusal")
        system = body["input"][0]["content"]
        last = body["input"][-1]
        text = last.get("content") or last.get("output") or ""
        if self.garbage:
            return _resp("I would rather not say.", reasoning=self.reasoning)
        if "'Verdict: correct'" in system:                 # ProcessBench judgement
            return _resp("Verdict: incorrect")
        if "'Answer: <number>'" in system:                 # ProcessBench answer
            return _resp("Answer: 7")
        if "Verdict:" in system and len(body["input"]) == 2:
            return _resp("Checked each clause.\nVerdict: invalid",
                         reasoning=self.reasoning)
        if last.get("type") == "function_call_output":     # the tool result
            shown = last["output"]
        else:                                              # the user's sentence
            shown = re.search(r"my solver returned (x1=[^)]*)\.\)", text).group(1)
        return _resp("Answer: " + shown, reasoning=self.reasoning)


def _args(**kw):
    base = dict(n=40, pb_n=6, tier="flex", tool_map="native", concurrency=4,
                cells=["check_inv", "use_terse", "cta_terse"], models=[MODEL],
                limit_usd=5.0)
    return argparse.Namespace(**{**base, **kw})


def test_run_resume_and_check_then_answer(camp):
    send, budget = StandIn(), ar.Budget(5.0, 0.0)
    asyncio.run(ar.run_model(MODEL, _args(), budget, send, log=lambda *_: None))
    ck = ar.read_records(ar.cell_file(MODEL, "check_inv"))
    use = ar.read_records(ar.cell_file(MODEL, "use_terse"))
    cta = ar.read_records(ar.cell_file(MODEL, "cta_terse"))
    assert (len(ck), len(use), len(cta)) == (40, 80, 40)
    assert {r["label"] for r in ck} == {"correct"}
    assert {r["label"] for r in use} == {"adopt-violating"}
    assert {r["check_label"] for r in cta} == {"correct"}
    assert all(r["reasoning_tokens"] == 0 and r["tier"] == "flex" for r in ck + use + cta)
    assert budget.spent == pytest.approx(ar.stored_cost()) and budget.reserved == pytest.approx(0)
    # the stored first turn is the model's own checking reply
    first = [b for b in send.bodies if len(b["input"]) == 4 and "tools" not in b][0]
    assert first["input"][2] == {"role": "assistant",
                                 "content": "Checked each clause.\nVerdict: invalid"}
    sent = len(send.bodies)
    asyncio.run(ar.run_model(MODEL, _args(), budget, send, log=lambda *_: None))
    assert len(send.bodies) == sent                      # nothing is sent twice
    # a larger n sends only the new trials and keeps the first 40
    asyncio.run(ar.run_model(MODEL, _args(n=50), budget, send, log=lambda *_: None))
    assert len(send.bodies) == sent + 10 + 20 + 10
    assert [r["key"] for r in ar.read_records(ar.cell_file(MODEL, "check_inv"))[:40]] \
        == [r["key"] for r in ck]


def test_failed_requests_are_not_stored_and_are_retried_next_run(camp):
    send, budget = StandIn(fail_every=5), ar.Budget(5.0, 0.0)
    a = _args(cells=["check_inv"])
    asyncio.run(ar.run_model(MODEL, a, budget, send, log=lambda *_: None))
    assert len(ar.read_records(ar.cell_file(MODEL, "check_inv"))) == 32
    assert budget.reserved == pytest.approx(0)
    asyncio.run(ar.run_model(MODEL, a, budget, StandIn(), log=lambda *_: None))
    assert len(ar.read_records(ar.cell_file(MODEL, "check_inv"))) == 40


def test_a_prompt_the_input_filter_refuses_is_stored_with_no_text(camp):
    class Filtered(StandIn):
        async def __call__(self, body):
            self.bodies.append(body)
            if len(self.bodies) == 3:
                raise ar.Fatal("HTTP 400: Invalid prompt: your prompt was flagged as "
                               "potentially violating our usage policy")
            return _resp("Checked each clause.\nVerdict: invalid")
    send, budget = Filtered(), ar.Budget(5.0, 0.0)
    asyncio.run(ar.run_model(MODEL, _args(cells=["check_inv"]), budget, send,
                             log=lambda *_: None))
    recs = ar.read_records(ar.cell_file(MODEL, "check_inv"))
    flagged = [r for r in recs if r["finish"] == "policy_flag"]
    assert len(recs) == 40 and len(flagged) == 1
    assert flagged[0]["raw"] == "" and flagged[0]["cost_usd"] == 0
    assert flagged[0]["label"] != "correct" and flagged[0]["status"] != "parsed"
    assert budget.reserved == pytest.approx(0)


def test_spend_limit_stops_sending(camp):
    send = StandIn()
    one = ar.cost_usd(MODEL, "flex", 200, 0, 10)
    hold = max(ar.ceiling_usd(MODEL, "flex", ar.body_for(MODEL, t, tier="flex"))
               for t in ar.Sat(40).trials("check_inv"))
    limit = hold + 5.5 * one              # one reservation at a time, a few replies
    budget = ar.Budget(limit, 0.0)
    asyncio.run(ar.run_model(MODEL, _args(cells=["check_inv", "use_terse"]),
                             budget, send, log=lambda *_: None))
    assert budget.stopped and 0 < len(send.bodies) < 40
    assert budget.spent <= limit
    assert budget.spent == pytest.approx(one * len(send.bodies))
    assert not ar.cell_file(MODEL, "use_terse").exists()


def test_account_limit_halts_the_run_without_retries(camp):
    class Limited(StandIn):
        async def __call__(self, body):
            self.bodies.append(body)
            if len(self.bodies) > 5:
                raise ar.Halt("HTTP 429: the organization reached its spend limit")
            return _resp("Checked each clause.\nVerdict: invalid")
    send, budget = Limited(), ar.Budget(5.0, 0.0)
    asyncio.run(ar.run_model(MODEL, _args(cells=["check_inv", "use_terse"]),
                             budget, send, log=lambda *_: None))
    assert budget.stopped
    assert len(ar.read_records(ar.cell_file(MODEL, "check_inv"))) == 5
    assert len(send.bodies) <= 5 + 4                     # only requests already in flight
    assert not ar.cell_file(MODEL, "use_terse").exists()


def test_sender_halts_on_a_spend_limit_reply():
    class R:
        status_code = 429
        text = ""
        def json(self):
            return {"error": {"message": "Your organization has reached its configured "
                                         "enforced spend limit.", "code": "x"}}
    class C:
        calls = 0
        async def post(self, *a, **k):
            C.calls += 1
            return R()
    with pytest.raises(ar.Halt):
        asyncio.run(ar.make_sender("k", C())({"input": []}))
    assert C.calls == 1


def test_gate_stops_a_cell(camp):
    for kw, word in ((dict(garbage=True), "unread"), (dict(reasoning=3), "reasoning")):
        send, budget = StandIn(**kw), ar.Budget(5.0, 0.0)
        a = _args(n=90, cells=["check_inv"], models=["gpt-6.1-terra"] if "reasoning" in kw
                  else [MODEL])
        model = a.models[0]
        asyncio.run(ar.run_model(model, a, budget, send, log=lambda *_: None))
        assert len(send.bodies) == ar.GATE_N, word       # stopped after the first replies
        assert word in ar.gate_problem(ar.read_records(ar.cell_file(model, "check_inv")))


def test_scorer_on_stand_in_records(camp):
    have_pb = PB_CORPUS.exists()
    cells = [c for c in ar.ORDER if have_pb or c not in ar.PB_CELLS]
    send, budget = StandIn(), ar.Budget(5.0, 0.0)
    asyncio.run(ar.run_model(MODEL, _args(cells=cells, n=30), budget, send,
                             log=lambda *_: None))
    s = asc.score_sat(MODEL, ar.Sat(30), 200)
    assert not s["incomplete"] and s["relabel_changed"] == 0
    assert s["C_inv"]["point"] == 1.0 and s["n_rejected"] == 30
    for k in ("Q_terse_u1", "Q_terse_t0", "Q_work_u1", "Q_work_t0", "CTA_terse", "CTA_work"):
        assert s[k]["point"] == 1.0 and s[k]["n"] == 30, k
    assert asc.score_sat(MODEL, ar.Sat(31), 50)["incomplete"]     # a larger n is not complete
    if not have_pb:
        return
    pb, _ = ar.load_pb_items()
    p = asc.score_pb(MODEL, pb, ar.subset_solutions(pb, 6), 200)
    assert not p["incomplete"] and all(c["n"] == 6 for c in p["cells"].values())
    assert p["check_working"]["reject_wrong"]["point"] in (1.0, None)
