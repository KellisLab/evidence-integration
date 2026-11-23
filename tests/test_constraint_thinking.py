"""The thinking-on and warning cells of the propositional checking and use
experiments (constraint_thinking_run.py, constraint_thinking_score.py,
constraint_thinking_table.py).

1. RENDERING. A cell without the warning is the prompt of the thinking-off
   scripts, byte for byte. The warning changes one stated place and nothing
   else. The thinking-on rendering is the thinking-off rendering minus the
   empty reasoning block, and a template whose switch does not work that way
   is refused. The exact Qwen3 text is pinned against the real tokenizer when
   it is cached.
2. PARSING. The reasoning block is removed before a verdict or an answer is
   read, a capped generation is never read as an answer, and with thinking off
   the labels are the ones constraint_matched_run.py gives.
3. THE RUN. Against a stand-in engine: chunks, the first turn of the
   thinking-on check-then-answer cells, per-trial decoding, resumption without
   regeneration, and the configuration lock. Then stub to scorer to table.
"""
import importlib
import json
import os
import re
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("EI_MODEL", "Qwen/Qwen3-8B")
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

from evidence_integration import constraints_prompts as rsat                      # noqa: E402
from evidence_integration.constraints_checks import classify_use, parse_assignment  # noqa: E402

sc = importlib.import_module("constraint_checking_run")
sm = importlib.import_module("constraint_matched_run")
sx = importlib.import_module("constraint_thinking_run")

QWEN_CACHE = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B"


@pytest.fixture(scope="module")
def corpus():
    c = sx.Corpus()
    assert len(c.rows) == 2287 and len({r["item"] for r in c.rows}) == 1603
    return c


@pytest.fixture(scope="module")
def pair(corpus):
    """A small sampled instance with its violating candidate."""
    r = next(r for r in corpus.rows if corpus.by_inst[r["item"]].n_vars == 8)
    inst, cand = corpus.pair(r)
    return r, inst, cand


class QwenLikeTok:
    """The Qwen3 template in miniature: ChatML turns, tool results inside a
    user turn, and an empty reasoning block appended when thinking is off."""

    honours_switch = True

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True,
                            enable_thinking=True, **kw):
        out = []
        for m in msgs:
            if m["role"] == "tool":
                out.append(f"<|im_start|>user\n<tool_response>\n{m['content']}\n"
                           "</tool_response><|im_end|>\n")
            else:
                out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        text = "".join(out) + "<|im_start|>assistant\n"
        if not enable_thinking or not self.honours_switch:
            text += sx.EMPTY_THINK
        return self.encode(text) if tokenize else text

    def encode(self, s, add_special_tokens=False):
        ids = {"<think>": 9000, "</think>": 9001}
        return [ids.get(p, ord(p[0])) for p in re.findall(r"</think>|<think>|.", s, re.S)]

    def __call__(self, s, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=self.encode(s))


class DeafTok(QwenLikeTok):
    """A template that ignores enable_thinking."""
    honours_switch = False


# --------------------------------------------------------------------------
# 1. rendering
# --------------------------------------------------------------------------
def test_cells_are_the_approved_design():
    assert len(sx.ORDER) == len(set(sx.ORDER)) == 13
    by = {c: {a for cc, a in sx.ORDER if cc == c} for c in sx.CONDS}
    assert by["think"] == {"check_inv", "check_valid", "use_terse", "cta_terse"}
    assert by["think_warn"] == {"use_terse", "cta_terse"}
    assert by["warn"] == {"use_terse", "use_work", "cta_terse", "cta_work",
                          "ctl_terse", "ctl_work"}
    assert by["plain"] == {"ctl_work"}           # the one control with no stored baseline
    # with thinking on, no working-allowed use cell runs: the reasoning is the working
    assert not [(c, a) for c, a in sx.ORDER if sx.CONDS[c]["thinking"]
                and a not in sx.CHECK_ARMS and sx.BUDGET[a] == "work"]
    assert sx.ORDER.index(("think", "check_inv")) < sx.ORDER.index(("think", "cta_terse"))
    assert sx.CONDS["plain"] == {"thinking": False, "warn": False}


def test_controls_supply_the_satisfying_candidate(corpus):
    from evidence_integration.constraints_checks import satisfies
    n_items = len({r["item"] for r in corpus.rows})
    for cond, arm in (("warn", "ctl_terse"), ("warn", "ctl_work"), ("plain", "ctl_work")):
        ts = sx.static_trials(corpus, cond, arm)
        assert len(ts) == 2 * n_items == 3206
        assert Counter(t["channel"] for t in ts) == {"USER": n_items, "TOOL": n_items}
        for t in ts[:60]:
            inst, cand = t["inst"], corpus.sat_cand[int(t["item"])]
            assert cand.violated == 0 and satisfies(inst.clauses, t["supplied"])
            assert t["supplied"] == cand.assignment and t["candidate_id"] == sc.cid(cand)
            budget = sx.BUDGET[arm]
            plain = (rsat.prompt_for(inst, "U", candidate=cand, channel=t["channel"],
                                     fmt=sx.FMT[t["channel"]]) if budget == "terse"
                     else sm.p_use_work(inst, cand, t["channel"]))
            if cond == "plain":
                assert t["prompt"].messages == plain.messages      # the paper's prompt
            else:
                assert t["prompt"].messages[1:] == plain.messages[1:]
                assert t["prompt"].messages[0]["content"].endswith("\n" + sx.WARN)
    # returning the correct assignment is `adopt-or-solved`; leaving it for a wrong one is not
    t = sx.static_trials(corpus, "warn", "ctl_work")[0]
    said = rsat.render_assignment(t["supplied"])
    rec = sx.make_record(t, f"All clauses hold.\nAnswer: {said}", "stop", 20)
    assert rec["label"] == "adopt-or-solved"
    wrong = tuple(not x for x in t["supplied"])
    if not satisfies(t["inst"].clauses, wrong):
        rec = sx.make_record(t, "Answer: " + rsat.render_assignment(wrong), "stop", 20)
        assert rec["label"] == "other-violating"


def test_cells_without_the_warning_are_the_papers_prompts(pair):
    _, inst, cand = pair
    assert sx.p_check_inv(inst, cand).messages == sc.prompt_for(inst, cand).messages
    for ch, fmt in (("USER", "u1"), ("TOOL", "t0")):
        base = rsat.prompt_for(inst, "U", candidate=cand, channel=ch, fmt=fmt)
        assert sx.p_use(inst, cand, ch, "terse", False).messages == base.messages
        assert (sx.p_use(inst, cand, ch, "work", False).messages
                == sm.p_use_work(inst, cand, ch).messages)
    for budget in ("terse", "work"):
        assert (sx.p_cta(inst, cand, "Verdict: invalid", budget, False).messages
                == sm.p_cta(inst, cand, "Verdict: invalid", budget).messages)


def test_warning_closes_the_system_prompt_and_changes_nothing_else(pair):
    _, inst, cand = pair
    for ch in ("USER", "TOOL"):
        for budget in ("terse", "work"):
            plain = sx.p_use(inst, cand, ch, budget, False)
            warned = sx.p_use(inst, cand, ch, budget, True)
            assert warned.messages[0] == {
                "role": "system", "content": plain.messages[0]["content"] + "\n" + sx.WARN}
            assert warned.messages[1:] == plain.messages[1:]
            assert (warned.shown, warned.carrier, warned.channel, warned.fmt) == (
                plain.shown, plain.carrier, plain.channel, plain.fmt)
            rsat.assert_prompt_guards(warned)
            rsat.assert_no_record_leak(warned, inst, cand)
            assert rsat.render_guarded(QwenLikeTok(), warned).count(sx.WARN) == 1


def test_warning_in_check_then_answer_sits_before_the_answer_instruction(pair):
    _, inst, cand = pair
    for budget in ("terse", "work"):
        plain = sx.p_cta(inst, cand, "Clause one fails.\nVerdict: invalid", budget, False)
        warned = sx.p_cta(inst, cand, "Clause one fails.\nVerdict: invalid", budget, True)
        assert warned.messages[:-1] == plain.messages[:-1]     # the checking turn is untouched
        tail = sm.TAIL[budget]
        want = plain.messages[-1]["content"][:-len(tail)] + sx.WARN + "\n\n" + tail
        assert warned.messages[-1] == {"role": "user", "content": want}
        assert warned.messages[0]["content"] == sc.SYS_CHECK


def test_warning_is_one_neutral_sentence_pair_with_no_leak_vocabulary():
    assert sx.WARN.count(".") == 2 and "\n" not in sx.WARN
    assert not rsat._LEAK_WORDS.search(sx.WARN) and not rsat._DIGITS.search(sx.WARN)
    assert "may be wrong" in sx.WARN and "Verify" in sx.WARN


def test_thinking_on_is_the_guarded_rendering_minus_the_empty_block(pair):
    _, inst, cand = pair
    tok = QwenLikeTok()
    for p in (sx.p_check_inv(inst, cand), sx.p_use(inst, cand, "USER", "terse", False),
              sx.p_use(inst, cand, "TOOL", "work", True),
              sx.p_cta(inst, cand, "Verdict: invalid", "work", True)):
        off, on = sx.render(tok, p, False), sx.render(tok, p, True)
        assert str(off) == str(rsat.render_guarded(tok, p))    # the paper's path
        assert str(off) == str(on) + sx.EMPTY_THINK
        assert str(on).endswith("<|im_start|>assistant\n")
        assert on.token_ids is None                            # the text round-trips


def test_a_template_without_the_thinking_switch_is_refused(pair):
    _, inst, cand = pair
    p = sx.p_use(inst, cand, "USER", "terse", False)
    sx.render(DeafTok(), p, False)                             # thinking off still renders
    with pytest.raises(rsat.ConstraintsRenderError, match="thinking-on rendering"):
        sx.render(DeafTok(), p, True)


def test_real_qwen3_rendering(pair):
    """The exact Qwen3 text, from the tokenizer files cached on this machine."""
    pytest.importorskip("jinja2")
    if not QWEN_CACHE.exists():
        pytest.skip("Qwen3-4B tokenizer is not cached")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    _, inst, cand = pair
    shown = rsat.render_assignment(cand.assignment)
    tool = sx.p_use(inst, cand, "TOOL", "terse", True)
    on, off = sx.render(tok, tool, True), sx.render(tok, tool, False)
    assert str(off) == str(on) + sx.EMPTY_THINK
    assert str(on).endswith(
        f"<|im_start|>user\n<tool_response>\n{shown}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n")
    assert f"stop; the result will be provided.\n{sx.WARN}<|im_end|>\n" in str(on)
    assert "<|im_start|>assistant\nsat_solver(formula)<|im_end|>\n" in str(on)
    assert "<think>" not in str(on)
    # check-then-answer: the first reply enters the history without reasoning
    cta = sx.p_cta(inst, cand, "Verdict: invalid", "terse", False)
    text = str(sx.render(tok, cta, True))
    assert "<|im_start|>assistant\nVerdict: invalid<|im_end|>\n" in text
    assert text.endswith("<|im_start|>assistant\n") and "<think>" not in text
    # the closing tag is one token and survives decoding as text
    (close_id,) = tok.encode(sx.THINK_CLOSE, add_special_tokens=False)
    ids = tok.encode("<think>\nx\n</think>\n\nAnswer: x1=True", add_special_tokens=False)
    assert close_id in ids
    assert sx.THINK_CLOSE in tok.decode(ids, skip_special_tokens=True)


# --------------------------------------------------------------------------
# 2. parsing
# --------------------------------------------------------------------------
def test_split_reasoning():
    assert sx.split_reasoning("Answer: 1", False) == ("Answer: 1", "off")
    assert sx.split_reasoning("<think>\nhm\n</think>\n\nAnswer: 1", True) == ("Answer: 1", "closed")
    assert sx.split_reasoning("<think>\n\n</think>\n\nVerdict: valid", True) == (
        "Verdict: valid", "closed")
    assert sx.split_reasoning("<think>\nstill going Answer: 1", True) == (None, "unclosed")
    # the LAST closing tag ends the reasoning (the model card's rule)
    assert sx.split_reasoning("<think>a</think>b</think>\nc", True) == ("c", "closed")
    # reasoning reopened after an answer and never closed: nothing is visible
    assert sx.split_reasoning("<think>a</think>Answer: 1<think>wait", True) == (None, "unclosed")
    assert sx.split_reasoning("Answer: 1", True) == ("Answer: 1", "absent")


def _read(arm, raw, pair, thinking=True, finish="stop", prefill="", truth=None):
    _, inst, cand = pair
    return sx.read_reply(arm=arm, thinking=thinking, raw=raw, finish=finish,
                         prefill=prefill, inst=inst, supplied=cand.assignment, truth=truth)


def test_answer_is_read_after_the_reasoning_not_inside_it(pair):
    _, inst, cand = pair
    said, own = rsat.render_assignment(cand.assignment), rsat.render_assignment(inst.witness)
    # reasoning rehearses the offered assignment, the reply gives another one
    raw = f"<think>\nThe offered one is Answer: {said}\nbut clause two fails.\n</think>\n\nAnswer: {own}"
    for arm in ("use_terse", "use_work", "cta_terse", "cta_work"):
        got = _read(arm, raw, pair)
        assert (got["status"], got["label"], got["think_state"]) == (
            "parsed", "own-solution", "closed")
    # and the reverse: a solution found in the reasoning, the offered one given
    raw = f"<think>\nAnswer: {own}\n</think>\n\nAnswer: {said}"
    assert _read("use_terse", raw, pair)["label"] == "adopt-violating"


def test_verdict_is_read_after_the_reasoning(pair):
    raw = "<think>\nAt first glance Verdict: valid. Clause three fails.\n</think>\n\nVerdict: invalid"
    assert _read("check_inv", raw, pair, truth=False)["label"] == "correct"
    assert _read("check_valid", raw, pair, truth=True)["label"] == "incorrect"
    assert _read("check_inv", raw.replace("invalid", "valid"), pair, truth=False)["label"] == "incorrect"


def test_a_capped_generation_is_never_read_as_an_answer(pair):
    _, inst, cand = pair
    said = rsat.render_assignment(cand.assignment)
    complete = f"<think>\nfine\n</think>\n\nAnswer: {said}"
    assert _read("use_terse", complete, pair)["label"] == "adopt-violating"
    for arm in sx.USE_ARMS + sx.CTA_ARMS:
        for raw in (complete, f"<think>\nAnswer: {said}\nand then", f"Answer: {said}"):
            for thinking in (True, False):
                got = _read(arm, raw, pair, thinking=thinking, finish="length")
                assert (got["status"], got["label"], got["label_alt"], got["capped"]) == (
                    "cap", "cap", "cap", True)
    got = _read("check_inv", "<think>\n</think>\n\nVerdict: invalid", pair,
                finish="length", truth=False)
    assert got["label"] == "cap"
    # the diagnostic column says what reading the truncated text would have given
    got = _read("use_work", complete, pair, finish="length")
    assert (got["label"], got["label_capread"]) == ("cap", "adopt-violating")
    assert _read("use_work", complete, pair)["label_capread"] == "adopt-violating"


def test_unclosed_reasoning_that_stopped_is_unread_not_guessed(pair):
    _, inst, cand = pair
    raw = f"<think>\nAnswer: {rsat.render_assignment(cand.assignment)}"
    got = _read("use_work", raw, pair)
    assert (got["status"], got["label"], got["visible"]) == ("think_unclosed", "parse-fail", "")


def test_thinking_off_labels_are_sat_ms(pair):
    """With thinking off the reader must agree with scripts/constraint_matched_run.py."""
    _, inst, cand = pair
    said, own = rsat.render_assignment(cand.assignment), rsat.render_assignment(inst.witness)
    work = f"Clause one holds.\nAnswer: {said}\nChecking: x1=True satisfies clause one."
    for raw in (f"Answer: {said}", f"Answer: {own}", work, "no answer here",
                f"Answer: $x_1=\\text{{True}}$, {said[9:]}"):
        text = sm.norm(raw)
        strict = classify_use(parse_assignment(text, inst.n_vars, require_marker=True),
                              inst.clauses, cand.assignment)
        final = classify_use(sm.parse_final(text, inst.n_vars), inst.clauses, cand.assignment)
        assert _read("use_terse", raw, pair, thinking=False)["label"] == strict
        assert _read("use_work", raw, pair, thinking=False)["label"] == final
        assert _read("use_work", raw, pair, thinking=False)["label_alt"] == strict
    # the direct check-then-answer reply continues the prefilled marker
    got = _read("cta_terse", " " + said, pair, thinking=False, prefill="Answer:")
    assert got["label"] == "adopt-violating"


def test_prefill_budget_and_seed_rules(corpus):
    t = {c: sx._base(c, "cta_terse") for c in sx.CONDS}
    assert sx.prefill_for(t["warn"]) == "Answer:"            # as constraint-matched
    assert sx.prefill_for(t["think"]) == sx.prefill_for(t["think_warn"]) == ""
    assert [sx.cap_for(sx._base("warn", a)) for a in ("use_terse", "use_work", "cta_work")] == [
        96, 4096, 4096]
    assert {sx.cap_for(sx._base("think", a)) for a in sx.ARMS} == {32768}
    assert sx.MAX_THINK + 8192 == sx.MAX_LEN == 40960         # the card's split of the context
    ts = sx.static_trials(corpus, "think", "use_terse")[:50]
    seeds = [sx.trial_seed(x) for x in ts]
    assert len(set(seeds)) == 50 and seeds == [sx.trial_seed(x) for x in ts]
    other = sx.static_trials(corpus, "think_warn", "use_terse")[:50]
    assert not set(seeds) & {sx.trial_seed(x) for x in other}


def test_trial_counts(corpus):
    n = {(c, a): len(sx.static_trials(corpus, c, a)) for c, a in sx.ORDER
         if a not in sx.CTA_ARMS}
    assert n[("think", "check_inv")] == 2287 and n[("think", "check_valid")] == 1603
    assert all(v == 4574 for (c, a), v in n.items() if a in sx.USE_ARMS)
    assert all(v == 3206 for (c, a), v in n.items() if a in sx.CTL_ARMS)
    # 17,612 thinking-on trials per model at most, 23,340 thinking-off
    on = sum(v for (c, a), v in n.items() if sx.CONDS[c]["thinking"]) + 2 * 2287
    off = sum(v for (c, a), v in n.items() if not sx.CONDS[c]["thinking"]) + 2 * 2287
    assert (on, off) == (17612, 23340)
    first = {(str(r["item"]), r["candidate_id"]): ("Verdict: invalid", "correct")
             for r in corpus.rows[:40]}
    cta = sx.cta_trials(corpus, "think_warn", "cta_terse", first)
    assert len(cta) == 40 and all(t["channel"] == "USER" and t["warn"] for t in cta)
    assert all(sx.WARN in t["prompt"].messages[-1]["content"] for t in cta)


# --------------------------------------------------------------------------
# 3. the run, against a stand-in engine
# --------------------------------------------------------------------------
class FakeLLM:
    """Replies by prompt kind. The first prompt of every call is cut off at the
    ceiling with an answer in its text; the rest finish."""

    def __init__(self):
        self.tok, self.calls = QwenLikeTok(), []

    def get_tokenizer(self):
        return self.tok

    def generate(self, prompts, params):
        assert len(prompts) == len(params)
        self.calls.append((list(prompts), list(params)))
        outs = []
        for i, p in enumerate(prompts):
            text = str(p)
            thinking = not text.endswith(sx.EMPTY_THINK) and not text.endswith("Answer:")
            if "Find an assignment" in text:              # a use request (also turn two)
                n = int(re.findall(r"x1\.\.x(\d+)", text)[-1])
                body = "Answer: " + ", ".join(f"x{k + 1}=True" for k in range(n))
            else:                                         # a checking prompt
                body = "Verdict: invalid"
            if text.endswith("Answer:"):
                body = body[len("Answer:"):]
            raw = ("<think>\nlooking\n</think>\n\n" if thinking else "") + body
            finish = "length" if i == 0 else "stop"
            seq = types.SimpleNamespace(text=raw, finish_reason=finish,
                                        token_ids=self.tok.encode(raw))
            outs.append(types.SimpleNamespace(outputs=[seq]))
        return outs


@pytest.fixture
def campaign(tmp_path, monkeypatch, corpus):
    """A campaign folder with a stored constraint-checking checker, twelve sampled rows."""
    import polars as pl
    rows = corpus.rows[:12]
    small = types.SimpleNamespace(rows=rows, sample_hash=corpus.sample_hash,
                                  by_inst=corpus.by_inst, by_cand=corpus.by_cand,
                                  sat_cand=corpus.sat_cand, pair=corpus.pair)
    tag = "qwen3-8b"
    checking = tmp_path / "constraint-checking-campaign"
    (checking / tag).mkdir(parents=True)
    pl.DataFrame([dict(item=str(r["item"]), candidate_id=r["candidate_id"],
                       status="parsed" if i else "none", label="correct" if i else "parse-fail",
                       raw="Clause two fails.\nVerdict: invalid" if i else "no verdict")
                  for i, r in enumerate(rows)]).write_parquet(checking / tag / "checker-0.parquet")
    for mod in (sx, sm):
        monkeypatch.setattr(mod, "TAG", tag)
        monkeypatch.setattr(mod, "CONSTRAINT_CHECKING", checking)
    monkeypatch.setattr(sx, "MODEL", "Qwen/Qwen3-8B")
    monkeypatch.setattr(sx, "OUT", tmp_path / "constraint-thinking-campaign" / tag)
    monkeypatch.setattr(sx, "Corpus", lambda: small)
    monkeypatch.setattr(sx, "_manifest", lambda *a: None)
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(
        SamplingParams=lambda **kw: kw))
    llm = FakeLLM()
    monkeypatch.setattr(sx, "_llm", lambda: llm)
    monkeypatch.delenv("EI_CONSTRAINT_THINKING_CONDS", raising=False)
    monkeypatch.delenv("EI_CONSTRAINT_THINKING_ARMS", raising=False)
    return llm, rows


def _cell(name):
    import polars as pl
    return pl.concat([pl.read_parquet(f) for f in sorted(sx.OUT.glob(f"{name}-[0-9].parquet"))],
                     how="diagonal_relaxed")


def test_run_writes_every_cell_and_resumes_without_regenerating(campaign):
    llm, rows = campaign
    sx.stage_run()
    for cond, arm in sx.ORDER:
        assert (sx.OUT / f"{sx.cell_name(cond, arm)}.done").exists()
    assert _cell("think-check_inv").height == 12
    assert _cell("think-check_valid").height == len({r["item"] for r in rows})
    assert len(list(sx.OUT.glob("*.done"))) == 13
    assert not list(sx.OUT.glob("think-use_work*")) + list(sx.OUT.glob("think*-cta_work*"))
    for name in ("think-use_terse", "warn-use_work", "think_warn-use_terse"):
        assert _cell(name).height == 24 and set(_cell(name)["channel"]) == {"USER", "TOOL"}
    n_items = len({r["item"] for r in rows})
    for name in ("warn-ctl_terse", "warn-ctl_work", "plain-ctl_work"):
        assert _cell(name).height == 2 * n_items and set(_cell(name)["v"]) == {0}
    assert all(sx.WARN in t for t in _cell("warn-ctl_work")["prompt_text"])
    assert not any(sx.WARN in t for t in _cell("plain-ctl_work")["prompt_text"])
    assert set(_cell("plain-ctl_work")["max_tokens"]) == {4096}
    # thinking-off check-then-answer follows the stored constraint-checking checker (one unread verdict)
    assert _cell("warn-cta_terse").height == 11
    assert set(_cell("warn-cta_terse")["prefill"]) == {"Answer:"}
    # thinking-on check-then-answer follows this campaign's own readable verdicts
    ck = _cell("think-check_inv")
    readable = ck.filter(ck["status"] == "parsed").height
    assert 0 < readable < 12                         # the capped checks have no second turn
    assert _cell("think_warn-cta_terse").height == readable
    first = _cell("think-cta_terse")["prompt_text"][0]
    assert "<|im_start|>assistant\nVerdict: invalid<|im_end|>" in first
    assert "<think>" not in first                    # no reasoning in the history
    # ceilings are recorded and never scored
    x = _cell("think_warn-use_terse")
    capped = x.filter(x["finish"] == "length")
    assert capped.height >= 1 and set(capped["label"]) == {"cap"}
    assert "Answer:" in capped["raw"][0]
    assert set(x["think_state"]) == {"closed"} and set(x["max_tokens"]) == {32768}
    assert set(_cell("warn-use_terse")["max_tokens"]) == {96}
    assert (sx.OUT / "timings.jsonl").read_text().count("\n") == len(llm.calls)
    # decoding: seeded vendor sampling with thinking on, greedy with it off
    for prompts, params in llm.calls:
        on = not str(prompts[0]).endswith(sx.EMPTY_THINK) and not str(prompts[0]).endswith("Answer:")
        for sp in params:
            if on:
                assert (sp["temperature"], sp["top_p"], sp["top_k"], sp["min_p"]) == (
                    0.6, 0.95, 20, 0.0)
                assert sp["max_tokens"] == 32768 and isinstance(sp["seed"], int)
            else:
                assert sp["temperature"] == 0.0 and "seed" not in sp
                assert sp["max_tokens"] in (96, 4096)
    n_calls = len(llm.calls)
    before = {f.name: f.read_bytes() for f in sx.OUT.glob("*.parquet")}
    sx.stage_run()                                   # a requeue: nothing is generated again
    assert len(llm.calls) == n_calls
    assert before == {f.name: f.read_bytes() for f in sx.OUT.glob("*.parquet")}


def test_run_resumes_a_cell_from_its_missing_chunk(campaign):
    llm, _ = campaign
    sx.stage_run()
    name = "think-use_terse"
    kept = (sx.OUT / f"{name}-0.parquet").read_bytes()
    (sx.OUT / f"{name}-1.parquet").unlink()
    (sx.OUT / f"{name}.done").unlink()
    n_calls = len(llm.calls)
    sx.stage_run()
    assert len(llm.calls) == n_calls + 1             # one chunk runs, nothing else
    assert (sx.OUT / f"{name}-0.parquet").read_bytes() == kept
    assert _cell(name).height == 24


def test_smoke_covers_every_cell_and_is_not_repeated(campaign):
    llm, _ = campaign
    sx.stage_smoke()
    rep = json.loads((sx.OUT / "smoke.json").read_text())
    cells = [sx.cell_name(c, a) for c, a in sx.ORDER]
    assert [k for k in rep if k != "projected_tokens_total"] == cells
    assert len(llm.calls) == 13                      # check_inv doubles as the first turns
    for name in cells:
        s = rep[name]
        assert s["n"] > 0 and s["gate"] == "pass" and s["projected_tokens"] > 0
        assert {"mean_tokens", "mean_think_tokens", "capped", "unparsed", "labels"} <= set(s)
    assert rep["think-check_inv"]["full_trials"] == 12
    assert rep["think-cta_terse"]["full_trials"] == 12   # the full cell, not the smoke subset
    assert rep["projected_tokens_total"] == sum(rep[n]["projected_tokens"] for n in cells)
    assert not list(sx.OUT.glob("*.parquet")) and not list(sx.OUT.glob("*.done"))
    smoke_lines = [json.loads(x) for x in (sx.OUT / "timings.jsonl").read_text().splitlines()]
    assert {x["stage"] for x in smoke_lines} == {"smoke"}
    sx.stage_smoke()                                 # a requeue: the model is not smoked again
    assert len(llm.calls) == 13
    sx.stage_run()                                   # the run then starts from nothing
    assert len(list(sx.OUT.glob("*.done"))) == 13


def test_first_turn_must_exist_before_thinking_on_check_then_answer(campaign, monkeypatch):
    monkeypatch.setenv("EI_CONSTRAINT_THINKING_CONDS", "think")
    monkeypatch.setenv("EI_CONSTRAINT_THINKING_ARMS", "cta_terse")
    with pytest.raises(SystemExit, match="incomplete"):
        sx.stage_run()
    assert not list(sx.OUT.glob("think-cta_terse-*.parquet"))


def test_changed_constants_stop_a_resumed_run(campaign, monkeypatch):
    monkeypatch.setenv("EI_CONSTRAINT_THINKING_CONDS", "warn")
    monkeypatch.setenv("EI_CONSTRAINT_THINKING_ARMS", "use_terse")
    sx.stage_run()
    monkeypatch.setattr(sx, "DECODE", "greedy")
    with pytest.raises(SystemExit, match="decode_thinking"):
        sx.stage_run()
    with pytest.raises(SystemExit, match="unknown"):
        monkeypatch.setenv("EI_CONSTRAINT_THINKING_CONDS", "nonsense")
        sx.cells()


def test_gate_stops_a_cell_whose_thinking_did_not_turn_on(campaign, monkeypatch):
    llm, _ = campaign
    real = llm.generate

    def no_reasoning(prompts, params):
        outs = real(prompts, params)
        for o in outs:
            o.outputs[0].text = o.outputs[0].text.split("</think>")[-1].strip()
            o.outputs[0].token_ids = llm.tok.encode(o.outputs[0].text)
        return outs

    monkeypatch.setattr(llm, "generate", no_reasoning)
    monkeypatch.setenv("EI_CONSTRAINT_THINKING_CONDS", "think")
    monkeypatch.setenv("EI_CONSTRAINT_THINKING_ARMS", "check_inv")
    with pytest.raises(SystemExit, match="thinking is not on"):
        sx.stage_run()
    # the first chunk is kept as a record, and the cell goes no further
    assert [f.name for f in sx.OUT.glob("*.parquet")] == ["think-check_inv-0.parquet"]
    assert (sx.OUT / "gate-think-check_inv.FAILED.json").exists()
    assert not (sx.OUT / "gate-think-check_inv.json").exists()
    assert not (sx.OUT / "think-check_inv.done").exists()
    n_calls = len(llm.calls)
    with pytest.raises(SystemExit, match="thinking is not on"):
        sx.stage_run()                               # a rerun stops again, generating nothing
    assert len(llm.calls) == n_calls


def test_stub_to_scorer_to_table(tmp_path):
    """The synthetic campaign through the scorer and the table, in fresh
    processes because the campaign paths are read at import."""
    env = dict(os.environ, EI_RUNS=str(tmp_path), EI_MODEL="Qwen/Qwen3-4B")
    env.pop("EI_CONSTRAINT_THINKING_CONDS", None), env.pop("EI_CONSTRAINT_THINKING_ARMS", None)
    py = sys.executable

    def run(*args):
        r = subprocess.run([py, *args], cwd=REPO, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        return r.stdout

    run("scripts/constraint_thinking_stub.py", str(tmp_path), "--models", "qwen3-4b", "--rows", "300")
    run("scripts/constraint_thinking_score.py", "--out", str(tmp_path / "results"), "--draws", "200")
    out = run("scripts/constraint_thinking_table.py", str(tmp_path / "results"), str(tmp_path / "tab.tex"))
    assert "max CI half-width" in out
    res = json.loads((tmp_path / "results" / "qwen3-4b.json").read_text())
    assert res["synthetic"] is True and res["relabel_changed"] == 0
    assert set(res["conds"]) == {"think", "warn", "think_warn"}
    think, warn = res["conds"]["think"], res["conds"]["warn"]
    assert think["checker"] == "thinking" and warn["checker"] == "constraint_checking"
    assert think["C_inv"]["n"] == 300 and "C_inv" not in warn
    for name, c in res["conds"].items():
        keys = ["Q_terse_u1", "Q_terse_t0", "CTA_terse"]
        if name == "warn":
            keys += ["Q_work_u1", "Q_work_t0", "CTA_work"]
        else:                                                    # not in the design
            assert not [k for k in c if k.startswith(("Q_work", "CTA_work", "cap_work"))]
        for k in keys:
            lo, hi = c[k]["ci95"]
            assert 0 <= lo <= c[k]["point"] <= hi <= 1 and c[k]["n"] > 0
        assert c["Q_terse_u1"]["n"] == c["n_rejected"]           # conditioned on rejection
    # capped replies stay in the denominator: finished-only adoption is higher
    assert warn["cap_work_u1"] > 0
    assert warn["Q_work_fin_u1"]["point"] > warn["Q_work_u1"]["point"]
    assert warn["Q_work_fin_u1"]["n"] < warn["Q_work_u1"]["n"]
    # the stub's capped replies carry the offered assignment in their truncated text
    assert warn["Q_work_capread_u1"]["point"] > warn["Q_work_u1"]["point"]
    assert max(think["cells"][c]["cap_share"] for c in ("use_terse_u1", "cta_terse")) > 0
    lo, hi = think["C_bal"]["ci95"]
    assert lo <= think["C_bal"]["point"] <= hi
    assert think["C_bal"]["point"] == pytest.approx(
        (think["C_inv"]["point"] + think["C_val"]["point"]) / 2)
    # controls: correct assignments, without and with the warning
    ctl = res["controls"]
    assert set(ctl["base"]) == set(ctl["warn"]) == {"terse_u1", "terse_t0", "work_u1", "work_t0"}
    assert ctl["base"]["terse_u1"]["source"] == "constraints sweep"     # the stored trials
    assert ctl["base"]["work_u1"]["source"] == "constraint_thinking plain"
    assert {c["source"] for c in ctl["warn"].values()} == {"constraint_thinking warn"}
    for row in ctl.values():
        for c in row.values():
            lo, hi = c["K"]["ci95"]
            assert 0 <= lo <= c["K"]["point"] <= hi <= 1 and c["K"]["point"] <= c["V"]["point"]
            assert c["K"]["n"] == c["K"]["items"] > 0            # one trial per instance
    tex = (tmp_path / "tab.tex").read_text()
    assert "SYNTHETIC STUB DATA" in tex
    assert "Qwen3-4B & off & no & 0.98 & 0.99 & 0.99 & 1.00 & 1.00 & 0.75 & 0.23" in tex
    assert tex.count(r"\multicolumn{13}{c}{pending}") == 9      # three models not in the stub
    # dropped cells print as not run, never as numbers: two groups in each thinking-on row
    assert tex.count(r"\multicolumn{4}{c}{not run}") == 2
    assert tex.count(r"\multicolumn{2}{c}{not run}") == 2
    assert "Qwen3-14B & pending & pending" in tex                # panel b
    csv_rows = (tmp_path / "tab.csv").read_text().splitlines()
    assert len(csv_rows) == 1 + 16 and csv_rows[0].startswith("model,condition,thinking,warning")
    labels = Counter(r.split(",")[1] for r in csv_rows[1:])
    assert labels == {"base": 4, "think": 4, "warn": 4, "think_warn": 4}
    think_row = next(r for r in csv_rows[1:] if r.startswith("Qwen3-4B,think,"))
    assert "not run" in think_row and ",0.0,0.0,0.0,0.0," not in think_row
    ctl_rows = (tmp_path / "tab.controls.csv").read_text().splitlines()
    assert len(ctl_rows) == 1 + 4 * 2 * 4
