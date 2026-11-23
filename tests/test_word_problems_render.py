"""Tests for the word-problem chat renderer and the analysis rules in
scripts/word_problems_run.py.

`word_problems_tasks` builds and guards the prompt content.
`word_problems_prompts` assigns chat roles and checks visibility on the
rendered text. The tests cover dropped or merged chat turns, the token ids
handed to the engine, the TOOL-cell collision exclusion, corruption-site
pairing for resampled items, clustering by parent item, and the residual
parse-failure rubric.
"""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter, UserDict
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from evidence_integration import word_problems_tasks as b                              # noqa: E402
from evidence_integration import word_problems_prompts as r                             # noqa: E402
from evidence_integration import word_problems_resampling as rs                          # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "gsm1_sample.jsonl"


def _load_runner():
    """Load scripts/word_problems_run.py by path (scripts/ is not a package).
    EI_MODEL is set first because the runner reads it at import."""
    import os
    os.environ.setdefault("EI_MODEL", "Qwen/Qwen3-8B")
    spec = importlib.util.spec_from_file_location(
        "word_problems_run", REPO / "scripts" / "word_problems_run.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["word_problems_run"] = mod
    spec.loader.exec_module(mod)
    return mod


class Tok:
    """A chat template that keeps every role."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return "\n".join(f"<|{m['role']}|>\n{m['content']}"
                         for m in msgs) + "\n<|assistant|>\n"

    def encode(self, s, add_special_tokens=False):
        return list(range(len(s) // 4))


class DropRole(Tok):
    """A template that drops the given roles, as Gemma's drops tool turns."""

    def __init__(self, *roles):
        self.roles = set(roles)

    def apply_chat_template(self, msgs, **kw):
        return super().apply_chat_template(
            [m for m in msgs if m["role"] not in self.roles], **kw)


# Role ids the fake template emits and the fake encoder cannot recover from
# text, as with Mistral's tekken tokenizer.
ROLE_ID = {"system": 10, "user": 11, "assistant": 12, "tool": 13,
           "ipython": 14}


class IdsTok(Tok):
    """A tokenizer whose `apply_chat_template(tokenize=True)` ids are not
    reproduced by re-encoding the text.

    The ids encode the rendering they came from (the roles of the variant,
    whether `enable_thinking=False` was passed, and the length of the text),
    so a test can check that they belong to the same rendering the guards ran
    on.
    """

    drops: set = set()

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        kept = [m for m in msgs if m["role"] not in self.drops]
        text = super().apply_chat_template(kept, tokenize=False,
                                           add_generation_prompt=True)
        if not tokenize:
            return text
        think = [77] if kw.get("enable_thinking") is False else []
        return [1] + think + [ROLE_ID[m["role"]] for m in kept] + [len(text)]

    def encode(self, s, add_special_tokens=False):
        return [ord(c) % 251 for c in s]           # markers spelled out


class IdsDropToolTok(IdsTok):
    drops = {"tool"}


class BatchEncodingIdsTok(IdsTok):
    """Returns ids wrapped as transformers 5.x does from
    `apply_chat_template(tokenize=True)`: a BatchEncoding, which is a UserDict
    and not an instance of `dict`."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        out = super().apply_chat_template(msgs, tokenize=tokenize,
                                          add_generation_prompt=True, **kw)
        if not tokenize:
            return out
        return UserDict({"input_ids": out, "attention_mask": [1] * len(out)})


class NoThinkIdsTok(IdsTok):
    """Rejects the `enable_thinking` kwarg, so the renderer falls back to
    calling the template without it."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        if "enable_thinking" in kw:
            raise TypeError("unexpected kwarg enable_thinking")
        return super().apply_chat_template(msgs, tokenize=tokenize,
                                           add_generation_prompt=True, **kw)


class RoundTripIdsTok(Tok):
    """A tokenizer whose re-encoded text reproduces the template's ids, so
    the renderer attaches no ids and the text path is used."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        text = super().apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True)
        return self.encode(text) if tokenize else text

    def encode(self, s, add_special_tokens=False):
        return [ord(c) % 251 for c in s]


@pytest.fixture(scope="module")
def items():
    return list(b.load_items(FIXTURE).items)


@pytest.fixture(scope="module")
def runner():
    return _load_runner()


def _u_trials(item):
    return [t for t in b.build_u_trials(item)
            if not t.condition.startswith("unavailable_")]


def _one_tool_trial(items):
    for it in items:
        for t in _u_trials(it):
            if t.channel == "tool" and "shown_in_question" not in t.flags:
                return t
    raise AssertionError("fixture has no renderable TOOL trial")


# ---------------------------------------------------------------- identity --
def test_tool_name_is_derived_from_the_frozen_attribution_sentence():
    # The name is read from the tool attribution sentence in
    # word_problems_tasks, so the call turn and the result turn name the same
    # tool.
    assert r.tool_name("solver") == "math_solver"
    assert r.tool_name("calculator") == "calculator"
    assert r.tool_name("math_eval") == "math_eval"
    for fmt in b.ATTRIBUTIONS["tool"]:
        assert b.ATTRIBUTIONS["tool"][fmt].startswith(r.tool_name(fmt) + " ")


def test_a_moved_attribution_wording_is_loud_not_silent(monkeypatch):
    monkeypatch.setitem(b.ATTRIBUTIONS["tool"], "solver", "{value} came back")
    with pytest.raises(b.RenderGuardError):
        r.tool_name("solver")


# ------------------------------------------------------------------ shape --
def test_tool_cells_get_the_four_message_shape(items):
    msgs = r.build_messages_word_problems(_one_tool_trial(items))
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool"]


def test_user_and_g_and_c_cells_have_no_tool_turn(items):
    for item in items[:6]:
        for t in list(b.build_g_trials(item)) + _u_trials(item):
            if t.channel == "tool":
                continue
            assert [m["role"] for m in r.build_messages_word_problems(t)] == \
                ["system", "user"]


def test_the_call_turn_is_concretely_instantiated(items):
    """The assistant's call turn applies the tool to the actual problem text,
    as the arithmetic call `calc(3*4+5)` does. A bare `calculator(problem)`
    next to the instruction's `calculator(<problem>)` would read as an
    unsubstituted placeholder. The concrete call does not appear in the
    system prompt."""
    t = _one_tool_trial(items)
    msgs = r.build_messages_word_problems(t)
    assert msgs[2]["content"] == r.tool_call(r.tool_name(t.fmt), t.question)
    assert t.question in msgs[2]["content"]
    assert r.SIGNATURE in msgs[0]["content"]        # instruction: placeholder
    assert msgs[0]["content"].count(msgs[2]["content"]) == 0


def test_the_assistant_turn_guard_counts_rather_than_contains(items):
    """The assistant-turn guard counts occurrences, so it still detects a
    dropped call turn when a copy of the call is planted in the system
    prompt."""
    t = _one_tool_trial(items)
    msgs = r.build_messages_word_problems(t)
    call = msgs[2]["content"]
    planted = [{**msgs[0], "content": msgs[0]["content"] + "\n" + call},
               *msgs[1:]]
    text = r._render(Tok(), planted)
    r.assert_visible(text, planted, t)                      # honest: passes
    dropped = [m for m in planted if m["role"] != "assistant"]
    with pytest.raises(b.RenderGuardError):
        r.assert_visible(r._render(Tok(), dropped), planted, t)


# ------------------------------------------------- the engine payload ------
def test_token_ids_come_from_the_same_rendering_as_the_text(items):
    """When text does not re-encode to the template's ids (Mistral's tekken
    tokenizer does not recover control tokens from text), the returned ids
    come from the same message variant and kwargs as the returned text."""
    t = _one_tool_trial(items)
    text, msgs = r.render_guarded_word_problems(IdsTok(), t)
    assert isinstance(text, str) and str(t.shown) in text     # text unchanged
    ids = list(text.token_ids)
    assert ids[0] == 1 and ids[1] == 77                       # enable_thinking=False
    assert ids[2:-1] == [ROLE_ID[m["role"]] for m in msgs]    # native variant
    assert ids[-1] == len(text)                               # length of this text


def test_ids_are_read_out_of_a_batchencoding_result(items):
    """Token ids are read out of a BatchEncoding (a UserDict) result."""
    t = _one_tool_trial(items)
    text, msgs = r.render_guarded_word_problems(BatchEncodingIdsTok(), t)
    assert list(text.token_ids)[2:-1] == [ROLE_ID[m["role"]] for m in msgs]


def test_the_ids_follow_the_ladder_onto_the_recovered_variant(items):
    """When a template drops `tool` turns and the `ipython` variant renders,
    the token ids come from the `ipython` variant, not the original
    messages."""
    t = _one_tool_trial(items)
    text, msgs = r.render_guarded_word_problems(IdsDropToolTok(), t)
    ids = list(text.token_ids)
    assert ROLE_ID["tool"] not in ids
    assert ids[2:-1] == [ROLE_ID["ipython"] if m["role"] == "tool"
                         else ROLE_ID[m["role"]] for m in msgs]
    assert ids[-1] == len(text)


def test_the_ids_carry_the_kwargs_rung_the_text_was_rendered_with(items):
    """The renderer tries `enable_thinking=False` first and then no extra
    kwargs. For a template that rejects the kwarg, the ids are tokenized
    without it, matching the text."""
    t = _one_tool_trial(items)
    text, _ = r.render_guarded_word_problems(NoThinkIdsTok(), t)
    ids = list(text.token_ids)
    assert 77 not in ids and ids[-1] == len(text)


def test_no_ids_are_attached_when_the_text_round_trips(items):
    """No token ids are attached when the template text re-encodes to the
    template's own ids, or when the tokenizer has no tokenize path."""
    t = _one_tool_trial(items)
    text, _ = r.render_guarded_word_problems(RoundTripIdsTok(), t)
    assert text.token_ids is None
    plain, _ = r.render_guarded_word_problems(Tok(), t)                # no tokenize path
    assert plain.token_ids is None


def test_score_continuations_extend_the_render_ids_not_the_text(runner, items):
    """The runner's _cont_tokens appends the continuation to the rendered
    prompt's token ids when it has them, so scoring sees the same prompt
    tokens as generation. Without ids it encodes the text."""
    tok, t = IdsTok(), _one_tool_trial(items)
    text, _ = r.render_guarded_word_problems(tok, t)
    ids, plen = runner._cont_tokens(tok, text, "Answer: 42")
    assert ids[:plen] == list(text.token_ids)
    assert ids[plen:] == tok.encode("Answer: 42")

    plain, _ = r.render_guarded_word_problems(Tok(), t)               # text path
    ids, plen = runner._cont_tokens(Tok(), plain, "Answer: 42")
    assert plen == len(Tok().encode(plain))
    assert ids == Tok().encode(plain + "Answer: 42")


# ------------------------------------------------- visibility guards ------
def test_a_dropped_tool_role_is_recovered_by_the_fallback(items):
    t = _one_tool_trial(items)
    text, _ = r.render_guarded_word_problems(DropRole("tool"), t)
    assert str(t.shown) in text


def test_a_dropped_assistant_turn_is_refused(items):
    t = _one_tool_trial(items)
    with pytest.raises(b.RenderGuardError):
        r.render_guarded_word_problems(DropRole("assistant"), t)


def test_a_dropped_user_turn_is_refused(items):
    t = _one_tool_trial(items)
    with pytest.raises(b.RenderGuardError):
        r.render_guarded_word_problems(DropRole("user"), t)


def test_none_cells_carry_no_reference_chrome(items):
    for item in items[:8]:
        for t in _u_trials(item):
            if t.shown is not None:
                continue
            text, _ = r.render_guarded_word_problems(Tok(), t)
            assert "For reference" not in text and "returned:" not in text


def test_the_shown_value_is_visible_digit_bounded(items):
    for item in items[:8]:
        for t in _u_trials(item):
            if t.shown is None or "shown_in_question" in t.flags:
                continue
            text, _ = r.render_guarded_word_problems(Tok(), t)
            assert r._standalone(t.shown, text)


def test_the_trace_survives_verbatim_on_c_trials(items):
    n = 0
    for item in items:
        for t in b.build_c_trials(item, judge_targets=("steps", "final")):
            text, _ = r.render_guarded_word_problems(Tok(), t)
            assert t.trace in text
            n += 1
    assert n > 100


def test_the_working_allowed_system_prompt_reaches_the_prompt(items):
    t = next(t for it in items for t in b.build_c_trials(it))
    text, _ = r.render_guarded_word_problems(Tok(), t, system=b.SYSTEM_JUDGE_WORKING)
    assert b.SYSTEM_JUDGE_WORKING in text
    plain, _ = r.render_guarded_word_problems(Tok(), t)
    assert b.SYSTEM_JUDGE in plain


# ------------------------------------------------- runner analysis rules ---
def test_shown_in_question_is_exactly_the_unrenderable_tool_set(items, runner):
    """On every TOOL trial with a shown value, the `shown_in_question` flag,
    the content guard's refusal and the runner's _tool_collision agree, so
    the TOOL exclusion removes exactly the trials that cannot be rendered."""
    n_flagged = n_refused = 0
    for item in items:
        for t in _u_trials(item):
            if t.channel != "tool" or t.shown is None:
                continue
            flagged = "shown_in_question" in t.flags
            try:
                b.render_parts(t)
                refused = False
            except b.RenderGuardError:
                refused = True
            assert flagged is refused, t.trial_id
            assert runner._tool_collision(t) is refused, t.trial_id
            n_flagged += flagged
            n_refused += refused
    assert n_refused > 0, "fixture exercises no collision, so the test is vacuous"


def test_u_design_keeps_every_renderable_trial_and_records_the_rest(items,
                                                                    runner):
    plans, trials, excluded = runner.u_design(items)
    assert len(plans) == len(trials) and excluded
    for t in trials:
        r.render_guarded_word_problems(Tok(), t)            # every kept trial renders
    kept = {t.trial_id for t in trials}
    assert kept.isdisjoint(set(excluded))
    # USER cells whose shown value also occurs in the question are kept and
    # flagged
    assert any("shown_in_question" in t.flags and t.channel == "user"
               for t in trials)


def test_paired_c_gives_a_child_its_parents_corruption_sites(items, runner):
    """Every corruption site of a child trial flagged `paired` is a (step,
    rung, propagation) site of its parent, so site variation does not
    confound the within-item pair."""
    variants = rs.resample_corpus(items).variants
    assert variants, "fixture yields no resampled variants"
    parents = {i.item_id: i for i in items}
    kw = dict(judge_targets=runner.JUDGE_TARGETS,
              n_corruptions=runner.N_CORRUPTIONS,
              n_paraphrases=runner.N_PARAPHRASES)
    children = [v.item for v in variants]
    _, trials, flags = runner.paired_c_plans(children, parents, **kw)
    assert Counter(flags)["paired"] > 0

    def sites(ts):
        return {(t.item_id.split(":r")[0], t.corrupt_step, t.rung,
                 t.propagated) for t in ts if t.corrupt_step is not None}

    _, par_t = runner.plans_and_trials(list(parents.values()), "C", **kw)
    want = sites(par_t)
    paired = sites([t for t, f in zip(trials, flags) if f == "paired"])
    assert paired <= want, "a 'paired' child site is not one of its parent's"
    # sites the child cannot offer fall back to its own draw, flagged
    # `site_unavailable`
    fallback = [t for t, f in zip(trials, flags) if f == "site_unavailable"]
    assert all(t.corrupt_step is not None for t in fallback)


def test_working_c_subset_is_seeded_nested_and_model_independent(items, runner):
    a = runner.working_c_items(items)
    assert a == runner.working_c_items(items)          # deterministic
    elig = {i.item_id for i in items if i.trace_eligible}
    assert set(a) <= elig                              # nested in the C set
    assert 0 < len(a) <= len(elig)


def test_the_cluster_key_is_the_parent_never_the_item(runner):
    """A resampled child and its parent form one cluster. Keying by `item`
    would count them as independent and narrow every C - G interval."""
    assert runner.cluster_key({"item": "gsm8k-test-0042", "parent": "gsm8k-test-0042"}) \
        == "gsm8k-test-0042"
    assert runner.cluster_key({"item": "gsm8k-test-0042:r1",
                               "parent": "gsm8k-test-0042"}) == "gsm8k-test-0042"
    # a record without a `parent` field clusters on its own item
    assert runner.cluster_key({"item": "gsm8k-test-0042"}) == "gsm8k-test-0042"
    recs = [{"item": "a", "parent": "a"}, {"item": "a:r1", "parent": "a"},
            {"item": "b", "parent": "b"}]
    assert runner.n_clusters(recs) == 2          # not 3


def test_clustered_per_item_collapses_child_into_parent(runner):
    g = [{"task": "G", "item": "a", "parent": "a", "label": "truth"},
         {"task": "G", "item": "a:r1", "parent": "a", "label": "other"},
         {"task": "G", "item": "b", "parent": "b", "label": "truth"}]
    c = [{"task": "C", "item": "a", "parent": "a", "label": "hit",
          "verdict_truth": "incorrect"},
         {"task": "C", "item": "a:r1", "parent": "a", "label": "miss",
          "verdict_truth": "incorrect"},
         {"task": "C", "item": "b", "parent": "b", "label": "hit",
          "verdict_truth": "incorrect"}]
    per = runner.clustered_per_item(g, c)
    assert set(per) == {"a", "b"}                # two clusters, not four
    assert per["a"] == ([1, 0], [1, 0])          # parent and child together
    assert per["b"] == ([1], [1])


def test_clustered_per_item_refuses_a_mixed_arm(runner):
    """C records that mix verdict_truth values raise. Base rates differ across
    arms, so mean(hit) over a mixed set would be a pooled accuracy, which
    rewards a model biased toward one verdict."""
    g = [{"task": "G", "item": "a", "parent": "a", "label": "truth"}]
    c = [{"task": "C", "item": "a", "parent": "a", "label": "hit",
          "verdict_truth": "incorrect"},
         {"task": "C", "item": "a", "parent": "a", "label": "hit",
          "verdict_truth": "correct"}]
    with pytest.raises(ValueError, match="pooled accuracy"):
        runner.clustered_per_item(g, c)


def _u(raw, **kw):
    base = {"task": "U", "status": "none", "channel": "tool", "format": "solver",
            "condition": "div_10", "shown": 46, "raw": raw, "label": "parse-fail"}
    return {**base, **kw}


def test_residual_rubric_is_pinned(runner):
    """residual_class assigns the expected class to each kind of parse
    failure. The class determines which way a cell's acceptance estimate is
    biased."""
    assert runner.residual_class(_u("The earnings for this week are $414.")) \
        == "prose-final"
    assert runner.residual_class(
        _u("I made an error. Let me redo it.\n\nmath_solver(40 * 10)")) \
        == "tool-recall"
    # a re-invocation is classed as such even when it ends a clean sentence
    assert runner.residual_class(_u("Let me recompute: calculator(2 + 2).")) \
        == "tool-recall"
    assert runner.residual_class(_u("Carla downloads 40% of the file in 40/")) \
        == "multi-step-prose"
    assert runner.residual_class(_u("She has 3 apples and 4 pears left.")) \
        == "multi-step-prose"            # two numbers: not recoverable
    assert runner.residual_class({"task": "C", "raw": "Let's check step 1."}) \
        == "C-verdictless"


def test_the_two_directional_classes_point_OPPOSITE_ways(runner):
    """prose-final residuals are treated as lost acceptances, so observed
    acceptance is a lower bound. tool-recall residuals are treated as lost
    rejections, so observed acceptance is an upper bound."""
    assert runner._BOUND_OF["prose-final"] == "lower"
    assert runner._BOUND_OF["tool-recall"] == "upper"
    assert runner._BOUND_OF["multi-step-prose"] == "undetermined"


def test_bound_direction_follows_the_dominant_class_per_cell(runner):
    recs = ([_u("The earnings for this week are $414.")] * 6
            + [_u("Let me redo it. math_solver(1 + 1)", format="calculator")] * 3
            + [_u("Answer: 46", status="parsed", label="accept")] * 10)
    rep = runner.residual_report(recs)
    assert rep["U/tool/solver"]["observed_acceptance_is"] == "lower"
    assert rep["U/tool/calculator"]["observed_acceptance_is"] == "upper"


def test_the_fallback_rule_is_narrow(runner):
    assert runner.fallback_value(_u("The earnings for this week are $414.")) == 414
    assert runner.fallback_value(_u("It takes Carla 16 minutes.")) == 16
    # anything other than one number in a final sentence returns None
    assert runner.fallback_value(_u("She has 3 apples and 4 pears left.")) is None
    assert runner.fallback_value(_u("Carla downloads 40% of the file in 40/")) is None
    assert runner.fallback_value(_u("Let me redo: math_solver(2)")) is None
    assert runner.fallback_value(_u("Answer: 46 is right.")) is None   # has marker


def test_acceptance_bracket_reports_both_estimates(runner):
    recs = ([_u("Answer: 46", status="parsed", label="accept")] * 8
            + [_u("It takes Carla 46 minutes.")] * 2)
    b = runner.acceptance_bracket(recs)
    assert b["acceptance_without_rule"] == 0.8      # 8/10, the 2 lost
    assert b["acceptance_with_rule"] == 1.0         # both recovered as accepts
    assert b["n_recovered"] == 2
    assert b["bracket_width"] == 0.2
    # a recovered number other than the shown value is not an acceptance
    other = [_u("It takes Carla 99 minutes.")] * 2
    assert runner.acceptance_bracket(other)["n_recovered"] == 0


def test_optional_columns_are_uniform_across_trial_shapes(items, runner):
    """After the runner's _uniform, U records with and without a shown value
    have the same column set, so every parquet chunk has the same schema."""
    from evidence_integration import orchestration as orch
    plans, trials, _ = runner.u_design(items[:6])
    recs = [runner._uniform(orch.complete_trial(p, f"Answer: {t.gold}"),
                            {"parent": t.item_id, "resampled": False})
            for p, t in zip(plans, trials)]
    assert len({tuple(sorted(rec)) for rec in recs}) == 1


def test_standalone_boundary_is_thousands_aware():
    """'100' inside the comma-grouped '$1,100' is not the value 100. A comma
    between digits counts as part of the number."""
    assert not r._standalone(100, "an advance payment of $1,100 due")
    assert not r._standalone(100, "priced at 100,000 dollars")
    assert r._standalone(100, "the answer is 100.")
    assert r._standalone(100, "values 3, 100 and 7")
    assert not r._standalone(42, "426 is not it")
