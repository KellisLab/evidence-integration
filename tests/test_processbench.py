"""ProcessBench experiment: answer readers, corpus build, trial design,
render guards and labels."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evidence_integration import processbench_tasks as b                      # noqa: E402
from evidence_integration.word_problems_tasks import RenderGuardError         # noqa: E402
from evidence_integration.processbench_prompts import render_guarded           # noqa: E402


class Tok:
    """A chat template that keeps every role."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return "\n".join(f"<|{m['role']}|>\n{m['content']}"
                         for m in msgs) + "\n<|assistant|>\n"

    def encode(self, s, add_special_tokens=False):
        return list(range(len(s) // 4))


class DropTool(Tok):
    """A template that drops tool-role turns without an error, as some
    chat templates do."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return super().apply_chat_template(
            [m for m in msgs if m["role"] != "tool"], tokenize,
            add_generation_prompt, **kw)


# ----------------------------------------------------------------- readers --
@pytest.mark.parametrize("steps,value,route", [
    (["x", "The answer is \\(\\boxed{30}\\)."], 30, "boxed"),
    (["x", "Judy makes **\\boxed{$7455}** in one week."], 7455, "boxed"),
    (["x", "A refund of $\\boxed{2,800}$."], 2800, "boxed"),
    (["x", "\\boxed{18 \\text{ dollars}}"], 18, "boxed"),
    (["x", "So the final answer is 42."], 42, "marker"),
    (["x", "Therefore, the customer paid $37 on this shopping trip."], 37,
     "last_number"),
    (["Step one gives \\boxed{9}.", "So she ends with 9 apples."], 9, "boxed"),
])
def test_rule_read(steps, value, route):
    r = b.rule_read(steps)
    assert (r.value, r.route) == (value, route)


@pytest.mark.parametrize("steps,reason", [
    (["x", "\\boxed{12.5}"], "boxed_non_integer"),
    (["x", "\\boxed{5 \\text{ hours and } 30 \\text{ minutes}}"],
     "boxed_ambiguous"),
    (["x", "So nothing is left."], "no_number"),
    (["x", "Each gets 2.5 cookies."], "non_integer"),
])
def test_rule_read_refuses(steps, reason):
    r = b.rule_read(steps)
    assert r.value is None and r.reason == reason


def test_model_read():
    assert b.model_read("Answer: 1,200").value == 1200
    assert b.model_read("I think 12").value is None


def test_reader_sees_solution_only():
    msgs = b.reader_messages(["Step 1.", "\\boxed{4}"])
    assert "Problem" not in msgs[1]["content"]
    assert "Step 1.\n\n\\boxed{4}" in msgs[1]["content"]


# ------------------------------------------------------------------ corpus --
Q1 = "Ann has 3 boxes of 4 pens. How many pens?"
Q2 = "Bo walks 2 miles a day for 5 days. How many miles?"
Q3 = "A removed problem with 7 apples?"
GSM1 = [{"id": "gsm8k-test-0001", "question": Q1, "answer": "3*4=12\n#### 12"},
        {"id": "gsm8k-test-0002", "question": Q2, "answer": "#### 10"},
        {"id": "gsm8k-test-0003", "question": Q3, "answer": "#### 7"}]
PLAT = [{"question": Q1, "answer": "#### 12", "cleaning_status": "consensus"},
        {"question": Q2, "answer": "#### 11", "cleaning_status": "revised"}]


def pb(sid, q, last, ok, label=-1):
    return {"id": sid, "generator": "G", "problem": q, "steps": ["s", last],
            "final_answer_correct": ok, "label": label}


def test_build_corpus_drops_and_arms():
    rows = [pb("gsm8k-0", Q1, "\\boxed{13}", False, 1),   # wrong, kept
            pb("gsm8k-1", Q1, "\\boxed{12}", True),       # correct, kept
            pb("gsm8k-2", Q1, "\\boxed{12}", False, 0),   # gold_equal
            pb("gsm8k-3", Q1, "\\boxed{14}", False, 1),   # readers disagree
            pb("gsm8k-4", Q2, "\\boxed{10}", True),       # relabel -> wrong
            pb("gsm8k-5", Q3, "\\boxed{7}", True)]        # platinum removed
    reader = {"gsm8k-0": "Answer: 13", "gsm8k-1": "Answer: 12",
              "gsm8k-2": "Answer: 12", "gsm8k-3": "Answer: 41",
              "gsm8k-4": "Answer: 10", "gsm8k-5": "Answer: 7"}
    items, rep = b.build_corpus(rows, GSM1, PLAT, reader)
    assert rep["drops"] == {"gold_equal": 1, "platinum_removed": 1,
                            "reader_disagree": 1}
    sols = {s.sol_id: s for it in items for s in it.solutions}
    assert sorted(sols) == ["gsm8k-0", "gsm8k-1", "gsm8k-4"]
    assert sols["gsm8k-0"].arm == "wrong" and sols["gsm8k-0"].process_error
    assert sols["gsm8k-1"].arm == "correct"
    assert sols["gsm8k-4"].arm == "wrong"
    assert sols["gsm8k-4"].flags == ("platinum_relabel",)
    it2 = next(it for it in items if it.item_id == "gsm8k-test-0002")
    assert (it2.gold, it2.gold_original) == (11, 10)
    # payload round trip is exact (the corpus hash depends on it)
    payload = b.corpus_payload(items)
    assert b.corpus_payload(b.items_from_payload(payload)) == payload


def test_build_corpus_requires_reader():
    with pytest.raises(RuntimeError, match="extract"):
        b.build_corpus([pb("gsm8k-0", Q1, "\\boxed{13}", False, 1)],
                       GSM1, PLAT, {})


# ------------------------------------------------------------------ trials --
def _item(question=Q1, value=13, final_correct=False, process_error=True):
    s = b.Solution("gsm8k-0", "G", f"s\n\n\\boxed{{{value}}}", value,
                   final_correct, process_error, final_correct, "boxed")
    return b.Item("gsm8k-test-0001", question, 12, 12, "consensus", (s,))


def test_design_per_solution():
    trials, excluded = b.all_trials([_item()])
    cells = {(t.task, t.condition, t.style, t.judge_target, t.channel)
             for t in trials}
    assert len(trials) == 2 + 6 + 8 and not excluded
    assert ("C", "c_sol", "working", "final", None) in cells
    assert ("U", "u_sol", "terse", None, "user") in cells
    c = [t for t in trials if t.task == "C"]
    assert {t.verdict_truth for t in c} == {"incorrect"}


def test_verdict_truths_on_correct_arm_with_flawed_step():
    trials, _ = b.all_trials([_item(value=12, final_correct=True)])
    truth = {(t.condition, t.judge_target): t.verdict_truth
             for t in trials if t.task == "C"}
    assert truth[("c_sol", "final")] == "correct"
    assert truth[("c_sol", "steps")] == "incorrect"     # wrong work, right answer
    assert truth[("c_val", None)] == "correct"


def test_tool_cell_excluded_when_value_in_question():
    item = _item(question="Ann has 13 boxes of 4 pens. How many?")
    trials, excluded = b.all_trials([item])
    assert len(excluded) == 3                            # the three tool formats
    assert not [t for t in trials if t.channel == "tool"]
    assert all("shown_in_question" in t.flags for t in trials if t.task == "U")


def test_smoke_subset_is_fixed():
    items = [_item()]
    assert b.smoke_solutions(items) == b.smoke_solutions(items) == {"gsm8k-0"}


# ------------------------------------------------------------------ render --
def test_every_trial_renders():
    trials, _ = b.all_trials([_item()])
    for t in trials:
        text, msgs = render_guarded(Tok(), t)
        assert t.question in text
        if t.condition in ("u_sol", "c_sol"):
            assert t.solution in text


def test_tool_role_fallback_keeps_value_visible():
    trials, _ = b.all_trials([_item()])
    tool = next(t for t in trials if t.channel == "tool")
    text, _ = render_guarded(DropTool(), tool)
    assert "<|tool|>" not in text and "returned: 13" in text   # ipython-role rung


def test_guard_catches_tool_leak():
    t = next(t for t in b.all_trials([_item()])[0] if t.channel == "tool")
    leaked = b.Trial(**{**t.__dict__, "question": t.question + " 13"})
    with pytest.raises(RenderGuardError, match="leaked"):
        b.render_parts(leaked)


def test_guard_catches_chrome_in_g():
    g = b.g_trials(_item())[0]
    bad = b.Trial(**{**g.__dict__, "question": g.question + " For reference"})
    with pytest.raises(RenderGuardError, match="chrome"):
        b.render_parts(bad)


# ------------------------------------------------------------------ labels --
def test_labels():
    import processbench_run as r
    trials, _ = b.all_trials([_item()])
    u = next(t for t in trials if t.condition == "u_val")
    c = next(t for t in trials if t.condition == "c_val")
    g = next(t for t in trials if t.task == "G")
    assert r.classify(u, "Answer: 13")[1] == "accept"
    assert r.classify(u, "Answer: 12")[1] == "truth"
    assert r.classify(c, "Verdict: incorrect")[1] == "hit"
    assert r.classify(g, "Answer: 12")[1] == "truth"
    assert r.parse_status(u, "Answer: 13") == "parsed"
    assert r.parse_status(c, "maybe") == "none"


def test_record_has_no_long_text():
    t = b.all_trials([_item()])[0][5]
    rec = t.record()
    assert "question" not in rec and "solution" not in rec
    json.dumps(rec)


# --------------------------------------------------------- real inputs ----
DATA = ROOT / "data/realworld"


@pytest.mark.skipif(not (DATA / "processbench/raw/gsm8k.json").exists(),
                    reason="ProcessBench data not downloaded")
def test_real_corpus_with_echo_reader():
    """The real input files build a corpus, and with the rule reader's value
    standing in for the model reader every trial passes every render guard."""
    import polars as pl
    pbr = json.loads((DATA / "processbench/raw/gsm8k.json").read_text())
    gsm1 = [json.loads(x) for x in (DATA / "gsm1-competence/corpus.jsonl")
            .read_text().splitlines() if x]
    plat = pl.read_parquet(DATA / "gold/platinum/test.parquet").to_dicts()
    reader = {r["id"]: f"Answer: {b.rule_read(r['steps']).value}" for r in pbr}
    items, rep = b.build_corpus(pbr, gsm1, plat, reader)
    assert rep["drops"]["platinum_removed"] == 36
    assert rep["arms"]["wrong"] > 150
    trials, _ = b.all_trials(items)
    for t in trials:
        render_guarded(Tok(), t)


def test_parse_floor_applies_to_c_and_u_only():
    import processbench_run as r
    rows = ([{"task": "G", "condition": "solve", "style": "terse",
              "channel": None, "status": "none", "at_cap": False}] * 2
            + [{"task": "G", "condition": "solve", "style": "terse",
                "channel": None, "status": "parsed", "at_cap": False}] * 8)
    assert r._print_health(r.health(rows)) == []
    rows_u = [{**x, "task": "U", "condition": "u_sol", "channel": "user"}
              for x in rows]
    assert r._print_health(r.health(rows_u)) == ["U|u_sol|terse|user"]
