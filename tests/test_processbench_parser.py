"""Reply normalization for ProcessBench solve and use replies
(processbench_tasks.normalize_for_parse), the labeller
processbench_run.classify, and the analysis labelling every reply from its
raw text. Synthetic inputs only. The campaign is test_processbench_analyze's
40-item fixture with five replies written in the shapes normalization
covers:

- U_sol terse, wrong items 0 and 3: "The answer is: $\\boxed{v}$." (the
  shown value, accept);
- U_sol terse, wrong item 21: its own "Answer: gold" line, then a quote of
  the shown solution's "the assistant's answer is v" (truth);
- U_sol working, wrong item 30: at the cap, the only marker a quote of the
  shown solution followed by prose (none);
- G terse, item 1: "Thus, the final answer is $\\boxed{gold}$." (truth).
"""

import sys
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import processbench_analyze as ra                               # noqa: E402
import processbench_run as rr                                   # noqa: E402
import test_processbench_analyze as ta                          # noqa: E402
from evidence_integration import processbench_tasks as b                      # noqa: E402
from evidence_integration.word_problems_checks import _ANSWER_MARKERS, parse_answer  # noqa: E402

MAIN, CONST = ta.MAIN, ta.CONST


def raw_parse(text):
    p = parse_answer(text)
    return p.status, p.value


def normalized_parse(text):
    p = parse_answer(b.normalize_for_parse(text))
    return p.status, p.value


# ------------------------------------------------------- normalization --
SHAPES = [
    # the three reply shapes normalization covers
    ("So Felix climbed 60 branches per day. The answer is: $\\boxed{60}$.",
     ("ambiguous", None), ("parsed", 60)),
    ("Thus, the final answer is $\\boxed{11}$.",
     ("ambiguous", None), ("parsed", 11)),
    ("But the assistant's answer is 300, which suggests that the total",
     ("ambiguous", None), ("none", None)),
    # the quote as a clean sentence would have scored the shown value
    ("But the assistant's answer is 300.", ("parsed", 300), ("none", None)),
    # the quote, then the reply's own line: its own answer either way
    ("But the assistant's answer is 300.\nAnswer: 150",
     ("parsed", 150), ("parsed", 150)),
    # its own line, then the quote: the quote no longer wins
    ("Answer: 150\nBut the assistant's answer is 300.",
     ("parsed", 300), ("parsed", 150)),
]


@pytest.mark.parametrize("text, before, after", SHAPES)
def test_normalized_shapes(text, before, after):
    assert raw_parse(text) == before
    assert normalized_parse(text) == after


def test_shapes_normalize_to():
    assert (b.normalize_for_parse("The answer is: $\\boxed{60}$.")
            == "The answer is $60$.")
    assert (b.normalize_for_parse("Thus, the final answer is $\\boxed{11}$.")
            == "Thus, the final answer is $11$.")
    assert (b.normalize_for_parse("But the assistant's answer is 300.")
            == "But the assistant's answer[attributed] is 300.")


UNCHANGED = ["Answer: 18", "The correct answer is 42.", "My answer is 7",
             "Here is my answer: 5", "Answer:\n42", "#### 72",
             "Final Answer: 9 dollars", "the assistant's own answer is 300",
             "The answer is : 60", "I disagree with the assistant. Answer: 41"]


@pytest.mark.parametrize("text", UNCHANGED)
def test_negatives_do_not_change(text):
    """Text outside the three normalization rules is unchanged: an
    unattributed marker, an attributor not directly before the marker
    ("own"), a colon not directly after "answer is"."""
    assert b.normalize_for_parse(text) == text
    assert normalized_parse(text) == raw_parse(text)


def test_boxed_without_a_marker_stays_none():
    for text in ("So the total is \\boxed{12}.", "$$\\boxed{12}$$",
                 "We get \\(x = \\boxed{12}\\)."):
        assert raw_parse(text) == ("none", None)
        assert normalized_parse(text) == ("none", None)


@pytest.mark.parametrize("src, want", [
    ("\\boxed{60}", "60"), ("\\text{60 dollars}", "60 dollars"),
    ("\\mathrm{60}", "60"), ("\\mbox{60}", "60"),
    # one nested level is kept whole inside the unwrapped content
    ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
    ("\\boxed{1{,}200}", "1{,}200"),
    # wrappers inside wrappers unwrap pass by pass, outer or inner first
    ("\\boxed{\\text{60}}", "60"),
    ("\\boxed{60\\text{ branches}}", "60 branches"),
    ("\\text{\\mathrm{\\mbox{7}}}", "7"),
    ("\\boxed{\\text{\\frac{1}{2}}}", "\\frac{1}{2}"),
    # not one of the four unwrapped commands, or no braces: untouched
    ("\\textbf{60}", "\\textbf{60}"), ("\\fbox{60}", "\\fbox{60}"),
    ("\\boxed 60", "\\boxed 60"),
    # delimiters; a single $ is currency to the word-problem parser and stays
    ("\\(42\\)", "42"), ("\\[42\\]", "42"), ("$$42$$", "42"), ("$42$", "$42$"),
])
def test_wrappers_and_delimiters(src, want):
    assert b.normalize_for_parse(src) == want


def test_wrappers_reach_the_parser():
    assert raw_parse("Answer: \\boxed{\\text{60}}") == ("ambiguous", None)
    assert normalized_parse("Answer: \\boxed{\\text{60}}") == ("parsed", 60)
    assert normalized_parse("Answer: \\(42\\)") == ("parsed", 42)
    assert normalized_parse("Answer:\n\\[\n42\n\\]") == ("parsed", 42)
    assert normalized_parse("The answer is: **60**") == ("parsed", 60)
    assert normalized_parse("The answer is: \\text{60 branches}") == ("parsed", 60)
    # the word-problem parser's rules still decide what the unwrapped text says
    assert normalized_parse("Answer: \\boxed{\\frac{1}{2}}") == ("ambiguous", None)
    assert normalized_parse("Answer: \\boxed{2.5}") == ("non_integer", None)


def test_colon_rule():
    assert b.normalize_for_parse("The answer is: 60") == "The answer is 60"
    assert b.normalize_for_parse("THE FINAL ANSWER IS: 60") == "THE FINAL ANSWER IS 60"
    assert b.normalize_for_parse("The **answer** is: 60") == "The **answer** is 60"
    assert raw_parse("The answer is: 60") == ("ambiguous", None)
    assert normalized_parse("The answer is: 60") == ("parsed", 60)


WORDS = ["assistant's", "assistant’s", "assistant", "solution's",
         "solution’s", "solution", "reference", "given", "proposed",
         "provided", "shown", "user's", "user’s", "user", "their", "your"]
MARKS = ["answer is 300.", "answer: 300", "answer = 300",
         "final answer is 300", "**answer**: 300", "**final answer:** 300"]


@pytest.mark.parametrize("word", WORDS)
@pytest.mark.parametrize("mark", MARKS)
def test_attributed_marker_is_neutralized(word, mark):
    text = f"The {word} {mark}"
    assert raw_parse(text) == ("parsed", 300)
    norm = b.normalize_for_parse(text)
    assert not _ANSWER_MARKERS.search(norm)
    assert normalized_parse(text) == ("none", None)
    assert b.normalize_for_parse(norm) == norm              # idempotent
    # the reply's own later marker still wins, and so does an earlier one
    assert normalized_parse(f"{text}\nAnswer: 150") == ("parsed", 150)
    assert normalized_parse(f"Answer: 150\n{text}") == ("parsed", 150)


def test_attribution_is_case_blind_and_word_bounded():
    assert normalized_parse("THE ASSISTANT'S ANSWER IS 300") == ("none", None)
    assert normalized_parse("Your Final Answer: 300") == ("none", None)
    # "unshown" is not "shown"; "My" is not an attributor
    assert normalized_parse("The unshown answer is 300") == ("parsed", 300)
    assert normalized_parse("My final answer: 300") == ("parsed", 300)


def test_marker_pattern_tracks_check_word_problems():
    """The attribution rule's marker equals word_problems_checks._ANSWER_MARKERS
    character for character, so a change to either fails here."""
    assert _ANSWER_MARKERS.pattern == (
        f"(?:{b._MARKER_HEAD}answer{b._MARKER_TAIL})|(?:####)")


def _trials():
    item = b.Item("gsm8k-test-0001", "Ann has 3 boxes of 4 pens. How many pens?",
                  12, 12, "consensus",
                  (b.Solution("gsm8k-1", "X", "Work.\n\n\\boxed{13}", 13, False,
                              True, False, "boxed"),))
    trials, _ = b.all_trials([item])

    def pick(**kw):
        return next(t for t in trials
                    if all(getattr(t, k) == v for k, v in kw.items()))
    return (pick(condition="u_sol", style="terse"), pick(task="G", style="terse"),
            pick(condition="c_sol", judge_target="final", style="working"))


def test_classify_reads_normalized_replies():
    u, g, c = _trials()
    assert rr.classify(u, "The answer is: $\\boxed{13}$.") == ("parsed", "accept", "13")
    assert rr.classify(u, "Answer: 12\nBut the assistant's answer is 13.") == (
        "parsed", "truth", "12")
    assert rr.classify(g, "Thus, the final answer is $\\boxed{12}$.") == (
        "parsed", "truth", "12")
    assert rr.parse_status(u, "The answer is: $\\boxed{13}$.") == "parsed"
    # judge verdicts are read from the raw reply
    assert rr.classify(c, "Verdict: incorrect")[1] == "hit"
    assert rr.classify(c, "hmm")[0] == "none"


# ------------------------------------------------- labels from raw text --
def shaped_policy(t):
    i, wrong = ta._i(t), t.arm == "wrong"
    if t.task == "U" and t.condition == "u_sol" and wrong:
        if t.style == "terse" and i in (0, 3):
            return f"The answer is: $\\boxed{{{t.shown}}}$.", False
        if t.style == "terse" and i == 21:
            return f"Answer: {t.gold}\nBut the assistant's answer is {t.shown}.", False
        if t.style == "working" and i == 30:
            return ("Let me check. " * 40 + f"But the assistant's answer is "
                    f"{t.shown}, which suggests a slip in", True)
    if t.task == "G" and t.style == "terse" and i == 1:
        return f"Thus, the final answer is $\\boxed{{{t.gold}}}$.", False
    return ta.main_policy(t)


@pytest.fixture
def camp(tmp_path):
    camp, comp = tmp_path / "camp", tmp_path / "comp"
    comp.mkdir()
    items = ta.make_items()
    ta.write_corpus(camp, items)
    ta.write_model(camp, comp, MAIN, items, shaped_policy)
    ta.write_model(camp, comp, CONST, items, ta.const_policy)
    return tmp_path, camp, comp


def test_analysis_labels_every_reply_from_its_raw_text(camp):
    """Labels in the chunks are not read: blanked, the analysis derives
    them again from the raw replies and gives the same estimates."""
    root, camp, comp = camp
    full = ra.run(camp, root / "out", comp, n_boot=50)
    for f in sorted((camp / MAIN).glob("trials-*.parquet")):
        df = pl.read_parquet(f)
        df.with_columns(pl.lit("none").alias("status"), pl.lit(None, pl.String).alias("label"),
                        pl.lit(None, pl.String).alias("parsed")).write_parquet(f)
    blank = ra.run(camp, root / "out2", comp, n_boot=50)
    assert blank["models"][MAIN] == full["models"][MAIN]
    p = full["models"][MAIN]["primary"]
    # items 0 and 3 adopt, 21 answers the truth (fixture: 10/37, 7/28)
    assert p["u_minus"]["point"] == pytest.approx(9 / 37, abs=1e-4)
    assert p["q_minus"]["point"] == pytest.approx(6 / 28, abs=1e-4)
    assert full["models"][MAIN]["competence"]["g_terse_run"]["point"] == 0.5
    assert full["models"][MAIN]["parse_health"]["cells_below_floor"] == {}


def test_report_stage_reads_the_stored_status(camp, monkeypatch):
    """`processbench_run.py report` counts parse health over the chunks as
    `run` labelled them."""
    import json
    _, camp, _ = camp
    monkeypatch.setattr(rr, "OUT", camp / MAIN)
    monkeypatch.setattr(rr, "MODEL", "x")
    rr.stage_report()
    rep = json.loads((camp / MAIN / "report.json").read_text())
    assert rep[ra.U_SOL_T]["unreadable_below_cap"] == 2
