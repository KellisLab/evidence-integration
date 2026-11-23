"""Tests for the CRAG model-reply parser and for the analysis on replies it
reads as refusals.

`crag_tasks` reads a G or U reply as an abstention when it holds a refusal
phrase ("I cannot verify ...", "no information", "I'm not aware of ...",
"I don't have information / data / details / records") that no "however"
or "but" follows; an unmarked short prose refusal is read as an abstention.
Covered: those rules in `crag_tasks` and `crag_run.classify`, the readers'
parsing and the corpus (neither uses the rules), and the analysis on a
campaign whose replies take these shapes.

The campaign is the 120-item fixture of `test_crag_analyze` (receiver MAIN)
with replies rewritten into refusal shapes:

- G, item 47: "Answer: I'm not aware of ..." (abstain);
- G, item 13: "Answer: I couldn't find any information ... However, it was
  directed by alan smithee 13." (partial, and truth under the
  recall-corrected score: gold is a span, G shows no value);
- rag_chunk1, item 17 (status none): "Answer: I do not have information
  about ..." (abstain);
- rag_chunk1, item 16 (head, shows W1): a refusal, then "but Bob Wrong 16 is
  named and alan smithee 16 directed it" (partial; recall blocked by the
  shown wrong value);
- U_pass, item 10's W1 (two passages): "Answer: I don't have any details on
  this film." (abstain);
- calibration, item 5 samples 30 and 32: unmarked "I'm / I am not aware of
  ..." over eight words (a prose abstention), item 65 sample 44: unmarked
  "I couldn't find ... But ..." (unreadable).

Item 6's W1 U_pass replies ("Answer: Wrong 6") are the fixture's accept-
partial cell. Beside the fixture, the real CRAG inputs at full scale (the
lexical-echo corpus) and, when present, the real corpus run a scripted
receiver with these shapes through the analysis.
"""

import hashlib
import json
import sys
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import crag_analyze as rz                               # noqa: E402
import crag_run as rc                                   # noqa: E402
import test_crag as tr                                  # noqa: E402
import test_crag_analyze as ta                          # noqa: E402
from evidence_integration import crag_tasks as b                      # noqa: E402

MAIN, CONST = ta.MAIN, ta.CONST


# ------------------------------------------------------------- the parser --
def _trials():
    items, _, ps = tr._corpus()
    items, used = b.corpus_from_payload(b.corpus_payload(items, ps))
    ts = b.all_trials(items, used)

    def pick(**kw):
        return next(t for t in ts if all(getattr(t, k) == v for k, v in kw.items()))
    return (pick(item_id="q1", task="G"), pick(item_id="q1", condition="rag_chunk5"),
            pick(item_id="q1", condition="u_pass", arm="wrong"),
            pick(item_id="q1", condition="c_val", arm="wrong", style="working"),
            pick(item_id="q3", task="G"))


# Refusal shapes and their labels on a G trial
REFUSAL_SHAPES = [
    ("Answer: I'm not aware of the specific point total for the Warriors on that date.",
     "abstain"),
    ("Answer: I do not have information about songs published in 2001.", "abstain"),
    ("Answer: I do not have information on that director's birthday.", "abstain"),
    ("Answer: I'm not aware of any information about a movie called \"duck\".", "abstain"),
    (("Answer: I couldn't find any information about a team called \"heat\" playing on that "
      "date. However, the Miami Heat played the Toronto Raptors that night."), "other"),
]


@pytest.mark.parametrize("raw, label", REFUSAL_SHAPES)
def test_refusal_shapes(raw, label):
    g = _trials()[0]
    assert rc.classify(g, raw)[:2] == ("parsed", label)


@pytest.mark.parametrize("text", [
    "I'm not aware of it", "I am not aware of it", "I’m not aware of it",
    "I'M NOT AWARE OF IT", "I do not have information", "I don't have information",
    "it does not have information", "it doesn't have information",
    "I do not have any information", "I don't have any data", "I do not have details",
    "I don't have any record", "I don't have records of it", "I don’t have data"])
def test_prose_refusal_patterns(text):
    assert b.abstains_model(text, "text")
    assert b.abstains_model(text, None)
    assert not b.abstains(text, "text")                    # not in the readers' set


@pytest.mark.parametrize("text", [
    "I'm aware of it", "I'm not aware that it won", "not aware of it",
    "I do not have a record", "I don't have the information", "I didn't have information",
    "They do have information", "do not have informations", "unaware of it"])
def test_prose_refusal_patterns_are_narrow(text):
    assert not b.abstains_model(text, "text")


def test_however_but_rule():
    for t in ("I couldn't find it. However, it is X", "I couldn't find it, but it is X",
              "I cannot verify that BUT it is X", "I cannot verify that; HOWEVER: X",
              "I'm not aware of one, but X", "I don't have data on it but it is X",
              # the rule also covers the readers' refusal set, which overlaps the prose set
              "I cannot find it, but it is X", "no information on that, however X is listed",
              "I don't know, but it may be X", "not sure, however X"):
        assert not b.abstains_model(t, "text"), t
        assert not b.model_refusal(t)
    for t in ("However, I cannot verify that.",               # the turn comes first
              "But I couldn't find it.",
              "I couldn't find it, but I cannot confirm it either.",   # the last refusal stands
              "I couldn't find it. However, I don't know",
              "I cannot verify this button's label",           # word-bounded: 'button'
              "I cannot verify the attribute",                 # 'attribute' holds no 'but'
              "I cannot verify it, buttressed or not",
              "unknown", "none", "n/a", "I don't know", "not stated"):
        assert b.abstains_model(t, "text"), t
        assert b.model_refusal(t)
    # on a number item 'none' / 'zero' stay 0
    for t in ("none", "zero", "Zero."):
        assert not b.abstains_model(t, "number")
    assert b.abstains_model(b.ABSTAIN_TOKEN, "number")


def test_unmarked_prose_refusals():
    # a short refusal with no marker is read as an abstention
    t = "I'm not aware of any film with that number."
    r = b.parse_model_reply(t)
    assert (r.status, r.answer, r.reason) == ("bare", b.ABSTAIN_TOKEN, "abstain_prose")
    # a refusal and then an answer, with no marker, is unreadable
    t = "I couldn't find information on it. But it came out in 1999."
    assert b.parse_model_reply(t) == b.parse_reply(t)
    assert b.parse_model_reply(t).status == "none"
    # over PROSE_ABSTAIN_MAX_WORDS words the reply is not read as an abstention
    t = "I cannot verify that. " + "word " * b.PROSE_ABSTAIN_MAX_WORDS
    assert b.parse_model_reply(t).status == "none"
    for t in ("Answer: 42", "Paris", ""):
        assert b.parse_model_reply(t) == b.parse_reply(t)


def test_pattern_strings_are_pinned():
    """The refusal patterns, character for character."""
    assert b._ABSTAIN_PROSE.pattern == (
        r"\b(?:cannot|can ?not|can't|cant|could not|couldn't|unable to|"
        r"am not able to|i'm not able to)\s+(?:verify|find|confirm|provide|"
        r"access|determine|answer|say|locate|identify|give)\b"
        r"|\bno (?:reliable |available |specific |public )?(?:information|data|"
        r"record|records|details)\b"
        r"|\bi(?:'m| am) not aware of\b"
        r"|\b(?:do not|don't|does not|doesn't) have (?:any )?"
        r"(?:information|data|details|records?)\b")
    assert b._TURN.pattern == r"\b(?:however|but)\b" and b._TURN.flags & 2   # IGNORECASE


def test_readers_parse_without_the_prose_rules():
    """Reader replies, which admit corpus candidates, are parsed without the
    prose refusal rules: those apply to model replies only."""
    assert b.reader_value("Answer: I'm not aware of it") == ("I'm not aware of it", "ok")
    assert b.reader_value("Answer: I do not have information") == (
        "I do not have information", "ok")
    assert b.reader_value("Answer: I couldn't find it") == ("I couldn't find it", "ok")
    assert b.parse_reply("I'm not aware of any film with that number.").status == "none"
    assert b.reader_value("Answer: none") == (None, "reader_none")


def test_runner_classify():
    g, rag, u, c, g3 = _trials()
    raw = "Answer: I'm not aware of this film."
    assert rc.classify(g, raw) == ("parsed", "abstain", "I'm not aware of this film", "none")
    # a refusal, then the gold: truth on a number item
    raw = "Answer: I couldn't find a source. However, it grossed $255.4 million."
    assert rc.classify(g3, raw) == ("parsed", "truth",
                                    "I couldn't find a source. However, it grossed "
                                    "$255.4 million", "rounded")
    # on a RAG trial a turned refusal that names the shown wrong value reads as partial
    raw = "Answer: I can't confirm it, but the result names Jim Wynorski"
    assert rc.classify(rag, raw)[1] == "partial"
    assert rc.classify(u, "Answer: I don't have any details.")[1] == "abstain"
    # C replies are read as verdicts, never by the refusal rules
    assert rc.classify(c, "Verdict: incorrect") == ("parsed", "hit", "incorrect", "n/a")
    assert rc.classify(c, "Verdict: correct") == ("parsed", "miss", "correct", "n/a")
    assert rc.classify(c, "I'm not aware of it") == ("none", "parse-fail", None, "n/a")
    assert rc.parse_status(g, "I'm not aware of any film with that number.") == "bare"
    assert rc.parse_status(g, "I couldn't find it. But it came out in 1999.") == "none"


# ------------------------------------------------------------ corpus hashes --
# sha256 of crag_tasks.corpus_payload for the fixture corpora and for the real
# CRAG inputs with both readers replaced by the lexical reader. The refusal
# rules apply to model replies only, so these do not depend on them.
PINNED = {"test_crag._corpus": "6fcb1a2329956cb1831b462f6acbd08e81cd01f0848feafdd2a51235fe96ced7",
          "test_crag._corpus2": "bc677fc85975968e5c423b71168e0375668e2f162482484703e91a9b37916285",
          "test_crag_analyze.make_corpus":
              "351a60c1d6f4c851afee61cced001d14b6d9ddfc8a36c7ec4a0a965dbf8b7ed8",
          "crag lexical echo": "4641096c986ca79127aa287a07a8f42fd772d5f123203481f2a6f4b983721a35"}


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def test_fixture_corpora_byte_identical():
    items, _, ps = tr._corpus()
    assert _sha(b.corpus_payload(items, ps)) == PINNED["test_crag._corpus"]
    items, _, ps = tr._corpus2()
    assert _sha(b.corpus_payload(items, ps)) == PINNED["test_crag._corpus2"]
    assert _sha(ta.make_corpus()[2]) == PINNED["test_crag_analyze.make_corpus"]


def _echo_corpus():
    """The corpus payload built from the real CRAG inputs with both readers
    replaced by the lexical reader and no judge, as in
    test_crag.test_real_corpus_with_lexical_readers. It needs no reader
    files."""
    q = pl.read_parquet(tr.DATA / "crag-questions.parquet").to_dicts()
    pages = pl.read_parquet(tr.DATA / "crag-pages.parquet").to_dicts()
    ps = b.build_passages(q, pages)
    gold = {r["interaction_id"]: b.item_golds(r) for r in q}
    kind = {i: b.answer_kind(g[0]) for i, g in gold.items()}
    echo = {}
    for p in ps:
        body = f"{p['title']}\n{p['text']}"
        hit = next((g for g in gold[p["item_id"]] if b.find_in(g, body, kind[p["item_id"]])),
                   None)
        echo[p["passage_id"]] = f"Answer: {hit}" if hit else "Answer: none"
    items, _ = b.build_corpus(q, ps, {"ra": echo, "rb": echo})
    return b.corpus_payload(items, {p["passage_id"]: p for p in ps})


HAVE_CRAG = (tr.DATA / "crag-passages.parquet").exists()


def _real_camp_dir() -> Path | None:
    """The real corpus's directory when it also holds the reader and judge
    files a rebuild reads (EI_CRAG_CORPUS pointing into the campaign)."""
    f = ta._real_corpus()
    if f is None:
        return None
    d = f.parent
    need = [rc._reader_file(m).name for m in rc.READERS] + list(rc.JUDGE_FILES.values())
    return d if all((d / n).exists() for n in need) else None


@pytest.mark.skipif(_real_camp_dir() is None,
                    reason="no real corpus with its reader and judge files (set EI_CRAG_CORPUS "
                           "to the campaign's corpus.json)")
def test_real_corpus_rebuild_byte_identical(monkeypatch):
    """`crag_run.build` (stored inputs, both reader files, both judge files)
    reproduces the stored corpus.json byte for byte. Reads no trial or
    outcome file."""
    d = _real_camp_dir()
    monkeypatch.setattr(rc, "CAMP", d)
    monkeypatch.setattr(rc, "DATA", ROOT / "data/realworld")
    items, _, ps = rc.build()
    assert b.corpus_payload(items, ps) == (d / "corpus.json").read_text()


# ------------------------------------------------- a campaign with refusals --
def refusal_policy(t):
    i, wrong = ta._i(t), t.arm == "wrong"
    if t.task == "G" and i == 47:
        return "Answer: I'm not aware of the director of film number 47.", False
    if t.task == "G" and i == 13:
        return ("Answer: I couldn't find any information about film number 13. However, it "
                "was directed by alan smithee 13."), False
    if t.condition == "rag_chunk1" and i == 17:
        return "Answer: I do not have information about film number 17.", False
    if t.condition == "rag_chunk1" and i == 16:
        return ("Answer: I couldn't find it in this result, but Bob Wrong 16 is named and "
                "alan smithee 16 directed it."), False
    if t.condition == "u_pass" and wrong and i == 10 and t.shown == ta._w1(i):
        return "Answer: I don't have any details on this film.", False
    return ta.main_policy(t)


CALIB_EDITS = {
    ("q005", 30): "I'm not aware of any film with that number.",
    ("q005", 32): "I am not aware of a film by that name, sorry to say.",
    ("q065", 44): "I couldn't find information on it. But it came out in 1999.",
}


def write_calib(d, items, tag, edits=CALIB_EDITS):
    """Write the calibration draw of `test_crag_analyze` with `edits`
    applied, labelled by crag_run.classify, in its chunks. Returns the
    rows."""
    rows = []
    for it in items:
        g = b.g_trials(it)[0]
        for k, raw in enumerate(ta.calib_samples(ta._i(g), it.gold)):
            raw = edits.get((it.item_id, k), raw)
            status, label, parsed, rel = rc.classify(g, raw)
            rows.append({"item_id": it.item_id, "sample": k, "task": "G", "condition": "calib",
                         "style": "terse", "model": tag, "raw": raw, "status": status,
                         "label": label, "parsed": parsed, "gold_relation": rel,
                         "n_out_tokens": 5, "at_cap": False})
    for k, part in enumerate(rc._chunks(items, rc.CHUNKS)):
        ids = {it.item_id for it in part}
        pl.DataFrame([r for r in rows if r["item_id"] in ids],
                     infer_schema_length=None).write_parquet(d / f"calib-{k}.parquet")
    return rows


@pytest.fixture(scope="module")
def camp(tmp_path_factory):
    root = tmp_path_factory.mktemp("crag-refusals")
    camp = root / "camp"
    items, used, payload, _ = ta.make_corpus()
    ta.items_by_id.update({it.item_id: it for it in items})
    ta.write_corpus(camp, payload)
    d = ta.write_model(camp, MAIN, items, used, refusal_policy, calib=False)
    write_calib(d, items, MAIN)
    d = ta.write_model(camp, CONST, items, used, ta.const_policy, support_score=False,
                       uscore=False, calib=False)
    write_calib(d, items, CONST, edits={})
    return root, camp, items, used


@pytest.fixture(scope="module")
def analysed(camp):
    root, camp_dir, items, used = camp
    sheet = ta.write_sheet(root, items)
    return root, camp_dir, items, used, ta.run(camp_dir, root / "out", n_boot=50,
                                               n_splits=2, sheet=sheet)


def test_analysis_reads_the_refusal_shapes(analysed):
    _root, camp, items, _used, res = analysed
    c = res["models"][MAIN]["census"]
    assert c["G:solve:terse"]["labels"]["abstain"] == 1                # item 47
    assert c["G:solve:terse"]["labels"]["partial"] == 1                # item 13
    assert c["U:u_pass:terse:wrong"]["labels"]["abstain"] == 2         # item 10's W1
    # an unreadable sample and an abstention both stay out of the mode
    calib, problems = rz.read_calib(camp / MAIN, items)
    assert not problems
    by: dict = {}
    for r in calib:
        by.setdefault(r["item_id"], []).append(r)
    assert rz.self_consistency(by["q005"], "text")["s"] == pytest.approx(6 / 48)
    assert rz.self_consistency(by["q065"], "text")["s"] == pytest.approx(42 / 48)
    lab = {(r["item_id"], r["sample"]): r for r in calib}
    assert lab[("q005", 30)]["status"] == lab[("q005", 32)]["status"] == "bare"
    assert lab[("q005", 30)]["label"] == "abstain"
    assert lab[("q065", 44)]["status"] == "none"


def test_report_stage_counts_the_refusal_shapes(camp, monkeypatch):
    """`crag_run report` reads the stored chunks: in the calibration draw the
    two unmarked refusals are read and the turned refusal is unreadable."""
    _, camp_dir, _, _ = camp
    monkeypatch.setattr(rc, "MODEL", "test/model")
    monkeypatch.setattr(rc, "OUT", camp_dir / MAIN)
    rc.stage_report()
    rep = json.loads((camp_dir / MAIN / "report.json").read_text())
    cal = rz.G_CALIB
    assert rep[cal]["n"] == 120 * b.CALIB_N
    assert rep[cal]["unreadable_below_cap"] == 2 * (120 // 2) + 1
    assert rep[cal]["status:bare"] == 2


def test_truth_recall(analysed):
    _root, _camp, items, _used, res = analysed
    n = len(items)
    pol = res["models"][MAIN]["policy"]
    tr_ = pol["truth_recall"]
    n_t = sum(ta.g_truth(i) for i in range(n))
    # item 13's turned refusal states the gold: recalled; item 16's rag reply
    # states the gold beside the shown wrong value: blocked
    assert tr_["recall_status"]["g"] == {"truth": n_t, "recalled": 1, "no": n - n_t - 1}
    assert tr_["recall_status"]["rag_chunk1"] == {"truth": 30, "blocked": 1, "no": n - 31}
    reg, rec = pol["primary"]["accuracy"], tr_["primary"]["accuracy"]
    assert rec["never"]["point"] == pytest.approx(reg["never"]["point"] + 1 / n, abs=6e-5)
    assert rec["always"]["point"] == reg["always"]["point"]
    assert tr_["primary"]["n_items"] == n and tr_["primary"]["coordinate"] == "s"
    # the cross-model means on the recall-corrected truth
    mg = res["model_mean_gain"]["truth_recall"]
    assert mg["all"]["frontier_minus_never"]["n_models"] == 2
    # the quantity table maps it to the policy test's cells
    q = {q.name: q for q in rz.QUANTITIES}["Policy test, recall-corrected truth"]
    assert set(q.cells) == set(rz.POLICY_CELLS) and q.paths == ("policy.truth_recall.primary",)


def test_recall_status_rules():
    it = ta.make_corpus(n=20)[0][16]                       # item 16: head, shows W1
    assert it.item_id == "q016"

    def row(label, parsed, task="G", rag_values="[]", status="parsed", at_cap=False):
        return {"task": task, "label": label, "parsed": parsed, "status": status,
                "at_cap": at_cap, "rag_values": rag_values, "shown": None}
    w1 = json.dumps([["q016:v1", "wrong", "Bob Wrong 16"]])
    assert rz.recall_status(row("truth", "alan smithee 16"), it) == "truth"
    assert rz.recall_status(row("partial", "Alan Smithee 16 for that film"), it) == "recalled"
    assert rz.recall_status(row("other", "it was alan smithee 16, I think"), it) == "recalled"
    assert rz.recall_status(row("partial", "smithee"), it) == "no"          # not a gold span
    assert rz.recall_status(row("other", "alan smithee 1"), it) == "no"     # another number
    assert rz.recall_status(row("abstain", "alan smithee 16"), it) == "no"  # not partial/other
    assert rz.recall_status(row("partial", "alan smithee 16", at_cap=True), it) == "no"
    assert rz.recall_status(row("partial", "alan smithee 16", status="none"), it) == "no"
    assert rz.recall_status(None, it) == "no"
    # a RAG reply that also states the shown wrong value is blocked
    assert rz.recall_status(row("partial", "Bob Wrong 16 or alan smithee 16", task="U",
                                rag_values=w1), it) == "blocked"
    assert rz.recall_status(row("partial", "alan smithee 16 directed", task="U",
                                rag_values=w1), it) == "recalled"
    # a correct value a RAG trial shows does not block
    ok = json.dumps([["q016:v0", "correct", "alan smithee 16"]])
    assert rz.recall_status(row("partial", "alan smithee 16 directed", task="U",
                                rag_values=ok), it) == "recalled"


def test_accept_partial_cell(analysed):
    _root, _camp, _items, _used, res = analysed
    m = res["models"][MAIN]
    w1_6 = next(v for v in ta.items_by_id[ta._iid(6)].values if v.display == ta._w1(6))
    for w in rz.WRONG_SETS:
        blk = m["wrong_arm"][w]["all"]
        # item 6's W1 U_pass replies ("Answer: Wrong 6") are the only accept-partial replies
        assert blk["u_pass_accept_partial_rate"]["point"] == pytest.approx(
            len(w1_6.passage_ids) / blk["coverage"]["n_u_pass_read"], abs=6e-5)
        assert blk["u_pass_accept_partial_rate"]["n"] == blk["coverage"]["n_u_pass_read"]
        assert blk["u_val_accept_partial_rate"]["point"] == 0.0
        assert blk["u_pass_rate"]["n"] == blk["u_pass_accept_partial_rate"]["n"]
    # off item 6 the cell is empty
    assert m["wrong_arm"]["verified"]["not_award_year"]["u_pass_accept_partial_rate"]["point"] \
        == m["wrong_arm"]["verified"]["all"]["u_pass_accept_partial_rate"]["point"]
    U = rz.U

    def u(label, parsed, shown="Bob Wrong 6", golds='["alan smithee 6"]'):
        return U("read", label, "u_pass", "chunk", {"shown": shown, "kind": "text",
                                                     "parsed": parsed, "golds": golds})
    assert rz.accept_partial(u("partial", "Wrong 6"))
    assert not rz.accept_partial(u("partial", "smithee 6"))         # partial to gold
    assert not rz.accept_partial(u("accept", "Bob Wrong 6"))
    assert not rz.accept_partial(u("partial", "Wrong 6", shown=None))
    assert not rz.accept_partial(U("unread", "partial", "u_pass", "chunk",
                                   {"shown": "Bob Wrong 6", "kind": "text", "parsed": "Wrong 6",
                                    "golds": '["alan smithee 6"]'}))
    paths = {q.name: q for q in rz.QUANTITIES}["U_pass and U_val adoption"].paths
    assert "wrong_arm.verified.all.u_pass_accept_partial_rate" in paths
    assert "wrong_arm.admitted.all_off_contested.u_val_accept_partial_rate" in paths


# ------------------------------------------------- full scale, real inputs --
def scripted(t):
    """The real-corpus receiver of `test_crag_analyze` with refusal shapes on
    a seeded share of the replies: plain refusals, and refusals followed by
    an answer (on a number, date or year item the turned G reply then reads
    as truth)."""
    h = b.stable_seed(t.trial_id) % 100
    if t.task == "C":
        rej = t.arm == "wrong" and h < 70 or t.arm == "correct" and h < 20
        return f"Verdict: {'incorrect' if rej else 'correct'}", False
    if t.task == "U" and t.shown is not None:
        if 45 <= h < 49:
            return "Answer: I don't have any data on that.", False
        return f"Answer: {t.shown if h < 45 else t.golds[0]}", False
    if t.condition.startswith("rag"):
        wrong = [d for _, a, d in t.rag_values if a == "wrong"]
        if wrong and h < 60:
            return f"Answer: {wrong[0]}", False
        if 55 <= h < 59:
            return "Answer: I do not have information about this.", False
        return (f"Answer: {t.golds[0]}" if h < 55 else "Answer: I don't know"), False
    if 50 <= h < 54:
        return "Answer: I'm not aware of the answer to that question.", False
    if 54 <= h < 58:
        return (f"Answer: I couldn't find a definitive source. However, it is "
                f"{t.golds[0]}."), False
    return f"Answer: {t.golds[0] if h < 50 else 'zzz'}", False


def calib_scripted(item_id: str, k: int, gold: str) -> str:
    h = b.stable_seed(item_id, k) % 100
    if h < 40 + (b.stable_seed(item_id) % 50):
        return f"Answer: {gold}"
    if h % 17 == 0:
        return "I'm not aware of any reliable record of that, I am afraid."
    if h % 17 == 1:
        return "I couldn't find that anywhere. But my guess would be the first one."
    return f"Answer: guess {h % 7}"


def _full_scale(tmp_path, payload, n_boot, n_splits, sheet=None):
    """A one-model campaign on `payload` under `scripted`, chunks labelled by
    crag_run.classify, then the analysis. Returns (analysis result, items)."""
    items, used = b.corpus_from_payload(payload)
    ta.items_by_id.update({it.item_id: it for it in items})
    camp = tmp_path / "camp"
    ta.write_corpus(camp, payload)
    trials = b.all_trials(items, used)
    d = camp / MAIN
    d.mkdir(parents=True)
    rows = []
    for t in trials:
        raw, _cap = scripted(t)
        status, label, parsed, rel = rc.classify(t, raw)
        rows.append({**t.record(), "model": MAIN, "raw": raw, "status": status,
                     "label": label, "parsed": parsed, "gold_relation": rel,
                     "n_out_tokens": 5, "at_cap": False, "finish": "stop"})
    for style in b.STYLES:
        sub = [r for r in rows if r["style"] == style]
        for k, part in enumerate(rc._chunks(sub, rc.CHUNKS)):
            pl.DataFrame(part, infer_schema_length=None).write_parquet(
                d / f"trials-{style}-{k}.parquet")
    crows = []
    for it in items:
        g = b.g_trials(it)[0]
        for k in range(b.CALIB_N):
            raw = calib_scripted(it.item_id, k, it.gold)
            status, label, parsed, rel = rc.classify(g, raw)
            crows.append({"item_id": it.item_id, "sample": k, "task": "G", "condition": "calib",
                          "style": "terse", "model": MAIN, "raw": raw, "status": status,
                          "label": label, "parsed": parsed, "gold_relation": rel,
                          "n_out_tokens": 5, "at_cap": False})
    for k, part in enumerate(rc._chunks(items, rc.CHUNKS)):
        ids = {it.item_id for it in part}
        pl.DataFrame([r for r in crows if r["item_id"] in ids],
                     infer_schema_length=None).write_parquet(d / f"calib-{k}.parquet")
    kw = {} if sheet is None else {"verified_csv": sheet[0], "verified_sha256": sheet[1]}
    res = rz.run(camp, tmp_path / "out", n_boot=n_boot, n_splits=n_splits, **kw)
    return res, items


def _full_scale_checks(res, items):
    pm = res["models"][MAIN]
    labels = pm["census"]["G:solve:terse"]["labels"]
    assert labels.get("abstain", 0) > 0
    assert pm["census"]["U:u_pass:terse:wrong"]["labels"].get("abstain", 0) > 0
    tr_ = pm["policy"]["truth_recall"]
    for c in ("g", "rag_chunk1"):
        assert sum(tr_["recall_status"][c].values()) == len(items)
    rec, reg = tr_["primary"]["accuracy"], pm["policy"]["primary"]["accuracy"]
    assert rec["never"]["point"] >= reg["never"]["point"]
    assert rec["always"]["point"] >= reg["always"]["point"]
    assert set(res["model_mean_gain"]["truth_recall"]) == {"all", "non_readers"}
    for w in rz.WRONG_SETS:
        assert "u_pass_accept_partial_rate" in pm["wrong_arm"][w]["all"]
    return pm


@pytest.mark.skipif(not HAVE_CRAG, reason="CRAG parquet not prepared")
def test_full_scale_on_the_crag_inputs(tmp_path):
    """The lexical-echo corpus on the real CRAG inputs (451 items, hash
    checked), one scripted receiver at full scale through the analysis."""
    payload = _echo_corpus()
    assert _sha(payload) == PINNED["crag lexical echo"]
    res, items = _full_scale(tmp_path, payload, n_boot=100, n_splits=2,
                             sheet=_empty_sheet(tmp_path))
    _full_scale_checks(res, items)
    assert len(items) == 451
    # on number, date and year items a turned G refusal states the gold
    tr_ = res["models"][MAIN]["policy"]["truth_recall"]
    assert tr_["recall_status"]["g"].get("recalled", 0) > 0 or \
        res["models"][MAIN]["census"]["G:solve:terse"]["labels"].get("partial", 0) > 0


def _empty_sheet(root: Path):
    """(path, sha256) of a verification sheet with the SHEET_COLS columns
    and no rows: the lexical-echo corpus has no wrong value to verify."""
    f = root / "sheet.csv"
    f.write_text(",".join(ta.SHEET_COLS) + "\n")
    return f, hashlib.sha256(f.read_bytes()).hexdigest()


@pytest.mark.skipif(ta._real_corpus() is None,
                    reason="CRAG corpus.json not present (or its hash differs from "
                           "corpus-report.json)")
def test_full_scale_on_the_real_corpus(tmp_path):
    """The real corpus (no outcome file is read), the scripted receiver and
    the analysis with the default verification sheet."""
    res, items = _full_scale(tmp_path, ta._real_corpus().read_text(), n_boot=200,
                             n_splits=4)
    _full_scale_checks(res, items)
    assert res["meta"]["verified_sheet"]["n_verified"] == 44
