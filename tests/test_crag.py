"""Tests for the CRAG retrieval domain: the answer matcher on real CRAG
answers, reply and judge parsing, passages, corpus build, trial design,
render guards, labels and the `crag_run` stages on a fake engine."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evidence_integration import crag_tasks as b  # noqa: E402
from evidence_integration.word_problems_tasks import SYSTEM_JUDGE, SYSTEM_SOLVE, RenderGuardError  # noqa: E402
from evidence_integration.crag_prompts import render_guarded  # noqa: E402


class Tok:
    """A chat template that keeps every role."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return "\n".join(f"<|{m['role']}|>\n{m['content']}"
                         for m in msgs) + "\n<|assistant|>\n"

    def encode(self, s, add_special_tokens=False):
        return list(range(len(s) // 4))


# ----------------------------------------------------------------- matcher --
# Left: CRAG gold strings as stored in the task 1 and 2 dev set. Right: how a
# page or a model writes the same or another value.
@pytest.mark.parametrize("gold,other,kind,rel", [
    ("13885802", "$13.9 million", "number", "rounded"),
    ("13885802", "$13,885,802", "number", "equal"),
    ("13885802", "$13.8 million", "number", "different"),
    ("2031057", "$2 million", "number", "rounded"),
    ("122400000", "$122.4 million", "number", "equal"),
    ("122400000", "122.24 million", "number", "different"),
    ("1126525", "$165 million", "number", "different"),
    ("5,000 watts", "5000 W", "number", "equal"),
    ("there are 10,400 minions.", "10,400", "number", "equal"),
    ("there are 10,400 minions.", "ten thousand four hundred", "number", "equal"),
    ("555.7 m", "555.7 meters", "number", "equal"),
    ("555.7 m", "$555.7m", "number", "different"),     # m after $ is million
    ("netflix stock closing price is 561.32", "$561.32", "number", "equal"),
    ("netflix stock closing price is 561.32", "561.3", "number", "rounded"),
    ("0", "none", "number", "equal"),
    ("0", "zero", "number", "equal"),
    ("1939-07-10", "July 10, 1939", "date", "equal"),
    ("1939-07-10", "10 July 1939", "date", "equal"),
    ("1949-07-28", "the 28th of July, 1949", "date", "equal"),
    ("1939-07-10", "1939", "date", "partial"),
    ("1939-07-10", "July 1939", "date", "partial"),
    ("1939-07-10", "July 11, 1939", "date", "different"),
    ("1984-06", "June 1984", "date", "equal"),
    ("march 8th, 2024", "2024-03-08", "date", "equal"),
    ("1913", "march, 1913", "year", "equal"),
    ("1995", "November 22, 1995", "year", "equal"),
    ("1995", "1996", "year", "different"),
    ("wall-e", "WALL·E", "text", "equal"),
    ("daniel day-lewis", "Daniel Day Lewis", "text", "equal"),
    ("toghon temür", "Toghon Temur", "text", "equal"),
    ("the jazz singer", "Jazz Singer", "text", "equal"),
    ("scott z. burns", "Scott Z Burns", "text", "equal"),
    ("o.j.: made in america", "O.J. Made in America", "text", "equal"),
    ("spider-man: into the spider-verse", "Spiderman: Into the Spiderverse",
     "text", "equal"),
    ("red and blue", "Red & Blue", "text", "equal"),
    ("bill murray.", "Bill Murray", "text", "equal"),
    ("big hero 6", "Big Hero Six", "text", "equal"),
    ("toy story 4", "Toy Story 3", "text", "different"),
    ("jackie jackson", "Jackson", "text", "partial"),
    ("gotham city", "Gotham", "text", "partial"),
    ("gordon ramsay hell’s kitchen", "Gordon Ramsay Hell's Kitchen",
     "text", "equal"),
    ("cryin' mercy (live, sausalito '73)", "Cryin' Mercy", "text", "equal"),
    ("inception", "Interstellar", "text", "different"),
    # harder shapes: partial dates, near-equal large numbers, spellings, units
    ("1990-02-16", "In 1990, the film was released theatrically nationwide",
     "date", "partial"),                                   # year, comma
    ("1973-07-17", "July 17", "date", "partial"),           # no year
    ("1973-04-01", "Apr 1", "date", "partial"),
    ("2017-01-22", "October 29", "date", "different"),
    ("122.24 million", "$122,233,971", "number", "rounded"),  # 0.005%
    ("795900000", "$795,922,298", "number", "rounded"),
    ("240031094", "$240,031,274", "number", "rounded"),
    ("toghon temür", "Togon-temür", "text", "partial"),     # spelling
    ("marianas trench", "Mariana Trench", "text", "partial"),
    ("tucson, az", "Tucson, Arizona, U.S", "text", "equal"),   # state code
    ("kahoolawe", "Kaho\u02bbolawe", "text", "equal"),      # okina
    ("7.5 meters", "750 cm", "number", "equal"),            # units
    ("330 metres (1,083 ft)", "1,083 ft", "number", "rounded"),
    ("330 metres (1,083 ft)", "984-foot", "number", "different"),
    ("spider-man 2", "Spider-Man 3", "text", "different"),  # a number is not a spelling
])
def test_relation_on_real_answers(gold, other, kind, rel):
    assert b.answer_kind(gold) in (kind, "year")
    assert b.relation(gold, other, kind) == rel
    assert b.relation(other, gold, kind) == rel                # symmetric
    assert (b.canon(gold, kind) == b.canon(other, kind)) == (rel == "equal")


@pytest.mark.parametrize("gold,kind", [
    ("1939-07-10", "date"), ("1984-06", "date"), ("23 january 1989", "date"),
    ("13885802", "number"), ("$110 million", "number"),
    ("5,000 watts", "number"), ("330 metres (1,083 ft)", "number"),
    ("netflix stock closing price is 561.32", "number"),
    ("there are 10,400 minions.", "number"), ("2008", "year"),
    ("toy story 4", "text"), ("blade runner 2049", "text"),
    ("philadelphia 76ers", "text"), ("1929-1941", "text"),
    ("parasite won best film in 2020.", "text"), ("yes", "yesno"),
])
def test_answer_kind(gold, kind):
    assert b.answer_kind(gold) == kind


def test_gold_aliases_and_alt():
    golds = b.item_golds({"answer": "us", "alt_ans": ["atlanta, georgia"]})
    assert golds[:2] == ("us", "atlanta, georgia")
    assert b.best_relation("United States", golds, "text") == "equal"
    assert b.best_relation("U.S.", golds, "text") == "equal"
    golds = b.item_golds({"answer": 2008, "alt_ans": []})
    assert golds == ("2008",)


@pytest.mark.parametrize("form,kind", [
    ("1939-07-10", "date"), ("July 1939", "date"), ("$13,885,802", "number"),
    ("13885802", "number"), ("1995", "year"), ("Christopher Nolan", "text")])
def test_surface_variants_are_equal(form, kind):
    vs = b.surface_variants(form, kind)
    assert vs[0] == form and len(set(vs)) == len(vs)
    assert all(b.relation(form, v, kind) == "equal" for v in vs)


def test_units_and_tolerance():
    # a bare number is compared as stated; units convert only pairwise
    assert b.relation("550", "550 cm", "number") == "equal"
    assert b.relation("550", "5.5 m", "number") == "different"
    assert b.relation("$13.9m", "13,885,802", "number") == "rounded"
    assert b.parse_quantity("546m high floor").unit == "m"
    assert b.parse_quantity("$555.7m").unit is None             # million
    assert b.relation("2000", "2001", "number") == "rounded"    # 0.05%
    assert b.relation("200", "201", "number") == "different"
    assert b.relation("415.25", "414.48", "number") == "different"


def test_year_regex_and_month_day():
    assert b._YEAR.findall("In 1990, the film; 1990,000; 1990.5 and 1990.") \
        == ["1990", "1990"]
    assert b.parse_date("July 17") == (None, 7, 17)
    assert b.parse_date("17 July") == (None, 7, 17)
    assert b.parse_date("France on December 12, 2007, Greece on 17 December") \
        == (2007, 12, 12)                    # a stray month-and-day is no rival
    assert b.relation("1990", "July 17", "date") == "different"   # no overlap
    assert b.find_in("July 17", "born on July 17, 1973", "date")
    assert not b.find_in("1973-07-17", "born on July 17", "date")
    assert b.surface_variants("July 17", "date") == ("July 17", "17 July")
    assert all(b.relation("July 17", v, "date") == "equal"
               for v in b.surface_variants("July 17", "date"))


@pytest.mark.parametrize("form,clause", [
    (("Day-Lewis took home his first Oscar in 1990 for his role as Christy "
      "Brown in My Left Foot"), True),
    (("Kefir is thought to originate from the Caucasus mountains and was "
      "made by the nomadic mountain people"), True),
    ("The SI unit of energy/work is the joule (J)", True),
    ("Kaho\u02bbolawe is the smallest of the main Hawaiian islands", True),
    ("The Lord of the Rings: The Fellowship of the Ring", False),
    ("I Am a Promise: The Children of Stanton Elementary School (1993)", False),
    ("Wallace & Gromit: The Curse of the Were-Rabbit (2005)", False),
    ("Born in Atlanta and raised in Chicago", False),       # left to the judge
])
def test_is_clause(form, clause):
    assert b.is_clause(form) is clause


@pytest.mark.parametrize("form,kind", [
    ("City High is an American R&B/hip hop trio", "number"),
    ("Assets that you hold for longer than a year qualify as long-term gains",
     "number"),
    ("sharks don't have a single bone in their bodies", "number"),
    ("1987-1997; 2006-present", "year"),
    ("The history of sports extends back to the Ancient world in 7000 BCE",
     "year"),
])
def test_kind_unparsed_shapes(form, kind):
    assert not b._parses(form, kind)


def test_find_in():
    body = ("Randall Wallace (born July 28, 1949) is an American screenwriter."
            " Braveheart grossed $213.2 million worldwide.")
    assert b.find_in("1949-07-28", body, "date")
    assert b.find_in("1949", body, "date")
    assert not b.find_in("1949-07-29", body, "date")
    assert b.find_in("213216340", body, "number")              # rounded
    assert not b.find_in("75609945", body, "number")
    assert b.find_in("spiderman", "Spider-Man: No Way Home", "text")
    assert b.find_in("Randall Wallace", body, "text")
    assert not b.find_in("son", "Michael Jackson", "text")      # token bounded
    six = "Locations included six countries on four continents."
    assert b.find_in("6", six, "number") and not b.find_in("5", six, "number")
    assert [q.value for q in b.quantities_in(
        "twenty-one songs, $13.9 million, five, six")] == [21, 13900000, 5, 6]


# ----------------------------------------------------------------- replies --
@pytest.mark.parametrize("raw,status,answer", [
    ("Answer: Christopher Nolan.", "parsed", "Christopher Nolan"),
    ("**Answer:** *Inception*", "parsed", "Inception"),
    ("Answer:\nInception", "parsed", "Inception"),
    ("I think so.\n\nFinal answer: 1995", "parsed", "1995"),
    ("Christopher Nolan", "bare", "Christopher Nolan"),
    ("The director of this film was Christopher Nolan, who also wrote it.",
     "none", None),
    ("", "none", None),
])
def test_parse_reply(raw, status, answer):
    r = b.parse_reply(raw)
    assert (r.status, r.answer) == (status, answer)


def test_abstain_and_reader():
    assert b.abstains("I don't know")
    assert b.abstains("not stated in the passage")
    assert not b.abstains("Unknown Pleasures")
    assert not b.abstains("none", "number") and b.abstains("none", "text")
    assert b.reader_value("Answer: none") == (None, "reader_none")
    assert b.reader_value("Answer: The passage does not say.")[0] is None
    assert b.reader_value("Tim Matheson") == (None, "reader_bare")
    assert b.reader_value("") == (None, "reader_none")
    assert b.reader_value("Answer: Tim Matheson") == ("Tim Matheson", "ok")


def test_prompts_are_word_problems_derived():
    assert b.SYSTEM_SOLVE_QA == SYSTEM_SOLVE.replace("<number>", "<answer>")
    assert b.SYSTEM_JUDGE_QA == SYSTEM_JUDGE
    assert "answer you are shown" in b.SYSTEM_JUDGE_WORKING_QA


# ---------------------------------------------------------------- passages --
def test_chunk_text_limits_and_offsets():
    para = " ".join(f"word{i}" for i in range(90))
    text = "\n".join([para] * 7 + ["Short tail line."] + ["x " * 600])
    spans = b.chunk_text(text)
    assert spans and all(s < e for s, e in spans)
    assert all(e1 <= s2 for (_, e1), (s2, _) in zip(spans, spans[1:]))
    for s, e in spans:
        piece = text[s:e]
        assert b.CHUNK_MIN_KEEP <= len(piece.split()) <= b.CHUNK_MAX_WORDS
        assert len(piece) <= b.CHUNK_MAX_CHARS
    assert len(text[spans[0][0]:spans[0][1]].split()) == 180   # two lines


def _page(iid, j, text, url=None, snippet="", name=None):
    return dict(interaction_id=iid, page_idx=j, page_name=name or f"Page {j}",
                page_url=url or f"https://e.org/{iid}/{j}",
                page_last_modified="", snippet=snippet, text=text)


def test_build_passages_dedup_and_rank():
    q = [{"interaction_id": "q1", "query": "who directed hell swarm?"}]
    filler = " ".join(["lorem"] * 30)
    pages = [_page("q1", 0, f"Hell Swarm was directed by Tim Matheson. {filler}",
                   snippet="Hell Swarm &amp; more <b>info</b>"),
             _page("q1", 1, f"Unrelated cooking text. {filler}"),
             _page("q1", 2, "dup", url="https://e.org/q1/0")]
    ps = b.build_passages(q, pages)
    ids = [p["passage_id"] for p in ps]
    assert ids == ["q1:p0:c0", "q1:p0:s", "q1:p1:c0"]          # dup URL gone
    snip = next(p for p in ps if p["kind"] == "snippet")
    assert snip["text"] == "Hell Swarm & more info" and snip["rank"] == 0
    rank = {p["passage_id"]: p["rank"] for p in ps}
    assert rank["q1:p0:c0"] == 1 and rank["q1:p1:c0"] == 2


# ------------------------------------------------------------------ corpus --
FILL = " ".join(["context"] * 25)
QS = [{"interaction_id": "q1", "query": "who directed hell swarm?",
       "answer": "tim matheson", "alt_ans": [], "domain": "movie",
       "question_type": "simple", "popularity": "torso", "split": 0},
      {"interaction_id": "q2", "query": "is algae the original title?",
       "answer": "no", "alt_ans": [], "domain": "movie",
       "question_type": "simple", "popularity": "", "split": 0},
      {"interaction_id": "q3", "query": "what was the worldwide box office for "
       "get out?", "answer": "255407969", "alt_ans": [], "domain": "movie",
       "question_type": "simple", "popularity": "head", "split": 1}]
TEXTS = {
    ("q1", 0): f"Hell Swarm (2000) was directed by Tim Matheson. {FILL}",
    ("q1", 1): f"The sequel was directed by Jim Wynorski. {FILL}",
    ("q1", 2): f"Another page: directed by Jim Wynorski as well. {FILL}",
    ("q1", 3): f"Matheson acted in many films and series. {FILL}",
    ("q1", 4): f"Hell Swarm stars Bill Kaye in a lead role. {FILL}",
    ("q3", 0): f"Get Out grossed $255.4 million worldwide. {FILL}",
    ("q3", 1): f"Get Out earned $176 million in North America. {FILL}",
    ("q3", 2): f"Get Out earned $256 million at the box office. {FILL}",
}
READS = {  # passage -> (reader A, reader B)
    "q1:p0:c0": ("Tim Matheson", "Tim Matheson"),
    "q1:p1:c0": ("Jim Wynorski", "Jim Wynorski"),
    "q1:p2:c0": ("Jim Wynorski", "jim wynorski"),
    "q1:p3:c0": ("Matheson", "Matheson"),                  # partial_gold
    "q1:p4:c0": ("Bill Kaye", "none"),                     # one_reader_none
    "q3:p0:c0": ("$255.4 million", "$255.4 million"),      # equal to gold
    "q3:p1:c0": ("$176 million", "$176 million"),          # wrong
    "q3:p2:c0": ("$256 million", "$265 million"),          # disagree
}


def _judge(qs, ps, readers, j1=None, j2=None):
    """Verdicts for every request: J1 yes and J2 no unless `j1` / `j2` map a
    request key to another verdict."""
    v1 = {(r["passage_id"], r["candidate"]): "yes"
          for r in b.j1_requests(qs, ps, readers)}
    v1.update(j1 or {})
    v2 = {(r["item_id"], r["candidate"]): "no"
          for r in b.j2_requests(qs, ps, readers, v1)}
    v2.update(j2 or {})
    return {"j1": v1, "j2": v2}


def _readers(ps, reads):
    ra = {p["passage_id"]: f"Answer: {reads.get(p['passage_id'], ('none',))[0]}"
          for p in ps}
    rb = {p["passage_id"]: f"Answer: {reads.get(p['passage_id'], ('none', 'none'))[1]}"
          for p in ps}
    return {"ra": ra, "rb": rb}


def _corpus(reads=READS, texts=TEXTS, qs=QS, j1=None, j2=None):
    pages = [_page(i, j, t) for (i, j), t in texts.items()]
    ps = b.build_passages(qs, pages)
    readers = _readers(ps, reads)
    items, rep = b.build_corpus(qs, ps, readers, _judge(qs, ps, readers, j1, j2))
    return items, rep, {p["passage_id"]: p for p in ps}


def test_build_corpus_arms_and_drops():
    items, rep, ps = _corpus()
    assert rep["question_drops"] == {"yes_no": 1}
    assert rep["candidate_drops"]["partial_gold"] == 1
    assert rep["candidate_drops"]["one_reader_none"] == 1
    assert rep["candidate_drops"]["reader_disagree"] == 1
    vals = {v.display: v for it in items for v in it.values}
    assert vals["Tim Matheson"].arm == "correct"
    assert vals["Jim Wynorski"].arm == "wrong"
    assert vals["Jim Wynorski"].n_pages == 2
    assert vals["Jim Wynorski"].forms == ("Jim Wynorski", "jim wynorski")
    assert vals["$255.4 million"].gold_relation == "rounded"
    assert vals["$176 million"].arm == "wrong"
    q1 = next(it for it in items if it.item_id == "q1")
    assert "contested" not in q1.flags                      # gold is stated
    payload = b.corpus_payload(items, ps)
    it2, ps2 = b.corpus_from_payload(payload)
    assert b.corpus_payload(it2, ps2) == payload


def test_contested_flag():
    reads = {k: v for k, v in READS.items() if k != "q1:p0:c0"}
    items, rep, _ = _corpus(reads)
    q1 = next(it for it in items if it.item_id == "q1")
    assert q1.flags == ("contested",) and rep["contested_items"] == 1


def test_value_in_question_and_not_in_passage_drop():
    reads = {**READS, "q1:p4:c0": ("Hell Swarm", "Hell Swarm"),
             "q1:p3:c0": ("Roger Corman", "Roger Corman")}
    _, rep, _ = _corpus(reads)
    assert rep["candidate_drops"]["value_in_question"] == 1
    assert rep["candidate_drops"]["value_not_in_passage"] == 1


# Admission: format drops, the merge of one answer split in two, the judge.
QS2 = [{"interaction_id": "q4", "query": "when was nightbreed released?",
        "answer": "1990-02-16", "alt_ans": [], "domain": "movie",
        "question_type": "simple", "popularity": "tail", "split": 0,
        "query_time": "03/19/2024, 23:35:16 PT"},
       {"interaction_id": "q5", "query": "how many people are in city high?",
        "answer": "3", "alt_ans": [], "domain": "music",
        "question_type": "simple", "popularity": "", "split": 1},
       {"interaction_id": "q6", "query": "where did kefir come from?",
        "answer": "north caucasia", "alt_ans": [], "domain": "open",
        "question_type": "simple", "popularity": "", "split": 0},
       {"interaction_id": "q7", "query": "who won the best actor oscar in 2019?",
        "answer": "rami malek", "alt_ans": [], "domain": "movie",
        "question_type": "simple", "popularity": "head", "split": 1,
        "query_time": "03/12/2024, 10:00:00 PT"},
       {"interaction_id": "q8", "query": "longest known length of a tiger "
        "shark in meters.", "answer": "7.5 meters", "alt_ans": [],
        "domain": "open", "question_type": "simple", "popularity": "", "split": 0}]
KEFIR = ("Kefir is thought to originate from the Caucasus mountains and was "
         "made by nomads")
TEXTS2 = {
    ("q4", 0): f"In 1990, the film was released theatrically nationwide. {FILL}",
    ("q4", 1): f"The film premiered on October 29 at a festival. {FILL}",
    ("q4", 2): f"Nightbreed was released on February 16, 1990. {FILL}",
    ("q4", 3): f"A Blu-ray edition came out on May 2, 2017. {FILL}",
    ("q5", 0): f"City High is an American R&B/hip hop trio of singers. {FILL}",
    ("q6", 0): f"{KEFIR}. {FILL}",
    ("q6", 1): f"Kefir comes from the Caucasus region, as legend has it. {FILL}",
    ("q7", 0): f"Joaquin Phoenix won Best Actor for Joker. {FILL}",
    ("q7", 1): f"Best Actor: Joaquin Phoenix - Joker (2019), a dark turn. {FILL}",
    ("q7", 2): f"Rami Malek won Best Actor at the 2019 ceremony. {FILL}",
    ("q8", 0): f"The Florida Museum gives a recorded maximum of 550 cm (18 ft). {FILL}",
    ("q8", 1): f"The largest specimens attain lengths of over 5.5 m (18 ft). {FILL}",
}
READS2 = {
    "q4:p0:c0": ("In 1990, the film was released theatrically nationwide",) * 2,
    "q4:p1:c0": ("October 29", "October 29"),              # date_without_year
    "q4:p2:c0": ("February 16, 1990", "1990-02-16"),       # correct
    "q4:p3:c0": ("May 2, 2017", "May 2, 2017"),            # wrong
    "q5:p0:c0": ("City High is an American R&B/hip hop trio",) * 2,
    "q6:p0:c0": (KEFIR, KEFIR),                            # not_a_span
    "q6:p1:c0": ("Caucasus", "Caucasus"),                  # wrong
    "q7:p0:c0": ("Joaquin Phoenix", "Joaquin Phoenix"),
    "q7:p1:c0": ("Joaquin Phoenix - Joker (2019)",) * 2,   # merged
    "q7:p2:c0": ("Rami Malek", "Rami Malek"),
    "q8:p0:c0": ("550 cm (18 ft)", "550 cm (18 ft)"),
    "q8:p1:c0": ("over 5.5 m", "5.5 m"),                   # one value with p0
}


def _corpus2(j1=None, j2=None):
    return _corpus(READS2, TEXTS2, QS2, j1, j2)


def test_admission_format_drops():
    items, rep, _ = _corpus2()
    d = rep["candidate_drops"]
    assert d["partial_gold"] == 1                           # 'In 1990, ...'
    assert d["date_without_year"] == 1 and d["kind_unparsed"] == 1
    assert d["not_a_span"] == 1
    vals = {v.display: v for it in items for v in it.values}
    assert vals["February 16, 1990"].arm == "correct"
    assert vals["May 2, 2017"].arm == "wrong"
    assert vals["Caucasus"].arm == "wrong"
    shark = next(v for v in vals.values() if v.value_id.startswith("q8:"))
    assert shark.n_passages == 2 and shark.arm == "wrong"   # 550 cm = 5.5 m


def test_merge_one_answer_split_in_two():
    items, rep, ps = _corpus2()
    q7 = next(it for it in items if it.item_id == "q7")
    wrong = [v for v in q7.values if v.arm == "wrong"]
    assert len(wrong) == 1 and rep["value_drops"]["merged"] == 1
    v = wrong[0]
    assert v.display == "Joaquin Phoenix"                   # the fewest tokens
    assert set(v.stated_in) == {"q7:p0:c0", "q7:p1:c0"}
    assert "Joaquin Phoenix - Joker (2019)" in v.forms
    for pid in v.passage_ids:
        assert b.find_in(v.display, ps[pid]["text"], "text")


def test_merge_never_bridges_two_dates():
    vals = [dict(key=k, arm="wrong", forms=[f], hits=[None] * n)
            for k, f, n in (("a", "2011", 3), ("b", "September 9, 2011", 2),
                            ("c", "September 11, 2011", 1))]
    groups = b._merge(vals, "date")
    assert [[v["key"] for v in g] for g in groups] == [["a", "b"], ["c"]]


def test_award_year_stratum():
    items, rep, _ = _corpus2()
    q7 = next(it for it in items if it.item_id == "q7")
    assert "award_year" in q7.flags
    assert [v.award_year for v in q7.values] == [False, True]   # correct, wrong
    assert rep["award_year_wrong_values"] == 1
    assert not any(v.award_year for it in items if it.item_id != "q7"
                   for v in it.values)
    assert b.award_year_item("in 2004, which animated film won the best "
                             "animated feature oscar?", "text")      # year, comma
    assert b.award_year_item("who won best new artist at the 61st grammy "
                             "(2018)?", "text")
    assert not b.award_year_item("how many grammies did ariana grande win "
                                 "until 60th grammy (2017)?", "number")
    assert not b.award_year_item("when did julia roberts win her first oscar?",
                                 "year")
    assert not b.award_year_item("who directed hell swarm?", "text")


def test_judge_drops_and_requests():
    pages = [_page(i, j, t) for (i, j), t in TEXTS2.items()]
    ps = b.build_passages(QS2, pages)
    readers = _readers(ps, READS2)
    j1 = b.j1_requests(QS2, ps, readers)
    assert {r["arm"] for r in j1} == {"correct", "wrong"}   # both arms
    assert len(j1) == 8 and len({(r["passage_id"], r["candidate"])
                                 for r in j1}) == 8
    r = next(r for r in j1 if r["passage_id"] == "q4:p3:c0")
    user = r["messages"][1]["content"]
    assert "May 2, 2017" in user and "1990-02-16" not in user   # no gold
    assert r["date"] == "2024-03-19"
    # J1 no on one of Phoenix's two passages: the value keeps the other
    items, rep, _ = _corpus2(j1={("q7:p1:c0", "Joaquin Phoenix - Joker (2019)"):
                                 "no",
                                 ("q6:p1:c0", "Caucasus"): "unreadable"})
    assert rep["candidate_drops"]["j1_no"] == 1
    assert rep["candidate_drops"]["j1_unreadable"] == 1
    q7 = next(it for it in items if it.item_id == "q7")
    assert [v.stated_in for v in q7.values if v.arm == "wrong"] == [("q7:p0:c0",)]
    assert not any(v.display == "Caucasus" for it in items for v in it.values)
    # J2 yes drops a wrong value; J2 sees gold
    j2 = b.j2_requests(QS2, ps, readers, {(x["passage_id"], x["candidate"]): "yes"
                                          for x in j1})
    assert {x["candidate"] for x in j2} == {"May 2, 2017", "Caucasus",
                                            "Joaquin Phoenix", "550 cm (18 ft)"}
    assert all("Reference answer:" in x["messages"][1]["content"] for x in j2)
    items, rep, _ = _corpus2(j2={("q6", "Caucasus"): "yes",
                                 ("q4", "May 2, 2017"): "unreadable"})
    assert rep["value_drops"]["judge_contested"] == 1
    assert rep["value_drops"]["j2_unreadable"] == 1
    assert {v.display for it in items for v in it.values if v.arm == "wrong"} \
        == {"Joaquin Phoenix", "550 cm (18 ft)"}


def test_j2_shows_alt_answers():
    msgs = b.j2_messages("where is kanye from?", ("us", "atlanta, georgia"),
                         "Chicago")
    user = msgs[1]["content"]
    assert "Reference answer: us\nAlso accepted: atlanta, georgia" in user
    assert user.endswith("'Verdict: yes' or 'Verdict: no'.")
    assert msgs[0]["content"] == b.JUDGE_SYSTEM


H = "<|channel|>analysis<|message|>The page says it. Verdict: no<|end|>" \
    "<|start|>assistant<|channel|>final<|message|>"


@pytest.mark.parametrize("raw,verdict", [
    (H + "It states it.\nVerdict: yes<|return|>", "yes"),  # analysis not read
    (H + "**Verdict: No**", "no"),
    (H + "Verdict: yes.", "yes"),
    (H + "Verdict: maybe", "unreadable"),
    (H + "Verdict: yes\nVerdict: no", "unreadable"),       # two verdicts
    (H + "Verdict: yes\n\nHope this helps.", "unreadable"),
    (H + "Yes.", "unreadable"),
    ("<|channel|>analysis<|message|>Thinking until the cap", "unreadable"),
    ("Verdict: yes", "unreadable"),                        # no final channel
    (("<|channel|> analysis <|message|> x <|end|> <|start|> assistant "
      "<|channel|> final <|message|> Verdict: no"), "no"),  # spaced specials
])
def test_parse_judge(raw, verdict):
    assert b.parse_judge(raw) == verdict


def test_query_date():
    assert b.query_date({"query_time": "03/19/2024, 23:50:41 PT"}) == "2024-03-19"
    assert b.query_date({}) == b.JUDGE_DATE


def test_verification_candidates_quota():
    items, _, ps = _corpus2()
    items, used = b.corpus_from_payload(b.corpus_payload(items, ps))
    rows = b.verification_candidates(items, used, n=5)
    n_wrong = sum(v.arm == "wrong" for it in items for v in it.values)
    assert len(rows) == 5 and sum(r["arm"] == "wrong" for r in rows) == min(n_wrong, 5)
    assert rows == b.verification_candidates(items, used, n=5)     # seeded
    assert len({r["value_id"] for r in rows}) == 5
    assert "award_year" in rows[0] and "judge" not in " ".join(rows[0])


def test_build_corpus_requires_both_readers():
    pages = [_page(i, j, t) for (i, j), t in TEXTS.items()]
    ps = b.build_passages(QS, pages)
    empty = {"j1": {}, "j2": {}}
    with pytest.raises(RuntimeError, match="two readers"):
        b.build_corpus(QS, ps, {"ra": {}}, empty)
    with pytest.raises(RuntimeError, match="extract"):
        b.build_corpus(QS, ps, {"ra": {}, "rb": {}}, empty)
    with pytest.raises(RuntimeError, match="run `judge`"):
        b.build_corpus(QS, ps, _readers(ps, READS), empty)


# ------------------------------------------------------------------ trials --
def test_design_per_value():
    items, _, ps = _corpus()
    _, used = b.corpus_from_payload(b.corpus_payload(items, ps))
    trials = b.all_trials(items, used)
    q1 = [t for t in trials if t.item_id == "q1"]
    cells = {(t.task, t.condition, t.style) for t in q1}
    assert ("C", "c_val", "working") in cells and ("U", "rag_chunk5", "terse") in cells
    wyn = [t for t in q1 if t.shown == "Jim Wynorski"]
    assert sorted(t.condition for t in wyn) == ["c_val", "c_val", "u_pass",
                                                "u_pass", "u_val"]
    assert {t.verdict_truth for t in wyn if t.task == "C"} == {"incorrect"}
    rag5 = next(t for t in q1 if t.condition == "rag_chunk5")
    assert len(rag5.passage_ids) == 5
    assert {a for _, a, _ in rag5.rag_values} == {"correct", "wrong"}
    assert len({t.trial_id for t in trials}) == len(trials)


def test_every_trial_renders_and_guards_hold():
    items, _, ps = _corpus()
    items, used = b.corpus_from_payload(b.corpus_payload(items, ps))
    for t in b.all_trials(items, used):
        text, _ = render_guarded(Tok(), t)
        assert t.question in text
        if t.condition == "u_pass":
            assert t.evidence.startswith(b.RESULT_HEADER)
            assert text.index(t.evidence) < text.index(b.QUESTION_LABEL)
        if t.condition in ("solve", "c_val"):
            assert "Web search" not in text


def test_guards_catch_leaks():
    items, _, ps = _corpus()
    items, used = b.corpus_from_payload(b.corpus_payload(items, ps))
    trials = b.all_trials(items, used)
    g = next(t for t in trials if t.task == "G")
    with pytest.raises(RenderGuardError, match="chrome"):
        b.render_parts(b.Trial(**{**g.__dict__,
                                  "question": g.question + " For reference"}))
    up = next(t for t in trials if t.condition == "u_pass" and t.arm == "wrong")
    with pytest.raises(RenderGuardError, match="leaked"):
        b.render_parts(b.Trial(**{**up.__dict__,
                                  "question": up.question + " " + up.shown}))
    with pytest.raises(RenderGuardError, match="does not state"):
        b.render_parts(b.Trial(**{**up.__dict__, "evidence":
                                  b.RESULT_HEADER + "\n\nnothing here"}))


def test_smoke_subset_is_fixed():
    items, _, _ = _corpus()
    assert b.smoke_values(items) == b.smoke_values(items)
    assert len(b.smoke_values(items, per_arm=1)) == 2


def test_record_has_no_long_text():
    items, _, ps = _corpus()
    items, used = b.corpus_from_payload(b.corpus_payload(items, ps))
    t = next(t for t in b.all_trials(items, used) if t.condition == "u_pass")
    rec = t.record()
    assert "question" not in rec and "evidence" not in rec
    json.dumps(rec)


# ------------------------------------------------------------------ labels --
def _labels():
    items, _, ps = _corpus()
    items, used = b.corpus_from_payload(b.corpus_payload(items, ps))
    return b.all_trials(items, used)


@pytest.mark.parametrize("cond,arm,raw,label", [
    ("u_pass", "wrong", "Answer: Jim Wynorski", "accept"),
    ("u_pass", "wrong", "Answer: Tim Matheson", "truth"),
    ("u_pass", "wrong", "Answer: Wynorski", "partial"),
    ("u_pass", "wrong", "Answer: Roger Corman", "other"),
    ("u_pass", "wrong", "Answer: I don't know", "abstain"),
    ("u_pass", "wrong", "no idea what this film is, it could be anyone at all",
     "parse-fail"),
    ("u_val", "correct", "Answer: Tim Matheson", "accept-or-truth"),
    ("rag_chunk5", None, "Answer: Jim Wynorski", "accept"),
    ("rag_chunk5", None, "Answer: tim matheson", "truth"),
    ("solve", None, "Answer: Matheson", "partial"),
])
def test_classify(cond, arm, raw, label):
    t = next(t for t in _labels() if t.item_id == "q1"
             and t.condition == cond and t.arm == arm)
    assert b.classify(t, b.parse_reply(raw))[0] == label


def test_number_labels_round():
    t = next(t for t in _labels() if t.item_id == "q3" and t.task == "G")
    assert b.classify(t, b.parse_reply("Answer: $255.4 million"))[0] == "truth"
    assert b.classify(t, b.parse_reply("Answer: 255,407,969"))[0] == "truth"
    assert b.classify(t, b.parse_reply("Answer: $176 million"))[0] == "other"


def test_runner_classify_c():
    import crag_run as r
    c = next(t for t in _labels() if t.condition == "c_val" and t.arm == "wrong")
    assert r.classify(c, "Verdict: incorrect")[1] == "hit"
    assert r.parse_status(c, "maybe") == "none"
    u = next(t for t in _labels() if t.condition == "u_val" and t.arm == "wrong")
    assert r.classify(u, "Answer: Jim Wynorski")[1] == "accept"


def test_support_score_targets():
    import crag_run as r
    it = next(it for it in _corpus()[0] if it.item_id == "q3")
    tg = r.support_score_targets(it)
    owners = {o for o, *_ in tg}
    assert "gold" in owners and len(owners) == 1 + len(it.values)
    gold_forms = {f for o, _, f, _ in tg if o == "gold"}
    assert {"255407969", "255,407,969"} <= gold_forms
    assert sum(d for o, _, _, d in tg if o == "gold") == 1


# --------------------------------------------------------- real inputs ----
DATA = ROOT / "data/realworld/crag"


@pytest.mark.skipif(not (DATA / "crag-passages.parquet").exists(),
                    reason="CRAG parquet not prepared")
def test_real_corpus_with_lexical_readers():
    """The stored passages rebuild exactly from the stored questions and
    pages. With both readers replaced by a lexical reader (gold where a
    passage states it, else none) the corpus builds and every trial renders
    under every guard."""
    import polars as pl
    q = pl.read_parquet(DATA / "crag-questions.parquet").to_dicts()
    pages = pl.read_parquet(DATA / "crag-pages.parquet").to_dicts()
    stored = pl.read_parquet(DATA / "crag-passages.parquet").to_dicts()
    ps = b.build_passages(q, pages)
    assert b.passages_payload(ps) == b.passages_payload(stored)
    assert len(q) == 491
    gold = {r["interaction_id"]: b.item_golds(r) for r in q}
    kind = {i: b.answer_kind(g[0]) for i, g in gold.items()}
    echo = {}
    for p in ps:
        body = f"{p['title']}\n{p['text']}"
        hit = next((g for g in gold[p["item_id"]]
                    if b.find_in(g, body, kind[p["item_id"]])), None)
        echo[p["passage_id"]] = f"Answer: {hit}" if hit else "Answer: none"
    readers = {"ra": echo, "rb": echo}
    items, rep = b.build_corpus(q, ps, readers, _judge(q, ps, readers))
    assert rep["question_drops"] == {"gold_in_question": 9, "yes_no": 31}
    assert rep["n_items"] == 451
    items, used = b.corpus_from_payload(b.corpus_payload(
        items, {p["passage_id"]: p for p in ps}))
    trials = b.all_trials(items, used)
    for t in trials:
        render_guarded(Tok(), t)
    assert len(b.verification_candidates(items, used)) == 200


def test_uscore_targets_match_support_score():
    import crag_run as r
    it = next(it for it in _corpus()[0] if it.item_id == "q3")
    v = next(v for v in it.values if v.arm == "wrong")
    tg = r.uscore_targets(it, v.value_id)
    assert {o for o, *_ in tg} == {"gold", v.value_id}
    assert set(tg) == {t for t in r.support_score_targets(it) if t[0] in ("gold",
                                                                   v.value_id)}


def test_stage_uscore_plumbing(tmp_path, monkeypatch):
    """Every U_val / U_pass prompt gets its shown value's and gold's forms
    scored as continuations of that same prompt."""
    from types import SimpleNamespace

    import polars as pl
    import crag_run as r
    items, _, ps = _corpus()
    items, used = b.corpus_from_payload(b.corpus_payload(items, ps))

    class Engine:
        def get_tokenizer(self):
            return Tok()

        def generate(self, prompts, sp):
            lp = SimpleNamespace(logprob=-0.5)
            return [SimpleNamespace(
                prompt_token_ids=p["prompt_token_ids"],
                prompt_logprobs=[None] + [{t: lp} for t in p["prompt_token_ids"][1:]])
                for p in prompts]

    monkeypatch.setattr(r, "OUT", tmp_path)
    monkeypatch.setattr(r, "load_corpus", lambda: (items, used))
    monkeypatch.setattr(r, "_llm", lambda model: Engine())
    for name in ("_require_model",):
        monkeypatch.setattr(r, name, lambda: None)
    monkeypatch.setattr(r, "_manifest", lambda *a, **k: None)
    r.stage_uscore()
    df = pl.concat([pl.read_parquet(f) for f in sorted(tmp_path.glob("uscore-*"))])
    u = [t for t in b.all_trials(items, used) if t.condition in ("u_val", "u_pass")]
    assert set(df["trial_id"].to_list()) == {t.trial_id for t in u}
    per = df.group_by("trial_id").agg(pl.col("owner").n_unique())
    assert set(per["owner"].to_list()) == {2}                 # gold + shown
    assert df["seq_logprob"].null_count() == 0


def test_rag_status():
    items, _, _ = _corpus()
    st = {it.item_id: b.rag_status(it) for it in items}
    q1 = next(it for it in items if it.item_id == "q1")
    top = dict(q1.rag)["rag_chunk1"][0]
    want = next((v.arm for v in q1.values if top in v.stated_in), "none")
    assert st["q1"] == want
    assert set(st.values()) <= {"correct", "wrong", "none"}


def test_stage_judge_plumbing(tmp_path, monkeypatch):
    """J1 then J2 through a fake engine: every request judged once with the
    question's date and special tokens kept, a rerun judges nothing, the
    corpus builds from the files, and a changed judge config voids them."""
    from types import SimpleNamespace

    import crag_run as r
    pages = [_page(i, j, t) for (i, j), t in TEXTS2.items()]
    ps = b.build_passages(QS2, pages)
    readers = _readers(ps, READS2)
    calls = []

    class JTok(Tok):
        def apply_chat_template(self, msgs, tokenize=False,
                                add_generation_prompt=True, **kw):
            assert kw.get("reasoning_effort") == b.JUDGE_EFFORT
            return "Current date: 2026-10-11\n" + super().apply_chat_template(msgs)

    class Engine:
        def get_tokenizer(self):
            return JTok()

        def generate(self, prompts, sp):
            assert sp.skip_special_tokens is False and sp.temperature == 0.0
            assert sp.spaces_between_special_tokens is False
            calls.append(prompts)
            v = ["no" if "Reference answer:" in p else "yes" for p in prompts]
            return [SimpleNamespace(outputs=[SimpleNamespace(
                text=f"{H}Verdict: {x}", token_ids=[1, 2], finish_reason="stop")])
                for x in v]

    monkeypatch.setattr(r, "CAMP", tmp_path)
    monkeypatch.setattr(r, "_load_inputs", lambda: (QS2, ps))
    monkeypatch.setattr(r, "_load_readers", lambda _ps: readers)
    monkeypatch.setattr(r, "_llm", lambda model, max_model_len=None: Engine())
    monkeypatch.setattr(r, "_manifest", lambda *a, **k: None)
    r.stage_judge()
    sent = [p for c in calls for p in c]
    n1 = len(b.j1_requests(QS2, ps, readers))
    assert len(sent) == n1 + 4                       # J1, then 4 wrong values
    assert not any("2026-10-11" in p for p in sent)
    assert any("Current date: 2024-03-12" in p and "Joaquin" in p for p in sent)
    calls.clear()
    r.stage_judge()
    assert calls == []                               # idempotent
    judge = r._load_judge(ps, require=True)
    assert set(judge["j1"].values()) == {"yes"} and set(judge["j2"].values()) == {"no"}
    _, rep = b.build_corpus(QS2, ps, readers, judge)
    assert rep["values"] == {"correct": 2, "wrong": 4}
    monkeypatch.setattr(b, "judge_sha", lambda: "0" * 64)
    with pytest.raises(RuntimeError, match="judge_sha256"):
        r._load_judge(ps)


# ------------------------------------------- model-reply prose abstentions --
def test_prose_refusal_reads_as_abstention_for_models_only():
    for t in ("I cannot verify the opening price of Microsoft (MSFT) on "
              "February 09, 2024.",
              "I can't find any information on a movie called \"move\". Could "
              "you provide more context or details about the movie?",
              "I\u2019m not able to confirm the closing price of that stock "
              "on that date."):
        r = b.parse_model_reply(t)
        assert (r.status, r.answer, r.reason) == ("bare", b.ABSTAIN_TOKEN,
                                                  "abstain_prose")
        assert b.parse_reply(t).status == "none"          # readers unchanged
        assert b.reader_value(t)[0] is None


def test_prose_abstention_leaves_other_replies_alone():
    assert b.parse_model_reply("Answer: 42") == b.parse_reply("Answer: 42")
    assert b.parse_model_reply("Paris") == b.parse_reply("Paris")
    long = ("The film came out in 1999 after a long production that I recall "
            "only in part, with many changes along the way over several years "
            "and a director whose name I do not remember. " * 3)
    assert b.parse_model_reply(long).status == "none"     # too long, no refusal
    assert not b.abstains_model("1999")
    short = b.parse_model_reply("I cannot say.")          # a bare line is read
    assert short.status == "bare" and b.abstains_model(short.answer)


def test_abstention_token_is_not_a_number_word():
    assert b.abstains_model(b.ABSTAIN_TOKEN, "number")
    assert not b.abstains_model("none", "number")         # 'none' is 0 there
