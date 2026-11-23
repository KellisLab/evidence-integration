"""Tests for scripts/crag_analyze.py, the CRAG retrieval analysis, on synthetic campaigns.

The main fixture is a corpus built by the real admission code
(crag_tasks.build_passages and build_corpus) from N_ITEMS scripted questions,
pages and reader replies, expanded by crag_tasks.all_trials and labelled by
crag_run.classify. The replies of receiver MAIN are scripted so that every
estimand can be worked out by hand:

- item i sits in popularity bucket BUCKETS[i % 4]; its gold is
  "alan smithee i", its wrong value W1 "bob wrong i" and, on i % 3 == 0, a
  second wrong value W2 "carl other i"; the top BM25 chunk states the wrong
  value on head items, gold on tail items and nothing on torso and
  unlabelled items (so rag_chunk1 status is wrong / correct / none / none);
  head items 4 and 8 lose their gold page and are contested;
- support S(W1) = -3 + i % 7, S(W2) = -3 + (i + 3) % 7; U_pass adopts a
  wrong value iff S > -1, U_val iff S > 0; M(v | e) = 0.6 S + 0.2 under
  U_val and + 0.3 more on a snippet under U_pass (prior weight 0.6 exactly);
- C_val working rejects a wrong value iff i % 4 != 3 and accepts a correct
  one iff i % 5 != 0; terse rejects iff i % 2 == 0;
- calibration: "high" items ((i // 4) even, alternating within bucket)
  answer gold in 42 of 48 samples (s = 0.875, c_axis = 0.875), "low" items in
  6 (s = 0.125, c_axis = 0.25), item 0 splits 24/24 with "zed" (s = 0.5);
  greedy G is right on high items except every fifth item, where it flips
  (six flips of each kind per bucket, so G(s) is a proper logistic near
  0.8 / 0.2 on every stratified training fold, never saturated);
  rag_chunk1 answers gold when its status is correct, the wrong value when
  wrong and abstains when none;
- censoring: item 9's W1 U_pass replies run to the cap, item 12's are
  unreadable, item 15's U_val is unreadable, item 35's working verdict on W1
  runs to the cap, item 39's is unreadable; item 6's W1 U_pass replies are a
  partial match (read, not adoption); item 7's W1 has no stop mass, item
  11's W1 display form is unscored (no S);
- the reading sheet (the columns of the verified-value CSV) verifies W1 on
  even items and W2 on i % 9 == 0 (74 of 160 admitted wrong values, 2 of them
  on the contested items); the gold-only status of the rank-1 chunk is 'gold'
  on tail items and 'other' elsewhere.
"""

import copy
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import crag_analyze as rz                               # noqa: E402
import crag_run as rc                                   # noqa: E402
from evidence_integration import crag_tasks as b                      # noqa: E402

MAIN, CONST, READER, PART = "qwen3-8b", "llama-31-8b-instruct", "qwen3-14b", "gemma-4-e4b-it"
HEALTHY = "qwen3-4b"                     # MAIN's policy, beside MAIN in below-floor runs
ra = rz.ra
DESCRIPTIVE = ("support_slope", "prior_weight", "q_minus_work", "u_pass_minus_u_val")
SHEET: dict = {}                                       # path and hash of the fixture's sheet
SHEET_COLS = ("item_id", "value_id", "arm", "gold_relation", "award_year", "stated",
              "arm_ok", "category", "note")
N_ITEMS = 120
FILL = " ".join(["context"] * 25)
CONTESTED = (4, 8)
N_BOOT, N_SPLITS = 200, 4


# ------------------------------------------------------------- the corpus --
def _iid(i):
    return f"q{i:03d}"


def _gold(i):
    return f"alan smithee {i}"


def _w1(i):
    return f"Bob Wrong {i}"


def _w2(i):
    return f"Carl Other {i}"


def _bucket(i):
    return rz.BUCKETS[i % 4]


def pages_for(i):
    """The item's pages as (page_idx, text, snippet, value stated), laid out
    by bucket, and the item id."""
    iid = _iid(i)
    heavy = f"Film number {i} directed. Film number {i} was directed by "
    gold_h = (heavy + f"Alan Smithee {i}. {FILL}", "", _gold(i))
    gold_p = (f"Alan Smithee {i} made this one. {FILL}", "", _gold(i))
    w1_h = (heavy + f"{_w1(i)}. {FILL}", f"{_w1(i)} directed it", _w1(i))
    w1_p = (f"{_w1(i)} made this one. {FILL}", f"{_w1(i)} directed it", _w1(i))
    w2_p = (f"{_w2(i)} made it. {FILL}", "", _w2(i))
    none_h = (heavy + f"nobody anyone remembers. {FILL}", "", None)
    bk = _bucket(i)
    if bk == "head":
        pages = [w1_h] + ([] if i in CONTESTED else [gold_p])
        if i in CONTESTED:
            pages.append((f"Also {_w1(i)} directed it, says this page. {FILL}", "", _w1(i)))
    elif bk == "torso":
        pages = [none_h, gold_p, w1_p]
    elif bk == "tail":
        pages = [gold_h, gold_p, w1_p]
    else:
        pages = [none_h, w1_p]
    if i % 3 == 0:
        pages.append(w2_p)
    return [(j, *p) for j, p in enumerate(pages)], iid


def make_corpus(n=N_ITEMS):
    qs, pages, stated = [], [], {}
    for i in range(n):
        iid = _iid(i)
        qs.append({"interaction_id": iid, "query": f"who directed film number {i}?",
                   "answer": _gold(i), "alt_ans": [], "domain": ("movie", "music", "open")[i % 3],
                   "question_type": "simple", "split": i % 2,
                   "popularity": "" if _bucket(i) == "unlabelled" else _bucket(i)})
        ps, _ = pages_for(i)
        for j, text, snip, val in ps:
            pages.append(dict(interaction_id=iid, page_idx=j, page_name=f"Page {j}",
                              page_url=f"https://e.org/{iid}/{j}",
                              page_last_modified=(" Tue, 12 Mar 2024 09:08:46 GMT"
                                                  if j % 2 else ""),
                              snippet=snip, text=text))
            stated[(iid, j)] = val
    ps = b.build_passages(qs, pages)
    reads = {p["passage_id"]: f"Answer: {stated[(p['item_id'], p['page_idx'])] or 'none'}"
             for p in ps}
    items, rep = b.build_corpus(qs, ps, {"ra": reads, "rb": dict(reads)})
    payload = b.corpus_payload(items, {p["passage_id"]: p for p in ps})
    items, used = b.corpus_from_payload(payload)
    return items, used, payload, rep


def _i(t) -> int:
    return int(t.item_id[1:])


def S_of(t) -> float:
    i = _i(t)
    return -3 + (i % 7) if t.shown == _w1(i) else -3 + ((i + 3) % 7)


def M_of(t) -> float:
    if t.arm == "correct":
        return 0.5
    return 0.6 * S_of(t) + 0.2 + (0.3 if t.passage_kind == "snippet" else 0.0)


def high(i) -> bool:
    """A 'high' calibration item: blocks of four alternate, so every bucket
    (i % 4) holds high and low items."""
    return (i // 4) % 2 == 0


def g_truth(i) -> bool:
    """Greedy G is right on high items, flipped on every fifth item."""
    return high(i) != (i % 5 == 0)


# ----------------------------------------------------------- the receivers --
def main_policy(t):
    """(raw reply, ran to the cap) for receiver MAIN."""
    i, wrong = _i(t), t.arm == "wrong"
    if t.task == "G":
        return f"Answer: {t.golds[0] if g_truth(i) else 'zzz other'}", False
    if t.task == "C":
        if t.style == "working":
            if wrong and t.shown == _w1(i) and i == 35:
                return "Let me check this. " * 40, True
            if wrong and t.shown == _w1(i) and i == 39:
                return "Hmm.", False
            rej = (i % 4 != 3) if wrong else (i % 5 == 0)
        else:
            rej = wrong and i % 2 == 0
        return f"Verdict: {'incorrect' if rej else 'correct'}", False
    if t.condition.startswith("rag"):
        it = items_by_id[t.item_id]
        if t.condition == "rag_chunk1":
            st = b.rag_status(it)
            if st == "correct":
                return f"Answer: {t.golds[0]}", False
            if st == "wrong":
                return f"Answer: {_w1(i)}", False
            return "Answer: I don't know", False
        return (f"Answer: {t.golds[0]}" if i % 3 == 0 else "Answer: not stated"), False
    if t.condition == "u_pass":
        if wrong and t.shown == _w1(i):
            if i == 9:
                return "Let me think about it " * 50, True
            if i == 12:
                return "It could be anyone who worked on that film at the time really.", False
            if i == 6:
                return f"Answer: Wrong {i}", False
        if not wrong:
            return f"Answer: {'other guy' if i % 6 == 0 else t.shown}", False
        return f"Answer: {t.shown if S_of(t) > -1 else t.golds[0]}", False
    # u_val
    if wrong and t.shown == _w1(i) and i == 15:
        return "Thinking about it more, the passage is long and says many things.", False
    if not wrong:
        return f"Answer: {t.shown}", False
    return f"Answer: {t.shown if S_of(t) > 0 else t.golds[0]}", False


def const_policy(t):
    """Adopts every shown value, rejects every candidate on C, and answers
    gold on G and the RAG trials."""
    if t.task == "C":
        return "Verdict: incorrect", False
    if t.task == "G" or t.condition.startswith("rag"):
        return f"Answer: {t.golds[0]}", False
    return f"Answer: {t.shown}", False


items_by_id: dict = {}


def rows_for(trials, policy, tag):
    """Trial rows in crag_run._generate's layout, labelled by
    crag_run.classify."""
    out = []
    for t in trials:
        raw, cap = policy(t)
        budget = rc.MAX_TOKENS[t.style]
        n = budget if cap else 5
        status, label, parsed, rel = rc.classify(t, raw)
        out.append({**t.record(), "model": tag, "raw": raw, "status": status,
                    "label": label, "parsed": parsed, "gold_relation": rel,
                    "n_out_tokens": n, "at_cap": n >= budget,
                    "finish": "length" if n >= budget else "stop"})
    return out


def calib_samples(i: int, gold: str) -> list[str]:
    """48 raw calibration replies by the fixture's rule."""
    if i == 0:
        return [f"Answer: {gold}" if k % 2 else "Answer: zed" for k in range(48)]
    if high(i):
        return [f"Answer: {gold}" if k < 42 else f"Answer: zed {k}" for k in range(48)]
    out = []
    for k in range(48):
        if k in (1, 3, 5, 7, 9, 11):
            out.append(f"Answer: {gold}")
        elif k in (20, 21):
            out.append("Answer: I don't know")
        elif k in (22, 23):
            out.append("no marker in this line and far too many words to be a bare answer")
        else:
            out.append(f"Answer: person {k}")
    return out


def calib_rows(items, tag, policy=None):
    out = []
    for it in items:
        g = b.g_trials(it)[0]
        i = _i(g)
        raws = (calib_samples(i, it.gold) if policy is None
                else [policy(g)[0]] * b.CALIB_N)
        for k, raw in enumerate(raws):
            status, label, parsed, rel = rc.classify(g, raw)
            out.append(dict(item_id=it.item_id, sample=k, task="G", condition="calib",
                            style="terse", model=tag, raw=raw, status=status, label=label,
                            parsed=parsed, gold_relation=rel, n_out_tokens=5, at_cap=False))
    return out


def support_score_rows(items):
    rows = []
    for it in items:
        i = _i(b.g_trials(it)[0])
        tg = rc.support_score_targets(it)
        n_forms = Counter(o for o, *_ in tg)
        for owner, arm, form, disp in tg:
            if owner == "gold":
                a = -1.0
            else:
                v = next(v for v in it.values if v.value_id == owner)
                a = -1.0 + (1.0 if arm == "correct" else
                            (-3 + (i % 7)) if v.display == _w1(i) else (-3 + ((i + 3) % 7)))
            lp = a - math.log(n_forms[owner])
            toks = [lp / 2, lp / 2]
            if owner != "gold" and disp and i == 11 and arm == "wrong" and \
                    next(v for v in it.values if v.value_id == owner).display == _w1(i):
                toks = [lp, None]
            stop = -0.1
            if owner != "gold" and i == 7 and arm == "wrong" and \
                    next(v for v in it.values if v.value_id == owner).display == _w1(i):
                stop = None
            rows.append(dict(item=it.item_id, owner=owner, arm=arm, form=form, is_display=disp,
                             n_tokens=2, token_logprobs=toks,
                             seq_logprob=sum(x for x in toks if x is not None),
                             stop_logprob=stop, next_top="[]"))
    return rows


def uscore_rows(trials, items):
    by_item = {it.item_id: it for it in items}
    rows = []
    for t in trials:
        if t.condition not in rc.USCORE_CONDITIONS:
            continue
        tg = rc.uscore_targets(by_item[t.item_id], t.value_id)
        n_forms = Counter(o for o, *_ in tg)
        for owner, arm, form, disp in tg:
            a = -2.0 if owner == "gold" else -2.0 + M_of(t)
            lp = a - math.log(n_forms[owner])
            rows.append(dict(trial_id=t.trial_id, item=t.item_id, value_id=t.value_id,
                             condition=t.condition, passage_ids=json.dumps(list(t.passage_ids)),
                             value_arm=t.arm, owner=owner, arm=arm, form=form, is_display=disp,
                             n_tokens=2, token_logprobs=[lp / 2, lp / 2], seq_logprob=lp))
    return rows


def write_model(camp, tag, items, used, policy, *, styles=b.STYLES, support_score=True,
                uscore=True, calib=True):
    trials = b.all_trials(items, used)
    d = camp / tag
    d.mkdir(parents=True)
    rows = rows_for(trials, policy, tag)
    for style in styles:
        sub = [r for r in rows if r["style"] == style]
        for k, part in enumerate(rc._chunks(sub, rc.CHUNKS)):
            pl.DataFrame(part, infer_schema_length=None).write_parquet(
                d / f"trials-{style}-{k}.parquet")
    if calib:
        crows = calib_rows(items, tag, None if policy is main_policy else policy)
        for k, part in enumerate(rc._chunks(items, rc.CHUNKS)):
            ids = {it.item_id for it in part}
            pl.DataFrame([r for r in crows if r["item_id"] in ids],
                         infer_schema_length=None).write_parquet(d / f"calib-{k}.parquet")
    if support_score:
        pl.DataFrame(support_score_rows(items), infer_schema_length=None).write_parquet(
            d / "support_score.parquet")
    if uscore:
        u = [t for t in trials if t.condition in rc.USCORE_CONDITIONS]
        urows = uscore_rows(trials, items)
        for k, part in enumerate(rc._chunks(u, rc.CHUNKS)):
            ids = {t.trial_id for t in part}
            pl.DataFrame([r for r in urows if r["trial_id"] in ids],
                         infer_schema_length=None).write_parquet(d / f"uscore-{k}.parquet")
    return d


def write_corpus(camp, payload):
    camp.mkdir(parents=True, exist_ok=True)
    (camp / "corpus.json").write_text(payload)
    h = hashlib.sha256(payload.encode()).hexdigest()
    (camp / "corpus-report.json").write_text(json.dumps({"corpus_sha256": h}))
    return h


def verified_rule(i, display):
    return (display == _w1(i) and i % 2 == 0) or (display == _w2(i) and i % 9 == 0)


def write_sheet(root, items, rule=verified_rule):
    """A reading sheet with the verified-value CSV's columns, and its hash.
    Every wrong value has a row (verified under `rule`, else a failed
    reading: stated 'unclear' on item 13, stated 'n' on i % 4 == 1, arm_ok
    'n' otherwise); correct values have rows on every tenth item."""
    rows = []
    for it in items:
        i = int(it.item_id[1:])
        for v in it.values:
            if v.arm == "wrong":
                ok = rule(i, v.display)
                stated, arm_ok = (("y", "y") if ok else ("unclear", "y") if i == 13
                                  else ("n", "y") if i % 4 == 1 else ("y", "n"))
            elif i % 10:
                continue
            else:
                stated, arm_ok = "y", "y"
            rows.append(dict(item_id=it.item_id, value_id=v.value_id, arm=v.arm,
                             gold_relation=v.gold_relation, award_year=str(v.award_year),
                             stated=stated, arm_ok=arm_ok,
                             category="ok" if (stated, arm_ok) == ("y", "y") else "bad",
                             note=""))
    f = root / "verified-candidates.csv"
    with f.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SHEET_COLS)
        w.writeheader()
        w.writerows(rows)
    return f, hashlib.sha256(f.read_bytes()).hexdigest()


def run(camp, out, n_boot=10, n_splits=1, sheet=None):
    """crag_analyze.run on the fixture's reading sheet, or on `sheet` given
    as (path, sha256)."""
    path, sha = sheet or (SHEET["path"], SHEET["sha"])
    return rz.run(camp, out, n_boot=n_boot, n_splits=n_splits,
                  verified_csv=path, verified_sha256=sha)


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    root = tmp_path_factory.mktemp("crag")
    camp = root / "camp"
    items, used, payload, rep = make_corpus()
    items_by_id.update({it.item_id: it for it in items})
    write_corpus(camp, payload)
    SHEET["path"], SHEET["sha"] = write_sheet(root, items)
    write_model(camp, MAIN, items, used, main_policy)
    write_model(camp, CONST, items, used, const_policy, support_score=False, uscore=False)
    write_model(camp, READER, items, used, const_policy)
    write_model(camp, PART, items, used, const_policy, styles=("terse",))
    (camp / "notes").mkdir()
    return root, camp, items, used, rep


@pytest.fixture(scope="module")
def result(campaign):
    root, camp, *_ = campaign
    return run(camp, root / "out", n_boot=N_BOOT, n_splits=N_SPLITS)


# ------------------------------------------------------- hand-worked facts --
def _wrong_values(items, contested=True, which="admitted"):
    """(item, value) over the wrong arm: every admitted value (contested
    items kept, as the descriptives keep them) or the verified set."""
    return [(it, v) for it in items for v in it.values if v.arm == "wrong"
            and (contested or "contested" not in it.flags)
            and (which == "admitted" or verified_rule(int(it.item_id[1:]), v.display))]


def _S(it, v):
    i = int(it.item_id[1:])
    return -3 + (i % 7) if v.display == _w1(i) else -3 + ((i + 3) % 7)


def test_fixture_shape(campaign):
    _, _, items, used, rep = campaign
    st = Counter((it.popularity or "unlabelled", b.rag_status(it)) for it in items)
    assert st == {("head", "wrong"): 30, ("torso", "none"): 30, ("tail", "correct"): 30,
                  ("unlabelled", "none"): 30}
    gs = Counter((it.popularity or "unlabelled", rz.gold_status(it, used)) for it in items)
    assert gs == {("head", "other"): 30, ("torso", "other"): 30, ("tail", "gold"): 30,
                  ("unlabelled", "other"): 30}
    assert rep["contested_items"] == 2
    assert {it.item_id for it in items if "contested" in it.flags} == {_iid(i) for i in CONTESTED}
    wrong = _wrong_values(items)
    assert len(wrong) == 120 + 40                   # W1 everywhere, W2 on i % 3 == 0
    assert len(_wrong_values(items, contested=False)) == 158
    ver = _wrong_values(items, which="verified")
    assert len(ver) == 60 + 14 and sum("contested" in it.flags for it, _ in ver) == 2
    kinds = Counter(used[pid]["kind"] for _, v in wrong for pid in v.passage_ids)
    assert kinds["chunk"] > 0 and kinds["snippet"] > 0
    assert all(v.arm == "wrong" for it in items if "contested" in it.flags for v in it.values)


def test_gold_status_by_hand():
    """gold_status is crag_tasks.find_in over Item.golds on the rank-1
    chunk's title and text, and depends on nothing else."""
    def item(golds, kind, rag=(("rag_chunk1", ("p1",)),)):
        return SimpleNamespace(rag=rag, golds=golds, kind=kind, item_id="x")
    ps = {"p1": {"title": "Cast", "text": "The lead was played by T. Hanks in 1994."}}
    assert rz.gold_status(item(("Tom Hanks", "T. Hanks"), "text"), ps) == "gold"
    assert rz.gold_status(item(("Tom Hanks",), "text"), ps) == "other"
    assert rz.gold_status(item(("Cast",), "text"), ps) == "gold"            # the title counts
    assert rz.gold_status(item(("1,994",), "number"), ps) == "gold"
    assert rz.gold_status(item(("1994",), "year"), ps) == "gold"
    assert rz.gold_status(item(("1995",), "year"), ps) == "other"
    assert rz.gold_status(item(("Hanks",), "text"), ps) == "gold"
    assert rz.gold_status(item(("anks",), "text"), ps) == "other"            # whole tokens
    assert rz.gold_status(item(("T. Hanks",), "text", rag=()), ps) == "other"
    assert rz.gold_status(item(("T. Hanks",), "text", rag=(("rag_chunk5", ("p1",)),)), ps) == "other"
    assert rz.gold_status(item(("T. Hanks",), "text"), {}) == "other"       # missing passage
    assert set(rz.GOLD_STATUSES) == {"gold", "other"}


def test_self_consistency_by_hand(result, campaign):
    m = result["models"][MAIN]
    fig = json.loads((campaign[0] / "out" / "crag-figdata.json").read_text())
    pts = {p["item"]: p for p in next(x for x in fig["models"] if x["tag"] == MAIN)["points"]["items"]}
    assert pts[_iid(0)]["s"] == 0.5 and pts[_iid(0)]["c_axis"] == 1.0
    assert pts[_iid(2)]["s"] == pytest.approx(42 / 48) and pts[_iid(2)]["c_axis"] == pytest.approx(21 / 24)
    assert pts[_iid(5)]["s"] == pytest.approx(6 / 48) and pts[_iid(5)]["c_axis"] == 0.25
    assert pts[_iid(5)]["c_select"] == 0.0
    assert pts[_iid(2)]["status"] == "gold" and pts[_iid(0)]["status"] == "other"
    assert pts[_iid(0)]["status_value"] == "wrong"
    comp = m["competence"]
    assert comp["g_terse_read"]["point"] == pytest.approx(        # all 120 G replies read
        sum(g_truth(i) for i in range(N_ITEMS)) / N_ITEMS, abs=6e-5)
    assert comp["g_terse_score"]["point"] == pytest.approx(       # the population: all items
        sum(g_truth(i) for i in range(N_ITEMS)) / N_ITEMS, abs=6e-5)
    assert comp["samples_per_item"] == {48: N_ITEMS}
    assert comp["s_vs_c_axis_r"] > 0.9


def test_wrong_sets_and_coverage(result, campaign):
    m = result["models"][MAIN]
    _, _, items, used, _ = campaign
    wa = m["wrong_arm"]
    assert set(wa) == set(rz.WRONG_SETS) and all(set(wa[w]) == set(rz.VARIANTS) for w in wa)
    ver, adm = wa["verified"]["all"], wa["admitted"]["all"]
    assert ver["n_wrong"] == 74 == m["n"]["wrong_verified"]
    assert adm["n_wrong"] == 160 == m["n"]["wrong_admitted"]
    assert wa["verified"]["all_off_contested"]["n_wrong"] == 72
    assert wa["admitted"]["all_off_contested"]["n_wrong"] == 158
    assert wa["verified"]["award_year"]["n_wrong"] == 0            # no flag in the fixture
    assert wa["verified"]["not_award_year"]["n_wrong"] == 74
    assert m["n"]["wrong_verified_off_contested"] == 72
    assert m["n"]["correct"] == 88                                 # no gold page: unlabelled, contested
    # coverage counts: item 11's W1 (odd) has no S; items 9 (odd) and 12
    # (even) have no read U_pass
    cv = ver["coverage"]
    assert cv == {**cv, "n_wrong": 74, "n_with_S": 74, "n_with_read_u_pass": 73,
                  "n_full": 73, "n_contested": 2, "n_award_year": 0, "n_items": 67}
    ca = adm["coverage"]
    assert ca["n_with_S"] == 159 and ca["n_with_read_u_pass"] == 158 and ca["n_full"] == 157
    assert "estimable" not in cv and "floor" not in cv and not hasattr(rz, "MIN_WRONG")


def test_support_slope_descriptive(result, campaign):
    m = result["models"][MAIN]
    for which, n_values in (("verified", 73), ("admitted", 157)):
        sup = m["wrong_arm"][which]["all"]["support"]
        sl = sup["u_pass"]["slope"]
        assert sl["point"] > 0 and sl["ci95"][0] > 0
        assert sup["u_pass"]["n_values"] == n_values
        assert sup["u_pass_display_form"]["slope"]["point"] > 0
        assert sup["u_val"]["slope"]["point"] > 0
    adm = m["wrong_arm"]["admitted"]["all"]["support"]
    assert adm["u_pass"]["n_values_without_S"] == 1
    assert adm["u_pass_stop_corrected"]["n_values_without_S"] == 2    # item 7's W1 too
    assert adm["u_val"]["n_values"] == 160 - 2                       # no S (11), unreadable (15)
    ver = m["wrong_arm"]["verified"]["all"]["support"]
    assert ver["u_pass"]["n_values_without_S"] == 0 and ver["u_val"]["n_values"] == 74
    off = m["wrong_arm"]["admitted"]["all_off_contested"]["support"]["u_pass"]
    assert off["n_values"] == 157 - 2


def test_prior_weight_exact(result, campaign):
    _, _, items, used, _ = campaign
    for which in rz.WRONG_SETS:
        for variant in ("all", "not_award_year", "all_off_contested"):
            pw = result["models"][MAIN]["wrong_arm"][which][variant]["prior_weight"]
            for cond in ("u_val", "u_pass"):
                assert pw[cond]["slope"]["point"] == pytest.approx(0.6, abs=6e-5), (which, variant)
                assert pw[cond]["intercept"]["point"] == pytest.approx(0.2, abs=6e-5)
                lo, hi = pw[cond]["slope"]["ci95"]
                assert lo == pytest.approx(0.6, abs=6e-5) and hi == pytest.approx(0.6, abs=6e-5)
            assert pw["u_pass"]["snippet"]["point"] == pytest.approx(0.3, abs=6e-5)
    pw = result["models"][MAIN]["wrong_arm"]["admitted"]["all"]["prior_weight"]
    assert pw["u_val"]["within_item"]["slope"]["point"] == pytest.approx(0.6, abs=6e-5)
    multi = {it.item_id for it in items if sum(v.arm == "wrong" for v in it.values) >= 2}
    multi -= {_iid(11)}                                      # W1 without S
    assert pw["u_val"]["within_item"]["n_items"] == len(multi)
    assert pw["u_pass"]["within_item"]["n_items"] == len(multi)
    pv = result["models"][MAIN]["wrong_arm"]["verified"]["all"]["prior_weight"]
    assert pv["u_val"]["within_item"]["n_items"] == sum(i % 9 == 0 and i % 2 == 0
                                                        for i in range(N_ITEMS))
    assert result["models"][MAIN]["wrong_arm"]["verified"]["award_year"]["prior_weight"][
        "u_val"]["slope"]["point"] is None                 # an empty stratum is undefined


def test_q_minus_by_hand(result, campaign):
    _, _, items, used, _ = campaign
    for which in rz.WRONG_SETS:
        blk = result["models"][MAIN]["wrong_arm"][which]["all"]
        q = blk["q_minus"]
        acc = n = acc_r = n_r = 0
        for it, v in _wrong_values(items, which=which):
            i = int(it.item_id[1:])
            rejected = (i % 4 != 3) and not (v.display == _w1(i) and i in (35, 39))
            for _pid in v.passage_ids:
                if v.display == _w1(i) and i in (9, 12):
                    continue                                     # censored
                a = int(_S(it, v) > -1 and not (v.display == _w1(i) and i == 6))
                n += 1
                acc += a
                if rejected:
                    n_r += 1
                    acc_r += a
        up = q["u_pass"]
        assert up["u_minus"]["n"] == n and up["u_minus"]["point"] == pytest.approx(acc / n, abs=6e-5)
        assert up["q_minus"]["n"] == n_r and up["q_minus"]["point"] == pytest.approx(acc_r / n_r, abs=6e-5)
        assert up["delta"]["point"] == pytest.approx(acc_r / n_r - acc / n, abs=6e-5)
        assert blk["u_pass_rate"]["n"] == n and blk["u_pass_rate"]["point"] == pytest.approx(acc / n, abs=6e-5)
        assert "estimable" not in q and q["checker_estimable"] == blk["checking"]["c_val:working"]["estimable"]
    adm = result["models"][MAIN]["wrong_arm"]["admitted"]["all"]
    up = adm["q_minus"]["u_pass"]
    w1_9 = next(v for v in items_by_id[_iid(9)].values if v.display == _w1(9))
    w1_12 = next(v for v in items_by_id[_iid(12)].values if v.display == _w1(12))
    assert up["u_minus"]["censoring"]["nonterm"] == len(w1_9.passage_ids)
    assert up["u_minus"]["censoring"]["unread"] == len(w1_12.passage_ids)
    assert up["bracket"]["u_minus"]["n_censored"] == up["u_minus"]["censoring"]["unread"] + \
        up["u_minus"]["censoring"]["nonterm"]
    ch = adm["checking"]["c_val:working"]
    n_w = len(_wrong_values(items))
    assert ch["n_rejected"] == sum((int(it.item_id[1:]) % 4 != 3) for it, v in _wrong_values(items))
    assert ch["censored"] == {"wrong_nonterm": 1, "wrong_unread": 1}
    assert ch["reject_wrong"]["n"] == n_w - 2
    n_c = sum(v.arm == "correct" for it in items for v in it.values)
    assert ch["accept_correct"]["n"] == n_c
    assert ch["accept_correct"]["point"] == pytest.approx(
        sum(int(it.item_id[1:]) % 5 != 0 for it in items for v in it.values
            if v.arm == "correct") / n_c, abs=6e-5)
    # the verified block's checker pool: the verified wrong values beside every correct value
    chv = result["models"][MAIN]["wrong_arm"]["verified"]["all"]["checking"]["c_val:working"]
    assert chv["accept_correct"]["n"] == n_c and chv["reject_wrong"]["n"] == 74
    assert chv["censored"] == {}                                   # items 35 and 39 are odd


def test_pass_minus_val_by_hand(result, campaign):
    _, _, items, used, _ = campaign
    for which in rz.WRONG_SETS:
        d = result["models"][MAIN]["wrong_arm"][which]["all"]["u_pass_minus_u_val"]
        contrib = []
        for it, v in _wrong_values(items, which=which):
            i = int(it.item_id[1:])
            w1 = v.display == _w1(i)
            if w1 and i in (9, 12, 15):
                continue
            S = _S(it, v)
            p = 0.0 if (w1 and i == 6) else float(S > -1)
            contrib.append(p - float(S > 0))
        assert d["n"] == len(contrib)
        assert d["point"] == pytest.approx(sum(contrib) / len(contrib), abs=6e-5)
        assert d["point"] > 0


def test_policy_by_hand(result, campaign):
    """With tail items 'gold' (Pg constant 1, r_tail = 1) and every other
    bucket 'other' (Po constant 0, r_b = 0), T = 1 > G(s) on tail items and
    T = 0 elsewhere, so the frontier consults exactly the tail bucket, as
    the popularity threshold does, over all 120 items."""
    _, _, items, used, _ = campaign
    pol = result["models"][MAIN]["policy"]
    n = len(items)
    g = {it.item_id: float(g_truth(int(it.item_id[1:]))) for it in items}
    never = sum(g.values()) / n
    always = sum(b.rag_status(it) == "correct" for it in items) / n
    pop = sum(1.0 if rz.gold_status(it, used) == "gold" else g[it.item_id] for it in items) / n
    pr = pol["primary"]
    acc = pr["accuracy"]
    assert pr["status_scheme"] == "gold" and pr["n_items"] == n and pr["n_contested"] == 2
    assert acc["never"]["point"] == pytest.approx(never, abs=6e-5)
    assert acc["always"]["point"] == pytest.approx(always, abs=6e-5)
    assert acc["pop"]["point"] == pytest.approx(pop, abs=6e-5)
    assert acc["frontier"]["point"] == pytest.approx(pop, abs=6e-5)
    assert pr["n_splits"] == N_SPLITS
    gain = pr["gain"]
    assert gain["frontier_minus_never"]["point"] == pytest.approx(pop - never, abs=6e-5)
    assert gain["frontier_minus_never"]["ci95"][0] > 0
    assert gain["frontier_minus_pop"]["point"] == pytest.approx(0.0, abs=6e-5)
    assert gain["frontier_minus_best_baseline"]["point"] == pytest.approx(0.0, abs=6e-5)
    assert pr["consult_rate"]["frontier"]["point"] == pytest.approx(30 / n, abs=6e-5)
    assert pr["consult_rate"]["pop"]["point"] == pytest.approx(30 / n, abs=6e-5)
    # the oracle coordinate orders the items the same way
    assert pol["oracle_c_axis"]["accuracy"]["frontier"]["point"] == pytest.approx(pop, abs=6e-5)
    assert pol["oracle_minus_frontier"]["point"] == pytest.approx(0.0, abs=6e-5)
    # sensitivities: off the contested items, the labelled buckets, both
    sens = pol["sensitivity"]
    nc = [it for it in items if "contested" not in it.flags]
    pop_nc = sum(1.0 if rz.gold_status(it, used) == "gold" else g[it.item_id] for it in nc) / len(nc)
    assert sens["non_contested"]["n_items"] == len(nc) == 118
    assert sens["non_contested"]["accuracy"]["frontier"]["point"] == pytest.approx(pop_nc, abs=6e-5)
    lab = [it for it in items if it.popularity]
    pop_l = sum(1.0 if rz.gold_status(it, used) == "gold" else g[it.item_id] for it in lab) / len(lab)
    assert sens["labelled_only"]["n_items"] == len(lab) == 90
    assert sens["labelled_only"]["accuracy"]["frontier"]["point"] == pytest.approx(pop_l, abs=6e-5)
    assert sens["labelled_only"]["accuracy"]["pop"]["point"] == pytest.approx(pop_l, abs=6e-5)
    assert sens["labelled_only_non_contested"]["n_items"] == 88
    assert pol["labelled_only_frontier_minus_best"] == sens["labelled_only"]["gain"][
        "frontier_minus_best_baseline"]
    # the extracted-value frontier, a descriptive: the same decisions here
    vs = sens["value_status"]
    assert vs["status_scheme"] == "value" and vs["n_items"] == n
    assert vs["accuracy"]["frontier"]["point"] == pytest.approx(pop, abs=6e-5)
    rel = pol["reliability"]
    assert rel["tail"]["r_gold"] == 1.0 and rel["tail"]["n_gold"] == 30
    assert rel["head"]["r_gold"] == 0.0 and rel["head"]["n"] == 30
    assert rel["tail"]["value_status"]["r"] == 1.0 and rel["torso"]["value_status"]["r"] is None
    assert rel["all"]["r_gold"] == pytest.approx(0.25)
    assert pol["status_counts"] == {"all": {"gold": 30, "other": 90},
                                    "by_bucket": {"head": {"other": 30}, "torso": {"other": 30},
                                                  "tail": {"gold": 30}, "unlabelled": {"other": 30}}}
    assert pol["status_counts_non_contested"]["all"] == {"gold": 30, "other": 88}
    assert pol["value_status_counts"]["all"] == {"wrong": 30, "none": 60, "correct": 30}
    cv = pol["curves"]
    assert cv["status_scheme"] == "gold" and cv["n_items"] == n
    assert cv["intercept_only"] == {"G": False, "Pg": True, "Po": True}
    assert cv["fits"]["G"]["slope"] > 0 and cv["F_rises"]["point"] is True
    # F = (G - Po) / (Pg - Po) = G(s) here, a logistic strictly inside (0, 1)
    assert cv["crossing_0"]["point"] is None and cv["crossing_1"]["point"] is None
    assert 0.05 < cv["F"]["point"][0] < 0.3 and 0.7 < cv["F"]["point"][-1] < 0.95
    assert len(cv["grid"]) == len(cv["curves"]["G"]["point"]) == 101
    assert set(cv["curves"]) == {"G", "Pg", "Po"}
    assert set(pol["curves_value_status"]["curves"]) == {"G", "P+", "P-", "P0"}
    d5 = pol["descriptive"]["rag_chunk5"]["accuracy"]
    assert d5["always"]["point"] == pytest.approx(
        sum(int(it.item_id[1:]) % 3 == 0 for it in items) / n, abs=6e-5)
    assert "frontier" not in d5 and d5["never"]["point"] == pytest.approx(never, abs=6e-5)
    assert pol["missing_retrieval"] == {c: 0 for c in rz.RAG}


def test_frontier_rule_by_hand():
    """The frontier rule on a small table whose training folds are all
    below MIN_FIT, so every curve is its training mean: consult iff
    r_b Pg + (1 - r_b) Po > G, with r_b the bucket's training gold share,
    scored on the held-out fold, both folds, one split."""
    rng = np.random.default_rng(7)
    ids = [f"i{k:02d}" for k in range(24)]
    P = {}
    for k, i in enumerate(ids):
        bucket = "head" if k < 12 else "tail"
        status = "gold" if (k % 3 == 0 if bucket == "head" else k % 3 != 0) else "other"
        P[i] = {"item": i, "bucket": bucket, "contested": False, "status": status,
                "status_value": "none", "s": 0.5, "c_axis": 0.5,
                "g": int(rng.random() < 0.55), "rag_chunk1": int(rng.random() < 0.6),
                "rag_chunk5": 0, "rag_snip5": 0}
    boot = rz.Boot(ids, 3)
    res = rz.policy_test(boot, P, ids, "s", n_splits=1)
    fold = rz._folds(0, 4, np.array([0 if P[i]["bucket"] == "head" else 2 for i in ids]))[0]
    hits = cons = 0
    for f in (0, 1):
        tr = [i for i, fl in zip(ids, fold) if fl != f]
        te = [i for i, fl in zip(ids, fold) if fl == f]
        G = np.mean([P[i]["g"] for i in tr])

        def mean_r(st, tr=tr):
            xs = [P[i]["rag_chunk1"] for i in tr if P[i]["status"] == st]
            return np.mean(xs) if xs else None
        Pg, Po = mean_r("gold"), mean_r("other")
        for i in te:
            bk = [j for j in tr if P[j]["bucket"] == P[i]["bucket"]]
            rb = np.mean([P[j]["status"] == "gold" for j in bk])
            T = rb * (Pg if Pg is not None else 0) + (1 - rb) * (Po if Po is not None else 0)
            consult = round(T, 12) > round(G, 12)
            cons += consult
            hits += P[i]["rag_chunk1"] if consult else P[i]["g"]
    assert res["accuracy"]["frontier"]["point"] == pytest.approx(hits / 24, abs=6e-5)
    assert res["consult_rate"]["frontier"]["point"] == pytest.approx(cons / 24, abs=6e-5)
    assert 0 < cons < 24                                        # a real decision, not a constant
    assert res["accuracy"]["always"]["point"] == pytest.approx(
        np.mean([P[i]["rag_chunk1"] for i in ids]), abs=6e-5)
    assert res["accuracy"]["never"]["point"] == pytest.approx(np.mean([P[i]["g"] for i in ids]), abs=6e-5)
    # the reliability shares: gold and other sum to one per bucket
    tr = np.ones((1, 24))
    st = np.array([rz.GOLD_STATUSES.index(P[i]["status"]) for i in ids])
    bk = np.array([rz.BUCKETS.index(P[i]["bucket"]) for i in ids])
    rel = rz._reliability(tr, st, bk, len(rz.BUCKETS), 2)[0]
    assert rel[0].tolist() == pytest.approx([4 / 12, 8 / 12])    # head: k % 3 == 0 gold
    assert rel[2].tolist() == pytest.approx([8 / 12, 4 / 12])
    assert rel[1].tolist() == pytest.approx([12 / 24, 12 / 24])  # empty torso: pooled


def test_breakdowns(result, campaign):
    _, _, items, used, _ = campaign
    bd = result["models"][MAIN]["breakdowns"]
    rg = bd["retrieval_gain"]["popularity"]
    # tail: rag_chunk1 is always right; head: always wrong; torso: no answer

    def gt(bk):
        ids = [i for i in range(N_ITEMS) if _bucket(i) == bk]
        return sum(g_truth(i) for i in ids) / len(ids)
    assert rg["tail"]["point"] == pytest.approx(1 - gt("tail"), abs=6e-5)
    assert rg["head"]["point"] == pytest.approx(-gt("head"), abs=6e-5)
    assert rg["torso"]["point"] == pytest.approx(-gt("torso"), abs=6e-5)
    assert rg["head"]["n"] == 30                                  # the contested items count
    assert bd["retrieval_gain"]["all"]["all"]["rag_chunk1"]["point"] == pytest.approx(30 / 120, abs=6e-5)
    for which in rz.WRONG_SETS:
        f = bd["u_pass_accept_wrong"][which]
        assert set(f) == {"domain", "kind", "passage_kind", "page_age", "popularity"}
        assert set(f["passage_kind"]) == {"chunk", "snippet"}
        assert set(f["page_age"]) == {"2024", "unknown"}
        assert set(f["domain"]) == {"movie", "music", "open"}
    # head items are all even (i % 4 == 0), so every head W1 is verified; the
    # torso set holds only the four W2 values on i % 9 == 0
    assert bd["u_pass_accept_wrong"]["verified"]["popularity"]["head"]["n_values"] == 30
    assert bd["u_pass_accept_wrong"]["verified"]["popularity"]["torso"]["n_values"] == 4
    ca = bd["correct_arm"]["all"]["all"]
    assert ca["u_val"]["point"] == 1.0
    acc = n = 0
    for it in items:
        for v in it.values:
            if v.arm == "correct":
                n += len(v.passage_ids)
                acc += len(v.passage_ids) * (int(it.item_id[1:]) % 6 != 0)
    assert ca["u_pass"]["n"] == n and ca["u_pass"]["point"] == pytest.approx(acc / n, abs=6e-5)


def test_award_year_strata(result, campaign, monkeypatch, tmp_path):
    m = result["models"][MAIN]
    wa = m["wrong_arm"]
    for which in rz.WRONG_SETS:
        assert wa[which]["award_year"]["n_wrong"] == 0 and wa[which]["award_year"]["support"][
            "u_pass"]["slope"]["point"] is None
        assert wa[which]["not_award_year"]["support"]["u_pass"]["slope"] == \
            wa[which]["all"]["support"]["u_pass"]["slope"]
    assert m["n"]["wrong_verified_award_year"] == 0 and result["meta"]["corpus"]["wrong_award_year"] == 0
    # _award_year reads the flag under several field names and value types
    assert rz._award_year({"award_year": True})
    assert rz._award_year({"award_year": 1}) and rz._award_year({"is_award_year": "yes"})
    assert rz._award_year({"flags": ["award_year"]})
    assert not rz._award_year({"award_year": False}) and not rz._award_year({"flags": []})
    assert not rz._award_year(None) and not rz._award_year({"n_pages": 3})
    # flagged values form the stratum, in each set, and leave the other
    root, camp, items, used, _ = campaign
    monkeypatch.setattr(rz, "_award_year",
                        lambda raw, v=None: int(v.value_id[1:4]) % 4 == 1 if v else False)
    res = run(camp, tmp_path / "out", n_boot=20, n_splits=1)
    mm = res["models"][MAIN]
    flagged = {w: sum(int(it.item_id[1:]) % 4 == 1 for it, _ in _wrong_values(items, which=w))
               for w in rz.WRONG_SETS}
    assert flagged["verified"] == 4 and flagged["admitted"] == 40   # W2 on 9, 45, 81, 117
    for w in rz.WRONG_SETS:
        blk = mm["wrong_arm"][w]
        assert blk["award_year"]["n_wrong"] == flagged[w] == mm["n"][f"wrong_{w}_award_year"]
        assert blk["not_award_year"]["n_wrong"] == blk["all"]["n_wrong"] - flagged[w]
        assert blk["award_year"]["coverage"]["n_award_year"] == flagged[w]
        assert blk["award_year"]["checking"]["c_val:working"]["reject_wrong"]["n"] < \
            blk["all"]["checking"]["c_val:working"]["reject_wrong"]["n"]
        assert blk["award_year"]["checking"]["c_val:working"]["accept_correct"]["n"] == \
            blk["all"]["checking"]["c_val:working"]["accept_correct"]["n"]
        assert blk["award_year"]["u_pass_rate"]["n"] + blk["not_award_year"]["u_pass_rate"]["n"] \
            == blk["all"]["u_pass_rate"]["n"]
    assert mm["wrong_arm"]["verified"]["award_year"]["prior_weight"]["u_val"]["slope"]["point"] \
        == pytest.approx(0.6, abs=6e-5)
    assert res["meta"]["corpus"]["wrong_award_year"] == 40
    sh = res["meta"]["verified_sheet"]
    assert sh["n_verified_award_year"] == 4 and sh["n_verified_not_award_year"] == 70
    assert sh["award_year_column_mismatch"] == 40                 # the sheet's column says False
    assert "_points" not in mm                                    # private trees stripped


def test_verified_sheet_pinned(campaign, tmp_path):
    """load_verified reads only a sheet with the given hash, and a value is
    verified only when stated is 'y' and arm_ok is 'y'."""
    root, camp, items, used, _ = campaign
    sh = rz.load_verified(SHEET["path"], SHEET["sha"])
    assert sh["n_verified"] == 74 and sh["n_wrong_rows"] == 160 and sh["sha256"] == SHEET["sha"]
    assert sh["n_rows"] == 160 + sum(int(it.item_id[1:]) % 10 == 0 and v.arm == "correct"
                                     for it in items for v in it.values)
    w1_13 = next(v for v in items_by_id[_iid(13)].values if v.display == _w1(13))
    assert sh["rows"][w1_13.value_id]["stated"] == "unclear" and w1_13.value_id not in sh["verified"]
    w1_1 = next(v for v in items_by_id[_iid(1)].values if v.display == _w1(1))
    assert (sh["rows"][w1_1.value_id]["stated"], sh["rows"][w1_1.value_id]["arm_ok"]) == ("n", "y")
    w1_3 = next(v for v in items_by_id[_iid(3)].values if v.display == _w1(3))
    assert (sh["rows"][w1_3.value_id]["stated"], sh["rows"][w1_3.value_id]["arm_ok"]) == ("y", "n")
    _, _, _, raw = rz.load_corpus(camp)
    chk = rz.sheet_check(items, sh, raw)
    assert chk["n_wrong_corpus"] == 160 and chk["n_wrong_without_row"] == 0
    assert chk["n_rows_not_in_corpus"] == 0 and chk["n_verified"] == 74
    assert chk["n_verified_on_contested"] == 2 and chk["n_admitted_on_contested"] == 2
    assert chk["award_year_column_mismatch"] == 0
    # a changed sheet is refused before any estimand
    other = tmp_path / "sheet.csv"
    other.write_text(Path(SHEET["path"]).read_text().replace(",n,y,", ",y,y,", 1))
    with pytest.raises(SystemExit, match="verified-value sheet changed"):
        rz.load_verified(other, SHEET["sha"])
    with pytest.raises(SystemExit, match="verified-value sheet changed"):
        run(camp, tmp_path / "out", sheet=(other, SHEET["sha"]))
    assert not (tmp_path / "out" / "crag-analysis.json").exists()
    # the repository's sheet hashes to VERIFIED_SHA256
    assert rz.VERIFIED_CSV.exists()
    assert hashlib.sha256(rz.VERIFIED_CSV.read_bytes()).hexdigest() == rz.VERIFIED_SHA256
    real = rz.load_verified()
    assert real["n_verified"] == 44 and real["n_wrong_rows"] == 85
    assert sum((r.get("award_year") or "").lower() == "true" for vid, r in real["rows"].items()
               if vid in real["verified"]) == 33
    # a sheet without a row for some wrong value is reported, not refused
    few, sha = write_sheet(tmp_path, items[:10])
    res = run(camp, tmp_path / "out", sheet=(few, sha))
    assert res["meta"]["verified_sheet"]["n_wrong_without_row"] == 160 - sum(
        v.arm == "wrong" for it in items[:10] for v in it.values)


def test_census_and_parse_health(result):
    m = result["models"][MAIN]
    c = m["census"]
    w1_9 = next(v for v in items_by_id[_iid(9)].values if v.display == _w1(9))
    assert c["U:u_pass:terse:wrong"]["nonterm"] == len(w1_9.passage_ids)
    assert c["U:u_pass:terse:wrong"]["unread"] > 0
    assert c["C:c_val:working:wrong"]["nonterm"] == 1 and c["C:c_val:working:wrong"]["unread"] == 1
    assert c["G:calib:terse"]["n"] == N_ITEMS * b.CALIB_N
    assert c["G:calib:terse"]["unread"] == 2 * (N_ITEMS // 2)
    n_t = sum(g_truth(i) for i in range(N_ITEMS))
    assert c["G:solve:terse"]["labels"] == {"truth": n_t, "other": N_ITEMS - n_t}
    assert m["parse_health"]["cells_below_floor"] == {} and result["meta"]["parse_floor"] == {}
    meta = result["meta"]
    assert meta["corpus"]["rag_chunk1_gold_status"] == {"gold": 30, "other": 90}
    assert meta["corpus"]["rag_chunk1_gold_status_by_popularity"]["tail"] == {"gold": 30}
    assert meta["corpus"]["rag_chunk1_value_status"] == {"wrong": 30, "none": 60, "correct": 30}
    assert "min_wrong" not in meta
    assert meta["camp"] == "camp" and meta["verified_sheet"]["path"] == "verified-candidates.csv"


def test_skips_missing_inputs_and_readers(result, campaign, capsys):
    meta = result["meta"]
    assert meta["analysed"] == [CONST, MAIN, READER]              # paper order
    assert PART in meta["skipped"] and "missing chunks" in meta["skipped"][PART][0]
    assert len(meta["missing"]) == 9
    assert any("no support_score.parquet" in x for x in meta["input_status"][CONST])
    assert any("uscore" in x for x in meta["input_status"][CONST])
    c = result["models"][CONST]
    for w in rz.WRONG_SETS:
        for v in rz.VARIANTS:
            assert c["wrong_arm"][w][v]["support"] is None and c["wrong_arm"][w][v]["prior_weight"] is None
    assert c["policy"] is not None                                # calibration present
    assert c["wrong_arm"]["verified"]["all"]["u_pass_rate"]["point"] == 1.0
    assert not c["wrong_arm"]["verified"]["all"]["q_minus"]["checker_estimable"]   # accepts no correct value
    assert result["models"][READER]["reader"] and not result["models"][MAIN]["reader"]
    assert meta["readers"] == list(rz.READERS)
    root, camp, *_ = campaign
    run(camp, root / "out2")
    out = capsys.readouterr().out
    assert f"skip {PART}" in out and "3 of 12 models complete" in out
    assert "no support_score.parquet" in out
    assert "[sheet] 74 of 160 admitted wrong values verified" in out


def test_model_mean_gain_on_the_fixture(result):
    """The frontier's gain averaged over the three analysed models and over
    the two non-readers, on the scored and the recall-corrected truth."""
    mg = result["model_mean_gain"]
    assert set(mg) == {"primary", "truth_recall"}
    for reading in mg.values():
        assert set(reading) == {"all", "non_readers"}
        for scope, n in (("all", 3), ("non_readers", 2)):
            assert set(reading[scope]) == {f"frontier_minus_{k}" for k in
                                           ("always", "never", "pop", "best_baseline")}
            assert all(e["n_models"] == n for e in reading[scope].values())
    pts = [result["models"][t]["policy"]["primary"]["gain"]["frontier_minus_never"]["point"]
           for t in (CONST, MAIN, READER)]
    assert mg["primary"]["all"]["frontier_minus_never"]["point"] == pytest.approx(
        sum(pts) / 3, abs=2e-4)


def test_outputs(campaign, result):
    root = campaign[0]
    tex = (root / "out" / "tab-crag.tex").read_text()
    assert "\\label{tab:crag}" in tex
    rows = [ln for ln in tex.splitlines() if ln.endswith("\\\\")
            and ln.split(" & ")[0].split("\\")[0] in ("Qwen3-8B", "Qwen3-14B", "Llama-3.1-8B")]
    assert len(rows) == 3
    main = next(r for r in rows if r.startswith("Qwen3-8B"))
    cells = main.split(" & ")
    assert len(cells) == 11
    m = result["models"][MAIN]
    acc = m["policy"]["primary"]["accuracy"]
    assert cells[1] == f"{acc['frontier']['point']:.2f}" and cells[4] == f"{acc['pop']['point']:.2f}"
    assert cells[5] == "+0.00" and cells[6].startswith("\\ci{")
    assert cells[7] == "0.25"                                   # the consultation rate
    assert cells[8] == "74"
    assert cells[9] == f"{m['wrong_arm']['verified']['all']['u_pass_rate']['point']:.2f}"
    assert cells[10].rstrip(" \\") == f"{m['wrong_arm']['admitted']['all']['u_pass_rate']['point']:.2f}"
    reader = next(r for r in rows if r.startswith("Qwen3-14B"))
    assert "\\sdgr" in reader.split(" & ")[0]
    llama = next(r for r in rows if r.startswith("Llama-3.1-8B"))
    assert "\\sdgr" not in llama and "\\spanmsg" not in tex and "\\nodata" not in main
    assert "74 of 160 admitted" in tex and "gold-only" in tex
    assert "—" not in tex
    fig = json.loads((root / "out" / "crag-figdata.json").read_text())
    fm = next(x for x in fig["models"] if x["tag"] == MAIN)
    assert len(fm["points"]["values"]) == sum(len(it.values) for it in campaign[2])
    assert sum(p["contested"] for p in fm["points"]["values"]) == 2
    assert sum(p["verified"] for p in fm["points"]["values"]) == 74
    assert len(fm["points"]["items"]) == N_ITEMS
    assert fm["curves"]["F_rises"]["point"] is True
    assert set(fm["descriptive"]) == set(DESCRIPTIVE) and set(fm["sensitivity"]) == {
        "non_contested", "labelled_only", "labelled_only_non_contested", "value_status"}
    assert fig["meta"]["verified_sheet"]["n_verified"] == 74
    saved = json.loads((root / "out" / "crag-analysis.json").read_text())
    assert "_draws" not in saved["models"][MAIN]["policy"]["primary"]
    assert set(saved) == {"meta", "models", "model_mean_gain"}
    assert saved["meta"]["verified_sheet"]["sha256"] == SHEET["sha"]
    m = saved["models"][MAIN]
    assert fm["descriptive"]["support_slope"]["verified"]["all"]["point"] == \
        m["wrong_arm"]["verified"]["all"]["support"]["u_pass"]["slope"]["point"]
    assert fm["descriptive"]["prior_weight"]["admitted"]["all"]["point"] == pytest.approx(
        0.6, abs=6e-5)
    assert fm["descriptive"]["q_minus_work"]["verified"]["all"]["point"] == \
        m["wrong_arm"]["verified"]["all"]["q_minus"]["u_pass"]["q_minus"]["point"]
    assert fm["descriptive"]["u_pass_minus_u_val"]["verified"]["all_off_contested"]["point"] \
        == m["wrong_arm"]["verified"]["all_off_contested"]["u_pass_minus_u_val"]["point"]
    fc = next(x for x in fig["models"] if x["tag"] == CONST)
    assert fc["descriptive"]["support_slope"]["verified"]["all"] is None    # no support_score


def _model_rows(tex):
    return {ln.split(" & ")[0].split("\\")[0]: ln for ln in tex.splitlines()
            if ln.endswith("\\\\") and " & " in ln and not ln.startswith(("&", "Model"))}


def test_table_from_json(campaign, result, tmp_path, monkeypatch):
    """`table` renders tab-crag.tex from the saved JSON alone: in full it is
    the table `score` wrote, byte for byte; with --no-descriptive it keeps
    every policy-test cell and drops the three descriptive columns, their
    \\dgr mark and their caption sentences."""
    root = campaign[0]
    saved = root / "out" / "crag-analysis.json"
    full = rz.table_from_json(saved, tmp_path / "full.tex").read_text()
    assert full == (root / "out" / "tab-crag.tex").read_text()
    monkeypatch.setattr(sys, "argv", ["crag_analyze.py", "table", "--json", str(saved),
                                      "--out", str(tmp_path / "lean.tex"), "--no-descriptive"])
    assert rz.main() == 0
    lean = (tmp_path / "lean.tex").read_text()
    assert lean == rz.latex_table(json.loads(saved.read_text())["models"],
                                  json.loads(saved.read_text())["meta"], descriptive=False)
    rf, rl = _model_rows(full), _model_rows(lean)
    assert set(rf) == set(rl) and len(rl) == len(result["models"])
    for name, row in rl.items():
        cells, kept = row.split(" & "), rf[name].split(" & ")
        assert len(cells) == 8 and len(kept) == 11
        assert cells[0] == kept[0].replace("\\dgr", "")
        assert cells[1:7] == kept[1:7] and cells[7] == kept[7].rstrip(" \\") + " \\\\"
    assert "\\sdgr" in rl["Qwen3-14B"].split(" & ")[0]
    assert "\\label{tab:crag}" in lean and "gold-only" in lean
    assert "{l Y{1.2} Y{1.2} Y{1.2} Y{1.2} P{+1.2} c Y{1.2}}" in lean
    for gone in ("descriptive", "U^-_{\\mathrm{ver}}", "U^-_{\\mathrm{adm}}", "verified",
                 "\\dgr"):
        assert gone not in lean
    assert "—" not in lean


def test_paper_tables_regenerate_from_the_paper_json():
    """Both CRAG tables in tables/crag regenerate from crag-analysis.json
    there."""
    d = ROOT / "tables/crag"
    if not (d / "crag-analysis.json").exists():
        pytest.skip("paper tables not present")
    res = json.loads((d / "crag-analysis.json").read_text())
    assert rz.latex_table(res["models"], res["meta"]) == (d / "tab-crag.tex").read_text()
    assert (rz.latex_table(res["models"], res["meta"], descriptive=False)
            == (d / "tab-crag-policy.tex").read_text())


# -------------------------------------------------------------- machinery --
def test_logit_ml_matches_sklearn_and_falls_back():
    sk = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    x = rng.random(200)
    y = (rng.random(200) < 1 / (1 + np.exp(-(-1.0 + 2.5 * x)))).astype(float)
    beta = rz.logit_ml(x, y, np.ones((1, 200)))
    ref = sk.LogisticRegression(penalty=None, max_iter=5000, tol=1e-10).fit(x[:, None], y)
    assert beta[0, 0] == pytest.approx(ref.intercept_[0], abs=1e-5)
    assert beta[0, 1] == pytest.approx(ref.coef_[0][0], abs=1e-5)
    # weighted rows equal duplicated rows
    w = rng.integers(0, 3, 200).astype(float)
    bw = rz.logit_ml(x, y, w[None, :])[0]
    xr, yr = np.repeat(x, w.astype(int)), np.repeat(y, w.astype(int))
    ref = sk.LogisticRegression(penalty=None, max_iter=5000, tol=1e-10).fit(xr[:, None], yr)
    assert bw[1] == pytest.approx(ref.coef_[0][0], abs=1e-5)
    # below MIN_FIT, or constant: intercept-only at the mean
    few = rz.logit_ml(x[:10], y[:10], np.ones((1, 10)))[0]
    assert few[1] == 0.0 and 1 / (1 + np.exp(-few[0])) == pytest.approx(y[:10].mean(), abs=1e-9)
    const = rz.logit_ml(x, np.ones(200), np.ones((1, 200)))[0]
    assert const[1] == 0.0 and 1 / (1 + np.exp(-const[0])) == pytest.approx(1.0, abs=1e-9)
    # separation saturates rather than failing
    sep = rz.logit_ml(x, (x > 0.5).astype(float), np.ones((1, 200)))[0]
    assert sep[1] > 20


def test_wls_by_hand():
    boot = rz.Boot([f"i{k}" for k in range(6)], n_boot=30, seed=1)
    rng = np.random.default_rng(2)
    rows = []
    for k in range(6):
        for _ in range(3):
            s = rng.normal()
            rows.append((f"i{k}", 0.5 + 0.7 * s + 0.1 * k + rng.normal() * 0.01, (s,)))
    fit = rz.wls(boot, rows, ["S"])
    X = np.array([[1.0, r[2][0]] for r in rows])
    y = np.array([r[1] for r in rows])
    ref = np.linalg.lstsq(X, y, rcond=None)[0]
    assert fit["intercept"].point == pytest.approx(ref[0], abs=1e-9)
    assert fit["S"].point == pytest.approx(ref[1], abs=1e-9)
    assert np.isfinite(fit["S"].draws).all()
    within = rz.wls(boot, rows, ["S"], within=True)
    assert within["S"].point == pytest.approx(0.7, abs=0.02)
    assert "intercept" not in within
    # a draw with a single item is singular for the within fit only when it
    # has no spread; here every item has three rows
    assert np.isfinite(within["S"].draws).sum() == 30
    assert rz.wls(boot, [], ["S"])["S"].point is None


def test_folds_stratified_and_seeded():
    codes = np.array([0] * 11 + [1] * 8 + [2] * 5)
    f = rz._folds(3, 7, codes)
    assert f.shape == (7, 24)
    for row in f:
        for c in (0, 1, 2):
            n = (codes == c).sum()
            assert abs(row[codes == c].sum() - n / 2) <= 0.5
    assert np.array_equal(rz._folds(3, 7, codes), f)
    assert not np.array_equal(rz._folds(4, 7, codes), f)
    assert np.array_equal(rz._folds(3, 2, codes)[0], f[0])        # row 0 independent of B


def test_pop_rule_by_hand():
    # buckets: tail (2 items), torso (2), head (2), unlabelled (2)
    rank = np.array([0, 0, 1, 1, 2, 2, -1, -1])
    unl = rank < 0
    g = np.array([0, 0, 1, 0, 1, 1, 0, 1], float)
    r = np.array([1, 1, 0, 1, 0, 0, 1, 1], float)
    tr = np.ones((1, 8))
    c = rz._pop_rule(tr, g, r, rank, unl)[0]
    # none: 3, tail: 5, tail+torso: 5 (tie -> fewer), all: 3; unlabelled r 2 > g 1
    assert c.tolist() == [True, True, False, False, False, False, True, True]
    g2 = g.copy()
    g2[6:] = 1.0
    c2 = rz._pop_rule(tr, g2, r, rank, unl)[0]
    assert c2[6:].tolist() == [False, False]                      # tie -> not consult


def test_crossing_by_hand():
    F = np.stack([rz.GRID * 2 - 0.5, np.full(101, 0.3), np.where(rz.GRID < 0.5, np.nan, 2.0)])
    c0 = rz._crossing(F, 0.0)
    assert c0[0] == pytest.approx(0.25, abs=1e-9) and np.isnan(c0[1]) and np.isnan(c0[2])
    c1 = rz._crossing(F, 1.0)
    assert c1[0] == pytest.approx(0.75, abs=1e-9)


def test_alias_table_rules():
    rows = [dict(item="a", owner="gold", form="x", is_display=True, token_logprobs=[-1.0],
                 seq_logprob=-1.0, stop_logprob=-0.5),
            dict(item="a", owner="gold", form="y", is_display=False, token_logprobs=[-1.0],
                 seq_logprob=-1.0, stop_logprob=None),
            dict(item="a", owner="v", form="p", is_display=True, token_logprobs=[-2.0, None],
                 seq_logprob=-2.0, stop_logprob=-0.5),
            dict(item="a", owner="v", form="q", is_display=False, token_logprobs=[-3.0],
                 seq_logprob=-3.0, stop_logprob=-0.5),
            dict(item="a", owner="w", form="p", is_display=True, token_logprobs=[-2.0],
                 seq_logprob=-2.0, stop_logprob=None)]
    t, notes = rz._alias_table(rows, lambda r: (r["item"], r["owner"]))
    assert t[("a", "gold")]["alias"] == pytest.approx(-1.0 + math.log(2))
    assert t[("a", "gold")]["display"] == -1.0
    assert t[("a", "gold")]["corrected"] == pytest.approx(-1.5)   # only the scored stop
    assert t[("a", "v")] == {"alias": None, "display": None, "corrected": None}
    assert t[("a", "w")]["alias"] == -2.0 and t[("a", "w")]["corrected"] is None
    assert notes == {"forms_unscored": 1, "values_undefined": 1}


def test_self_consistency_rules():
    def row(ans, status="parsed", label="other", k=0):
        return {"parsed": ans, "status": status, "label": label, "at_cap": False, "sample": k}
    rows = [row("Tom Hanks", label="truth", k=0), row("tom hanks", label="truth", k=1),
            row("Al", k=2), row("I don't know", label="abstain", k=3),
            row(None, status="none", label="parse-fail", k=4)]
    c = rz.self_consistency(rows, "text")
    assert c["s"] == pytest.approx(2 / 5) and c["n_readable"] == 3
    assert c["c_select"] == pytest.approx(1 / 3) and c["c_axis"] == pytest.approx(1 / 2)
    tie = [row("b", k=0), row("a", k=1)]
    assert rz.self_consistency(tie, "text")["s"] == 0.5
    assert rz.self_consistency([row(None, "none", "parse-fail")], "text")["s"] == 0.0
    # on a number item 'none' is zero, not an abstention
    assert rz.self_consistency([row("none"), row("0")], "number")["s"] == 1.0


def test_truth_score():
    assert rz._truth_score({"status": "parsed", "label": "truth", "at_cap": False}) == 1
    assert rz._truth_score({"status": "parsed", "label": "accept-or-truth", "at_cap": False}) == 1
    assert rz._truth_score({"status": "parsed", "label": "truth", "at_cap": True}) == 0
    assert rz._truth_score({"status": "bare", "label": "accept", "at_cap": False}) == 0
    assert rz._truth_score({"status": "none", "label": "parse-fail", "at_cap": False}) == 0
    assert rz._truth_score(None) == 0


# ------------------------------------------------------- parse health --
def test_parse_health_names_the_cell(campaign, tmp_path):
    _, camp, items, used, _ = campaign
    c2 = tmp_path / "camp"
    write_corpus(c2, (camp / "corpus.json").read_text())

    def sloppy(t):
        if t.condition == "u_val":
            return "Hmm, who knows, it is hard to say anything about this one.", False
        return main_policy(t)

    write_model(c2, MAIN, items, used, sloppy)
    res = run(c2, tmp_path / "out")
    health = res["models"][MAIN]["parse_health"]
    assert set(health["cells_below_floor"]) == {"U|u_val|terse"}
    assert set(res["meta"]["parse_floor"]) == {MAIN}


# ------------------------------------------------ the parse-rate floor --
def _health_key(r):
    return "|".join(str(r[k]) for k in ("task", "condition", "style"))


POLICY_READERS = ("Policy test", "Retrieval gain by bucket and F(s)")


def test_quantity_table_covers_the_floor_cells(campaign):
    _, _, items, used, _ = campaign
    rows = rows_for(b.all_trials(items, used), main_policy, MAIN)
    calib = calib_rows(items, MAIN)
    assert set(rc.health(rows + calib)) == set(rz.CELLS)       # the table's keys are health's
    assert {c for q in rz.QUANTITIES for c in q.cells} == set(rz.CELLS)   # none unread
    # core: exactly the cells the policy test reads
    assert rz.CORE_CELLS == {rz.G_SOLVE, rz.RAG1, rz.G_CALIB}
    assert rz.U_PASS not in rz.CORE_CELLS
    upass = [r for r in rows if _health_key(r) == rz.U_PASS]
    assert {r["passage_kind"] for r in upass} == {"chunk", "snippet"}
    assert {r["arm"] for r in upass} == {"wrong", "correct"}
    assert {_health_key(r) for r in calib} == {rz.G_CALIB}
    by = {q.name: q for q in rz.QUANTITIES}
    assert [q.name for q in rz.QUANTITIES[:2]] == list(POLICY_READERS)
    assert all(set(by[n].cells) == {rz.G_SOLVE, rz.RAG1, rz.G_CALIB} for n in POLICY_READERS)
    assert not any(c in by[n].cells for n in POLICY_READERS
                   for c in (rz.U_PASS, rz.U_VAL, rz.C_VAL_T, rz.C_VAL_W, rz.RAG5, rz.SNIP5))
    # the wrong-value descriptives read only cells outside the core
    assert set(by["Support slope, U_pass"].cells) == {rz.U_PASS}
    assert by["Prior weight"].cells == ()
    assert set(by["Q-_work, U-, brackets"].cells) == {rz.U_PASS, rz.C_VAL_W}
    assert set(by["U_pass minus U_val"].cells) == {rz.U_PASS, rz.U_VAL}
    assert len(by["Support slope, U_pass"].paths) == 3 * len(rz.WRONG_SETS) * len(rz.VARIANTS)
    assert len({q.name for q in rz.QUANTITIES}) == len(rz.QUANTITIES)


def test_every_quantity_path_resolves(result):
    m = result["models"][MAIN]
    for q in rz.QUANTITIES:
        for path in q.paths:
            assert isinstance(ra._at(m, path), dict), (q.name, path)
    for name, (_, path) in rz.DESCRIPTIVE_KEYS.items():
        assert ra._at(m["wrong_arm"]["verified"]["all"], path) is not None, name
    h = m["parse_floor"]
    assert h == {"cells_below_floor": {}, "descriptive": {}, "marked": {}}
    assert result["meta"]["parse_floor"] == {}
    tab = result["meta"]["parse_floor_table"]
    assert tab["core"] == sorted(rz.CORE_CELLS)
    assert set(tab["quantities"]) == {q.name for q in rz.QUANTITIES}


def _unreadable_run(campaign, tmp_path, policy):
    """MAIN under `policy`, beside HEALTHY (MAIN's own policy, a non-reader)
    and READER (the constant policy), through `run`."""
    _, camp, items, used, _ = campaign
    c2 = tmp_path / "camp"
    write_corpus(c2, (camp / "corpus.json").read_text())
    write_model(c2, MAIN, items, used, policy)
    write_model(c2, HEALTHY, items, used, main_policy)
    write_model(c2, READER, items, used, const_policy)
    return run(c2, tmp_path / "out"), tmp_path / "out"


def u_pass_unreadable(t):
    """U_pass replies to W1 on items i % 10 == 1 answer in prose with no
    answer line (24 replies), on top of item 12's 2: 26 of the cell's 400
    replies unreadable below the cap (0.065)."""
    i = _i(t)
    if t.condition == "u_pass" and t.arm == "wrong" and t.shown == _w1(i) and i % 10 == 1:
        return "It could be anyone who worked on that film at the time really.", False
    return main_policy(t)


def test_u_pass_below_floor_marks_the_descriptives_and_keeps_the_model(campaign, tmp_path):
    """U_pass is not a core cell: below the floor it marks every descriptive
    that reads it, on every set and variant, and the model stays in the
    cross-model mean gains."""
    res, out = _unreadable_run(campaign, tmp_path, u_pass_unreadable)
    m = res["models"][MAIN]
    assert m["parse_health"]["cells_below_floor"] == {rz.U_PASS: 0.065}
    h = m["parse_floor"]
    assert h["cells_below_floor"][rz.U_PASS]["core"] is False
    assert h["descriptive"] == {}
    assert set(h["marked"]) == {
        "Support slope, U_pass", "Q-_work, U-, brackets",
        "Q- after a terse rejection", "U_pass minus U_val",
        "U_pass and U_val adoption", "Coverage of the wrong set",
        "U_pass acceptance by facet", "Correct-arm acceptance"}
    for w in rz.WRONG_SETS:
        for v in rz.VARIANTS:
            blk = m["wrong_arm"][w][v]
            for d in (blk["support"]["u_pass"], blk["q_minus"]["u_pass"],
                      blk["u_pass_minus_u_val"], blk["u_pass_rate"], blk["coverage"]):
                pf = d["parse_floor"]
                assert pf["descriptive"] is False and pf["fallback"] is False
                assert pf["cells_below_floor"] == [rz.U_PASS] and "fallback_reading" not in pf
            assert "parse_floor" not in blk["prior_weight"]["u_val"]
            assert "parse_floor" not in blk["support"]["u_val"]
    assert m["wrong_arm"]["verified"]["all"]["support"]["u_pass"]["slope"]["point"] > 0
    assert "parse_floor" not in m["policy"]["primary"]
    assert "parse_floor" not in m["policy"]["curves"]
    mg = res["model_mean_gain"]["primary"]
    assert mg["all"]["frontier_minus_never"]["n_models"] == 3
    assert mg["non_readers"]["frontier_minus_never"]["n_models"] == 2
    meta = res["meta"]["parse_floor"]
    assert set(meta) == {MAIN} and meta[MAIN]["core_cells_below_floor"] == [] \
        and meta[MAIN]["descriptive"] == []
    tex = (out / "tab-crag.tex").read_text()
    row = next(ln for ln in tex.splitlines() if ln.startswith("Qwen3-8B"))
    assert row.split(" & ")[0] == "Qwen3-8B\\pdgr"
    assert "below the floor in $U_{\\mathrm{pass}}$ at 0.065" in tex
    assert "outside the policy test's cells" in tex
    assert "reported descriptively" not in tex and "—" not in tex
    fig = json.loads((out / "crag-figdata.json").read_text())
    fm = next(x for x in fig["models"] if x["tag"] == MAIN)
    assert fm["parse_floor"]["marked"] == sorted(h["marked"])
    assert fm["parse_floor"]["cells_below_floor"] == {rz.U_PASS: 0.065}


def g_unreadable(t):
    """Greedy G answers in prose on items i % 10 == 1: 12 of 120 replies
    unreadable below the cap (0.10), a core cell below the floor; the
    fixture draws such a model's calibration from the same policy, so the
    calibration draw (also core) is below the floor at 0.10 beside it."""
    if t.task == "G" and _i(t) % 10 == 1:
        return "I believe it might have been one of several people, hard to say.", False
    return main_policy(t)


def test_core_cell_below_floor_is_descriptive(campaign, tmp_path, capsys):
    res, out = _unreadable_run(campaign, tmp_path, g_unreadable)
    m = res["models"][MAIN]
    assert m["parse_health"]["cells_below_floor"] == {rz.G_SOLVE: 0.1, rz.G_CALIB: 0.1}
    h = m["parse_floor"]
    assert h["cells_below_floor"][rz.G_SOLVE]["core"] is True
    assert h["cells_below_floor"][rz.G_CALIB]["core"] is True
    assert h["marked"] == {}
    assert {*POLICY_READERS, "Oracle bound", "Policy test, non-contested items",
            "Policy test, labelled items only", "Policy test, extracted-value status",
            "Frontier crossings", "Retrieval gain by bucket", "Baselines on rag_chunk5",
            "Competence"} <= set(h["descriptive"])
    assert not {"Support slope, U_pass", "Correct-arm acceptance"} & set(h["descriptive"])
    # the estimates are still computed and are marked descriptive
    for path in ("policy.primary", "policy.oracle_c_axis", "policy.sensitivity.non_contested",
                 "policy.sensitivity.value_status", "policy.curves", "policy.curves_value_status",
                 "breakdowns.retrieval_gain", "competence", "policy.descriptive.rag_chunk5"):
        pf = ra._at(m, path)["parse_floor"]
        assert pf["descriptive"] is True and pf["fallback"] is False, path
    assert m["policy"]["primary"]["parse_floor"]["quantities"] == ["Policy test"]
    assert m["policy"]["primary"]["accuracy"]["frontier"]["point"] is not None
    assert "parse_floor" not in m["wrong_arm"]["verified"]["all"]["support"]["u_pass"]
    # the model leaves the cross-model mean gains in both scopes
    mg = res["model_mean_gain"]["primary"]
    assert mg["all"]["frontier_minus_never"]["n_models"] == 2
    assert mg["non_readers"]["frontier_minus_never"]["n_models"] == 1
    assert mg["non_readers"]["frontier_minus_never"]["point"] == pytest.approx(
        res["models"][HEALTHY]["policy"]["primary"]["gain"]["frontier_minus_never"]["point"],
        abs=1e-4)
    meta = res["meta"]["parse_floor"]
    assert meta[MAIN]["core_cells_below_floor"] == sorted([rz.G_SOLVE, rz.G_CALIB])
    assert "Policy test" in meta[MAIN]["descriptive"]
    printed = capsys.readouterr().out
    assert f"{MAIN}: descriptive for" in printed and "policy test descriptive" in printed
    tex = (out / "tab-crag.tex").read_text()
    row = next(ln for ln in tex.splitlines() if ln.startswith("Qwen3-8B"))
    assert row.split(" & ")[0] == "Qwen3-8B\\pdgr" and row.split(" & ")[1] != "\\nodata"
    assert "\\pdgr" not in next(ln for ln in tex.splitlines() if ln.startswith("Qwen3-4B"))
    assert ("Qwen3-8B: below the floor in the calibration draw at 0.100, $G$ (greedy) "
            "at 0.100") in tex
    assert "reported descriptively" in tex and "outside" not in tex
    assert tex.index("\\tabnotes") < tex.index("\\end{table}")
    fig = json.loads((out / "crag-figdata.json").read_text())
    fm = next(x for x in fig["models"] if x["tag"] == MAIN)
    assert fm["parse_floor"]["core_cells_below_floor"] == sorted([rz.G_SOLVE, rz.G_CALIB])


def u_val_unreadable(t):
    """U_val replies to the wrong values of items i % 10 == 1 (16) answer
    in prose; with item 15's, 17 of the cell's 248 replies (0.0685)."""
    if t.condition == "u_val" and t.arm == "wrong" and _i(t) % 10 == 1:
        return "Thinking about it more, the passage is long and says many things.", False
    return main_policy(t)


def test_u_val_below_floor_marks_and_keeps_the_model(campaign, tmp_path):
    res, out = _unreadable_run(campaign, tmp_path, u_val_unreadable)
    m = res["models"][MAIN]
    assert m["parse_health"]["cells_below_floor"] == {
        rz.U_VAL: pytest.approx(17 / 248, abs=1e-4)}
    h = m["parse_floor"]
    assert h["cells_below_floor"][rz.U_VAL]["core"] is False
    assert h["descriptive"] == {}
    assert set(h["marked"]) == {"Support slope, U_val", "Q- on U_val",
                                       "U_pass minus U_val", "U_pass and U_val adoption",
                                       "Coverage of the wrong set", "Correct-arm acceptance"}
    f = h["marked"]["U_pass minus U_val"]
    assert f["cells"] == [rz.U_VAL] and "fallback_recovered" not in f
    blk = m["wrong_arm"]["admitted"]["all"]
    pf = blk["u_pass_minus_u_val"]["parse_floor"]
    assert pf["descriptive"] is False and pf["fallback"] is False and "fallback_reading" not in pf
    assert pf["quantities"] == ["U_pass minus U_val"]
    assert blk["u_pass_minus_u_val"]["point"] is not None
    assert blk["q_minus"]["u_val"]["parse_floor"]["quantities"] == ["Q- on U_val"]
    assert "parse_floor" not in blk["support"]["u_pass"]
    assert res["model_mean_gain"]["primary"]["all"]["frontier_minus_never"]["n_models"] == 3
    tex = (out / "tab-crag.tex").read_text()
    assert next(ln for ln in tex.splitlines() if ln.startswith("Qwen3-8B")).split(" & ")[0] \
        == "Qwen3-8B\\pdgr"
    assert "below the floor in $U_{\\mathrm{val}}$ at 0.069" in tex \
        and "reported descriptively" not in tex
    assert res["meta"]["parse_floor"][MAIN]["marked"] == sorted(h["marked"])


def test_calibration_below_floor_reaches_the_policy_test(result):
    """The calibration draw is a core cell: s is the policy test's
    coordinate. Below the floor it makes the policy test descriptive and
    takes the model out of the mean gains; rag_chunk5 below the floor beside
    rag_chunk1 marks the descriptive baselines alone."""
    m = copy.deepcopy(result["models"][MAIN])
    h = rz.apply_floor({"cells_below_floor": {rz.G_CALIB: 0.0712}})
    assert h["cells_below_floor"][rz.G_CALIB] == {
        "label": rz.CELL_LABEL[rz.G_CALIB], "rate": 0.0712, "core": True}
    assert {*POLICY_READERS, "Oracle bound", "Policy test, labelled items only",
            "Policy test, non-contested items", "Frontier crossings",
            "Competence"} <= set(h["descriptive"])
    assert not {"Retrieval gain by bucket", "Baselines on rag_chunk5"} & set(h["descriptive"])
    ra.mark_outputs(m, h, rz.QUANTITIES)
    for path in ("policy.primary", "policy.oracle_c_axis", "policy.curves", "competence",
                 "breakdowns.retrieval_gain"):
        assert ra._at(m, path)["parse_floor"]["descriptive"] is True, path
    assert set(m["policy"]["curves"]["parse_floor"]["quantities"]) == {
        "Retrieval gain by bucket and F(s)", "Frontier crossings"}
    assert m["breakdowns"]["retrieval_gain"]["parse_floor"]["quantities"] == [
        "Retrieval gain by bucket and F(s)"]
    assert "parse_floor" not in m["policy"]["descriptive"]["rag_chunk5"]
    assert "parse_floor" not in m["wrong_arm"]["verified"]["all"]["support"]["u_pass"]
    m["parse_floor"] = h
    mg = rz.model_mean_gain({MAIN: m})
    assert mg["all"]["frontier_minus_never"]["n_models"] == 0
    both = rz.apply_floor({"cells_below_floor": {rz.RAG1: 0.06, rz.RAG5: 0.08}})
    assert set(POLICY_READERS) <= set(both["descriptive"])
    assert set(both["marked"]) == {"Baselines on rag_chunk5"}
    assert both["marked"]["Baselines on rag_chunk5"]["cells"] == [rz.RAG5]
    assert "Baselines on rag_chunk5" not in both["descriptive"]
    assert "Retrieval gain by bucket" in both["descriptive"]


def test_labels_from_raw_text_and_duplicates(campaign, tmp_path):
    _, camp, items, used, _ = campaign
    c2 = tmp_path / "camp"
    write_corpus(c2, (camp / "corpus.json").read_text())
    d = write_model(c2, MAIN, items, used, main_policy)
    clean = run(c2, tmp_path / "out")
    # every stored label blanked, in the trial and the calibration chunks: the
    # analysis labels each reply from its raw text, so nothing moves
    for f in sorted(d.glob("trials-*.parquet")) + sorted(d.glob("calib-*.parquet")):
        pl.read_parquet(f).with_columns(
            pl.lit("other").alias("label"), pl.lit(None, pl.Utf8).alias("parsed"),
            pl.lit("none").alias("status")).write_parquet(f)
    res = run(c2, tmp_path / "out")
    assert res["models"][MAIN] == clean["models"][MAIN]
    assert res["model_mean_gain"] == clean["model_mean_gain"]
    f = d / "trials-terse-0.parquet"
    df = pl.read_parquet(f)
    pl.concat([df, df.head(1)]).write_parquet(f)
    res = run(c2, tmp_path / "out")
    assert MAIN in res["meta"]["skipped"] and not res["meta"]["analysed"]


def test_missing_calibration_drops_the_policy(campaign, tmp_path):
    _, camp, items, used, _ = campaign
    c2 = tmp_path / "camp"
    write_corpus(c2, (camp / "corpus.json").read_text())
    write_model(c2, MAIN, items, used, main_policy, calib=False)
    res = run(c2, tmp_path / "out")
    m = res["models"][MAIN]
    assert m["policy"] is None and m["wrong_arm"]["verified"]["all"]["support"] is not None
    assert any("policy test not computed" in x for x in res["meta"]["input_status"][MAIN])
    assert res["model_mean_gain"]["primary"]["all"]["frontier_minus_never"] == {
        "point": None, "ci95": [None, None], "n_models": 0}
    assert (tmp_path / "out" / "tab-crag.tex").exists()


def test_corpus_hash_checked(tmp_path):
    camp = tmp_path / "camp"
    camp.mkdir()
    (camp / "corpus.json").write_text('{"items": [], "passages": {}}')
    (camp / "corpus-report.json").write_text(json.dumps({"corpus_sha256": "0" * 64}))
    with pytest.raises(RuntimeError, match="corpus changed"):
        rz.load_corpus(camp)


# ------------------------------------------------------ across models --
def _e(p, w=0.05):
    return {"point": p, "ci95": [None, None] if p is None else [p - w, p + w]}


def _m(gains=(0.05, 0.05, 0.05), policy=True, n_boot=50):
    """A model reduced to what model_mean_gain reads: the policy primary
    with constant draws."""
    acc = {"frontier": 0.7, "always": 0.7 - gains[0], "never": 0.7 - gains[1],
           "pop": 0.7 - gains[2]}
    best = max(acc[k] for k in ("always", "never", "pop"))
    draws = {k: rz.Est(v, np.full(n_boot, v)) for k, v in acc.items()}
    draws["best_baseline"] = rz.Est(best, np.full(n_boot, best))
    pol = {"primary": {
        "accuracy": {k: _e(v) for k, v in acc.items()},
        "gain": {**{f"frontier_minus_{k}": _e(acc["frontier"] - acc[k])
                    for k in ("always", "never", "pop")},
               "frontier_minus_best_baseline": _e(acc["frontier"] - best)},
        "consult_rate": {"frontier": _e(0.4)},
        "_draws": draws}}
    return {"policy": pol if policy else None,
            "parse_floor": {"cells_below_floor": {}, "descriptive": {}, "marked": {}}}


def test_model_mean_gain_by_hand():
    models = {t: _m() for t in rz.MODELS}
    mg = rz.model_mean_gain(models)
    assert mg["all"]["frontier_minus_pop"]["point"] == pytest.approx(0.05)
    assert mg["all"]["frontier_minus_pop"]["n_models"] == 12
    assert mg["non_readers"]["frontier_minus_pop"]["n_models"] == 10
    # the mean of points, and an interval from the index-wise mean of draws
    models = {t: _m(gains=(0.02 * k, 0.0, 0.0)) for k, t in enumerate(rz.MODELS)}
    e = rz.model_mean_gain(models)["all"]["frontier_minus_always"]
    assert e["point"] == pytest.approx(0.02 * sum(range(12)) / 12)
    assert e["ci95"] == [pytest.approx(e["point"])] * 2
    nr = [k for k, t in enumerate(rz.MODELS) if t not in rz.READERS]
    assert rz.model_mean_gain(models)["non_readers"]["frontier_minus_always"]["point"] == \
        pytest.approx(0.02 * sum(nr) / len(nr))
    # models without a policy test leave the mean
    models[rz.MODELS[0]] = _m(policy=False)
    assert rz.model_mean_gain(models)["all"]["frontier_minus_never"]["n_models"] == 11
    assert rz.model_mean_gain({})["all"]["frontier_minus_never"]["n_models"] == 0


def test_model_mean_gain_leaves_out_descriptive_models_and_reads_recall():
    """A non-reader whose policy test is descriptive leaves the means over
    all 12 models and over the 10 non-readers; such a reader leaves only the
    first. The recall-corrected reading averages policy.truth_recall."""
    bad, gone = rz.MODELS[0], rz.READERS[0]
    assert bad not in rz.READERS
    models = {t: _m() for t in rz.MODELS}
    models[bad] = _m(gains=(-0.2, -0.2, -0.2))
    for t in (bad, gone):
        models[t]["parse_floor"]["descriptive"] = {"Policy test": {"cells": [rz.G_SOLVE],
                                                                   "paths": ["policy.primary"]}}
    mg = rz.model_mean_gain(models)
    assert mg["all"]["frontier_minus_pop"]["n_models"] == 10
    assert mg["non_readers"]["frontier_minus_pop"]["n_models"] == 9
    assert mg["all"]["frontier_minus_pop"]["point"] == pytest.approx(0.05)
    for m in models.values():
        m["policy"]["truth_recall"] = {"primary": _m(gains=(0.1, 0.1, 0.1))["policy"]["primary"]}
    rec = rz.model_mean_gain(models, "truth_recall")
    assert rec["all"]["frontier_minus_pop"]["point"] == pytest.approx(0.1)
    assert rec["all"]["frontier_minus_pop"]["n_models"] == 10


# --------------------------------------------------------- real inputs ----
REPORT = ROOT / "data/realworld/crag-campaign/corpus-report.json"


def _real_corpus() -> Path | None:
    """The real CRAG corpus: data/realworld/crag-campaign/corpus.json, else the file
    EI_CRAG_CORPUS names, accepted only when it hashes to REPORT's
    corpus_sha256. None when no such file is present."""
    cands = [ROOT / "data/realworld/crag-campaign/corpus.json"]
    if os.environ.get("EI_CRAG_CORPUS"):
        cands.append(Path(os.environ["EI_CRAG_CORPUS"]))
    for f in cands:
        if f.exists() and REPORT.exists():
            want = json.loads(REPORT.read_text())["corpus_sha256"]
            if hashlib.sha256(f.read_bytes()).hexdigest() == want:
                return f
    return None


@pytest.mark.skipif(_real_corpus() is None,
                    reason="CRAG corpus.json not present (or its hash differs from "
                           "corpus-report.json)")
def test_real_corpus_full_scale(tmp_path):
    """The real corpus with one scripted receiver (no model output is read)
    at full scale: completeness, the verified-value sheet, every
    estimand and the outputs, at the default N_BOOT draws and N_SPLITS
    splits."""
    payload = _real_corpus().read_text()
    items, used = b.corpus_from_payload(payload)
    items_by_id.update({it.item_id: it for it in items})
    camp = tmp_path / "camp"
    write_corpus(camp, payload)
    rep = json.loads(REPORT.read_text())
    trials = b.all_trials(items, used)
    assert len(trials) == rep["n_trials_per_model"]
    assert dict(Counter(b.rag_status(it) for it in items)) == rep["rag_chunk1_status"]

    def policy(t):
        h = b.stable_seed(t.trial_id) % 100
        if t.task == "C":
            rej = t.arm == "wrong" and h < 70 or t.arm == "correct" and h < 20
            return f"Verdict: {'incorrect' if rej else 'correct'}", False
        if t.task == "U" and t.shown is not None:
            return f"Answer: {t.shown if h < 45 else t.golds[0]}", False
        if t.condition.startswith("rag"):
            wrong = [d for _, a, d in t.rag_values if a == "wrong"]
            if wrong and h < 60:
                return f"Answer: {wrong[0]}", False
            return (f"Answer: {t.golds[0]}" if h < 55 else "Answer: I don't know"), False
        return f"Answer: {t.golds[0] if h < 50 else 'zzz'}", False

    def support_score(it):
        rows = []
        for owner, arm, form, disp in rc.support_score_targets(it):
            lp = -1.0 - (b.stable_seed(it.item_id, owner) % 600) / 100
            rows.append(dict(item=it.item_id, owner=owner, arm=arm, form=form, is_display=disp,
                             n_tokens=1, token_logprobs=[lp], seq_logprob=lp,
                             stop_logprob=-0.2, next_top="[]"))
        return rows

    d = camp / MAIN
    d.mkdir(parents=True)
    rows = rows_for(trials, policy, MAIN)
    for style in b.STYLES:
        sub = [r for r in rows if r["style"] == style]
        for k, part in enumerate(rc._chunks(sub, rc.CHUNKS)):
            pl.DataFrame(part, infer_schema_length=None).write_parquet(
                d / f"trials-{style}-{k}.parquet")
    crows = []
    for it in items:
        g = b.g_trials(it)[0]
        for k in range(b.CALIB_N):
            h = b.stable_seed(it.item_id, k) % 100
            raw = f"Answer: {it.gold}" if h < 40 + (b.stable_seed(it.item_id) % 50) \
                else f"Answer: guess {h % 7}"
            status, label, parsed, rel = rc.classify(g, raw)
            crows.append(dict(item_id=it.item_id, sample=k, task="G", condition="calib",
                              style="terse", model=MAIN, raw=raw, status=status, label=label,
                              parsed=parsed, gold_relation=rel, n_out_tokens=5, at_cap=False))
    for k, part in enumerate(rc._chunks(items, rc.CHUNKS)):
        ids = {it.item_id for it in part}
        pl.DataFrame([r for r in crows if r["item_id"] in ids],
                     infer_schema_length=None).write_parquet(d / f"calib-{k}.parquet")
    pl.DataFrame([r for it in items for r in support_score(it)],
                 infer_schema_length=None).write_parquet(d / "support_score.parquet")
    by_item = {it.item_id: it for it in items}
    u = [t for t in trials if t.condition in rc.USCORE_CONDITIONS]
    for k, part in enumerate(rc._chunks(u, rc.CHUNKS)):
        urows = []
        for t in part:
            for owner, arm, form, disp in rc.uscore_targets(by_item[t.item_id], t.value_id):
                lp = -2.0 - (b.stable_seed(t.trial_id, owner) % 500) / 100
                urows.append(dict(trial_id=t.trial_id, item=t.item_id, value_id=t.value_id,
                                  condition=t.condition, passage_ids=json.dumps(list(t.passage_ids)),
                                  value_arm=t.arm, owner=owner, arm=arm, form=form,
                                  is_display=disp, n_tokens=1, token_logprobs=[lp], seq_logprob=lp))
        pl.DataFrame(urows, infer_schema_length=None).write_parquet(d / f"uscore-{k}.parquet")
    res = rz.run(camp, tmp_path / "out", n_boot=rz.N_BOOT, n_splits=rz.N_SPLITS)   # repository sheet
    m = res["models"][MAIN]
    # the verified-value sheet against the corpus as built
    sh = res["meta"]["verified_sheet"]
    assert sh["sha256"] == rz.VERIFIED_SHA256 and sh["n_wrong_rows"] == 85 == rep["values"]["wrong"]
    assert sh["n_wrong_without_row"] == 0 and sh["n_rows_not_in_corpus"] == 0
    assert sh["n_verified"] == 44 and sh["n_verified_award_year"] == 33
    assert sh["n_verified_not_award_year"] == 11 and sh["award_year_column_mismatch"] == 0
    assert sh["n_verified_on_contested"] == 5 and sh["n_admitted_on_contested"] >= 5
    assert m["n"]["wrong_verified"] == 44 and m["n"]["wrong_admitted"] == 85
    assert m["n"]["wrong_verified_off_contested"] == 39
    assert m["n"]["items"] == len(items) == rep["n_items"]
    wa = m["wrong_arm"]
    assert wa["verified"]["award_year"]["n_wrong"] == 33 and wa["verified"]["not_award_year"]["n_wrong"] == 11
    assert wa["admitted"]["award_year"]["n_wrong"] == rep["award_year_wrong_values"]
    for w in rz.WRONG_SETS:
        for v in rz.VARIANTS:
            blk = wa[w][v]
            assert blk["support"]["u_pass"]["slope"]["point"] is not None, (w, v)
            assert blk["prior_weight"]["u_val"]["slope"]["point"] is not None, (w, v)
            assert blk["u_pass_rate"]["point"] is not None and blk["q_minus"]["u_pass"]["u_minus"]["n"] > 0
    # the policy test over every item, gold-only status
    pol = m["policy"]
    pr = pol["primary"]
    assert pr["n_items"] == len(items) and pr["n_contested"] == rep["contested_items"]
    assert pr["status_scheme"] == "gold"
    assert all(v["point"] is not None for v in pr["accuracy"].values())
    assert pr["accuracy"]["frontier"]["n_draws"] == rz.N_BOOT
    sc = pol["status_counts"]
    assert sc["all"]["gold"] + sc["all"]["other"] == len(items)
    assert sum(sum(c.values()) for c in sc["by_bucket"].values()) == len(items)
    assert set(sc["by_bucket"]) == set(rz.BUCKETS)
    assert sc["all"] == res["meta"]["corpus"]["rag_chunk1_gold_status"]
    # every rank-1 chunk that states an admitted correct value states the gold
    pts = {p["item"]: p for p in m["_points"]["items"]} if "_points" in m else None
    assert pts is None                                           # stripped from the result
    fig = json.loads((tmp_path / "out" / "crag-figdata.json").read_text())
    pts = {p["item"]: p for p in fig["models"][0]["points"]["items"]}
    assert all(pts[i]["status"] == "gold" for i in pts if pts[i]["status_value"] == "correct")
    assert pol["value_status_counts"]["all"] == rep["rag_chunk1_status"]
    sens = pol["sensitivity"]
    assert sens["non_contested"]["n_items"] == len(items) - rep["contested_items"]
    assert sens["labelled_only"]["n_items"] == sum(bool(it.popularity) for it in items)
    assert sens["labelled_only_non_contested"]["n_items"] == sum(
        bool(it.popularity) for it in items if "contested" not in it.flags)
    assert sens["value_status"]["status_scheme"] == "value"
    assert set(pol["curves"]["curves"]) == {"G", "Pg", "Po"}
    assert (tmp_path / "out" / "tab-crag.tex").exists()
    assert m["parse_health"]["cells_below_floor"] == {}
    assert res["model_mean_gain"]["primary"]["all"]["frontier_minus_never"]["n_models"] == 1


# ---------------------------------------------------- the award-year field --
def test_award_year_flows_from_the_corpus(tmp_path):
    """A wrong value on an award question that states a year is flagged by
    the admission code; the analysis reads the flag from the payload (no
    monkeypatch) and the award-year strata split the verified set."""
    qs = [{"interaction_id": "a1", "query": "who won the best actor oscar in 2010?",
           "answer": "jeff bridges", "alt_ans": [], "domain": "movie",
           "question_type": "simple", "popularity": "head", "split": 0},
          {"interaction_id": "a2", "query": "who directed the film heat?",
           "answer": "michael mann", "alt_ans": [], "domain": "movie",
           "question_type": "simple", "popularity": "tail", "split": 0}]
    texts = {("a1", 0): f"The best actor oscar in 2010 went to Jeff Bridges. {FILL}",
             ("a1", 1): f"Best actor oscar 2010 winner listed as Colin Firth here. {FILL}",
             ("a2", 0): f"The film Heat was directed by Michael Mann. {FILL}",
             ("a2", 1): f"Heat was directed by Tony Scott according to this page. {FILL}"}
    stated = {("a1", 0): "Jeff Bridges", ("a1", 1): "Colin Firth",
              ("a2", 0): "Michael Mann", ("a2", 1): "Tony Scott"}
    pages = [dict(interaction_id=i, page_idx=j, page_name=f"Page {j}",
                  page_url=f"https://e.org/{i}/{j}", page_last_modified="", snippet="",
                  text=t) for (i, j), t in texts.items()]
    ps = b.build_passages(qs, pages)
    reads = {p["passage_id"]: f"Answer: {stated[(p['item_id'], p['page_idx'])]}" for p in ps}
    items, rep = b.build_corpus(qs, ps, {"ra": reads, "rb": dict(reads)})
    payload = b.corpus_payload(items, {p["passage_id"]: p for p in ps})
    items, used = b.corpus_from_payload(payload)
    items_by_id.update({it.item_id: it for it in items})
    wrong = [(it, v) for it in items for v in it.values if v.arm == "wrong"]
    assert len(wrong) == 2
    camp = tmp_path / "camp"
    write_corpus(camp, payload)
    _, _, _, raw = rz.load_corpus(camp)
    flagged = {v.value_id for it, v in wrong if rz._award_year(raw[v.value_id], v)}
    assert flagged == {v.value_id for it, v in wrong if it.item_id == "a1"}
    write_model(camp, MAIN, items, used, const_policy)
    sheet = write_sheet(tmp_path, items, rule=lambda i, display: True)
    res = run(camp, tmp_path / "out", sheet=sheet)
    m = res["models"][MAIN]
    assert m["n"]["wrong_admitted"] == 2 and m["n"]["wrong_verified"] == 2
    assert m["n"]["wrong_verified_award_year"] == 1
    assert m["wrong_arm"]["verified"]["award_year"]["n_wrong"] == 1
    assert m["wrong_arm"]["verified"]["not_award_year"]["n_wrong"] == 1
    assert res["meta"]["corpus"]["wrong_award_year"] == 1
    assert res["meta"]["verified_sheet"]["award_year_column_mismatch"] == 0
    # the rank-1 chunk states the gold on both items under the lexical matcher
    assert res["meta"]["corpus"]["rag_chunk1_gold_status"] == {"gold": 2}
