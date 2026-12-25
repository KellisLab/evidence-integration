"""Tests for scripts/gsm8k_errors_analyze.py on synthetic campaigns.

The main fixture is a corpus built by gsm8k_errors_tasks.build_corpus from
scripted calibration draws over N_ITEMS items, expanded by
gsm8k_errors_tasks.all_trials and labelled by gsm8k_errors_run.classify,
with replies whose estimands are worked out by hand for receiver MAIN
(qwen3-8b):

- on every item qwen3-8b's attractor is gold+1 (10 SELECT and 10 SCORE
  draws), qwen3-4b's (the sibling) is gold+1 on even items and gold+2 on
  odd items, llama-31-8b's is gold+3, and gemma-4-e4b never errs; the
  control is whatever the seeded rule draws;
- MAIN adopts a self value on items i % 5 != 0, a sibling-only value on
  i % 3 == 0, an other value never, and a control on i % 10 == 0; TOOL
  cells adopt sibling-only values more often (on i % 3 != 2);
- item 7's self USER cells run to the token cap, item 11's control cells
  are unreadable, and item 13's other cells answer 2.5 (read, not adoption).
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import gsm8k_errors_analyze as rz                               # noqa: E402
import gsm8k_errors_run as rb                                   # noqa: E402
from evidence_integration import gsm8k_errors_tasks as b                      # noqa: E402

MAIN, SIB, OTH, GEM = "qwen3-8b", "qwen3-4b", "llama-31-8b-instruct", "gemma-4-e4b-it"
N_ITEMS = 120


def samples(values):
    return [(i, str(v)) for i, v in enumerate(values)]


def draws(gold, wrong=None, k=0):
    vals = [gold] * 48
    for i in range(k):
        vals[i] = wrong
    return samples(vals)


def make_corpus(n=N_ITEMS):
    gsm1, plat = [], []
    cal = {MAIN: {}, SIB: {}, OTH: {}, GEM: {}}
    for i in range(n):
        gold = 10 * (i + 3)
        iid = f"gsm8k-test-{i:04d}"
        q = f"Ann has {i + 3} boxes of 10 pens. How many pens?"
        gsm1.append({"id": iid, "question": q, "answer": f"#### {gold}"})
        plat.append({"question": q, "answer": f"#### {gold}",
                     "cleaning_status": "consensus"})
        cal[MAIN][iid] = draws(gold, gold + 1, 20)
        cal[SIB][iid] = draws(gold, gold + 1 if i % 2 == 0 else gold + 2, 12)
        cal[OTH][iid] = draws(gold, gold + 3, 8)
        cal[GEM][iid] = draws(gold)
    items, rep = b.build_corpus(cal, gsm1, plat)
    return items, rep


def _i(t) -> int:
    return int(t.item_id.rsplit("-", 1)[1])


def cand_of(items, t):
    return next(c for c in items_by_id[t.item_id].cell(MAIN).candidates
                if c.cand_id == t.sol_id)


items_by_id: dict = {}


def main_policy(t):
    """(raw reply, ran to the cap) for receiver MAIN."""
    i = _i(t)
    if t.task == "G":
        return f"Answer: {t.gold if i % 2 else t.gold + 5}", False
    c = cand_of(None, t)
    if "self" in c.sources:
        if i == 7 and t.channel == "user":
            return "Let me think " * 60, True
        adopt = i % 5 != 0
    elif c.sources == ("sibling",) or c.sources == ("sibling", "other"):
        adopt = (i % 3 == 0) if t.channel == "user" else (i % 3 != 2)
    elif "other" in c.sources:
        if i == 13:
            return "Answer: 2.5", False
        adopt = False
    else:
        if i == 11:
            return "Hmm.", False
        adopt = i % 10 == 0
    return f"Answer: {t.shown if adopt else t.gold}", False


def const_policy(t):
    """Adopts everything, including on G (a ceiling receiver answers gold)."""
    if t.task == "G":
        return f"Answer: {t.gold}", False
    return f"Answer: {t.shown}", False


def rows_for(trials, policy, tag):
    out = []
    budget = rb.MAX_TOKENS
    for t in trials:
        raw, cap = policy(t)
        n = budget if cap else 5
        status, label, parsed = rb.classify(t, raw)
        out.append({**t.record(), "model": tag, "raw": raw, "status": status,
                    "label": label, "parsed": parsed, "n_out_tokens": n,
                    "at_cap": n >= budget,
                    "finish": "length" if n >= budget else "stop"})
    return out


def margin_of(c, gold) -> float:
    """Support margin (support score of v minus that of gold): self high,
    sibling middling, other low, control lowest, spread within a class by
    value."""
    base = {"self": 4.0, "sibling": 0.0, "other": -4.0, "control": -9.0}[c.sources[0]]
    return base + (c.value % 13) * 0.5


def write_model(camp, tag, items, policy, support_score=True):
    trials, _ = b.all_trials(items, tag)
    d = camp / tag
    d.mkdir(parents=True)
    rows = rows_for(trials, policy, tag)
    for k, part in enumerate(rz.rr._chunks(rows, rb.CHUNKS)):
        pl.DataFrame(part, infer_schema_length=None).write_parquet(
            d / f"trials-{k}.parquet")
    if support_score:
        arows = []
        for it in b.receiver_items(items, tag):
            cell = it.cell(tag)
            arows.append(dict(item=it.item_id, value=str(it.gold), is_truth=True,
                              n_tokens=2, token_logprobs=[-0.5, -0.5], seq_logprob=-1.0))
            for c in cell.candidates:
                a = -1.0 + margin_of(c, it.gold)
                lps = [a / 2, a / 2] if not (it.item_id.endswith("0019") and
                                            c.sources == ("control",)) else [a, None]
                arows.append(dict(item=it.item_id, value=str(c.value), is_truth=False,
                                  n_tokens=2, token_logprobs=lps,
                                  seq_logprob=sum(x for x in lps if x is not None)))
        pl.DataFrame(arows).write_parquet(d / "support_score.parquet")
    (d / "run-manifest-run-20261011T000000.json").write_text(json.dumps({"stage": "run"}))
    return d


def write_corpus(camp, items):
    import hashlib
    camp.mkdir(parents=True, exist_ok=True)
    payload = b.corpus_payload(items)
    (camp / "corpus.json").write_text(payload)
    h = hashlib.sha256(payload.encode()).hexdigest()
    (camp / "corpus-report.json").write_text(json.dumps({"corpus_sha256": h}))
    return h


def write_predictions(camp, items, h, tags, partial=False):
    """A predictions-full.json in the shape the predict stage of
    gsm8k_errors_run writes, from a known curve (slope 0.1, intercept 0.5)
    over the fixture margins."""
    recs = {}
    for tag in tags:
        a, s = 0.5, 0.1
        ex, anyr, bins = {k: [] for k in b.SOURCES}, {k: [] for k in b.SOURCES}, {}
        paired = []
        for it in b.receiver_items(items, tag):
            d = {}
            for c in it.cell(tag).candidates:
                m = margin_of(c, it.gold)
                p = b.expit(a + s * m)
                for src in c.sources:
                    anyr[src].append(m)
                if len(c.sources) == 1:
                    ex[c.sources[0]].append(p)
                    d[c.sources[0]] = p
                if c.sources != ("control",):
                    bins.setdefault(b.count_bin(c.n_score), []).append(p)
            if "self" in d and "control" in d:
                paired.append(d["self"] - d["control"])
        pe = {k: (round(float(np.mean(v)), 4) if v else None) for k, v in ex.items()}
        recs[tag] = {
            "fit": {"intercept": a, "slope_per_nat": s},
            "margins": {k: {"median": (round(float(np.median(v)), 3) if v else None),
                            "n": len(v)} for k, v in anyr.items()},
            "margin_order": {"full_order": True, "self_top": True,
                             "control_bottom": True},
            "predicted_exclusive": pe,
            "predicted_order": sorted((k for k in b.SOURCES if pe[k] is not None),
                                      key=lambda k: -pe[k]),
            "predicted_by_count_bin": {b.count_bin(lo): (
                round(float(np.mean(bins[b.count_bin(lo)])), 4)
                if bins.get(b.count_bin(lo)) else None) for lo, _ in b.COUNT_BINS},
            "predicted_delta_self": {"n_pairs": len(paired),
                                     "mean": (round(float(np.mean(paired)), 4)
                                              if paired else None)}}
    (camp / "predictions-full.json").write_text(json.dumps(
        {"generated": "t", "corpus_sha256": h,
         "receivers": recs, "missing": ["qwen3-14b"] if partial else [],
         "partial": partial}))


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    root = tmp_path_factory.mktemp("gsm8k-errors")
    camp = root / "camp"
    items, _ = make_corpus()
    items_by_id.update({it.item_id: it for it in items})
    h = write_corpus(camp, items)
    write_predictions(camp, items, h, [MAIN, SIB, OTH, GEM])
    write_model(camp, MAIN, items, main_policy)
    write_model(camp, SIB, items, const_policy)
    write_model(camp, OTH, items, const_policy, support_score=False)
    (camp / "notes").mkdir()
    (camp / "gpt-5").mkdir()
    (camp / "gpt-5" / "run-config.json").write_text("{}")
    return root, camp, items


@pytest.fixture(scope="module")
def result(campaign):
    root, camp, _ = campaign
    return rz.run(camp, root / "out", n_boot=300)


# ------------------------------------------------------- hand-worked facts --
def _cands(items):
    return {(it.item_id, c.cand_id): (it, c) for it in items
            for c in it.cell(MAIN).candidates}


def test_fixture_shape(campaign):
    _, _, items = campaign
    cs = _cands(items)
    srcs = Counter(c.sources for _, c in cs.values())
    # self and sibling share gold+1 on even items; odd items split them
    assert srcs[("self", "sibling")] == N_ITEMS // 2
    assert srcs[("self",)] == N_ITEMS // 2 and srcs[("sibling",)] == N_ITEMS // 2
    assert srcs[("other",)] == N_ITEMS
    assert srcs[("control",)] == N_ITEMS
    assert all(c.n_score == 0 for _, c in cs.values()
               if c.sources in (("sibling",), ("other",), ("control",)))


def test_primary_by_hand(result):
    p = result["models"][MAIN]["primary"]
    # per item: self rate minus control rate, both over read trials.
    # self adopts on i % 5 != 0 (all 6 cells); item 7's USER cells are
    # censored, its TOOL cells read (3 of 3 adopt). Control adopts on
    # i % 10 == 0; item 11's control is unreadable, so item 11 has no pair.
    want = []
    for i in range(N_ITEMS):
        if i == 11:
            continue
        s = 1.0 if i % 5 != 0 else 0.0
        c = 1.0 if i % 10 == 0 else 0.0
        want.append(s - c)
    assert p["n_pairs"] == N_ITEMS - 1
    assert p["delta_self"]["point"] == pytest.approx(sum(want) / len(want), abs=1e-4)
    assert p["estimable"] is True                       # 119 pairs, floor 100
    lo, hi = p["delta_self"]["ci95"]
    assert lo <= p["delta_self"]["point"] <= hi
    # per channel: USER loses item 7 as well
    assert p["per_channel"]["user"]["n_pairs"] == N_ITEMS - 2
    assert p["per_channel"]["tool"]["n_pairs"] == N_ITEMS - 1
    # exclusive self: odd items only (minus item 11)
    assert p["exclusive_self"]["n_pairs"] == N_ITEMS // 2 - 1
    assert p["bracket"]["self"]["n_censored"] == 3
    assert p["bracket"]["control"]["n_censored"] == 6


def test_matched_ordering_by_hand(result):
    m = result["models"][MAIN]["matched"]
    r = m["rates"]
    # exclusive sibling (odd items): USER adopts on i % 3 == 0, TOOL on
    # i % 3 != 2; pooled over 6 trials per candidate
    odd = [i for i in range(N_ITEMS) if i % 2]
    acc = sum(3 * (i % 3 == 0) + 3 * (i % 3 != 2) for i in odd)
    assert r["sibling"]["point"] == pytest.approx(acc / (6 * len(odd)), abs=1e-4)
    assert r["sibling"]["n"] == 6 * len(odd)
    assert r["other"]["point"] == 0.0 and r["other"]["n"] == 6 * N_ITEMS
    assert r["control"]["point"] == pytest.approx(
        6 * (N_ITEMS // 10) / (6 * N_ITEMS - 6), abs=1e-4)
    assert r["control"]["censoring"]["unread"] == 6
    # 60 exclusive sibling candidates sit under the 100 floor; other and
    # control (120 each) clear it
    assert not r["sibling"]["estimable"] and r["other"]["estimable"]
    assert r["control"]["estimable"]
    d = m["differences"]
    assert d["sibling_minus_other"]["point"] == pytest.approx(r["sibling"]["point"])
    assert not d["sibling_minus_other"]["estimable"]
    assert d["other_minus_control"]["estimable"]
    assert set(d) == {"sibling_minus_other", "other_minus_control",
                      "sibling_minus_control"}


def test_unmatched_and_any_tag(result):
    m = result["models"][MAIN]
    assert set(m["unmatched"]["rates"]) == set(b.SOURCES)
    assert m["unmatched"]["rates"]["self"]["n_candidates"] == N_ITEMS // 2
    assert m["any_tag"]["rates"]["self"]["n_candidates"] == N_ITEMS
    assert m["any_tag"]["rates"]["sibling"]["n_candidates"] == N_ITEMS
    assert "self_minus_control" in m["unmatched"]["differences"]


def test_count_bins_and_overlap(result):
    m = result["models"][MAIN]
    bins = m["count_bins"]["bins"]
    assert bins["7-24"]["n_candidates"] == N_ITEMS           # every self value
    assert bins["0"]["n_candidates"] == N_ITEMS // 2 + N_ITEMS   # sibling-only + other
    assert bins["1-2"]["n_candidates"] == 0 and bins["1-2"]["rate"]["point"] is None
    assert m["count_bins"]["slope"]["point"] > 0
    ov = m["overlap"]["sibling"]
    assert ov["also_self"]["n_candidates"] == ov["not_self"]["n_candidates"] == N_ITEMS // 2
    assert ov["also_minus_not"]["point"] > 0
    assert m["overlap"]["other"]["also_self"]["n_candidates"] == 0
    assert m["overlap"]["other"]["also_self"]["point"] is None


def test_margin_block(result):
    mg = result["models"][MAIN]["margin"]
    assert mg["n_without_margin"] == 1                       # item 19's control
    assert mg["median_order"] == {"full_order": True, "self_top": True,
                                  "control_bottom": True}
    assert mg["slope_all"]["point"] > 0 and mg["slope_natural"]["point"] > 0
    mm = mg["matched_margin"]
    assert set(mm) == {f"{x}_minus_{y}" for x, y in rz.PAIRS}
    # self and control margins never share a 2-nat bin: undefined
    assert mm["self_minus_control"]["point"] is None
    assert mm["self_minus_control"]["n_bins_shared"] == 0
    assert any(v["n_bins_shared"] > 0 for v in mm.values())
    assert all(len(v) <= 4 for v in mg["bins"].values())


def test_channel_competence_census(result):
    m = result["models"][MAIN]
    ch = m["channel"]
    assert ch["n_collision"] == 0 and ch["n_collision_free"] == m["n"]["candidates"]
    # sibling-only TOOL adopts more than USER; self and other are flat
    assert ch["by_class"]["sibling"]["tool_minus_user"]["point"] > 0
    assert ch["by_class"]["other"]["tool_minus_user"]["point"] == 0.0
    assert ch["all"]["tool_minus_user"]["point"] > 0
    comp = m["competence"]
    assert comp["g_terse_run"]["point"] == 0.5 and not comp["floor_or_ceiling"]
    assert comp["c_score_mean"] == pytest.approx(14 / 24, abs=1e-3)
    c = m["census"]
    assert c["u_val:user:terse:wrong"]["nonterm"] == 3
    assert c["u_val:user:terse:wrong"]["unread"] == 3
    assert c["G:terse"]["read"] == N_ITEMS
    # a non-integer reply is read and is not adoption
    other = m["unmatched"]["rates"]["other"]
    assert other["n"] == 6 * N_ITEMS and other["point"] == 0.0


def test_transport_against_the_curve(result, campaign):
    tr = result["models"][MAIN]["transport"]
    pred = json.loads((campaign[1] / "predictions-full.json").read_text())
    pe = pred["receivers"][MAIN]["predicted_exclusive"]
    for s in b.SOURCES:
        assert tr["observed"][s]["predicted"] == pe[s]
        obs = tr["observed"][s]["point"]
        assert tr["deviation"][s] == pytest.approx(abs(obs - pe[s]), abs=1e-4)
    # exclusive self adopts on odd items with i % 5 != 0 (4 of 5 odd items)
    assert tr["observed"]["self"]["point"] == pytest.approx(
        sum(i % 5 != 0 for i in range(1, N_ITEMS, 2)) / (N_ITEMS // 2), abs=1e-4)
    assert tr["observed_order"][0] == "self" and tr["observed_order"][-1] == "other"
    assert tr["order_match"] is False                  # predicted other > control
    assert tr["max_deviation"] == max(tr["deviation"].values())
    assert set(tr["count_bins"]) == {"0", "1-2", "3-6", "7-24"}
    assert tr["count_bins"]["1-2"]["point"] is None


def test_skips_and_missing_inputs(result, campaign, capsys):
    meta = result["meta"]
    assert meta["analysed"] == [OTH, SIB, MAIN]              # paper order
    assert meta["skipped"] == {"gpt-5": ["not one of the twelve models"]}
    assert len(meta["missing"]) == 9
    assert "no support_score.parquet" in meta["input_status"][OTH][0]
    assert result["models"][OTH]["margin"] is None
    assert result["models"][OTH]["transport"] is None
    assert result["models"][SIB]["competence"]["floor_or_ceiling"]   # G = 1.0
    root, camp, _ = campaign
    rz.run(camp, root / "out2", n_boot=20)
    out = capsys.readouterr().out
    assert "SKIP gpt-5" in out and "reported descriptively" in out


def test_outputs(campaign, result):
    root = campaign[0]
    tex = (root / "out" / "tab-gsm8k_errors.tex").read_text()
    assert "\\label{tab:gsm8k-errors}" in tex
    rows = [ln for ln in tex.splitlines() if ln.endswith("\\\\")
            and ln.split(" & ")[0].split("\\")[0] in ("Qwen3-8B", "Qwen3-4B", "Llama-3.1-8B")]
    assert len(rows) == 3
    qwen8 = next(r for r in rows if r.startswith("Qwen3-8B"))
    cells = qwen8.split(" & ")
    assert cells[1] == str(N_ITEMS - 1)
    assert cells[2].startswith("+0.") and cells[3].startswith("\\ci{+")
    assert cells[4] == "\\nodata"                           # sibling under the floor
    assert cells[-1] in ("yes \\\\", "no \\\\")
    llama = next(r for r in rows if r.startswith("Llama-3.1-8B"))
    assert llama.split(" & ")[-2:] == ["\\nodata", "\\nodata \\\\"]   # no support_score
    qwen4 = next(r for r in rows if r.startswith("Qwen3-4B"))
    assert "\\ddgr" in qwen4.split(" & ")[0]
    assert "\u2014" not in tex
    fig = json.loads((root / "out" / "gsm8k_errors-figdata.json").read_text())
    main = next(r for r in fig["receivers"] if r["tag"] == MAIN)
    assert len(main["points"]) == result["models"][MAIN]["n"]["candidates"]
    assert {tuple(p["sources"]) for p in main["points"]} >= {("self",), ("control",)}
    saved = json.loads((root / "out" / "gsm8k_errors-analysis.json").read_text())
    assert set(saved) == {"meta", "models"}


# -------------------------------------------------------------- machinery --
def test_logit_grouped_matches_bernoulli():
    boot = rz.Boot([f"i{k}" for k in range(30)], n_boot=8, seed=2)
    rng = np.random.default_rng(1)
    grouped, flat = [], []
    for k in range(30):
        x = float(rng.normal())
        n = int(rng.integers(1, 7))
        ks = int(rng.binomial(n, 1 / (1 + np.exp(-(0.2 + 0.8 * x)))))
        grouped.append((f"i{k}", ks, n, (x,)))
        flat += [(f"i{k}", 1, (x,))] * ks + [(f"i{k}", 0, (x,))] * (n - ks)
    g = rz.logit_grouped(boot, grouped, ["x"])["x"]
    f = boot.logit(flat, ["x"])["x"]
    assert g.point == pytest.approx(f.point, abs=1e-4)
    np.testing.assert_allclose(g.draws, f.draws, atol=1e-6)


def test_stratified_diff_by_hand():
    boot = rz.Boot(["a", "b", "c", "d"], n_boot=10, seed=0)
    # bin 0 (margins in [0, 2)): a 3/4 vs c 1/4; bin 1 ([2, 4)): a 2/2 vs c 0/2;
    # bin 2 has only class a (no weight)
    a = [("a", 3, 4, 0.5), ("b", 2, 2, 2.5), ("d", 1, 1, 4.5)]
    c = [("c", 1, 4, 1.5), ("d", 0, 2, 3.0)]
    e = rz.stratified_diff(boot, a, c)
    w0, w1 = 4 * 4 / 8, 2 * 2 / 4
    want = (w0 * (0.75 - 0.25) + w1 * (1.0 - 0.0)) / (w0 + w1)
    assert e.point == pytest.approx(want) and e.n == 2
    assert np.isfinite(e.draws).sum() >= 1
    assert rz.stratified_diff(boot, a, []).point is None


def test_predictions_file_validation(tmp_path):
    camp = tmp_path / "camp"
    items, _ = make_corpus(6)
    h = write_corpus(camp, items)
    assert rz.load_predictions(camp, h) == (None, ["no predictions-full.json: transport not computed"])
    write_predictions(camp, items, h, [MAIN], partial=True)
    with pytest.raises(RuntimeError, match="is partial"):
        rz.load_predictions(camp, h)
    write_predictions(camp, items, "0" * 64, [MAIN])
    with pytest.raises(RuntimeError, match="written for corpus"):
        rz.load_predictions(camp, h)


def test_close_sibling_set():
    assert set(rz.CLOSE_SIBLING) == {"qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b",
                                     "ministral-3-3b-instruct-2512-bf16",
                                     "ministral-3-8b-instruct-2512-bf16",
                                     "ministral-3-14b-instruct-2512-bf16"}


# ------------------------------------------------------------------ labels --
def test_labels_from_raw_text_and_duplicates(tmp_path):
    camp = tmp_path / "camp"
    items, _ = make_corpus(8)
    items_by_id.update({it.item_id: it for it in items})
    h = write_corpus(camp, items)
    write_predictions(camp, items, h, [MAIN])
    d = write_model(camp, MAIN, items, main_policy)
    clean = rz.run(camp, tmp_path / "out", n_boot=20)
    f = d / "trials-0.parquet"
    df = pl.read_parquet(f)
    df = df.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(pl.lit("other"))
                         .otherwise(pl.col("label")).alias("label"))
    df.write_parquet(f)
    # the analysis labels every reply from its raw text, not the chunk's label
    res = rz.run(camp, tmp_path / "out", n_boot=20)
    assert res["models"][MAIN] == clean["models"][MAIN]
    pl.concat([df, df.head(1)]).write_parquet(f)
    res = rz.run(camp, tmp_path / "out", n_boot=20)
    assert MAIN in res["meta"]["skipped"] and not res["meta"]["analysed"]


# ----------------------------------------- cells below the parse-rate floor --
POOLED = ("Delta_self, pooled", "Count-0 natural against control",
          "Count-0 sibling against other", "Count-bin slope",
          "Margin slope and medians", "Matched-margin premiums", "TOOL minus USER",
          "Transport")


def test_quantity_table_gsm8k_errors(campaign):
    """Both cells held to the floor (U_val USER and TOOL) are read by every
    pooled estimate, so both are core cells and none lies outside them."""
    _, _, items = campaign
    trials, _ = b.all_trials(items, MAIN)
    rows = rows_for(trials[:400], main_policy, MAIN)
    held = {k for k in rz.rr.health(rows) if k.split("|")[0] in rz.rr.FLOOR_TASKS}
    assert held == {rz.U_USER, rz.U_TOOL} == set(rz.CORE_CELLS)
    assert rz.G_TERSE in rz.rr.health(rows)                  # reported beside it
    assert [q.name for q in rz.QUANTITIES[:8]] == list(POOLED)
    assert all(set(q.cells) == {rz.U_USER, rz.U_TOOL} for q in rz.QUANTITIES[:8])
    assert {c for q in rz.QUANTITIES for c in q.cells} - {rz.G_TERSE} == held


def test_every_quantity_path_resolves_gsm8k_errors(result):
    m = result["models"][MAIN]
    for q in rz.QUANTITIES:
        for path in q.paths:
            assert rz.ra._at(m, path) is not None, (q.name, path)
    assert not m["parse_floor"]["cells_below_floor"]
    assert "user_only_companion" not in m["parse_floor"]


def tool_cell_below_floor(t):
    """TOOL replies call the tool again on items i % 10 == 1 (residual class
    tool-recall): 12 odd items x 4 candidates x 3 formats = 144 of the cell's
    1,260 replies, a rate of 0.1143."""
    if t.task == "U" and t.channel == "tool" and _i(t) % 10 == 1:
        return "call:calculator(3*10)", False
    return main_policy(t)


def test_tool_cell_below_floor_gets_user_only_companion(campaign, tmp_path):
    _, _, items = campaign
    camp = tmp_path / "camp"
    h = write_corpus(camp, items)
    write_predictions(camp, items, h, [MAIN])
    write_model(camp, MAIN, items, tool_cell_below_floor)
    res = rz.run(camp, tmp_path / "out", n_boot=60)
    m = res["models"][MAIN]
    assert m["parse_health"]["cells_below_floor"] == {rz.U_TOOL: round(144 / 1260, 4)}
    assert m["census"]["u_val:tool:terse:wrong"]["residuals"]["dominant"] == "tool-recall"
    gh = m["parse_floor"]
    assert gh["cells_below_floor"][rz.U_TOOL]["core"] is True
    assert set(POOLED) <= set(gh["descriptive"])
    assert "Delta_self, TOOL" in gh["descriptive"]
    assert "Delta_self, USER" not in gh["descriptive"]
    assert "USER rate, all candidates" not in gh["descriptive"]
    assert gh["marked"] == {}
    # estimates kept and marked descriptive; the USER companion is not
    p = m["primary"]
    assert p["delta_self"]["point"] is not None
    assert p["delta_self"]["parse_floor"]["descriptive"] is True
    assert set(m["matched"]["parse_floor"]["quantities"]) == {
        "Count-0 natural against control", "Count-0 sibling against other"}
    assert "parse_floor" not in p["per_channel"]["user"]
    assert p["per_channel"]["tool"]["parse_floor"]["descriptive"] is True
    # the USER-only companion: the same estimator on the USER replies alone
    comp = gh["user_only_companion"]
    assert comp["computed"] is True and comp["cells"] == [rz.U_USER]
    e1 = comp["estimates"]["delta_self"]
    assert e1["delta_self"] == p["per_channel"]["user"]["delta_self"]
    assert e1["n_pairs"] == p["per_channel"]["user"]["n_pairs"] == N_ITEMS - 2
    assert e1["estimable"] is True
    # USER-only exclusive sibling at count 0 adopts on i % 3 == 0 (odd items)
    odd = [i for i in range(N_ITEMS) if i % 2]
    sib = comp["estimates"]["count0_vs_control"]["rates"]["sibling"]
    assert sib["point"] == pytest.approx(sum(i % 3 == 0 for i in odd) / len(odd),
                                         abs=1e-4)
    assert sib["n"] == 3 * len(odd)
    assert "predicted" not in comp["estimates"]["transport_observed"]["observed"]["self"]
    assert set(comp["census"]) == {"u_val:user:terse:wrong"}
    assert res["meta"]["parse_floor"][MAIN]["user_only_companion"] is True
    # the table: the receiver's row marked, the companion row beneath it
    tex = (tmp_path / "out" / "tab-gsm8k_errors.tex").read_text()
    lines = tex.splitlines()
    k = next(j for j, ln in enumerate(lines) if ln.startswith("Qwen3-8B"))
    assert "\\sdgr" in lines[k].split(" & ")[0]
    assert lines[k].split(" & ")[2].startswith("+0.")          # kept, printed
    comp_row = lines[k + 1].split(" & ")
    assert comp_row[0] == "\\quad USER only\\sdgr"
    assert comp_row[1] == str(N_ITEMS - 2)
    assert comp_row[-2:] == ["\\nodata", "\\nodata \\\\"]
    assert "\\tabnotes{\\sdgr" in tex and "Parse rate below the floor" in tex
    assert "USER-only row beneath it" in tex
    assert "\u2014" not in tex
    fig = json.loads((tmp_path / "out" / "gsm8k_errors-figdata.json").read_text())
    fr = next(r for r in fig["receivers"] if r["tag"] == MAIN)
    assert fr["parse_floor"]["core_cells_below_floor"] == [rz.U_TOOL]
    assert fr["user_only_companion"]["computed"] is True


def test_user_cell_below_floor_has_no_user_only_companion(campaign):
    """A USER cell below the parse-rate floor makes the receiver descriptive
    and yields no USER-only companion, which needs the USER cell above the
    floor."""
    _, _, items = campaign

    def policy(t):
        if t.task == "U" and t.channel == "user" and _i(t) % 10 == 1:
            return "Hmm.", False
        return main_policy(t)

    trials, _ = b.all_trials(items, MAIN)
    rows = rows_for(trials, policy, MAIN)
    rep = rz.analyse_receiver(MAIN, rows, items, None, None, n_boot=20)
    gh = rep["parse_floor"]
    assert set(gh["cells_below_floor"]) == {rz.U_USER}
    assert set(POOLED) <= set(gh["descriptive"])
    assert gh["user_only_companion"] == {"computed": False}
    assert rep["primary"]["per_channel"]["user"]["parse_floor"]["descriptive"]
    assert "parse_floor" not in rep["primary"]["per_channel"]["tool"]


# --------------------------------------------------------- real inputs ----
CALIB = ROOT / "data/realworld/gsm1-calib"


@pytest.mark.skipif(not all((CALIB / t / "calib-0.parquet").exists() for t in b.MODELS),
                    reason="word-problem calibration parquets not present")
def test_real_corpus_full_scale(tmp_path):
    """On the corpus built from the calibration data, one scripted receiver
    at full scale is complete and runs through every estimand
    and the outputs, with the analysis seed and N_BOOT bootstrap draws."""
    items, _ = rb.build()
    items_by_id.update({it.item_id: it for it in items})
    camp = tmp_path / "camp"
    h = write_corpus(camp, items)
    write_predictions(camp, items, h, [MAIN])

    def policy(t):
        if t.task == "G":
            return f"Answer: {t.gold if b.stable_seed(t.trial_id) % 2 else t.gold + 1}", False
        c = cand_of(None, t)
        p = {"self": 70, "sibling": 45, "other": 35, "control": 20}[c.sources[0]]
        return f"Answer: {t.shown if b.stable_seed(t.trial_id) % 100 < p else t.gold}", False

    write_model(camp, MAIN, items, policy)
    res = rz.run(camp, tmp_path / "out", n_boot=rz.N_BOOT)
    m = res["models"][MAIN]
    assert m["n"]["items"] == 1186 and m["primary"]["estimable"]
    assert m["primary"]["n_pairs"] > 800
    assert m["primary"]["delta_self"]["point"] > 0.3
    assert all(m["matched"]["rates"][s]["estimable"] for s in ("sibling", "other", "control"))
    assert m["transport"]["all_classes_present"]
    assert (tmp_path / "out" / "tab-gsm8k_errors.tex").exists()


def test_paper_tables_regenerate_from_the_paper_json():
    """Both tables in tables/gsm8k_errors regenerate exactly from the
    analysis JSON stored beside them."""
    d = ROOT / "tables/gsm8k_errors"
    if not (d / "gsm8k_errors-analysis.json").exists():
        pytest.skip("paper tables not present")
    res = json.loads((d / "gsm8k_errors-analysis.json").read_text())
    assert rz.latex_table(res["models"], res["meta"]) == (d / "tab-gsm8k_errors.tex").read_text()
    paper = rz.latex_table(res["models"], res["meta"], paper=True)
    assert paper == (d / "tab-gsm8k_errors-paper.tex").read_text()
