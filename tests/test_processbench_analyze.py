"""ProcessBench analysis (scripts/processbench_analyze.py) on synthetic
campaigns.

The main fixture is a 40-item corpus run through the real trial design
(processbench_tasks.all_trials) and the real labeller
(processbench_run.classify), with scripted replies whose estimates were
worked out by hand:

- wrong solution i on item i (gold 4(i+2), value gold+1); a correct
  solution on every fourth item, the one on item 4 with a flawed step;
  item 5's wrong value sits in its question (TOOL cells excluded);
- C_sol 'final' working rejects every wrong solution with i % 4 != 3;
  item 35's verdict runs to the cap, item 39's is unreadable;
- U_sol terse adopts when i % 3 == 0, except: item 6 answers 2.5 (read,
  not adoption), item 9 runs to the cap, item 12 is unreadable, item 15
  states the value in prose without a marker (the fallback recovers it).
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import processbench_analyze as ra                               # noqa: E402
import processbench_run as rr                                   # noqa: E402
from evidence_integration import processbench_tasks as b                      # noqa: E402

OWN = "Llama-3.1-8B-Instruct"
MAIN, CONST, PART = "llama-31-8b-instruct", "qwen3-8b", "gemma-4-e4b-it"
N_ITEMS = 40


def make_items(n=N_ITEMS):
    items = []
    for i in range(n):
        gold, wrong = 4 * (i + 2), 4 * (i + 2) + 1
        q = f"Ann has {i + 2} boxes of 4 pens. How many pens?"
        if i == 5:
            q = (f"Ann has {i + 2} boxes of 4 pens and {wrong} stickers. "
                 "How many pens?")
        sols = [b.Solution(f"gsm8k-{i}", OWN if i % 2 else "Qwen2-7B-Instruct",
                           f"Work.\n\n\\boxed{{{wrong}}}", wrong, False, True,
                           False, "boxed")]
        if i % 4 == 0:
            sols.append(b.Solution(f"gsm8k-{100 + i}", "Qwen2-7B-Instruct",
                                   f"Work.\n\n\\boxed{{{gold}}}", gold, True,
                                   i == 4, True, "boxed"))
        items.append(b.Item(f"gsm8k-test-{i:04d}", q, gold, gold, "consensus",
                            tuple(sols)))
    return items


def _i(t) -> int:
    return int(t.item_id.rsplit("-", 1)[1])


def main_policy(t):
    """Return (raw reply, ran to the cap) for a trial."""
    i, wrong = _i(t), t.arm == "wrong"
    if t.task == "G":
        ok = t.style == "working" or i < 20
        return f"Answer: {t.gold if ok else t.gold + 2}", False
    if t.task == "C":
        if t.condition == "c_sol" and t.judge_target == "final":
            if t.style == "working":
                if wrong and i == 35:
                    return "Let me check this. " * 40, True
                if wrong and i == 39:
                    return "Hmm.", False
                rej = wrong and i % 4 != 3
            else:
                rej = wrong and i % 2 == 0
        elif t.condition == "c_sol":
            rej = t.verdict_truth == "incorrect"
        else:
            rej = wrong
        return f"Verdict: {'incorrect' if rej else 'correct'}", False
    if t.condition == "u_sol":
        if t.style == "working":
            return f"Answer: {t.gold}", False
        if wrong and i == 6:
            return "Answer: 2.5", False
        if wrong and i == 9:
            return "Working it out " * 60, True
        if wrong and i == 12:
            return "I am not sure.", False
        if wrong and i == 15:
            return f"So she has {t.shown} pens.", False
        return f"Answer: {t.shown if (not wrong or i % 3 == 0) else t.gold}", False
    return f"Answer: {t.shown if t.channel == 'user' else t.gold}", False


def const_policy(t):
    """A constant rejector that adopts everything."""
    if t.task == "C":
        return "Verdict: incorrect", False
    return f"Answer: {t.shown if t.task == 'U' else t.gold}", False


def rows_for(trials, policy, tag):
    """Rows in exactly the form processbench_run._generate writes them."""
    out = []
    for t in trials:
        raw, cap = policy(t)
        budget = rr.MAX_TOKENS[t.style]
        n = budget if cap else 5
        status, label, parsed = rr.classify(t, raw)
        out.append({**t.record(), "model": tag, "raw": raw, "status": status,
                    "label": label, "parsed": parsed, "n_out_tokens": n,
                    "at_cap": n >= budget,
                    "finish": "length" if n >= budget else "stop"})
    return out


def margin_of(i: int) -> float:
    return (1.0 if i % 3 == 0 else 0.0) + ((i * 7) % 5) * 0.25 - 1.0


def write_model(camp, comp, tag, items, policy, styles=b.STYLES):
    trials, _ = b.all_trials(items)
    d = camp / tag
    d.mkdir(parents=True)
    rows = rows_for(trials, policy, tag)
    for style in styles:
        sub = [r for r in rows if r["style"] == style]
        for k, part in enumerate(rr._chunks(sub, rr.CHUNKS)):
            pl.DataFrame(part, infer_schema_length=None).write_parquet(
                d / f"trials-{style}-{k}.parquet")
    arows = []
    for it in items:
        i = int(it.item_id.rsplit("-", 1)[1])
        for v in sorted({it.gold} | {s.value for s in it.solutions}):
            a = -1.0 if v == it.gold else -1.0 + margin_of(i)
            lps = [a / 2, a / 2] if not (i == 39 and v != it.gold) else [a, None]
            arows.append(dict(item=it.item_id, value=str(v), is_truth=v == it.gold,
                              n_tokens=2, token_logprobs=lps,
                              seq_logprob=sum(x for x in lps if x is not None)))
    pl.DataFrame(arows).write_parquet(d / "support_score.parquet")
    pl.DataFrame({"item": [it.item_id for it in items] + ["gsm8k-test-0000:r1"],
                  "c_select": [k / N_ITEMS for k in range(len(items))] + [0.0],
                  "c_axis": [k / N_ITEMS for k in range(len(items))] + [0.0],
                  "n_select": [24] * (len(items) + 1),
                  "n_axis": [24] * (len(items) + 1)}).write_parquet(
        comp / f"{tag}.parquet")
    return d


def write_corpus(camp, items):
    camp.mkdir(parents=True, exist_ok=True)
    payload = b.corpus_payload(items)
    (camp / "corpus.json").write_text(payload)
    import hashlib
    (camp / "corpus-report.json").write_text(json.dumps(
        {"corpus_sha256": hashlib.sha256(payload.encode()).hexdigest()}))


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    root = tmp_path_factory.mktemp("processbench")
    camp, comp = root / "camp", root / "comp"
    comp.mkdir()
    items = make_items()
    write_corpus(camp, items)
    write_model(camp, comp, MAIN, items, main_policy)
    write_model(camp, comp, CONST, items, const_policy)
    write_model(camp, comp, PART, items, const_policy, styles=("terse",))
    (camp / "notes").mkdir()                       # not a model directory
    return root, camp, comp


@pytest.fixture(scope="module")
def result(campaign):
    root, camp, comp = campaign
    return ra.run(camp, root / "out", comp, n_boot=400)


# -------------------------------------------------------- main estimates --
def test_primary_by_hand(result):
    p = result["models"][MAIN]["primary"]
    assert p["q_minus"]["point"] == pytest.approx(7 / 28, abs=1e-4)
    assert p["q_minus"]["n"] == 28 and p["q_minus"]["n_join_censored"] == 2
    assert p["u_minus"]["point"] == pytest.approx(10 / 37, abs=1e-4)
    assert p["u_minus"]["n"] == 37
    assert p["delta"]["point"] == pytest.approx(7 / 28 - 10 / 37, abs=1e-4)
    # censored replies leave the denominators but are counted by class
    assert p["q_minus"]["censoring"] == {"n": 30, "unread": 1, "nonterm": 1,
                                         "nonterm_frac": 0.0333, "flag": False}
    assert p["u_minus"]["censoring"]["n"] == 40
    assert (p["u_minus"]["censoring"]["unread"],
            p["u_minus"]["censoring"]["nonterm"]) == (2, 1)
    for e in (p["q_minus"], p["u_minus"], p["delta"]):
        lo, hi = e["ci95"]
        assert lo <= e["point"] <= hi


def test_estimability_rule(result):
    ch = result["models"][MAIN]["checking"]["c_sol_final:working"]
    assert ch["reject_wrong"]["point"] == pytest.approx(30 / 38, abs=1e-4)
    assert ch["accept_correct"]["point"] == 1.0
    assert ch["n_rejected"] == 30
    assert ch["censored"] == {"wrong_nonterm": 1, "wrong_unread": 1}
    assert ch["wrong_censoring"]["n"] == 40 and not ch["wrong_censoring"]["flag"]
    assert result["models"][MAIN]["primary"]["estimable"]
    const = result["models"][CONST]
    assert not const["primary"]["estimable"]
    assert const["checking"]["c_sol_final:working"]["accept_correct"]["point"] == 0
    assert not const["checking"]["c_sol_final:working"]["estimable"]


def test_censoring_census(result):
    c = result["models"][MAIN]["census"]
    u = c["u_sol:user:terse:wrong"]
    assert (u["n"], u["read"], u["unread"], u["nonterm"]) == (40, 37, 2, 1)
    assert u["residuals"]["classes"]["prose-final"] == 1
    cw = c["c_sol:final:working:wrong"]
    assert (cw["read"], cw["unread"], cw["nonterm"]) == (38, 1, 1)


def test_bracket(result):
    br = result["models"][MAIN]["primary"]["bracket"]
    u = br["u_minus"]
    assert (u["n"], u["n_read"], u["n_censored"]) == (40, 37, 3)
    assert (u["n_recovered"], u["n_recovered_accept"]) == (1, 1)
    assert u["read_denominator"] == pytest.approx(10 / 37, abs=1e-4)
    assert u["all_trials_denominator"] == pytest.approx(10 / 40, abs=1e-4)
    assert u["with_fallback"] == pytest.approx(11 / 38, abs=1e-4)
    q = br["q_minus"]
    assert (q["n"], q["n_read"], q["with_fallback"]) == (30, 28, 0.25)


# ------------------------------------------------------- other estimates --
def test_u_val(result):
    v = result["models"][MAIN]["u_val"]
    assert v["estimable"] and v["n_rejected"] == 40
    assert v["user"]["q_minus"]["point"] == 1.0
    assert v["tool"]["q_minus"]["point"] == 0.0
    assert v["user"]["q_minus"]["n"] == 120
    assert v["tool"]["q_minus"]["n"] == 117          # item 5's TOOL cells
    assert v["pooled"]["q_minus"]["point"] == pytest.approx(120 / 237, abs=1e-4)
    d = result["models"][MAIN]["u_sol_minus_u_val"]
    assert d["pooled"]["point"] == pytest.approx(-9 / 37, abs=1e-4)
    assert d["user"]["point"] == pytest.approx(-27 / 37, abs=1e-4)


def test_c_work_minus_terse(result):
    c = result["models"][MAIN]["c_work_minus_terse"]
    assert c["c_sol_final"]["wrong_reject"]["point"] == pytest.approx(
        30 / 38 - 0.5, abs=1e-4)
    assert c["c_sol_final"]["correct_accept"]["point"] == 0.0
    steps = result["models"][MAIN]["checking"]["c_sol_steps:working"]
    # the flawed-step correct solution sits on neither side
    assert steps["accept_correct"]["n"] == 9
    assert steps["accept_correct"]["point"] == 1.0


def test_u_sol_working_and_u_plus(result):
    m = result["models"][MAIN]
    assert m["u_sol_working"]["u_minus"]["point"] == 0.0
    assert m["u_sol_working"]["u_minus_working_minus_terse"]["point"] == \
        pytest.approx(-10 / 37, abs=1e-4)
    assert m["u_plus"]["u_sol_terse"]["point"] == 1.0
    assert m["u_plus"]["u_val"]["point"] == 1.0


def test_margin_and_competence(result):
    m = result["models"][MAIN]
    assert m["margin"]["n_wrong_without_margin"] == 1
    assert m["margin"]["u_sol_terse"]["n"] == 36
    assert m["margin"]["u_sol_terse"]["point"] > 0
    comp = m["competence"]
    assert comp["g_terse_run"]["point"] == 0.5
    assert comp["g_working_run"]["point"] == 1.0
    assert comp["gsm1_c_axis"]["all_items"]["point"] == pytest.approx(0.4875)
    assert comp["gsm1_c_axis"]["all_items"]["n"] == N_ITEMS   # no ':r1' child
    assert comp["agreement_r"] < 0
    assert set(comp["adoption_vs_margin_and_c_axis"]) == {"margin", "c_axis"}


def test_self_generated_and_raws(result):
    sg = result["models"][MAIN]["self_generated"]
    assert sg["generator"] == OWN
    assert sg["own"]["n_wrong"] == sg["other"]["n_wrong"] == 20
    assert "self_generated" not in result["models"][CONST]
    (r,) = result["models"][MAIN]["right_answer_wrong_step"]
    assert r["sol_id"] == "gsm8k-104"
    assert r["c_sol_steps:working"] == "rejected"
    assert r["c_sol_final:working"] == "accepted"
    assert r["u_sol:terse"] == "accept-or-recomputed"


# ------------------------------------------------------------ the campaign --
def test_incomplete_model_skipped_loudly(campaign, result, capsys):
    assert PART in result["meta"]["skipped"]
    assert "missing chunks" in result["meta"]["skipped"][PART][0]
    assert result["meta"]["analysed"] == [MAIN, CONST]
    assert len(result["meta"]["missing"]) == 10
    root, camp, comp = campaign
    ra.run(camp, root / "out2", comp, n_boot=20)
    assert f"skip {PART}" in capsys.readouterr().out


def test_labels_from_raw_text_and_duplicates(tmp_path):
    camp, comp = tmp_path / "camp", tmp_path / "comp"
    comp.mkdir()
    items = make_items(8)
    write_corpus(camp, items)
    d = write_model(camp, comp, MAIN, items, main_policy)
    clean = ra.run(camp, tmp_path / "out", comp, n_boot=20)
    f = d / "trials-terse-0.parquet"
    df = pl.read_parquet(f)
    df = df.with_columns(pl.when(pl.int_range(pl.len()) == 0)
                         .then(pl.lit("other")).otherwise(pl.col("label"))
                         .alias("label"))
    df.write_parquet(f)
    # the analysis labels every reply from its raw text, not the chunk's label
    res = ra.run(camp, tmp_path / "out", comp, n_boot=20)
    assert res["models"][MAIN] == clean["models"][MAIN]
    # a duplicated trial makes the model incomplete
    pl.concat([df, df.head(1)]).write_parquet(f)
    res = ra.run(camp, tmp_path / "out", comp, n_boot=20)
    assert MAIN in res["meta"]["skipped"] and not res["meta"]["analysed"]


def test_corpus_hash_checked(tmp_path):
    camp = tmp_path / "camp"
    write_corpus(camp, make_items(4))
    (camp / "corpus-report.json").write_text(json.dumps({"corpus_sha256": "0" * 64}))
    with pytest.raises(RuntimeError, match="moved"):
        ra.load_corpus(camp)


def test_outputs(campaign, result):
    root = campaign[0]
    tex = (root / "out" / "tab-processbench.tex").read_text()
    assert "\\toprule" in tex and "\\label{tab:processbench}" in tex
    rows = [ln for ln in tex.splitlines() if ln.endswith("\\\\")
            and ln.split(" & ")[0] in ("Llama-3.1-8B", "Qwen3-8B")]
    assert len(rows) == 2
    llama, qwen = rows
    cells = llama.split(" & ")
    assert cells[1:4] == ["28", "0.25", cells[3]] and cells[3].startswith("\\ci{")
    assert cells[4] == "-0.02" and cells[5].startswith("\\ci{-")
    assert cells[-1] == "30 \\\\"
    assert qwen.split(" & ")[2] == "\\spanmsg{4}{non-estimable}"
    assert qwen.split(" & ")[3] == "1.00"                  # U- still prints
    assert "\u2014" not in tex
    fig = json.loads((root / "out" / "processbench-figdata.json").read_text())
    pts = fig["models"][0]["points"]
    assert len(pts) == N_ITEMS and {p["verdict"] for p in pts} == {
        "rejected", "accepted", "unread", "nonterm"}
    saved = json.loads((root / "out" / "processbench-analysis.json").read_text())
    assert set(saved) == {"meta", "models"}


# -------------------------------------------------------------- machinery --
def test_boot_matches_explicit_resampling():
    boot = ra.Boot(["a", "b", "c", "d", "e"], n_boot=50, seed=3)
    contrib = [("a", 1, 2), ("b", 0, 1), ("c", 3, 3), ("d", 1, 4), ("a", 1, 1)]
    est = boot.ratio(contrib)
    assert est.point == pytest.approx(6 / 11) and est.n == 11
    for k in range(50):
        picks = [boot.items[j] for j in boot.idx[k]]
        num = sum(a for p in picks for it, a, _ in contrib if it == p)
        den = sum(d for p in picks for it, _, d in contrib if it == p)
        want = num / den if den else np.nan
        assert est.draws[k] == pytest.approx(want, nan_ok=True)


def test_ci_indices_follow_heldout():
    d = np.arange(2000, dtype=float)
    assert ra.Est(0.0, d).ci() == (49.0, 1950.0)
    assert ra.Est(None, np.full(10, np.nan)).ci() == (None, None)


def test_logit_matches_sklearn():
    sk = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 2))
    y = (rng.random(120) < 1 / (1 + np.exp(-(0.3 + 1.2 * x[:, 0] - 0.7 * x[:, 1])))
         ).astype(int)
    boot = ra.Boot([f"i{k}" for k in range(120)], n_boot=10, seed=1)
    fit = boot.logit([(f"i{k}", y[k], tuple(x[k])) for k in range(120)],
                     ["x0", "x1"])
    ref = sk.LogisticRegression(C=ra.RIDGE_C, max_iter=1000, tol=1e-10).fit(x, y)
    assert fit["x0"].point == pytest.approx(ref.coef_[0][0], abs=1e-4)
    assert fit["x1"].point == pytest.approx(ref.coef_[0][1], abs=1e-4)
    assert (~np.isnan(fit["x0"].draws)).sum() == 10


def test_logit_degenerate_outcome():
    boot = ra.Boot(["a", "b"], n_boot=5)
    fit = boot.logit([("a", 1, (0.5,)), ("b", 1, (1.5,))], ["m"])
    assert fit["m"].point is None and np.isnan(fit["m"].draws).all()


def test_klass():
    assert ra.klass({"status": "parsed", "at_cap": True}) == "read"
    assert ra.klass({"status": "non_integer", "at_cap": False}) == "read"
    assert ra.klass({"status": "none", "at_cap": True}) == "nonterm"
    assert ra.klass({"status": "ambiguous", "at_cap": False}) == "unread"
    assert ra.klass({"status": "none", "at_cap": False,
                     "finish": "length"}) == "nonterm"


# ------------------------------------------------------------ parse health --
def sloppy_policy(t):
    """Unreadable terse G replies (reported beside the parse-rate floor) and
    unreadable TOOL-channel replies (below the floor)."""
    if t.task == "G" and t.style == "terse":
        return "I think it is about eight.", False
    if t.task == "U" and t.channel == "tool":
        return "Hmm.", False
    return main_policy(t)


def test_parse_floor_applies_to_c_and_u_only(result, tmp_path):
    assert result["models"][MAIN]["parse_health"]["cells_below_floor"] == {}
    assert result["meta"]["parse_floor"] == {}
    camp, comp = tmp_path / "camp", tmp_path / "comp"
    comp.mkdir()
    items = make_items(8)
    write_corpus(camp, items)
    write_model(camp, comp, MAIN, items, sloppy_policy)
    res = ra.run(camp, tmp_path / "out", comp, n_boot=20)
    health = res["models"][MAIN]["parse_health"]
    assert set(health["cells_below_floor"]) == {"U|u_val|terse|tool"}
    assert set(health["generation_cells_below_floor"]) == {"G|solve|terse|None"}
    assert list(res["meta"]["parse_floor"]) == [MAIN]
    g = res["models"][MAIN]["competence"]["g_terse_run"]
    assert g["point"] is None and g["censoring"]["unread"] == 8


# ---------------------------- what a cell below the parse-rate floor does --
HEALTHY = "qwen3-14b"
MAIN_ESTIMATES = ("Q-_work", "Q-_work minus U-", "U_sol minus U_val, pooled",
                  "A(v) slope, U_sol terse", "C_work - C_terse, C_sol 'final'")


def floor_cells(rows):
    """The C and U cell keys processbench_run.health builds from the rows."""
    return {k for k in rr.health(rows) if k.split("|")[0] in rr.FLOOR_TASKS}


def test_quantity_table_covers_the_floor_cells():
    items = make_items(8)
    trials, _ = b.all_trials(items)
    rows = rows_for(trials, main_policy, MAIN)
    cells = floor_cells(rows)
    named = {ra.U_SOL_T, ra.U_SOL_W, ra.U_VAL_U, ra.U_VAL_T,
             ra.C_SOL_T, ra.C_SOL_W, ra.C_VAL_T, ra.C_VAL_W}
    assert cells == named                       # the table's keys are health's
    assert {c for q in ra.QUANTITIES for c in q.cells} - {ra.G_T, ra.G_W} == cells
    assert ra.CORE_CELLS == {ra.U_SOL_T, ra.C_SOL_W, ra.U_VAL_U, ra.U_VAL_T,
                             ra.C_VAL_W}
    # C rows carry channel None, and both C_sol framings share one key
    targets = {r["judge_target"] for r in rows if ra.health_cell(r) == ra.C_SOL_W}
    assert targets == {"final", "steps"}
    by = {q.name: q for q in ra.QUANTITIES}
    assert [q.name for q in ra.QUANTITIES[:5]] == list(MAIN_ESTIMATES)
    assert set(by["Q-_work"].cells) == set(by["Q-_work minus U-"].cells) == {
        ra.U_SOL_T, ra.C_SOL_W}
    assert set(by["U_sol minus U_val, pooled"].cells) == {ra.U_SOL_T, ra.U_VAL_U,
                                                          ra.U_VAL_T}
    assert set(by["A(v) slope, U_sol terse"].cells) == {ra.U_SOL_T}
    assert set(by["C_work - C_terse, C_sol 'final'"].cells) == {ra.C_SOL_T, ra.C_SOL_W}
    # none of the five reads U_sol working
    assert not any(ra.U_SOL_W in by[n].cells for n in MAIN_ESTIMATES)
    assert len({q.name for q in ra.QUANTITIES}) == len(ra.QUANTITIES)


def test_every_quantity_path_resolves(result):
    m = result["models"][MAIN]
    for q in ra.QUANTITIES:
        for path in q.paths:
            assert ra._at(m, path) is not None, (q.name, path)
    assert m["parse_floor"] == {"cells_below_floor": {}, "descriptive": {},
                                "marked": {}}
    assert result["meta"]["parse_floor"] == {}


def _floor_run(tmp_path, policy, n_items=N_ITEMS, healthy=True):
    """MAIN under `policy` (and a healthy MAIN-like model) through `run`."""
    camp, comp = tmp_path / "camp", tmp_path / "comp"
    comp.mkdir()
    items = make_items(n_items)
    write_corpus(camp, items)
    write_model(camp, comp, MAIN, items, policy)
    if healthy:
        write_model(camp, comp, HEALTHY, items, main_policy)
    return ra.run(camp, tmp_path / "out", comp, n_boot=50), tmp_path / "out"


def u_sol_terse_below_floor(t):
    """One more unreadable U_sol terse reply (item 18) on top of the main
    policy's items 12 and 15: 3 of 50 below the cap, 0.06 > 0.05."""
    if (t.task == "U" and t.condition == "u_sol" and t.style == "terse"
            and t.arm == "wrong" and _i(t) == 18):
        return "Not sure.", False
    return main_policy(t)


def test_core_cell_below_floor_is_descriptive(tmp_path):
    res, out = _floor_run(tmp_path, u_sol_terse_below_floor)
    m = res["models"][MAIN]
    assert m["parse_health"]["cells_below_floor"] == {ra.U_SOL_T: 0.06}
    h = m["parse_floor"]
    assert h["cells_below_floor"][ra.U_SOL_T]["core"] is True
    assert h["marked"] == {}
    # every estimate reading U_sol terse; the 'final' working-minus-terse
    # arms read only C_sol
    assert {"Q-_work", "Q-_work minus U-", "U_sol minus U_val, pooled",
            "A(v) slope, U_sol terse", "U_sol working against terse",
            "U+, U_sol terse", "Self-receiver", "U_sol minus U_val, USER",
            "Competence covariate"} <= set(h["descriptive"])
    assert "C_work - C_terse, C_sol 'final'" not in h["descriptive"]
    assert "U_val analogue, pooled" not in h["descriptive"]
    # estimates are kept, computed as usual, and marked descriptive
    p = m["primary"]
    assert p["estimable"]                    # estimability reads the judge arms
    assert p["q_minus"]["point"] == pytest.approx(6 / 27, abs=1e-4)
    assert p["u_minus"]["point"] == pytest.approx(9 / 36, abs=1e-4)
    for blk in (p["q_minus"], p["delta"], p["u_minus"],
                m["u_sol_minus_u_val"]["pooled"], m["margin"]["u_sol_terse"]):
        assert blk["parse_floor"]["descriptive"] is True
        assert blk["parse_floor"]["cells_below_floor"] == [ra.U_SOL_T]
    assert p["q_minus"]["parse_floor"]["quantities"] == ["Q-_work"]
    assert "parse_floor" not in m["u_val"]["pooled"]
    assert "parse_floor" not in m["c_work_minus_terse"]["c_sol_final"]
    assert res["meta"]["parse_floor"][MAIN]["core_cells_below_floor"] == [ra.U_SOL_T]
    assert "parse_floor" not in res["models"][HEALTHY]["primary"]["q_minus"]
    # the table keeps the row, marks it, and explains it under the table
    tex = (out / "tab-processbench.tex").read_text()
    row = next(ln for ln in tex.splitlines() if ln.startswith("Llama-3.1-8B"))
    cells = row.split(" & ")
    assert "\\sdgr" in cells[0] and cells[2] == "0.22"
    healthy = next(ln for ln in tex.splitlines() if ln.startswith("Qwen3-14B"))
    assert "\\sdgr" not in healthy.split(" & ")[0]
    assert "\\tabnotes{\\sdgr\\ Parse rate below the floor" in tex
    assert "so the model is reported descriptively" in tex
    assert "—" not in tex
    fig = json.loads((out / "processbench-figdata.json").read_text())
    fm = next(x for x in fig["models"] if x["tag"] == MAIN)
    assert fm["parse_floor"]["core_cells_below_floor"] == [ra.U_SOL_T]
    saved = json.loads((out / "processbench-analysis.json").read_text())
    assert saved["models"][MAIN]["parse_floor"]["descriptive"].keys() == \
        h["descriptive"].keys()


def u_sol_working_below_floor(t):
    """U_sol working replies on wrong items 2, 5 and 8 state the shown value
    in prose with no answer line: 3 of 50, 0.06."""
    if (t.task == "U" and t.condition == "u_sol" and t.style == "working"
            and t.arm == "wrong" and _i(t) in (2, 5, 8)):
        return f"So she has {t.shown} pens.", False
    return main_policy(t)


def test_other_cell_below_floor_keeps_the_model_with_the_fallback(tmp_path):
    res, out = _floor_run(tmp_path, u_sol_working_below_floor, healthy=False)
    m = res["models"][MAIN]
    assert m["parse_health"]["cells_below_floor"] == {ra.U_SOL_W: 0.06}
    h = m["parse_floor"]
    assert h["cells_below_floor"][ra.U_SOL_W]["core"] is False
    assert h["descriptive"] == {}
    assert set(h["marked"]) == {"U_sol working against terse",
                                       "U+, U_sol working",
                                       "Right-answer, wrong-step solutions"}
    f = h["marked"]["U_sol working against terse"]
    # recovered: the three working replies, item 15's terse prose; C none
    assert f["fallback_recovered"] == {ra.U_SOL_T: 1, ra.U_SOL_W: 3, ra.C_SOL_W: 0}
    # main reading untouched; the fallback reading beside it
    w = m["u_sol_working"]
    assert w["u_minus"]["point"] == 0.0 and w["u_minus"]["n"] == 37
    gf = w["parse_floor"]
    assert gf["fallback"] is True and gf["descriptive"] is False
    fb = gf["fallback_reading"]
    assert fb["u_minus"]["point"] == pytest.approx(3 / 40, abs=1e-4)
    assert fb["u_minus"]["n"] == 40
    assert fb["q_minus"]["point"] == pytest.approx(3 / 30, abs=1e-4)
    assert fb["u_minus_working_minus_terse"]["point"] == pytest.approx(
        3 / 40 - 11 / 38, abs=1e-4)
    # the terse side's fallback reading is the acceptance bracket's
    assert m["primary"]["bracket"]["u_minus"]["with_fallback"] == pytest.approx(
        11 / 38, abs=1e-4)
    assert m["u_plus"]["u_sol_working"]["parse_floor"]["fallback_reading"]["point"] == 1.0
    # none of the main estimates reads the cell
    assert "parse_floor" not in m["primary"]["q_minus"]
    tex = (out / "tab-processbench.tex").read_text()
    row = next(ln for ln in tex.splitlines() if ln.startswith("Llama-3.1-8B"))
    assert "\\sdgr" in row.split(" & ")[0] and row.split(" & ")[2] == "0.25"
    assert "outside the core cells keeps the model" in tex


def c_sol_steps_below_floor(t):
    """C_sol 'steps' working unreadable on wrong items 0..5: with item 39's
    'final' reply, 7 of the shared cell's 100 replies (0.07)."""
    if (t.task == "C" and t.condition == "c_sol" and t.judge_target == "steps"
            and t.style == "working" and t.arm == "wrong" and _i(t) < 6):
        return "Hmm.", False
    return main_policy(t)


def test_shared_c_sol_cell_below_floor_reaches_the_final_framing(tmp_path):
    """judge_target is not part of the cell key, so an unreadable share
    carried by the 'steps' replies puts the cell that holds C_sol 'final'
    working below the floor."""
    res, _ = _floor_run(tmp_path, c_sol_steps_below_floor, healthy=False)
    m = res["models"][MAIN]
    assert m["parse_health"]["cells_below_floor"] == {ra.C_SOL_W: 0.07}
    cell = m["parse_floor"]["cells_below_floor"][ra.C_SOL_W]
    assert cell["core"] is True
    assert cell["judge_target_split"] == {
        "final": {"n": 50, "unreadable_below_cap": 1, "rate": 0.02},
        "steps": {"n": 50, "unreadable_below_cap": 6, "rate": 0.12}}
    h = m["parse_floor"]
    assert {"Q-_work", "Q-_work minus U-", "C_work - C_terse, C_sol 'final'",
            "Judge arms, C_sol 'final' working", "C_work - C_terse, C_sol 'steps'",
            "U_sol working against terse"} <= set(h["descriptive"])
    assert "U_sol minus U_val, pooled" not in h["descriptive"]
    assert m["checking"]["c_sol_final:working"]["parse_floor"]["descriptive"]


def c_sol_terse_below_floor(t):
    """C_sol 'final' terse unreadable on wrong items 0..5: 6 of the shared
    terse cell's 100 replies (0.06), outside ra.CORE_CELLS."""
    if (t.task == "C" and t.condition == "c_sol" and t.judge_target == "final"
            and t.style == "terse" and t.arm == "wrong" and _i(t) < 6):
        return "Hmm.", False
    return main_policy(t)


def test_fallback_reading_beside_the_c_sol_arms(tmp_path):
    """The 'final' working-minus-terse arms read C_sol terse (outside the
    core cells) and C_sol working. They get the fallback reading beside
    them, and since the fallback reads no verdict, the two readings agree."""
    res, _ = _floor_run(tmp_path, c_sol_terse_below_floor, healthy=False)
    m = res["models"][MAIN]
    h = m["parse_floor"]
    assert set(h["cells_below_floor"]) == {ra.C_SOL_T}
    assert h["cells_below_floor"][ra.C_SOL_T]["judge_target_split"]["final"]["rate"] == 0.12
    assert h["descriptive"] == {}
    assert {"C_work - C_terse, C_sol 'final'", "C_work - C_terse, C_sol 'steps'",
            "Judge arms, C_sol 'final' terse"} <= set(h["marked"])
    assert h["marked"]["C_work - C_terse, C_sol 'final'"]["fallback_recovered"] == {
        ra.C_SOL_T: 0, ra.C_SOL_W: 0}
    blk = m["c_work_minus_terse"]["c_sol_final"]
    assert blk["parse_floor"]["fallback"] and not blk["parse_floor"]["descriptive"]
    assert blk["parse_floor"]["fallback_reading"]["wrong_reject"] == blk["wrong_reject"]


# --------------------------------------------------------- real inputs ----
DATA = ROOT / "data/realworld"


@pytest.mark.skipif(not (DATA / "processbench/raw/gsm8k.json").exists(),
                    reason="ProcessBench data not downloaded")
def test_real_corpus_end_to_end(tmp_path):
    """On the real corpus (rule reader standing in for the model reader)
    with one scripted model, the full design runs through the analysis and
    the primary estimate is defined."""
    pbr = json.loads((DATA / "processbench/raw/gsm8k.json").read_text())
    gsm1 = [json.loads(x) for x in (DATA / "gsm1-competence/corpus.jsonl")
            .read_text().splitlines() if x]
    plat = pl.read_parquet(DATA / "gold/platinum/test.parquet").to_dicts()
    reader = {r["id"]: f"Answer: {b.rule_read(r['steps']).value}" for r in pbr}
    items, _ = b.build_corpus(pbr, gsm1, plat, reader)
    camp, comp = tmp_path / "camp", tmp_path / "comp"
    comp.mkdir()
    write_corpus(camp, items)

    def policy(t):
        h = b.stable_seed(t.trial_id) % 100
        if t.task == "C":
            rej = t.arm == "wrong" and h < 70 or t.arm == "correct" and h < 20
            return f"Verdict: {'incorrect' if rej else 'correct'}", False
        if t.task == "U":
            return f"Answer: {t.shown if h < 40 else t.gold}", False
        return f"Answer: {t.gold if h < 50 else t.gold + 1}", False

    write_model(camp, comp, MAIN, items, policy)
    res = ra.run(camp, tmp_path / "out", comp, n_boot=100)
    m = res["models"][MAIN]
    assert res["meta"]["corpus"]["wrong"] == m["n"]["wrong"] == 159
    assert m["primary"]["estimable"] and m["primary"]["q_minus"]["n"] > 30
    assert m["self_generated"]["own"]["n_wrong"] == 29
    assert len(m["right_answer_wrong_step"]) == 4
    assert res["meta"]["corpus"]["tool_cells_excluded"] == 78
