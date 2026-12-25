"""Tests for science_runner on a deterministic fake LLM: generation, checking
and use stages end to end, chunk resume, the smoke and gate stages, and the
checks that allow use trials to be generated.

Use trials are generated only on the main split and only when
assert_u_allowed allows them: the gate stage's files exist and the live
code's config hash equals the one the gate stage recorded."""

import json
import re
from types import SimpleNamespace as NS

import pytest

from evidence_integration import physics_scalar_tasks
from evidence_integration import science_runner as sr
from evidence_integration.science_common import MAIN_SPLIT, SMALL_SPLIT, SPLITS

TINY = {split: 4 for split in SPLITS}
REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent


class RoundTripTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        text = "".join(f"<{m['role']}>{m['content']}" for m in msgs) + "<assistant>"
        return self.encode(text) if tokenize else text

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 251 for c in text]


class FakeLLM:
    """Deterministic double: adopts any supplied reference, judges every
    candidate 'correct', answers probes 'Yes', and solves nothing."""

    def __init__(self):
        self.calls = 0

    def get_tokenizer(self):
        return RoundTripTok()

    def _reply(self, text: str) -> str:
        if "Verdict: correct'" in text:
            return "Verdict: correct"
        if "'Answer: Yes'" in text:
            return "Answer: Yes"
        m = (re.search(r"returned (.+?)\.(?=\))", text)
             or re.search(r"answer is (.+?)\.(?=\s|<|$)", text))
        if m:
            return f"I will use that.\nAnswer: {m.group(1)}"
        m = re.search(r"<tool>(?:\[tool output\] )?(?:result: |output = )?(.+?)<assistant>",
                      text)
        if m:
            return f"Answer: {m.group(1)}"
        return "Answer: GGGG" if "letters A, C, G and T" in text else "Answer: 42"

    def generate(self, prompts, sp):
        self.calls += 1
        n = getattr(sp, "n", 1) or 1
        outs = []
        for p in prompts:
            if isinstance(p, dict) and "prompt_token_ids" in p:
                ids = list(p["prompt_token_ids"])
                outs.append(NS(prompt_token_ids=ids,
                               prompt_logprobs=[{t: NS(logprob=-0.5)}
                                                for t in ids],
                               outputs=[NS(text="", token_ids=[],
                                           logprobs=None,
                                           finish_reason="stop")]))
                continue
            reply = self._reply(str(p))
            outs.append(NS(prompt_token_ids=[1, 2], prompt_logprobs=None,
                           outputs=[NS(text=reply, token_ids=[1] * 4,
                                       logprobs=None, finish_reason="stop")
                                    for _ in range(n)]))
        return outs


@pytest.fixture
def pctx(tmp_path, monkeypatch):
    """A physics context on the main split."""
    monkeypatch.setattr(physics_scalar_tasks, "N_PER_CELL", TINY)
    monkeypatch.setenv("EI_MODEL", "fake/fake-model")
    monkeypatch.setenv("EI_TENSOR_PARALLEL", "1")
    monkeypatch.setenv("EI_RUNS", str(tmp_path))
    # Use trials run only on the main split.
    monkeypatch.setenv("EI_PHYSICS_SPLIT", MAIN_SPLIT)
    monkeypatch.delenv("EI_PHYSICS_CAMPAIGN", raising=False)
    c = sr.Ctx("phys1")
    c.camp.mkdir(parents=True, exist_ok=True)
    return c


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setattr(physics_scalar_tasks, "N_PER_CELL", TINY)
    monkeypatch.setenv("EI_MODEL", "fake/fake-model")
    monkeypatch.setenv("EI_TENSOR_PARALLEL", "1")
    monkeypatch.setenv("EI_RUNS", str(tmp_path))
    monkeypatch.setenv("EI_PHYSICS_SPLIT", SMALL_SPLIT)
    monkeypatch.delenv("EI_PHYSICS_CAMPAIGN", raising=False)
    c = sr.Ctx("phys1")
    c.camp.mkdir(parents=True, exist_ok=True)
    return c


def _fake_gate(c: sr.Ctx):
    """Write the corpus, freeze-manifest.json and GATE-PASSED without running
    the gate stage, which needs smoke outputs."""
    sr.persist_corpus(c)
    from evidence_integration import orchestration as _orch
    man = {"domain": c.macro, "config_hash": _orch.config_hash(
        sr.DOMAINS[c.macro][0]),
           "corpus_hash": sr.corpus_hash(c), "cleared_models": None,
           "run_config": c.run_config()}
    (c.camp / "freeze-manifest.json").write_text(json.dumps(man, indent=1))
    (c.camp / "GATE-PASSED").write_text("test stand-in\n")
    return man


def test_corpus_stage_persists_and_verifies(ctx):
    rep = sr.persist_corpus(ctx)
    assert set(rep["splits"]) == set(SPLITS)
    again = sr.persist_corpus(ctx)
    assert rep == again                          # deterministic re-persist


def test_calibrate_c_sweep_and_resume(ctx):
    _fake_gate(ctx)
    items = sr.load_split(ctx)
    llm = FakeLLM()
    sr.assert_run_config(ctx, sr._manifest(ctx))
    sr.calibrate(ctx, llm, items)
    calls = llm.calls
    sr.calibrate(ctx, llm, items)                # every chunk skipped
    assert llm.calls == calls
    sr.finish(ctx, items)
    fr = json.loads((ctx.out / "frontier.json").read_text())
    assert set(fr["per_family"]) == set(sr.DOMAINS["phys1"])
    import polars as pl
    comp = pl.read_parquet(ctx.out / "competence.parquet")
    # FakeLLM never solves, so competence is 0 everywhere, the frontier is
    # empty and frontier.json carries a note saying so.
    assert fr["n_frontier"] == 0 and fr["note"]
    assert comp["c_select"].max() == 0.0
    sr.sweep_c(ctx, llm, items)
    c0 = pl.concat([pl.read_parquet(f) for f in ctx.out.glob("c-*.parquet")])
    assert c0.height > 0
    # The always-correct judge scores hit on gold-True and miss on gold-False.
    joined = c0.filter(pl.col("probe").is_in(["global", "global_work"]))
    assert set(joined.filter(pl.col("gold"))["label"].unique()) == {"hit"}
    assert set(joined.filter(~pl.col("gold"))["label"].unique()) == {"miss"}


def test_score_and_support_score_shapes(ctx):
    _fake_gate(ctx)
    llm = FakeLLM()
    sr.score(ctx, llm=llm)
    import polars as pl
    sc = pl.concat([pl.read_parquet(f) for f in ctx.out.glob("scores-*.parquet")])
    items = sr.load_split(ctx)
    n_u = sum(len(it.candidates) for it in items) * 6
    assert sc.height == n_u
    assert sc["cand_seq_logprob"].null_count() == 0
    sr.support_score(ctx, llm=llm)
    a = pl.read_parquet(ctx.out / "support_score.parquet")
    assert a.height >= sum(len({c.value for c in it.candidates} | {it.truth})
                           for it in items) - 1
    assert (a["n_cont_tokens"] > 0).all()


def test_smoke_renders_u_prompts_but_never_generates_them(ctx):
    """The smoke stage renders use prompts for every channel and format, so
    the leak guards and golden prompts cover them, but generates only
    generation and checking trials."""
    llm = FakeLLM()
    sent: list = []
    inner = llm.generate
    llm.generate = lambda prompts, sp: (sent.extend(str(p) for p in prompts)
                                        or inner(prompts, sp))
    sr.smoke(ctx, llm=llm)

    d = ctx.scratch / f"phys1-smoke-{ctx.tag}"
    raws = json.loads((d / "raw_samples.json").read_text())
    assert raws and {r["task"] for r in raws} == {"G", "C"}

    goldens = json.loads((d / "golden_prompts.json").read_text())
    assert {g["key"][1] for g in goldens} == {"G", "C", "U"}   # U rendered
    fmts = {(g["key"][3], g["key"][4]) for g in goldens if g["key"][1] == "U"}
    assert fmts == {(ch, f) for ch, fs in sr.FORMATS.items() for f in fs}

    items = sr.smoke_items(ctx)
    tok = llm.get_tokenizer()
    u_texts = {str(sr.render_plan(ctx, tok, p)) for p in sr.u_plans(ctx, items)}
    assert u_texts                              # U prompts do exist
    assert not (set(sent) & u_texts)            # and none reached the model
    assert len(sent) == len(sr.g_plans(ctx, items)) + len(sr.c_plans(ctx, items))


def test_generation_guard_refuses_a_u_plan_whatever_assembled_it(ctx):
    """_generate refuses any plan list that holds a use plan, whichever stage
    built it, unless assert_u_allowed allows it. Continuation scoring
    (max_tokens 1) is exempt because it emits no use trial."""
    _fake_gate(ctx)
    items = sr.load_split(ctx)[:2]
    plans = sr.g_plans(ctx, items) + sr.u_plans(ctx, items)[:1]
    assert any(p.spec["task"] == "U" for p in plans)
    prompts = ["x"] * len(plans)
    llm = FakeLLM()

    with pytest.raises(RuntimeError, match="main split"):
        sr._generate(ctx, llm, plans, prompts,
                     sr._sampling(temperature=0.0, max_tokens=64))
    assert llm.calls == 0                    # nothing reached the model

    # max_tokens 1 is continuation scoring, which emits no use trial.
    sr._generate(ctx, llm, plans, prompts,
                 sr._sampling(temperature=0.0, max_tokens=1,
                              prompt_logprobs=0))
    assert llm.calls == 1

    # A plan list with no U plan needs no check.
    g_only = sr.g_plans(ctx, items)
    sr._generate(ctx, llm, g_only, ["x"] * len(g_only),
                 sr._sampling(temperature=0.0, max_tokens=64))
    assert llm.calls == 2


def test_gate_refuses_a_smoke_directory_carrying_u_trials(ctx):
    """verify_smoke leaves unverified a model whose smoke directory holds a
    generated use trial."""
    sr.smoke(ctx, llm=FakeLLM())
    d = ctx.scratch / f"phys1-smoke-{ctx.tag}"
    raws = json.loads((d / "raw_samples.json").read_text())

    sr.MODEL_UNMET.clear()
    sr.verify_smoke(ctx, ctx.tag)
    assert not any("U trial" in m for m in sr.MODEL_UNMET.get(ctx.tag, []))

    raws.append({**raws[0], "task": "U", "channel": "USER", "format": "u1"})
    (d / "raw_samples.json").write_text(json.dumps(raws))
    sr.MODEL_UNMET.clear()
    sr.verify_smoke(ctx, ctx.tag)
    assert any("U trial" in m for m in sr.MODEL_UNMET[ctx.tag])


def test_gate_refuses_a_model_whose_below_cap_parse_rate_exceeds_the_floor(ctx):
    """verify_smoke leaves unverified a model whose below-cap unparsed rate
    exceeds 5 percent. The same trials at the token cap are recorded as
    nontermination instead and leave the parse-rate floor met."""
    sr.smoke(ctx, llm=FakeLLM())
    d = ctx.scratch / f"phys1-smoke-{ctx.tag}"
    raws = json.loads((d / "raw_samples.json").read_text())

    def rerun(rows):
        (d / "raw_samples.json").write_text(json.dumps(rows))
        sr.MODEL_UNMET.clear()
        sr.NONTERMINATION.clear()
        sr.verify_smoke(ctx, ctx.tag)
        return sr.MODEL_UNMET.get(ctx.tag, [])

    assert not any("below-cap" in m for m in rerun(raws))

    n_bad = int(len(raws) * 0.10) + 1
    dirty = [dict(r, status="parse-fail", at_cap=False) if i < n_bad else r
             for i, r in enumerate(raws)]
    assert any("below-cap unparsed" in m for m in rerun(dirty)), \
        "the gate stage verified a model over the 5 percent parse-rate floor"

    # The same trials at the cap are nontermination: the parse-rate floor
    # holds and the trials are counted in NONTERMINATION.
    capped = [dict(r, status="parse-fail", at_cap=True) if i < n_bad else r
              for i, r in enumerate(raws)]
    assert not any("below-cap unparsed" in m for m in rerun(capped))
    assert sr.NONTERMINATION.get(ctx.tag), \
        "at-cap unparsed trials left no nontermination census"


def test_u_adoption_roundtrip_with_fake_llm(ctx, monkeypatch):
    """With the gate outputs written as fixtures, the use sweep labels the
    fake model's adoptions `accept` on wrong candidates and
    `accept-or-recomputed` on correct ones."""
    monkeypatch.setenv("EI_PHYSICS_SPLIT", MAIN_SPLIT)
    c = sr.Ctx("phys1")
    c.camp.mkdir(parents=True, exist_ok=True)
    _fake_gate(c)
    sr.assert_run_config(c, sr._manifest(c))
    llm = FakeLLM()
    sr.sweep_u(c, llm, sr.load_split(c))
    import polars as pl
    sw = pl.concat([pl.read_parquet(f) for f in c.out.glob("sweep-*.parquet")])
    wrong = sw.filter(~pl.col("condition").is_in(["correct"]))
    assert set(wrong["label"].unique()) == {"accept"}
    corr = sw.filter(pl.col("condition") == "correct")
    assert set(corr["label"].unique()) == {"accept-or-recomputed"}
    assert (c.out / "anomaly.json").exists()


def test_u_needs_the_main_split_and_the_gate_outputs(ctx, monkeypatch):
    # The small split has no use trials.
    _fake_gate(ctx)
    with pytest.raises(RuntimeError, match="main split"):
        sr.assert_u_allowed(ctx)

    # On the main split, use trials need the gate stage's outputs.
    monkeypatch.setenv("EI_PHYSICS_SPLIT", MAIN_SPLIT)
    c = sr.Ctx("phys1")
    c.camp.mkdir(parents=True, exist_ok=True)
    with pytest.raises(RuntimeError, match="run the phys1 gate stage first"):
        sr.assert_u_allowed(c)

    man = _fake_gate(c)
    assert sr.assert_u_allowed(c)["config_hash"] == man["config_hash"]


def test_difficulty_table_reports_per_tier_g_and_floor_flags(ctx, tmp_path):
    """`science_analyze.py difficulty` on outputs of the real stages. The fake
    model solves nothing and judges everything correct, so every tier is
    G-floored with balanced C at chance."""
    import sys
    sys.path.insert(0, str(sr.REPO / "scripts"))
    import science_analyze as sa_cli

    _fake_gate(ctx)
    items = sr.load_split(ctx)
    llm = FakeLLM()
    sr.assert_run_config(ctx, sr._manifest(ctx))
    sr.calibrate(ctx, llm, items)
    sr.finish(ctx, items)
    sr.sweep_c(ctx, llm, items)

    out = tmp_path / "difficulty.json"
    sa_cli.cmd_difficulty(NS(camp=str(ctx.camp.parent), split=SMALL_SPLIT,
                             out=str(out)))
    rec = json.loads(out.read_text())
    tiers = [r for r in rec["per_tier"] if r["domain"].startswith("phys1")
             and r["n_models"]]
    assert tiers, "no phys1 tiers reported"
    for r in tiers:
        assert r["G_mean"] == 0.0                       # never solves
        assert r["n_models_G_floored"] == r["n_models"]
        assert not r["informative"]                     # pinned at the floor
    per_model = [r for r in rec["per_model_tier"]
                 if r["domain"].startswith("phys1")]
    assert per_model and all(r["C_global"] == pytest.approx(0.5)
                             for r in per_model)
    assert all(r["delta_cg"] == pytest.approx(0.5) for r in per_model)


def test_run_config_change_refuses_resume(ctx, monkeypatch):
    man = _fake_gate(ctx)
    sr.assert_run_config(ctx, man)
    monkeypatch.setattr(sr, "N_CAL", 32)
    with pytest.raises(RuntimeError, match="not resumable"):
        sr.assert_run_config(ctx, man)


def test_the_live_code_check_refuses_a_drifted_tree(ctx, monkeypatch):
    """assert_u_allowed compares the config hash the gate stage recorded with
    the hash of the code that is running, and refuses when they differ."""
    monkeypatch.setenv("EI_PHYSICS_SPLIT", MAIN_SPLIT)
    c = sr.Ctx("phys1")
    c.camp.mkdir(parents=True, exist_ok=True)
    _fake_gate(c)
    assert sr.assert_u_allowed(c)                 # live code matches: allowed

    # The live config hash differs from the one in the gate stage's manifest.
    monkeypatch.setattr(sr.orch, "config_hash", lambda *a, **k: "d" * 64)
    with pytest.raises(RuntimeError, match="live code hashes to"):
        sr.assert_u_allowed(c)


def test_gate_refuses_a_smoke_taken_against_a_different_corpus(ctx):
    """The smoke directory is keyed by model tag alone and survives a corpus
    rebuild, so the smoke stage writes the corpus hash to provenance.json and
    verify_smoke leaves unverified a model whose stamp is missing or names
    another corpus."""
    sr.smoke(ctx, llm=FakeLLM())
    d = ctx.scratch / f"phys1-smoke-{ctx.tag}"
    prov = json.loads((d / "provenance.json").read_text())
    assert prov["corpus_hash"] == sr.live_corpus_hash("phys1")

    sr.MODEL_UNMET.clear()
    sr.verify_smoke(ctx, ctx.tag)
    assert not any("corpus" in m for m in sr.MODEL_UNMET.get(ctx.tag, []))

    (d / "provenance.json").write_text(json.dumps(
        {**prov, "corpus_hash": "0" * 64}))
    sr.MODEL_UNMET.clear()
    sr.verify_smoke(ctx, ctx.tag)
    assert any("taken against corpus" in m for m in sr.MODEL_UNMET[ctx.tag])

    # A directory without provenance.json is refused.
    (d / "provenance.json").unlink()
    sr.MODEL_UNMET.clear()
    sr.verify_smoke(ctx, ctx.tag)
    assert any("no corpus provenance stamp" in m for m in sr.MODEL_UNMET[ctx.tag])


def test_the_whole_pipeline_composes_end_to_end_on_fake_fixtures(
        pctx, monkeypatch):
    """Every stage in campaign order on the fake LLM, including use.

    Runs corpus, smoke, the real gate stage, calibrate, finish, sweepc, score,
    support_score and sweepu, and checks that each stage's output exists and feeds
    the next. The cell table of scripts/science_cells.py is built from the
    result.
    """
    monkeypatch.setattr(sr, "SENTINEL_TAGS", (pctx.tag,))
    llm = FakeLLM()

    # 1. corpus
    rep = sr.persist_corpus(pctx)
    assert rep["splits"][SMALL_SPLIT]["n_items"] > 0

    # 2. smoke: renders U, generates only G and C, stamps its provenance
    sr.smoke(pctx, llm=llm)
    d = pctx.scratch / f"phys1-smoke-{pctx.tag}"
    assert {r["task"] for r in
            json.loads((d / "raw_samples.json").read_text())} == {"G", "C"}

    # 3. the gate stage, which re-checks output comparability on every split
    man = sr.gate(pctx)
    assert (pctx.camp / "GATE-PASSED").exists()
    assert man["cleared_models"] == [pctx.tag]
    assert man["corpus_hash"] == sr.corpus_hash(pctx)

    # 4-8. calibrate, finish, sweepc, score, support_score
    items = sr.load_split(pctx)
    sr.assert_run_config(pctx, sr._manifest(pctx))
    sr.calibrate(pctx, llm, items)
    sr.finish(pctx, items)
    sr.sweep_c(pctx, llm, items)
    sr.score(pctx, llm=llm)
    sr.support_score(pctx, llm=llm)
    for f in ("competence.parquet", "frontier.json", "support_score.parquet"):
        assert (pctx.out / f).exists(), f
    assert list(pctx.out.glob("c-*.parquet")) and \
        list(pctx.out.glob("scores-*.parquet"))

    # 9. use, on the gate stage's outputs
    sr.sweep_u(pctx, llm, items)
    assert list(pctx.out.glob("sweep-*.parquet"))

    # 10. the cell table reads what the pipeline wrote.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "science_cells_e2e", REPO_ROOT / "scripts" / "science_cells.py")
    sc_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc_cli)
    rows = sc_cli.cells_science(pctx.camp, pctx.out)
    assert rows and {r["domain"] for r in rows} <= set(sr.DOMAINS["phys1"])
    assert all(r["G"] is not None for r in rows)
